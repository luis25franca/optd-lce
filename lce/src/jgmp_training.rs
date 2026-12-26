//! jgmp_training.rs — Training pipelines for the JGMP architecture (MSE and Flow Loss).

use std::collections::HashSet;
use std::path::PathBuf;

use candle_core::{Device, Tensor};
use candle_nn::{AdamW, Optimizer, ParamsAdamW};

use crate::estimator::{EstimatorConfig, LossType, compute_mse_loss};
use crate::featurizer::Predicate;
use crate::flow_loss::{
    DEFAULT_FLOW_GRAD_CLIP_NORM, FlowCostModel, FlowGraph, candle_surrogate_loss,
    clip_grad_l2_norm, evaluate_flow_loss,
};
use crate::jgmp_featurizer::{
    DEFAULT_UNKNOWN_TABLE_ROWS, JgmpBatch, JgmpEdge, JgmpFeaturizer, JgmpGraph,
    alias_to_table_name, extract_jgmp_samples,
};
use crate::jgmp_model::{JgmpModel, JgmpModelConfig};
use crate::model::{AnyModel, ModelConfig, ModelType};
use crate::qrep::load_qdata;
use crate::training::shuffle_slice;

/// Probability of replacing a node `table_id` or edge `join_id` with `UNKNOWN_ID` during JGMP training.
pub(crate) const UNKNOWN_DROPOUT_P: f64 = 0.05;

/// Clones `graph` and randomly replaces node/edge IDs with `UNKNOWN_ID` so the unknown embedding is trained.
pub(crate) fn dropout_unknown_ids(
    graph: &JgmpGraph,
    drop_prob: f64,
    rng: &mut impl rand::Rng,
) -> JgmpGraph {
    let mut g = graph.clone();
    for n in &mut g.nodes {
        if rng.gen_bool(drop_prob) {
            n.table_id = crate::jgmp_featurizer::UNKNOWN_ID;
        }
    }
    for e in &mut g.edges {
        if rng.gen_bool(drop_prob) {
            e.join_id = crate::jgmp_featurizer::UNKNOWN_ID;
        }
    }
    g
}

/// Self-supervised monotonicity loss from `dbis-ukon/jgmp` (`CardinalityModel.loss_relation`):
/// penalizes `preds_lesser > preds_greater` via `relu(preds_lesser - preds_greater)^2`.
pub fn compute_relation_loss(
    preds_lesser: &Tensor,
    preds_greater: &Tensor,
) -> candle_core::Result<Tensor> {
    let violation = (preds_lesser - preds_greater)?.relu()?;
    violation.sqr()?.mean_all()
}

enum MonotonicityOp {
    RelaxPredicate(usize),
    DropLeafPk(usize),
}

fn resolve_node_table<'a>(
    featurizer: Option<&'a JgmpFeaturizer>,
    alias: &'a str,
    table_id: usize,
) -> &'a str {
    featurizer
        .and_then(|f| f.id_to_table.get(table_id).map(|s| s.as_str()))
        .unwrap_or_else(|| alias_to_table_name(alias))
}

/// Produce a strictly less restrictive (`C(G) <= C(G_relaxed)`) graph by either:
/// 1) removing local predicates on a selective node (restoring unfiltered bitmap & `log_cardinality`), or
/// 2) removing a leaf primary-key table connected by a single FK -> PK join edge (Paper Section 5.2).
pub fn relax_graph_for_monotonicity(
    graph: &JgmpGraph,
    featurizer: Option<&JgmpFeaturizer>,
    seed: usize,
) -> Option<JgmpGraph> {
    let mut ops: Vec<MonotonicityOp> = Vec::new();
    for (idx, n) in graph.nodes.iter().enumerate() {
        let tbl = resolve_node_table(featurizer, &n.alias, n.table_id);
        let base_rows = featurizer
            .map(|f| f.table_rows(tbl))
            .unwrap_or(DEFAULT_UNKNOWN_TABLE_ROWS);
        let unfilt_log = (base_rows.ln() as f32).max(0.0);
        let unfilt_bm = featurizer.map(|f| f.compute_sample_bitmap(tbl, &[]));
        let bm_filtered = match &unfilt_bm {
            Some(ub) => n.sample_bitmap != *ub,
            None => n.sample_bitmap.iter().any(|&b| b < 1.0),
        };
        if bm_filtered || n.log_cardinality + 1e-3 < unfilt_log {
            ops.push(MonotonicityOp::RelaxPredicate(idx));
        }
    }

    if graph.nodes.len() >= 2 {
        for v in 0..graph.nodes.len() {
            let incident_edges: Vec<&JgmpEdge> = graph
                .edges
                .iter()
                .filter(|e| e.src_node_idx == v || e.dst_node_idx == v)
                .collect();
            let incoming_fk = incident_edges
                .iter()
                .filter(|e| e.dst_node_idx == v && e.direction > 0.5)
                .count();
            if incoming_fk == 1 && incident_edges.len() == 2 {
                ops.push(MonotonicityOp::DropLeafPk(v));
            }
        }
    }

    if ops.is_empty() {
        return None;
    }

    match ops[seed % ops.len()] {
        MonotonicityOp::RelaxPredicate(chosen) => {
            let mut relaxed = graph.clone();
            let tbl = resolve_node_table(
                featurizer,
                &relaxed.nodes[chosen].alias,
                relaxed.nodes[chosen].table_id,
            )
            .to_string();
            let bm_len = relaxed.nodes[chosen].sample_bitmap.len();
            relaxed.nodes[chosen].sample_bitmap = featurizer
                .map(|f| f.compute_sample_bitmap(&tbl, &[]))
                .unwrap_or_else(|| vec![1.0f32; bm_len]);
            let base_rows = featurizer
                .map(|f| f.table_rows(&tbl))
                .unwrap_or(DEFAULT_UNKNOWN_TABLE_ROWS);
            relaxed.nodes[chosen].log_cardinality = (base_rows.ln() as f32).max(0.0);
            Some(relaxed)
        }
        MonotonicityOp::DropLeafPk(drop_idx) => {
            let nodes = graph
                .nodes
                .iter()
                .enumerate()
                .filter(|&(i, _)| i != drop_idx)
                .map(|(_, n)| n.clone())
                .collect();
            let remap = |idx: usize| -> Option<usize> {
                if idx == drop_idx {
                    None
                } else if idx > drop_idx {
                    Some(idx - 1)
                } else {
                    Some(idx)
                }
            };
            let edges = graph
                .edges
                .iter()
                .filter_map(|e| {
                    let s = remap(e.src_node_idx)?;
                    let d = remap(e.dst_node_idx)?;
                    Some(JgmpEdge {
                        src_node_idx: s,
                        dst_node_idx: d,
                        join_id: e.join_id,
                        direction: e.direction,
                    })
                })
                .collect();
            Some(JgmpGraph {
                nodes,
                edges,
                target_cardinality: graph.target_cardinality,
            })
        }
    }
}

/// Add `selfsupervised_factor * loss_relation` when enabled (`selfsupervised_factor > 0.0`).
#[allow(clippy::too_many_arguments)]
pub fn add_relation_loss_if_enabled(
    base_loss: Tensor,
    model: &AnyModel,
    chunk_graphs: &[&JgmpGraph],
    preds: &Tensor,
    featurizer: Option<&JgmpFeaturizer>,
    num_joins: usize,
    selfsupervised_factor: f64,
    seed_offset: usize,
    dev: &Device,
) -> candle_core::Result<Tensor> {
    if selfsupervised_factor <= 0.0 || chunk_graphs.is_empty() {
        return Ok(base_loss);
    }
    let mut pair_indices = Vec::new();
    let mut relaxed_graphs = Vec::new();
    for (idx, &g) in chunk_graphs.iter().enumerate() {
        if let Some(rg) = relax_graph_for_monotonicity(g, featurizer, seed_offset.wrapping_add(idx))
        {
            pair_indices.push(idx as u32);
            relaxed_graphs.push(rg);
        }
    }
    if relaxed_graphs.is_empty() {
        return Ok(base_loss);
    }
    let relaxed_refs: Vec<&JgmpGraph> = relaxed_graphs.iter().collect();
    let relaxed_batch = JgmpBatch::from_graphs(&relaxed_refs, num_joins, dev)?;
    let preds_greater = model.forward_jgmp(&relaxed_batch)?;
    let idx_tensor = Tensor::from_slice(&pair_indices, pair_indices.len(), dev)?;
    let preds_lesser = preds.index_select(&idx_tensor, 0)?;
    let rel_loss = compute_relation_loss(&preds_lesser, &preds_greater)?;
    base_loss + (rel_loss * selfsupervised_factor)?
}

/// Shared FlowLoss (+ optional MSE anchor) step over a chunk of query flow graphs for JGMP/Hybrid.
#[allow(clippy::too_many_arguments)]
pub fn run_jgmp_flow_chunk_step(
    model: &AnyModel,
    opt: &mut AdamW,
    chunk_flows: &[(&[JgmpGraph], &FlowGraph)],
    num_joins: usize,
    cost_model: FlowCostModel,
    normalize_flow_loss: bool,
    flow_weight: f64,
    flow_mse_weight: f64,
    dev: &Device,
) -> Result<Option<f64>, Box<dyn std::error::Error>> {
    let mut batch_surrogates = Vec::new();
    let mut batch_loss_sum = 0.0f64;
    let mut rng = rand::thread_rng();

    for &(graphs, flow_graph) in chunk_flows {
        let dropped: Vec<JgmpGraph> = graphs
            .iter()
            .map(|g| dropout_unknown_ids(g, UNKNOWN_DROPOUT_P, &mut rng))
            .collect();
        let graph_refs: Vec<&JgmpGraph> = dropped.iter().collect();
        let batch = match JgmpBatch::from_graphs(&graph_refs, num_joins, dev) {
            Ok(b) => b,
            Err(_) => continue,
        };
        let preds = match model.forward_jgmp(&batch) {
            Ok(p) => p,
            Err(_) => continue,
        };
        let (mut query_loss, mut query_loss_val) = (None, 0.0f64);

        if flow_weight > 0.0 {
            let preds_vec: Vec<f32> = match preds.flatten_all().and_then(|p| p.to_vec1::<f32>()) {
                Ok(v) => v,
                Err(_) => continue,
            };
            let (q_loss, mut q_grad) = match evaluate_flow_loss(
                &preds_vec,
                flow_graph,
                0.0,
                1.0,
                cost_model,
                normalize_flow_loss,
            ) {
                Ok(res) if res.0.is_finite() && res.1.iter().all(|g| g.is_finite()) => res,
                _ => continue,
            };
            clip_grad_l2_norm(&mut q_grad, DEFAULT_FLOW_GRAD_CLIP_NORM);
            let mut surrogate = match candle_surrogate_loss(&preds, &q_grad, dev) {
                Ok(s) => s,
                Err(_) => continue,
            };
            if (flow_weight - 1.0).abs() > 1e-6 {
                surrogate = (surrogate * flow_weight)?;
            }
            query_loss = Some(surrogate);
            query_loss_val += (q_loss as f64) * flow_weight;
        }

        if flow_mse_weight > 0.0 {
            let mut mse_loss = compute_mse_loss(&preds, &batch.target)?;
            let mse_val = mse_loss.to_scalar::<f32>().unwrap_or(f32::NAN) as f64;
            if !mse_val.is_finite() {
                continue;
            }
            if (flow_mse_weight - 1.0).abs() > 1e-6 {
                mse_loss = (mse_loss * flow_mse_weight)?;
            }
            query_loss = Some(match query_loss {
                Some(existing) => (existing + mse_loss)?,
                None => mse_loss,
            });
            query_loss_val += mse_val * flow_mse_weight;
        }

        if let Some(ql) = query_loss {
            batch_surrogates.push(ql);
            batch_loss_sum += query_loss_val;
        }
    }

    if batch_surrogates.is_empty() {
        return Ok(None);
    }
    let m = batch_surrogates.len() as f64;
    let mut sum_surr = batch_surrogates[0].clone();
    for s in &batch_surrogates[1..] {
        sum_surr = (sum_surr + s)?;
    }
    let step_loss = (sum_surr / m)?;
    opt.backward_step(&step_loss)?;
    Ok(Some(batch_loss_sum / m))
}

/// Query flow container for JGMP subplan graphs.
#[derive(Clone)]
pub struct JgmpQueryFlow {
    pub graphs: Vec<JgmpGraph>,
    pub flow_graph: FlowGraph,
}

/// Extract query flow graphs with subplans featurized into `JgmpGraph`s.
pub fn extract_jgmp_flow_samples(
    files: &[PathBuf],
    jgmp_feat: &mut JgmpFeaturizer,
    cost_model: FlowCostModel,
    chunk_size: usize,
) -> Vec<JgmpQueryFlow> {
    let mut out = Vec::new();
    for chunk in files.chunks(chunk_size) {
        let qreps = load_qdata(chunk);
        for qrep in &qreps {
            for (_, _, e) in qrep.join_graph.edges() {
                jgmp_feat.register_join_with_fk_expansion(&e.join_condition);
            }

            let fg = match FlowGraph::from_qrep(qrep, 0.0, 1.0, cost_model) {
                Some(fg) => fg,
                None => continue,
            };

            let mut graphs = Vec::with_capacity(fg.nodes.len());
            for key in &fg.nodes {
                let alias_set: HashSet<&str> = key.aliases().iter().map(|s| s.as_str()).collect();
                let tables: Vec<String> = key.aliases().to_vec();
                let predicates: Vec<Predicate> = key
                    .aliases()
                    .iter()
                    .flat_map(|alias| {
                        qrep.join_graph
                            .node(alias)
                            .map(|node| {
                                node.pred_cols
                                    .iter()
                                    .enumerate()
                                    .map(|(ci, col)| Predicate {
                                        column: col.clone(),
                                        operator: node
                                            .pred_types
                                            .get(ci)
                                            .cloned()
                                            .unwrap_or_default(),
                                        value: node
                                            .pred_vals
                                            .get(ci)
                                            .map(crate::qrep::value_to_pred_value)
                                            .unwrap_or(crate::featurizer::PredicateValue::Null),
                                    })
                                    .collect::<Vec<_>>()
                            })
                            .unwrap_or_default()
                    })
                    .collect();
                let joins: Vec<String> = qrep
                    .join_graph
                    .edges()
                    .filter(|(s, d, _)| alias_set.contains(s) && alias_set.contains(d))
                    .map(|(_, _, e)| e.join_condition.clone())
                    .collect();
                let card = qrep
                    .subset_graph
                    .node(key)
                    .and_then(|n| n.cardinality.as_ref())
                    .map(|c| c.actual)
                    .unwrap_or(1.0);
                let target_log_card = (card.max(1.0).ln() as f32).max(0.0);
                let graph =
                    jgmp_feat.featurize_subplan(&tables, &predicates, &joins, target_log_card);
                graphs.push(graph);
            }

            out.push(JgmpQueryFlow {
                graphs,
                flow_graph: fg,
            });
        }
    }
    out
}

pub struct JgmpTrainResult {
    pub model: AnyModel,
    pub model_cfg: ModelConfig,
    pub jgmp_featurizer: JgmpFeaturizer,
}

/// Train a JGMP model using either MSE or Flow Loss.
pub fn train_jgmp(
    cfg: &EstimatorConfig,
    train_files: &[PathBuf],
    val_files: &[PathBuf],
) -> Result<JgmpTrainResult, Box<dyn std::error::Error>> {
    let mut jgmp_feat = if let Some(ref ctx) = cfg.sample_context {
        let mut f = JgmpFeaturizer::new_empty(cfg.jgmp_bitmap_size);
        f.sample_ctx = Some(std::sync::Arc::clone(ctx));
        f
    } else {
        JgmpFeaturizer::new(cfg.jgmp_bitmap_size)
    };
    for (tbl, &rows) in &cfg.table_row_counts {
        if rows.is_finite() && rows > 0.0 {
            jgmp_feat
                .table_row_counts
                .insert(tbl.trim().to_lowercase(), rows);
        }
    }
    for t in &cfg.extra_tables {
        let norm = t.trim().to_lowercase();
        if !norm.is_empty() {
            jgmp_feat.register_table(&norm);
        }
    }
    for (table, col) in &cfg.primary_keys {
        jgmp_feat.register_primary_key(table, col);
    }
    for (fk_table, fk_col, pk_table, pk_col) in &cfg.foreign_keys {
        jgmp_feat.register_foreign_key(fk_table, fk_col, pk_table, pk_col);
    }

    if cfg.loss_type == LossType::FlowLoss {
        return train_jgmp_flow_loss(cfg, jgmp_feat, train_files, val_files);
    }

    let verbose = cfg.log_every > 0 || crate::is_lce_verbose();
    let (train_graphs, val_graphs) = if cfg.random_split && cfg.train_dir == cfg.val_dir {
        if verbose {
            eprintln!("[JGMP] Extracting graphs from single dir and randomly splitting (80/20)...");
        }
        let mut all_graphs = extract_jgmp_samples(
            train_files,
            cfg.train_samples + cfg.val_samples,
            &mut jgmp_feat,
            cfg.file_chunk_size,
        );
        shuffle_slice(&mut all_graphs);
        let split = (all_graphs.len() * 4 / 5).min(cfg.train_samples);
        let train_g = all_graphs[..split].to_vec();
        let val_g = all_graphs[split..].to_vec();
        (train_g, val_g)
    } else {
        if verbose {
            eprintln!("[JGMP] Extracting train graphs from {:?}", cfg.train_dir);
        }
        let train_g = extract_jgmp_samples(
            train_files,
            cfg.train_samples,
            &mut jgmp_feat,
            cfg.file_chunk_size,
        );
        if verbose {
            eprintln!("[JGMP] Extracting val graphs from {:?}", cfg.val_dir);
        }
        let val_g = extract_jgmp_samples(
            val_files,
            cfg.val_samples,
            &mut jgmp_feat,
            cfg.file_chunk_size,
        );
        (train_g, val_g)
    };

    if verbose {
        eprintln!(
            "[JGMP] Graphs extracted: train={} val={}",
            train_graphs.len(),
            val_graphs.len()
        );
    }
    if train_graphs.is_empty() {
        return Err("No training graphs could be extracted".into());
    }

    let jgmp_cfg = JgmpModelConfig {
        num_tables: jgmp_feat.num_tables(),
        num_joins: jgmp_feat.num_joins(),
        bitmap_size: jgmp_feat.bitmap_size,
        ..Default::default()
    };

    let jgmp_model = JgmpModel::new(jgmp_cfg.clone(), cfg.device.clone());
    let mut model = AnyModel::Jgmp(jgmp_model);

    let model_cfg = ModelConfig {
        model_type: ModelType::Jgmp,
        jgmp_cfg: Some(jgmp_cfg),
        ..Default::default()
    };

    let opt_params = ParamsAdamW {
        lr: cfg.lr,
        ..Default::default()
    };
    let mut opt = AdamW::new(model.varmap().all_vars(), opt_params)?;

    let dev = cfg.device.clone();
    let num_joins = jgmp_feat.num_joins();
    if verbose {
        eprintln!(
            "[JGMP] Training config: epochs={} batch_size={} lr={} num_tables={} num_joins={} bitmap_size={}",
            cfg.epochs,
            cfg.batch_size,
            cfg.lr,
            jgmp_feat.num_tables(),
            num_joins,
            jgmp_feat.bitmap_size
        );
    }

    let mut best_val_loss = f64::MAX;
    let mut epochs_without_improvement = 0;
    let mut best_weights = None;
    let mut stopped_epoch = cfg.epochs;
    let mut rng = rand::thread_rng();

    for epoch in 0..cfg.epochs {
        let mut indices: Vec<usize> = (0..train_graphs.len()).collect();
        crate::training::shuffle(&mut indices);

        let mut epoch_loss = 0.0f64;
        let mut n_batches = 0usize;

        for chunk in indices.chunks(cfg.batch_size) {
            let dropped: Vec<JgmpGraph> = chunk
                .iter()
                .map(|&i| dropout_unknown_ids(&train_graphs[i], UNKNOWN_DROPOUT_P, &mut rng))
                .collect();
            let chunk_graphs: Vec<&JgmpGraph> = dropped.iter().collect();
            let batch = match JgmpBatch::from_graphs(&chunk_graphs, num_joins, &dev) {
                Ok(b) => b,
                Err(e) => {
                    eprintln!("[JGMP] Batching error: {e}");
                    continue;
                }
            };

            let preds = match model.forward_jgmp(&batch) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("[JGMP] Forward error: {e}");
                    continue;
                }
            };

            let base_loss = compute_mse_loss(&preds, &batch.target)?;
            let loss = add_relation_loss_if_enabled(
                base_loss,
                &model,
                &chunk_graphs,
                &preds,
                Some(&jgmp_feat),
                num_joins,
                cfg.selfsupervised_factor,
                epoch,
                &dev,
            )?;
            opt.backward_step(&loss)?;
            epoch_loss += loss.to_scalar::<f32>()? as f64;
            n_batches += 1;
        }

        let should_log = cfg.log_every > 0 && ((epoch + 1) % cfg.log_every == 0 || epoch == 0);
        let should_eval = should_log || (cfg.early_stopping_patience > 0 && !val_graphs.is_empty());

        if should_eval {
            let mut val_loss_sum = 0.0f64;
            let mut val_batches = 0usize;
            let mut q_errors = Vec::with_capacity(val_graphs.len());

            for chunk in (0..val_graphs.len())
                .collect::<Vec<_>>()
                .chunks(cfg.batch_size)
            {
                let chunk_graphs: Vec<&JgmpGraph> = chunk.iter().map(|&i| &val_graphs[i]).collect();
                if let Ok(batch) = JgmpBatch::from_graphs(&chunk_graphs, num_joins, &dev)
                    && let Ok(preds) = model.forward_jgmp(&batch)
                {
                    if let Ok(loss) = compute_mse_loss(&preds, &batch.target)
                        && let Ok(l) = loss.to_scalar::<f32>()
                    {
                        val_loss_sum += l as f64;
                        val_batches += 1;
                    }
                    if let (Ok(p_vec), Ok(t_vec)) = (
                        preds.flatten_all().and_then(|p| p.to_vec1::<f32>()),
                        batch.target.flatten_all().and_then(|t| t.to_vec1::<f32>()),
                    ) {
                        for (&p, &t) in p_vec.iter().zip(t_vec.iter()) {
                            let pred_card = (p as f64).exp().max(1.0);
                            let true_card = (t as f64).exp().max(1.0);
                            let q = (pred_card / true_card).max(true_card / pred_card);
                            q_errors.push(q);
                        }
                    }
                }
            }

            let val_loss = if val_batches > 0 {
                val_loss_sum / val_batches as f64
            } else {
                0.0
            };

            if should_log {
                q_errors.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                let q50 = q_errors
                    .get(q_errors.len() * 50 / 100)
                    .copied()
                    .unwrap_or(1.0);
                let q95 = q_errors
                    .get(q_errors.len() * 95 / 100)
                    .copied()
                    .unwrap_or(1.0);
                let qmax = q_errors.last().copied().unwrap_or(1.0);

                eprintln!(
                    "epoch {:03}/{} | train_loss={:.4} | val_loss={:.4} | q50={:.2} q95={:.2} qmax={:.2}",
                    epoch + 1,
                    cfg.epochs,
                    if n_batches > 0 {
                        epoch_loss / n_batches as f64
                    } else {
                        0.0
                    },
                    val_loss,
                    q50,
                    q95,
                    qmax,
                );
            }

            if cfg.early_stopping_patience > 0 && val_batches > 0 {
                if val_loss < best_val_loss {
                    best_val_loss = val_loss;
                    epochs_without_improvement = 0;
                    best_weights = Some(model.collect_weights());
                } else {
                    epochs_without_improvement += 1;
                    if epochs_without_improvement >= cfg.early_stopping_patience {
                        eprintln!(
                            "[JGMP] Early stopping at epoch {} (val_loss={:.4})",
                            epoch + 1,
                            best_val_loss
                        );
                        stopped_epoch = epoch + 1;
                        break;
                    }
                }
            }
        }
    }

    if verbose {
        eprintln!("[JGMP] Total epochs trained: {}", stopped_epoch);
    }
    if let Some(w) = best_weights {
        if verbose {
            eprintln!("[JGMP] Restoring best weights from early stopping");
        }
        model.load_state_dict(&w)?;
    }

    Ok(JgmpTrainResult {
        model,
        model_cfg,
        jgmp_featurizer: jgmp_feat,
    })
}

fn train_jgmp_flow_loss(
    cfg: &EstimatorConfig,
    mut jgmp_feat: JgmpFeaturizer,
    train_files: &[PathBuf],
    val_files: &[PathBuf],
) -> Result<JgmpTrainResult, Box<dyn std::error::Error>> {
    let verbose = cfg.log_every > 0 || crate::is_lce_verbose();
    let (train_flows, val_flows) = if cfg.random_split && cfg.train_dir == cfg.val_dir {
        if verbose {
            eprintln!(
                "[JGMP Flow] Extracting query flow graphs from single dir and randomly splitting (80/20)..."
            );
        }
        let mut all_flows = extract_jgmp_flow_samples(
            train_files,
            &mut jgmp_feat,
            cfg.flow_cost_model,
            cfg.file_chunk_size,
        );
        shuffle_slice(&mut all_flows);
        let split = (all_flows.len() * 4 / 5).min(cfg.train_samples);
        let train_f = all_flows[..split].to_vec();
        let val_f = all_flows[split..].to_vec();
        (train_f, val_f)
    } else {
        if verbose {
            eprintln!(
                "[JGMP Flow] Extracting train query flow graphs from {:?}",
                cfg.train_dir
            );
        }
        let train_f = extract_jgmp_flow_samples(
            train_files,
            &mut jgmp_feat,
            cfg.flow_cost_model,
            cfg.file_chunk_size,
        );
        if verbose {
            eprintln!(
                "[JGMP Flow] Extracting val query flow graphs from {:?}",
                cfg.val_dir
            );
        }
        let val_f = extract_jgmp_flow_samples(
            val_files,
            &mut jgmp_feat,
            cfg.flow_cost_model,
            cfg.file_chunk_size,
        );
        (train_f, val_f)
    };

    if verbose {
        eprintln!(
            "[JGMP Flow] Query flow graphs: train={} val={}",
            train_flows.len(),
            val_flows.len()
        );
    }
    if train_flows.is_empty() {
        return Err("No training flow graphs could be extracted".into());
    }

    let jgmp_cfg = JgmpModelConfig {
        num_tables: jgmp_feat.num_tables(),
        num_joins: jgmp_feat.num_joins(),
        bitmap_size: jgmp_feat.bitmap_size,
        ..Default::default()
    };

    let jgmp_model = JgmpModel::new(jgmp_cfg.clone(), cfg.device.clone());
    let mut model = AnyModel::Jgmp(jgmp_model);

    let model_cfg = ModelConfig {
        model_type: ModelType::Jgmp,
        jgmp_cfg: Some(jgmp_cfg),
        ..Default::default()
    };

    let opt_params = ParamsAdamW {
        lr: cfg.lr,
        ..Default::default()
    };
    let mut opt = AdamW::new(model.varmap().all_vars(), opt_params)?;

    let flow_batch_size = cfg.flow_batch_size.max(1);
    let dev = cfg.device.clone();
    let num_joins = jgmp_feat.num_joins();

    if verbose {
        eprintln!(
            "[JGMP Flow] Training config: epochs={} queries={} query_batch_size={} cost_model={:?} normalize={} lr={}",
            cfg.epochs,
            train_flows.len(),
            flow_batch_size,
            cfg.flow_cost_model,
            cfg.normalize_flow_loss,
            cfg.lr
        );
    }

    let mut best_val_loss = f64::MAX;
    let mut epochs_without_improvement = 0;
    let mut best_weights = None;
    let mut stopped_epoch = cfg.epochs;

    for epoch in 0..cfg.epochs {
        let mut query_indices: Vec<usize> = (0..train_flows.len()).collect();
        crate::training::shuffle(&mut query_indices);

        let mut epoch_loss = 0.0f64;
        let mut n_steps = 0usize;

        for batch_idxs in query_indices.chunks(flow_batch_size) {
            let chunk_flows: Vec<(&[JgmpGraph], &FlowGraph)> = batch_idxs
                .iter()
                .map(|&q_idx| {
                    let q_flow = &train_flows[q_idx];
                    (q_flow.graphs.as_slice(), &q_flow.flow_graph)
                })
                .collect();
            if let Some(step_loss) = run_jgmp_flow_chunk_step(
                &model,
                &mut opt,
                &chunk_flows,
                num_joins,
                cfg.flow_cost_model,
                cfg.normalize_flow_loss,
                cfg.flow_weight,
                cfg.flow_mse_weight,
                &dev,
            )? {
                epoch_loss += step_loss;
                n_steps += 1;
            }
        }

        let should_log = cfg.log_every > 0 && ((epoch + 1) % cfg.log_every == 0 || epoch == 0);
        let should_eval = should_log || (cfg.early_stopping_patience > 0 && !val_flows.is_empty());

        if should_eval {
            let mut val_flow_loss_sum = 0.0f64;
            let mut val_flow_count = 0usize;
            for q_flow in &val_flows {
                let graph_refs: Vec<&JgmpGraph> = q_flow.graphs.iter().collect();
                if let Ok(batch) = JgmpBatch::from_graphs(&graph_refs, num_joins, &dev)
                    && let Ok(preds) = model.forward_jgmp(&batch)
                    && let Ok(preds_vec) = preds.flatten_all().and_then(|p| p.to_vec1::<f32>())
                    && let Ok((v_loss, _)) = evaluate_flow_loss(
                        &preds_vec,
                        &q_flow.flow_graph,
                        0.0,
                        1.0,
                        cfg.flow_cost_model,
                        cfg.normalize_flow_loss,
                    )
                {
                    val_flow_loss_sum += v_loss as f64;
                    val_flow_count += 1;
                }
            }

            let val_flow_loss = if val_flow_count > 0 {
                val_flow_loss_sum / val_flow_count as f64
            } else {
                0.0
            };

            if should_log {
                eprintln!(
                    "epoch {:03}/{} | train_flow={:.4} | val_flow={:.4}",
                    epoch + 1,
                    cfg.epochs,
                    if n_steps > 0 {
                        epoch_loss / n_steps as f64
                    } else {
                        0.0
                    },
                    val_flow_loss,
                );
            }

            if cfg.early_stopping_patience > 0 && val_flow_count > 0 {
                if val_flow_loss < best_val_loss {
                    best_val_loss = val_flow_loss;
                    epochs_without_improvement = 0;
                    best_weights = Some(model.collect_weights());
                } else {
                    epochs_without_improvement += 1;
                    if epochs_without_improvement >= cfg.early_stopping_patience {
                        eprintln!(
                            "[JGMP Flow] Early stopping at epoch {} (val_loss={:.4})",
                            epoch + 1,
                            best_val_loss
                        );
                        stopped_epoch = epoch + 1;
                        break;
                    }
                }
            }
        }
    }

    if verbose {
        eprintln!("[JGMP Flow] Total epochs trained: {}", stopped_epoch);
    }
    if let Some(w) = best_weights {
        if verbose {
            eprintln!("[JGMP Flow] Restoring best weights from early stopping");
        }
        model.load_state_dict(&w)?;
    }

    Ok(JgmpTrainResult {
        model,
        model_cfg,
        jgmp_featurizer: jgmp_feat,
    })
}

/// Train a standalone [`JgmpModel`] directly on pre-featurized [`JgmpGraph`]s using exact
/// `dbis-ukon/jgmp` Table 3 defaults (log-MSE + optional monotonicity self-supervised loss).
pub fn train_jgmp_on_graphs(
    jgmp_feat: &JgmpFeaturizer,
    train_graphs: &[JgmpGraph],
    epochs: usize,
    batch_size: usize,
    lr: f64,
    selfsupervised_factor: f64,
    dev: &Device,
) -> Result<AnyModel, Box<dyn std::error::Error>> {
    let jgmp_cfg = JgmpModelConfig {
        num_tables: jgmp_feat.num_tables(),
        num_joins: jgmp_feat.num_joins(),
        bitmap_size: jgmp_feat.bitmap_size,
        ..JgmpModelConfig::default()
    };
    let model = AnyModel::Jgmp(JgmpModel::new(jgmp_cfg.clone(), dev.clone()));
    let mut opt = AdamW::new(
        model.varmap().all_vars(),
        ParamsAdamW {
            lr,
            ..Default::default()
        },
    )?;

    let mut indices: Vec<usize> = (0..train_graphs.len()).collect();
    let mut step = 0usize;
    for _epoch in 0..epochs {
        shuffle_slice(&mut indices);
        for chunk in indices.chunks(batch_size.max(1)) {
            let chunk_graphs: Vec<&JgmpGraph> = chunk.iter().map(|&i| &train_graphs[i]).collect();
            let batch = JgmpBatch::from_graphs(&chunk_graphs, jgmp_cfg.num_joins, dev)?;
            let preds = model.forward_jgmp(&batch)?;
            let base_loss = (&preds - &batch.target)?.sqr()?.mean_all()?;
            let loss = add_relation_loss_if_enabled(
                base_loss,
                &model,
                &chunk_graphs,
                &preds,
                Some(jgmp_feat),
                jgmp_cfg.num_joins,
                selfsupervised_factor,
                step,
                dev,
            )?;
            opt.backward_step(&loss)?;
            step += 1;
        }
    }

    Ok(model)
}

/// Predict cardinality for a single [`JgmpGraph`], decomposing disconnected components and
/// multiplying component predictions (matching `../jgmp/query/symmetry/eliminate_cross_product.py`).
pub fn predict_jgmp_graph(
    model: &AnyModel,
    graph: &JgmpGraph,
    num_joins: usize,
    dev: &Device,
) -> Result<f64, Box<dyn std::error::Error>> {
    let components = graph.connected_components();
    let refs: Vec<&JgmpGraph> = components.iter().collect();
    let batch = JgmpBatch::from_graphs(&refs, num_joins, dev)?;
    let preds = model.forward_jgmp(&batch)?;
    let vals = preds.flatten_all()?.to_vec1::<f32>()?;
    let mut prod = 1.0f64;
    for log_c in vals {
        let c = (log_c as f64).clamp(0.0, 30.0).exp().max(1.0);
        prod *= c;
    }
    Ok(prod.max(1.0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jgmp_featurizer::JgmpNode;

    #[test]
    fn relax_graph_uses_featurizer_table_row_counts() {
        let mut feat = JgmpFeaturizer::new(4);
        let tbl_id = feat.register_table("sensor_events");
        feat.table_row_counts
            .insert("sensor_events".to_string(), 50_000_000.0);

        // 500_000 is above default_table_rows("sensor_events") = 100_000,
        // so relaxation only triggers if table_row_counts is consulted.
        let graph = JgmpGraph {
            nodes: vec![JgmpNode {
                alias: "sensor_events".to_string(),
                table_id: tbl_id,
                sample_bitmap: vec![1.0; 4],
                log_cardinality: 500_000.0f32.ln(),
            }],
            edges: vec![],
            target_cardinality: 500_000.0f32.ln(),
        };

        let relaxed = relax_graph_for_monotonicity(&graph, Some(&feat), 0)
            .expect("should recognize node as filtered against 50M row count");
        let expected = 50_000_000.0f64.ln() as f32;
        assert!(
            (relaxed.nodes[0].log_cardinality - expected).abs() < 1e-4,
            "expected {expected}, got {}",
            relaxed.nodes[0].log_cardinality
        );
    }

    #[test]
    fn offline_train_jgmp_applies_constraints_and_row_counts_before_training() {
        let dir = std::env::temp_dir().join("optd_jgmp_offline_constraints_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let qrep_json = serde_json::json!({
            "name": "q1",
            "workload": "custom",
            "template_name": "custom_tpl",
            "join_graph": {
                "directed": false,
                "multigraph": false,
                "graph": {},
                "nodes": [
                    {
                        "id": "orders",
                        "real_name": "orders",
                        "pred_cols": [],
                        "pred_types": [],
                        "pred_vals": []
                    },
                    {
                        "id": "reviews",
                        "real_name": "reviews",
                        "pred_cols": [],
                        "pred_types": [],
                        "pred_vals": []
                    }
                ],
                "adjacency": [
                    [
                        {
                            "id": "reviews",
                            "join_condition": "orders.buyer_id = reviews.author_id"
                        }
                    ],
                    [
                        {
                            "id": "orders",
                            "join_condition": "orders.buyer_id = reviews.author_id"
                        }
                    ]
                ]
            },
            "subset_graph": {
                "directed": true,
                "multigraph": false,
                "graph": {},
                "nodes": [
                    {
                        "id": ["orders", "reviews"],
                        "cardinality": { "actual": 42.0, "expected": 40.0 }
                    }
                ],
                "adjacency": [[]]
            }
        });
        std::fs::write(
            dir.join("q1.json"),
            serde_json::to_string(&qrep_json).unwrap(),
        )
        .unwrap();

        let mut row_counts = std::collections::HashMap::new();
        row_counts.insert("users".to_string(), 12_345.0);
        row_counts.insert("orders".to_string(), 500.0);
        row_counts.insert("reviews".to_string(), 300.0);

        let cfg = EstimatorConfig {
            train_dir: dir.clone(),
            val_dir: dir.clone(),
            train_samples: 10,
            val_samples: 10,
            random_split: false,
            epochs: 1,
            batch_size: 4,
            lr: 1e-3,
            log_every: 0,
            model_type: ModelType::Jgmp,
            jgmp_bitmap_size: 4,
            device: Device::Cpu,
            sample_context: Some(std::sync::Arc::new(
                crate::sample_evaluator::SampleContext::default(),
            )),
            table_row_counts: row_counts,
            primary_keys: vec![("users".to_string(), "user_pk".to_string())],
            foreign_keys: vec![
                (
                    "orders".to_string(),
                    "buyer_id".to_string(),
                    "users".to_string(),
                    "user_pk".to_string(),
                ),
                (
                    "reviews".to_string(),
                    "author_id".to_string(),
                    "users".to_string(),
                    "user_pk".to_string(),
                ),
            ],
            ..Default::default()
        };

        let train_files = vec![dir.join("q1.json")];
        let res = train_jgmp(&cfg, &train_files, &train_files).unwrap();
        let _ = std::fs::remove_dir_all(&dir);

        let num_joins = res.model_cfg.jgmp_cfg.as_ref().unwrap().num_joins;
        let g = res.jgmp_featurizer.featurize_query(
            &["orders".to_string(), "reviews".to_string()],
            &[],
            &["orders.buyer_id = reviews.author_id".to_string()],
            0.0,
        );
        assert_eq!(g.nodes.len(), 3, "expected virtual PK node for users");
        let virt = g
            .nodes
            .iter()
            .find(|n| n.alias == "__virtual_users")
            .expect("virtual users node");
        assert!((virt.log_cardinality - 12_345.0f64.ln() as f32).abs() < 1e-3);
        assert!(g.edges.iter().any(|e| (e.direction - 1.0).abs() < 1e-6));
        assert!(g.edges.iter().any(|e| (e.direction - 0.0).abs() < 1e-6));
        assert!(
            g.edges
                .iter()
                .all(|e| e.join_id > 0 && e.join_id < num_joins),
            "all expanded FK->PK edges must have valid join_id < {num_joins}: {:?}",
            g.edges
        );
    }
}
