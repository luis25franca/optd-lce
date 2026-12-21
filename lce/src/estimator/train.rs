use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

use candle_core::{Device, Tensor};
use candle_nn::{AdamW, Optimizer, ParamsAdamW};

use crate::featurizer::Featurizer;
use crate::flow_loss::{FlowCostModel, candle_surrogate_loss, evaluate_flow_loss};
use crate::model::{AnyModel, ModelConfig};
use crate::qrep::load_qdata;
use crate::training::{
    extract_query_flow_samples, extract_query_flow_samples_random_split, extract_samples,
    extract_samples_random_split, make_batch, update_column_stats, update_max_sets,
    update_seen_preds, update_workload_stats, update_ystats,
};

use super::CardinalityEstimator;
use super::config::{EstimatorConfig, EvalMetrics, LossType, SubplanQuery};
use super::metrics::{buf_to_xbatch, collect_json_files, eval_metrics, unix_now};

/// Computes MSE loss with optional per-sample weights.
pub fn compute_mse_loss_weighted(
    preds: &Tensor,
    target: &Tensor,
    sample_weights: Option<&Tensor>,
) -> candle_core::Result<Tensor> {
    let squared = (preds - target)?.sqr()?;
    let loss = match sample_weights {
        Some(sw) => squared.broadcast_mul(sw)?,
        None => squared,
    };
    loss.mean_all()
}

/// Computes unweighted MSE loss.
pub fn compute_mse_loss(preds: &Tensor, target: &Tensor) -> candle_core::Result<Tensor> {
    compute_mse_loss_weighted(preds, target, None)
}

#[allow(clippy::too_many_arguments)]
fn run_mse_epoch(
    model: &AnyModel,
    opt: &mut AdamW,
    sample_refs: &[&crate::training::Sample],
    batch_size: usize,
    loss_weight: f64,
    max_t: usize,
    t_dim: usize,
    max_p: usize,
    p_dim: usize,
    max_j: usize,
    j_dim: usize,
    dev: &Device,
) -> Result<(), Box<dyn std::error::Error>> {
    if sample_refs.is_empty() || loss_weight <= 0.0 {
        return Ok(());
    }
    let mut indices: Vec<usize> = (0..sample_refs.len()).collect();
    crate::training::shuffle(&mut indices);

    let tt = max_t * t_dim;
    let pp = max_p * p_dim;
    let jj = max_j * j_dim;

    for chunk in indices.chunks(batch_size.max(1)) {
        let bs = chunk.len();
        let mut t = vec![0.0f32; bs * tt];
        let mut tm = vec![0.0f32; bs * tt];
        let mut p = vec![0.0f32; bs * pp];
        let mut pm = vec![0.0f32; bs * pp];
        let mut j = vec![0.0f32; bs * jj];
        let mut jm = vec![0.0f32; bs * jj];
        let mut y = vec![0.0f32; bs];
        let mut w = vec![1.0f32; bs];
        for (bi, &si) in chunk.iter().enumerate() {
            let s = sample_refs[si];
            t[bi * tt..(bi + 1) * tt].copy_from_slice(&s.t);
            tm[bi * tt..(bi + 1) * tt].copy_from_slice(&s.tm);
            p[bi * pp..(bi + 1) * pp].copy_from_slice(&s.p);
            pm[bi * pp..(bi + 1) * pp].copy_from_slice(&s.pm);
            j[bi * jj..(bi + 1) * jj].copy_from_slice(&s.j);
            jm[bi * jj..(bi + 1) * jj].copy_from_slice(&s.jm);
            y[bi] = s.y;
            w[bi] = s.weight;
        }
        let batch_buf = crate::training::BatchBuf {
            batch_size: bs,
            t,
            tm,
            p,
            pm,
            j,
            jm,
        };
        let xbatch = buf_to_xbatch(&batch_buf, dev, max_t, t_dim, max_p, p_dim, max_j, j_dim)?;
        let target_t = Tensor::from_slice(&y, (bs, 1), dev)?;
        let weight_t = Tensor::from_slice(&w, (bs, 1), dev)?;
        let preds = model.forward_t(&xbatch, true)?;
        let mut loss = compute_mse_loss_weighted(&preds, &target_t, Some(&weight_t))?;
        if (loss_weight - 1.0).abs() > 1e-9 {
            loss = (loss * loss_weight)?;
        }
        opt.backward_step(&loss)?;
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_flow_loss_epoch(
    model: &AnyModel,
    opt: &mut AdamW,
    flow_queries: &[(&crate::flow_loss::FlowGraph, &[crate::training::Sample])],
    min_val: f64,
    max_val: f64,
    flow_batch_size: usize,
    cost_model: FlowCostModel,
    normalize_flow_loss: bool,
    flow_weight: f64,
    flow_mse_weight: f64,
    max_t: usize,
    t_dim: usize,
    max_p: usize,
    p_dim: usize,
    max_j: usize,
    j_dim: usize,
    dev: &Device,
) -> Result<(f64, usize), Box<dyn std::error::Error>> {
    let mut query_indices: Vec<usize> = (0..flow_queries.len()).collect();
    crate::training::shuffle(&mut query_indices);

    let mut epoch_loss = 0.0f64;
    let mut n_steps = 0usize;

    for batch_idxs in query_indices.chunks(flow_batch_size.max(1)) {
        let mut batch_surrogates = Vec::new();
        let mut batch_loss_sum = 0.0f64;

        for &q_idx in batch_idxs {
            let (graph, samples) = flow_queries[q_idx];
            if samples.len() != graph.nodes.len() || samples.is_empty() {
                continue;
            }
            let sub_indices: Vec<usize> = (0..samples.len()).collect();
            let (batch_buf, y, w) = make_batch(
                &sub_indices,
                samples,
                max_t,
                t_dim,
                max_p,
                p_dim,
                max_j,
                j_dim,
            );
            let xbatch =
                match buf_to_xbatch(&batch_buf, dev, max_t, t_dim, max_p, p_dim, max_j, j_dim) {
                    Ok(xb) => xb,
                    Err(_) => continue,
                };
            let preds = match model.forward_t(&xbatch, true) {
                Ok(p) => p,
                Err(_) => continue,
            };

            let mut query_loss: Option<Tensor> = None;
            let mut query_loss_val = 0.0f64;

            if flow_weight > 0.0 {
                let preds_vec: Vec<f32> = match preds.flatten_all().and_then(|p| p.to_vec1::<f32>())
                {
                    Ok(v) => v,
                    Err(_) => continue,
                };

                let (q_loss, q_grad) = match evaluate_flow_loss(
                    &preds_vec,
                    graph,
                    min_val,
                    max_val,
                    cost_model,
                    normalize_flow_loss,
                ) {
                    Ok(res) if res.0.is_finite() && res.1.iter().all(|g| g.is_finite()) => res,
                    _ => continue,
                };

                let mut surrogate = match candle_surrogate_loss(&preds, &q_grad, dev) {
                    Ok(s) => s,
                    Err(_) => continue,
                };
                if (flow_weight - 1.0).abs() > 1e-9 {
                    surrogate = (surrogate * flow_weight)?;
                }
                query_loss = Some(surrogate);
                query_loss_val += (q_loss as f64) * flow_weight;
            }

            if flow_mse_weight > 0.0 {
                let n_sub = samples.len();
                let target_t = Tensor::from_slice(&y, (n_sub, 1), dev)?;
                let weight_t = Tensor::from_slice(&w, (n_sub, 1), dev)?;
                let mut mse = compute_mse_loss_weighted(&preds, &target_t, Some(&weight_t))?;
                let mse_val = mse.to_scalar::<f32>().unwrap_or(0.0) as f64;
                if (flow_mse_weight - 1.0).abs() > 1e-9 {
                    mse = (mse * flow_mse_weight)?;
                }
                query_loss = Some(match query_loss {
                    Some(existing) => (existing + mse)?,
                    None => mse,
                });
                query_loss_val += mse_val * flow_mse_weight;
            }

            if let Some(ql) = query_loss {
                batch_surrogates.push(ql);
                batch_loss_sum += query_loss_val;
            }
        }

        if !batch_surrogates.is_empty() {
            let m = batch_surrogates.len() as f64;
            let mut sum_surr = batch_surrogates[0].clone();
            for s in &batch_surrogates[1..] {
                sum_surr = (sum_surr + s)?;
            }
            let step_loss = (sum_surr / m)?;
            opt.backward_step(&step_loss)?;
            epoch_loss += batch_loss_sum / m;
            n_steps += 1;
        }
    }

    Ok((epoch_loss, n_steps))
}

impl CardinalityEstimator {
    /// Build and train a new estimator from JSON query-rep files.
    pub fn train(cfg: EstimatorConfig) -> Result<Self, Box<dyn std::error::Error>> {
        let verbose = cfg.log_every > 0 || crate::is_lce_verbose();
        let device_name = match cfg.device {
            Device::Cuda(_) => "CUDA",
            _ => "CPU",
        };
        let train_files = collect_json_files(&cfg.train_dir);
        let val_files = collect_json_files(&cfg.val_dir);
        if verbose {
            eprintln!("[LCE] Training on {device_name}");
            eprintln!(
                "[LCE] Train dir: {:?} ({} files)",
                cfg.train_dir,
                train_files.len()
            );
            eprintln!(
                "[LCE] Val dir: {:?} ({} files)",
                cfg.val_dir,
                val_files.len()
            );
        }

        if train_files.is_empty() {
            return Err(format!("No .json files found in {:?}", cfg.train_dir).into());
        }

        // Pass 1: featurizer statistics.
        let mut featurizer = Featurizer::new(cfg.featurizer.clone());
        let all_files: Vec<PathBuf> = if cfg.train_dir == cfg.val_dir {
            train_files.clone()
        } else {
            train_files.iter().chain(&val_files).cloned().collect()
        };

        let mut acc_seen_preds: HashMap<String, HashSet<String>> = HashMap::new();
        let mut acc_seen_like_preds: HashMap<String, HashSet<String>> = HashMap::new();
        let mut acc_seen_joins: HashSet<String> = HashSet::new();
        let mut acc_seen_tabs: HashSet<String> = HashSet::new();
        let mut global_min_y = f64::INFINITY;
        let mut global_max_y = f64::NEG_INFINITY;

        for chunk in all_files.chunks(cfg.file_chunk_size) {
            let qreps = load_qdata(chunk);
            if qreps.is_empty() {
                continue;
            }
            update_max_sets(&mut featurizer, &qreps);
            update_column_stats(&mut featurizer, &qreps);
            update_workload_stats(&mut featurizer, &qreps);
            update_seen_preds(&mut featurizer, &qreps);

            for (col, vals) in &featurizer.seen_preds {
                acc_seen_preds
                    .entry(col.clone())
                    .or_default()
                    .extend(vals.iter().cloned());
            }
            for (col, vals) in &featurizer.seen_like_preds {
                acc_seen_like_preds
                    .entry(col.clone())
                    .or_default()
                    .extend(vals.iter().cloned());
            }
            acc_seen_joins.extend(featurizer.seen_joins.iter().cloned());
            acc_seen_tabs.extend(featurizer.seen_tabs.iter().cloned());
            update_ystats(&mut featurizer, &qreps);
            global_min_y = global_min_y.min(featurizer.min_val);
            global_max_y = global_max_y.max(featurizer.max_val);
        }

        featurizer.seen_preds = acc_seen_preds;
        featurizer.seen_like_preds = acc_seen_like_preds;
        featurizer.seen_joins = acc_seen_joins;
        featurizer.seen_tabs = acc_seen_tabs;
        featurizer.min_val = global_min_y;
        featurizer.max_val = global_max_y;
        for t in &cfg.extra_tables {
            let norm = t.trim().to_lowercase();
            if !norm.is_empty() {
                featurizer.tables.insert(norm.clone());
                featurizer.aliases.entry(norm.clone()).or_insert(norm);
            }
        }
        featurizer.init_feature_mapping();

        let t_dim = featurizer.table_features_len;
        let p_dim = featurizer.max_pred_len;
        let j_dim = featurizer.join_features_len;
        let max_t = featurizer.max_tables;
        let max_p = featurizer.max_preds;
        let max_j = featurizer.max_joins;

        // Pass 2: extract samples.
        let (train_data, val_data, train_flow, val_flow) = if cfg.loss_type == LossType::FlowLoss {
            let (tf, vf) = if cfg.random_split && cfg.train_dir == cfg.val_dir {
                eprintln!(
                    "[MSCN] Flow Loss: extracting and randomly splitting queries from single directory"
                );
                extract_query_flow_samples_random_split(
                    &train_files,
                    0,
                    0,
                    &featurizer,
                    max_t,
                    t_dim,
                    max_p,
                    p_dim,
                    max_j,
                    j_dim,
                    cfg.flow_cost_model,
                    cfg.file_chunk_size,
                )
            } else {
                let tf = extract_query_flow_samples(
                    &train_files,
                    &featurizer,
                    max_t,
                    t_dim,
                    max_p,
                    p_dim,
                    max_j,
                    j_dim,
                    cfg.flow_cost_model,
                    cfg.file_chunk_size,
                );
                let vf = extract_query_flow_samples(
                    &val_files,
                    &featurizer,
                    max_t,
                    t_dim,
                    max_p,
                    p_dim,
                    max_j,
                    j_dim,
                    cfg.flow_cost_model,
                    cfg.file_chunk_size,
                );
                (tf, vf)
            };
            let td = tf
                .iter()
                .flat_map(|q| q.samples.iter().cloned())
                .collect::<Vec<_>>();
            let vd = vf
                .iter()
                .flat_map(|q| q.samples.iter().cloned())
                .collect::<Vec<_>>();
            if verbose {
                eprintln!(
                    "[LCE] Extracted Flow Loss queries: train={} ({} subplans), val={} ({} subplans)",
                    tf.len(),
                    td.len(),
                    vf.len(),
                    vd.len()
                );
            }
            (td, vd, tf, vf)
        } else {
            let (t, v) = if cfg.random_split && cfg.train_dir == cfg.val_dir {
                if verbose {
                    eprintln!(
                        "[LCE] Using random split from single directory (train={}, val={})",
                        cfg.train_samples, cfg.val_samples
                    );
                }
                let (t, _, v, _) = extract_samples_random_split(
                    &train_files,
                    cfg.train_samples,
                    cfg.val_samples,
                    &featurizer,
                    max_t,
                    t_dim,
                    max_p,
                    p_dim,
                    max_j,
                    j_dim,
                    cfg.file_chunk_size,
                );
                (t, v)
            } else {
                let (t, _) = extract_samples(
                    &train_files,
                    cfg.train_samples,
                    &featurizer,
                    max_t,
                    t_dim,
                    max_p,
                    p_dim,
                    max_j,
                    j_dim,
                    cfg.file_chunk_size,
                );
                let (v, _) = extract_samples(
                    &val_files,
                    cfg.val_samples,
                    &featurizer,
                    max_t,
                    t_dim,
                    max_p,
                    p_dim,
                    max_j,
                    j_dim,
                    cfg.file_chunk_size,
                );
                (t, v)
            };
            if verbose {
                eprintln!("[LCE] Extracted samples: train={} val={}", t.len(), v.len());
            }
            (t, v, Vec::new(), Vec::new())
        };

        let model_cfg = ModelConfig {
            hid_units: cfg.hidden_size,
            num_hidden_layers: cfg.num_layers,
            sample_feats: t_dim as i64,
            predicate_feats: p_dim as i64,
            join_feats: j_dim as i64,
            flow_feats: 0,
            n_out: 1,
            use_sigmoid: true,
            use_setconv_flow: cfg.loss_type == LossType::FlowLoss,
            max_tables: max_t,
            max_preds: max_p,
            max_joins: max_j,
            ..ModelConfig::default()
        };

        let trained_at = unix_now();
        let model;

        if cfg.loss_type == LossType::FlowLoss {
            let mut trained_model = AnyModel::new(model_cfg.clone(), cfg.device.clone());
            let opt_params = ParamsAdamW {
                lr: cfg.lr,
                ..Default::default()
            };
            let mut opt = AdamW::new(trained_model.varmap().all_vars(), opt_params)?;

            let flow_batch_size = cfg.flow_batch_size.max(1);
            let dev = cfg.device;
            if verbose {
                eprintln!(
                    "[LCE] Flow Loss training config: epochs={} queries={} query_batch_size={} cost_model={:?} normalize={} flow_weight={} flow_mse_weight={} lr={}",
                    cfg.epochs,
                    train_flow.len(),
                    flow_batch_size,
                    cfg.flow_cost_model,
                    cfg.normalize_flow_loss,
                    cfg.flow_weight,
                    cfg.flow_mse_weight,
                    cfg.lr
                );
            }

            let mut best_val_loss = f64::MAX;
            let mut epochs_without_improvement = 0;
            let mut best_weights = None;
            let mut stopped_epoch = cfg.epochs;

            let flow_refs: Vec<(&crate::flow_loss::FlowGraph, &[crate::training::Sample])> =
                train_flow
                    .iter()
                    .map(|q| (&q.graph, q.samples.as_slice()))
                    .collect();

            for epoch in 0..cfg.epochs {
                let (epoch_loss, n_steps) = run_flow_loss_epoch(
                    &trained_model,
                    &mut opt,
                    &flow_refs,
                    featurizer.min_val,
                    featurizer.max_val,
                    flow_batch_size,
                    cfg.flow_cost_model,
                    cfg.normalize_flow_loss,
                    cfg.flow_weight,
                    cfg.flow_mse_weight,
                    max_t,
                    t_dim,
                    max_p,
                    p_dim,
                    max_j,
                    j_dim,
                    &dev,
                )?;

                if cfg.log_every > 0 && ((epoch + 1) % cfg.log_every == 0 || epoch == 0) {
                    let mut val_flow_loss_sum = 0.0f64;
                    let mut val_flow_count = 0usize;
                    for q_flow in &val_flow {
                        let n_sub = q_flow.samples.len();
                        let sub_indices: Vec<usize> = (0..n_sub).collect();
                        let (batch_buf, _, _) = make_batch(
                            &sub_indices,
                            &q_flow.samples,
                            max_t,
                            t_dim,
                            max_p,
                            p_dim,
                            max_j,
                            j_dim,
                        );
                        if let Ok(xbatch) = buf_to_xbatch(
                            &batch_buf, &dev, max_t, t_dim, max_p, p_dim, max_j, j_dim,
                        ) && let Ok(preds) = trained_model.forward_t(&xbatch, false)
                            && let Ok(preds_vec) =
                                preds.flatten_all().and_then(|p| p.to_vec1::<f32>())
                            && let Ok((v_loss, _)) = evaluate_flow_loss(
                                &preds_vec,
                                &q_flow.graph,
                                featurizer.min_val,
                                featurizer.max_val,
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

                    let metrics = eval_metrics(
                        &trained_model,
                        &val_data,
                        &featurizer,
                        max_t,
                        t_dim,
                        max_p,
                        p_dim,
                        max_j,
                        j_dim,
                        cfg.batch_size,
                        &dev,
                    );
                    eprintln!(
                        "epoch {:03}/{} | train_flow={:.4} | val_flow={:.4} | q50={:.2} q95={:.2} qmax={:.2}",
                        epoch + 1,
                        cfg.epochs,
                        if n_steps > 0 {
                            epoch_loss / n_steps as f64
                        } else {
                            0.0
                        },
                        val_flow_loss,
                        metrics.q50,
                        metrics.q95,
                        metrics.qmax,
                    );

                    if cfg.early_stopping_patience > 0 {
                        let target_loss = if val_flow_count > 0 {
                            val_flow_loss
                        } else {
                            metrics.val_loss
                        };
                        if target_loss < best_val_loss {
                            best_val_loss = target_loss;
                            epochs_without_improvement = 0;
                            best_weights = Some(trained_model.collect_weights());
                        } else {
                            epochs_without_improvement += 1;
                            if epochs_without_improvement >= cfg.early_stopping_patience {
                                eprintln!(
                                    "[MSCN] Early stopping at epoch {} (val_loss={:.4})",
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
                eprintln!("[LCE] Total epochs trained: {}", stopped_epoch);
            }

            if let Some(w) = best_weights {
                if verbose {
                    eprintln!("[LCE] Restoring best weights from early stopping");
                }
                trained_model.load_state_dict(&w)?;
            }

            if verbose {
                let final_metrics = eval_metrics(
                    &trained_model,
                    &val_data,
                    &featurizer,
                    max_t,
                    t_dim,
                    max_p,
                    p_dim,
                    max_j,
                    j_dim,
                    cfg.batch_size,
                    &dev,
                );
                eprintln!(
                    "[LCE] Final q-error stats: q50={:.2} q90={:.2} q95={:.2} q99={:.2} qmax={:.2} qmean={:.2}",
                    final_metrics.q50,
                    final_metrics.q90,
                    final_metrics.q95,
                    final_metrics.q99,
                    final_metrics.qmax,
                    final_metrics.qmean,
                );
            }

            model = trained_model;
        } else {
            let mut trained_model = AnyModel::new(model_cfg.clone(), cfg.device.clone());
            let opt_params = ParamsAdamW {
                lr: cfg.lr,
                ..Default::default()
            };
            let mut opt = AdamW::new(trained_model.varmap().all_vars(), opt_params)?;

            let n_train = train_data.len();
            let dev = cfg.device;
            if verbose {
                eprintln!(
                    "[LCE] Training config: epochs={} batch_size={} lr={} hidden_size={} layers={}",
                    cfg.epochs, cfg.batch_size, cfg.lr, cfg.hidden_size, cfg.num_layers
                );
            }

            let mut best_val_loss = f64::MAX;
            let mut epochs_without_improvement = 0;
            let mut best_weights = None;
            let mut stopped_epoch = cfg.epochs;

            for epoch in 0..cfg.epochs {
                let mut indices: Vec<usize> = (0..n_train).collect();
                crate::training::shuffle(&mut indices);

                let mut epoch_loss = 0.0f64;
                let mut n_batches = 0usize;

                for chunk in indices.chunks(cfg.batch_size) {
                    let (batch_buf, targets_vec, weights_vec) =
                        make_batch(chunk, &train_data, max_t, t_dim, max_p, p_dim, max_j, j_dim);
                    let xbatch =
                        buf_to_xbatch(&batch_buf, &dev, max_t, t_dim, max_p, p_dim, max_j, j_dim)?;
                    let target_t =
                        Tensor::from_slice(&targets_vec, (batch_buf.batch_size, 1), &dev)?;
                    let weight_t =
                        Tensor::from_slice(&weights_vec, (batch_buf.batch_size, 1), &dev)?;

                    let preds = trained_model.forward_t(&xbatch, true)?;
                    let loss = compute_mse_loss_weighted(&preds, &target_t, Some(&weight_t))?;
                    opt.backward_step(&loss)?;
                    epoch_loss += loss.to_scalar::<f32>()? as f64;
                    n_batches += 1;
                }

                if cfg.log_every > 0 && ((epoch + 1) % cfg.log_every == 0 || epoch == 0) {
                    let metrics = eval_metrics(
                        &trained_model,
                        &val_data,
                        &featurizer,
                        max_t,
                        t_dim,
                        max_p,
                        p_dim,
                        max_j,
                        j_dim,
                        cfg.batch_size,
                        &dev,
                    );
                    eprintln!(
                        "epoch {:03}/{} | train_loss={:.4} | val_loss={:.4} | q50={:.2} q95={:.2} qmax={:.2}",
                        epoch + 1,
                        cfg.epochs,
                        epoch_loss / n_batches as f64,
                        metrics.val_loss,
                        metrics.q50,
                        metrics.q95,
                        metrics.qmax,
                    );

                    if cfg.early_stopping_patience > 0 {
                        if metrics.val_loss < best_val_loss {
                            best_val_loss = metrics.val_loss;
                            epochs_without_improvement = 0;
                            best_weights = Some(trained_model.collect_weights());
                        } else {
                            epochs_without_improvement += 1;
                            if epochs_without_improvement >= cfg.early_stopping_patience {
                                eprintln!(
                                    "[MSCN] Early stopping at epoch {} (val_loss={:.4})",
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
                eprintln!("[LCE] Total epochs trained: {}", stopped_epoch);
            }

            if let Some(w) = best_weights {
                if verbose {
                    eprintln!("[LCE] Restoring best weights from early stopping");
                }
                trained_model.load_state_dict(&w)?;
            }

            if verbose {
                let final_metrics = eval_metrics(
                    &trained_model,
                    &val_data,
                    &featurizer,
                    max_t,
                    t_dim,
                    max_p,
                    p_dim,
                    max_j,
                    j_dim,
                    cfg.batch_size,
                    &dev,
                );
                eprintln!(
                    "[LCE] Final q-error stats: q50={:.2} q90={:.2} q95={:.2} q99={:.2} qmax={:.2} qmean={:.2}",
                    final_metrics.q50,
                    final_metrics.q90,
                    final_metrics.q95,
                    final_metrics.q99,
                    final_metrics.qmax,
                    final_metrics.qmean,
                );
            }

            model = trained_model;
        }

        let estimator = Self::from_parts(
            model,
            featurizer,
            model_cfg,
            cfg.loss_type,
            cfg.flow_cost_model,
            cfg.normalize_flow_loss,
            cfg.flow_weight,
            cfg.flow_mse_weight,
            cfg.flow_batch_size,
            trained_at,
        );

        // Warm up Candle kernels.
        {
            let dummy_query = SubplanQuery {
                query_name: None,
                tables: vec![
                    "t".to_string(),
                    "mc".to_string(),
                    "ct".to_string(),
                    "it".to_string(),
                    "mi_idx".to_string(),
                ],
                predicates: vec![],
                joins: vec![
                    "t.id = mc.movie_id".to_string(),
                    "mc.movie_id = mi_idx.movie_id".to_string(),
                    "ct.id = mc.company_type_id".to_string(),
                    "it.id = mi_idx.info_type_id".to_string(),
                ],
            };
            let _ = estimator.estimate_batch(&vec![dummy_query.clone(); 1024]);
            let _ = estimator.estimate_batch(&vec![dummy_query.clone(); 128]);
            let _ = estimator.estimate_batch(&vec![dummy_query.clone(); 16]);
            let _ = estimator.estimate_one(&dummy_query);
            estimator.clear_cache();
        }

        Ok(estimator)
    }

    /// Fine-tune the estimator's neural network weights on the query samples stored in a `ReservoirReplayBuffer`.
    pub fn fine_tune_from_replay(
        &mut self,
        replay_buffer: &crate::replay_buffer::ReservoirReplayBuffer,
        epochs: usize,
        lr: f64,
        batch_size: usize,
        dev: Device,
    ) -> Result<EvalMetrics, Box<dyn std::error::Error>> {
        // Record all tables, joins, and predicates observed in the replay buffer so
        // `seen_tabs`, `seen_joins`, `seen_preds`, and `seen_like_preds` stay current
        // during cold-start / progressive online execution.
        for q in &replay_buffer.queries {
            for s in q.samples.iter().chain(q.flow_samples.iter()) {
                self.featurizer
                    .record_experienced_subplan(&s.tables, &s.joins, &s.predicates);
            }
        }

        let raw_sample_refs: Vec<&crate::training::Sample> = replay_buffer.all_samples();
        if raw_sample_refs.is_empty() {
            return Ok(EvalMetrics {
                val_loss: 0.0,
                q50: 1.0,
                q90: 1.0,
                q95: 1.0,
                q99: 1.0,
                qmax: 1.0,
                qmean: 1.0,
            });
        }

        let refreshed_samples: Vec<crate::training::Sample> = raw_sample_refs
            .iter()
            .map(|s| self.refresh_sample(s))
            .collect();
        let sample_refs: Vec<&crate::training::Sample> = refreshed_samples.iter().collect();

        let t_dim = self.featurizer.table_features_len;
        let p_dim = self.active_pred_dim();
        let j_dim = self.featurizer.join_features_len;
        let max_t = self.featurizer.max_tables;
        let max_p = self.featurizer.max_preds;
        let max_j = self.featurizer.max_joins;

        {
            let model = &mut self.model;
            let opt_params = ParamsAdamW {
                lr,
                ..Default::default()
            };
            let mut opt = AdamW::new(model.varmap().all_vars(), opt_params)?;

            if self.loss_type == LossType::FlowLoss {
                let refreshed_flow_queries: Vec<(
                    &crate::flow_loss::FlowGraph,
                    Vec<crate::training::Sample>,
                )> = replay_buffer
                    .queries
                    .iter()
                    .filter_map(|q| {
                        q.flow_graph.as_ref().and_then(|g| {
                            if q.flow_samples.len() == g.nodes.len() && !q.flow_samples.is_empty() {
                                let refreshed: Vec<crate::training::Sample> = q
                                    .flow_samples
                                    .iter()
                                    .map(|s| {
                                        Self::refresh_sample_with_featurizer(&self.featurizer, s)
                                    })
                                    .collect();
                                Some((g, refreshed))
                            } else {
                                None
                            }
                        })
                    })
                    .collect();
                let flow_queries: Vec<(&crate::flow_loss::FlowGraph, &[crate::training::Sample])> =
                    refreshed_flow_queries
                        .iter()
                        .map(|(g, s)| (*g, s.as_slice()))
                        .collect();

                let refreshed_non_flow: Vec<crate::training::Sample> = if self.flow_mse_weight > 0.0
                    || flow_queries.is_empty()
                {
                    replay_buffer
                        .queries
                        .iter()
                        .filter(|q| {
                            q.flow_graph.as_ref().is_none_or(|g| {
                                q.flow_samples.len() != g.nodes.len() || q.flow_samples.is_empty()
                            })
                        })
                        .flat_map(|q| {
                            q.samples
                                .iter()
                                .map(|s| Self::refresh_sample_with_featurizer(&self.featurizer, s))
                        })
                        .collect()
                } else {
                    Vec::new()
                };
                let non_flow_samples: Vec<&crate::training::Sample> =
                    refreshed_non_flow.iter().collect();

                if !flow_queries.is_empty() || !non_flow_samples.is_empty() {
                    for _epoch in 0..epochs {
                        if !flow_queries.is_empty() {
                            let _ = run_flow_loss_epoch(
                                model,
                                &mut opt,
                                &flow_queries,
                                self.featurizer.min_val,
                                self.featurizer.max_val,
                                self.flow_batch_size,
                                self.flow_cost_model,
                                self.normalize_flow_loss,
                                self.flow_weight,
                                self.flow_mse_weight,
                                max_t,
                                t_dim,
                                max_p,
                                p_dim,
                                max_j,
                                j_dim,
                                &dev,
                            )?;
                        }
                        if !non_flow_samples.is_empty() {
                            let mse_w = if flow_queries.is_empty() {
                                1.0
                            } else {
                                self.flow_mse_weight
                            };
                            run_mse_epoch(
                                model,
                                &mut opt,
                                &non_flow_samples,
                                batch_size,
                                mse_w,
                                max_t,
                                t_dim,
                                max_p,
                                p_dim,
                                max_j,
                                j_dim,
                                &dev,
                            )?;
                        }
                    }
                }
            } else {
                for _epoch in 0..epochs {
                    run_mse_epoch(
                        model,
                        &mut opt,
                        &sample_refs,
                        batch_size,
                        1.0,
                        max_t,
                        t_dim,
                        max_p,
                        p_dim,
                        max_j,
                        j_dim,
                        &dev,
                    )?;
                }
            }

            let owned: Vec<crate::training::Sample> =
                sample_refs.iter().map(|&s| s.clone()).collect();
            let final_metrics = eval_metrics(
                model,
                &owned,
                &self.featurizer,
                max_t,
                t_dim,
                max_p,
                p_dim,
                max_j,
                j_dim,
                batch_size,
                &dev,
            );
            self.clear_cache();
            Ok(final_metrics)
        }
    }
}
