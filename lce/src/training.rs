//! training.rs — featurizer stat-building and sample extraction.
//!
//! Uses the typed `JoinGraph` / `SubsetGraph` / `SubplanKey` from `qrep.rs`.
//! No string-based node-id parsing anywhere.

use std::collections::HashSet;
use std::path::PathBuf;

use crate::constants::TIMEOUT_CARD;
use crate::featurizer::{ColumnStat, FeatureDict, Featurizer, Predicate, PredicateValue};
use crate::flow_loss::{FlowCostModel, FlowGraph};
use crate::qrep::{
    QueryRep, SubplanKey, flatten_pred_val_to_strings, load_qdata, value_to_pred_value,
};
use crate::utils::strip_digits;

// ---------------------------------------------------------------------------
// Stat-building passes
// ---------------------------------------------------------------------------

/// Select the right join_col_map and record max table / join / pred counts.
pub fn update_max_sets(featurizer: &mut Featurizer, qreps: &[QueryRep]) {
    if let Some(first) = qreps.first() {
        featurizer.join_col_map = if first.template_name.contains("stats") {
            crate::constants::build_join_map_stats()
        } else if first.workload.contains("ergast") {
            crate::constants::build_join_map_ergast()
        } else if first.workload.contains("synth") {
            crate::constants::build_join_map_synth()
        } else if first.workload.contains("tpch") || first.template_name.contains("tpch") {
            crate::constants::build_join_map_tpch()
        } else {
            crate::constants::build_join_map_imdb()
        };
    }

    for qrep in qreps {
        if !featurizer.templates.contains(&qrep.template_name) {
            featurizer.templates.push(qrep.template_name.clone());
        }

        featurizer.max_tables = featurizer.max_tables.max(qrep.join_graph.node_count());
        featurizer.max_joins = featurizer.max_joins.max(qrep.join_graph.edge_count());

        let mut num_preds = 0usize;
        let mut num_pred_vals = 0usize;
        for (_, node) in qrep.join_graph.nodes() {
            if node.pred_vals.is_empty() {
                continue;
            }
            num_preds += node.pred_cols.len();
            match node.pred_vals.first() {
                Some(serde_json::Value::Array(a)) => num_pred_vals += a.len(),
                Some(_) => num_pred_vals += node.pred_vals.len(),
                None => {}
            }
        }
        featurizer.max_preds = featurizer.max_preds.max(num_preds);
        featurizer.max_pred_vals = featurizer.max_pred_vals.max(num_pred_vals);
    }

    featurizer.max_pred_vals = featurizer.max_pred_vals.max(featurizer.max_preds).max(2);
    featurizer.max_preds = featurizer.max_preds.max(2);
    featurizer.max_joins = featurizer.max_joins.max(2);
    featurizer.max_tables = featurizer.max_tables.max(2);
}

/// Compute per-column min/max/count from predicate values in the training set.
pub fn update_column_stats(featurizer: &mut Featurizer, qreps: &[QueryRep]) {
    for qrep in qreps {
        for (alias, node) in qrep.join_graph.nodes() {
            if !node.real_name.is_empty() {
                featurizer
                    .aliases
                    .insert(alias.to_string(), node.real_name.clone());
                featurizer
                    .aliases
                    .insert(strip_digits(alias), node.real_name.clone());
            }

            for (ci, col_raw) in node.pred_cols.iter().enumerate() {
                let col = normalise_col(featurizer, col_raw);
                let entry = featurizer
                    .column_stats
                    .entry(col.clone())
                    .or_insert_with(|| ColumnStat {
                        // Finite inverted sentinel (`min > max`) so JSON checkpoint
                        // serialization never emits `null` while remaining invalid across chunks.
                        min_value: 1e300,
                        max_value: -1e300,
                        num_values: 0,
                        continuous: false,
                    });

                if let Some(val) = node.pred_vals.get(ci) {
                    for s in flatten_pred_val_to_strings(val) {
                        entry.num_values += 1;
                        if let Ok(fv) = s.parse::<f64>()
                            && fv.is_finite()
                        {
                            if entry.min_value > entry.max_value {
                                entry.min_value = fv;
                                entry.max_value = fv;
                            } else {
                                if fv < entry.min_value {
                                    entry.min_value = fv;
                                }
                                if fv > entry.max_value {
                                    entry.max_value = fv;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Finalise the continuous flag without zeroing non-numeric sentinels,
    // so subsequent chunked calls to `update_column_stats` never mistake a string
    // column for continuous [0.0, 0.0].
    for (col, stat) in featurizer.column_stats.iter_mut() {
        let valid = stat.min_value.is_finite()
            && stat.max_value.is_finite()
            && stat.min_value <= stat.max_value;
        stat.continuous = valid && !crate::utils::is_id_like_column(col);
    }
}

/// Collect comparison operators, table names, and join strings.
pub fn update_workload_stats(featurizer: &mut Featurizer, qreps: &[QueryRep]) {
    for qrep in qreps {
        for (alias, node) in qrep.join_graph.nodes() {
            for op in &node.pred_types {
                featurizer.cmp_ops.insert(op.clone());
            }
            if !node.real_name.is_empty() {
                featurizer.tables.insert(node.real_name.clone());
            }
            featurizer
                .aliases
                .insert(alias.to_string(), node.real_name.clone());
            featurizer
                .aliases
                .insert(strip_digits(alias), node.real_name.clone());
        }

        for (_, _, edge) in qrep.join_graph.edges() {
            if edge.join_condition.is_empty() {
                continue;
            }
            let real = featurizer.join_str_to_real_join(&edge.join_condition);
            let mut keys: Vec<&str> = real.split('=').collect();
            keys.sort();
            featurizer.joins.insert(keys.join(","));
        }
    }
}

/// Record which predicate values / like patterns appear per column.
pub fn update_seen_preds(featurizer: &mut Featurizer, qreps: &[QueryRep]) {
    for qrep in qreps {
        for (_, _, edge) in qrep.join_graph.edges() {
            if !edge.join_condition.is_empty() {
                featurizer
                    .seen_joins
                    .insert(featurizer.join_str_to_real_join(&edge.join_condition));
            }
        }

        for (_, node) in qrep.join_graph.nodes() {
            featurizer.seen_tabs.insert(node.real_name.clone());

            for (ci, col_raw) in node.pred_cols.iter().enumerate() {
                let col = normalise_col(featurizer, col_raw);
                let seen = featurizer.seen_preds.entry(col.clone()).or_default();

                if let Some(val) = node.pred_vals.get(ci) {
                    for s in flatten_pred_val_to_strings(val) {
                        seen.insert(s);
                    }
                }

                if let Some(op) = node.pred_types.get(ci)
                    && op.contains("like")
                {
                    let like = featurizer.seen_like_preds.entry(col).or_default();
                    if let Some(val) = node.pred_vals.get(ci)
                        && let Some(v) = flatten_pred_val_to_strings(val).into_iter().next()
                    {
                        like.insert(v);
                    }
                }
            }
        }
    }
}

/// Compute min/max of log-normalised cardinalities across the training set.
pub fn update_ystats(featurizer: &mut Featurizer, qreps: &[QueryRep]) {
    let clamp = featurizer.cfg.clamp_timeouts;
    let clamp_max: f64 = if clamp {
        qreps
            .iter()
            .flat_map(|q| q.subset_graph.nodes())
            .filter_map(|(_, n)| n.cardinality.as_ref())
            .filter(|c| (c.actual as u64) < TIMEOUT_CARD)
            .map(|c| c.actual)
            .fold(f64::NEG_INFINITY, f64::max)
    } else {
        f64::INFINITY
    };

    let y: Vec<f64> = qreps
        .iter()
        .flat_map(|q| q.subset_graph.nodes())
        .filter_map(|(_, n)| n.cardinality.as_ref())
        .map(|c| {
            if clamp && (c.actual as u64) >= TIMEOUT_CARD {
                clamp_max
            } else {
                c.actual
            }
        })
        .map(|v| v.max(1.0).ln())
        .collect();

    if !y.is_empty() {
        featurizer.min_val = y.iter().cloned().fold(f64::INFINITY, f64::min);
        featurizer.max_val = y.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    }
}

// ---------------------------------------------------------------------------
// Sample extraction
// ---------------------------------------------------------------------------

/// Metadata for one extracted subplan (for val_estimates.json output).
pub struct SubplanRep {
    pub query_name: String,
    pub subplan_id: SubplanKey,
    pub query: serde_json::Value,
    pub actual_cardinality: f64,
    pub postgres_estimate: Option<f64>,
}

pub fn default_sample_weight() -> f32 {
    1.0
}

/// One pre-padded training sample: flat f32 buffers + normalised target.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Sample {
    pub t: Vec<f32>,
    pub tm: Vec<f32>,
    pub p: Vec<f32>,
    pub pm: Vec<f32>,
    pub j: Vec<f32>,
    pub jm: Vec<f32>,
    pub y: f32,
    #[serde(default)]
    pub has_unseen: bool,
    #[serde(default = "default_sample_weight")]
    pub weight: f32,
    #[serde(default)]
    pub is_heuristic: bool,
    #[serde(default)]
    pub tables: Vec<String>,
    #[serde(default)]
    pub joins: Vec<String>,
    #[serde(default)]
    pub predicates: Vec<crate::featurizer::Predicate>,
}

impl Sample {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        t: Vec<f32>,
        tm: Vec<f32>,
        p: Vec<f32>,
        pm: Vec<f32>,
        j: Vec<f32>,
        jm: Vec<f32>,
        y: f32,
        has_unseen: bool,
    ) -> Self {
        Self {
            t,
            tm,
            p,
            pm,
            j,
            jm,
            y,
            has_unseen,
            weight: 1.0,
            is_heuristic: false,
            tables: Vec::new(),
            joins: Vec::new(),
            predicates: Vec::new(),
        }
    }

    pub fn with_weight_and_heuristic(mut self, weight: f32, is_heuristic: bool) -> Self {
        self.weight = weight;
        self.is_heuristic = is_heuristic;
        self
    }

    pub fn with_query_features(
        mut self,
        tables: Vec<String>,
        joins: Vec<String>,
        predicates: Vec<crate::featurizer::Predicate>,
    ) -> Self {
        self.tables = tables;
        self.joins = joins;
        self.predicates = predicates;
        self
    }

    /// Pack a [`FeatureDict`] into zero-padded `t`/`tm`/`p`/`pm`/`j`/`jm` buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn from_feature_dict(
        x: &crate::featurizer::FeatureDict,
        y_val: f32,
        max_t: usize,
        t_dim: usize,
        max_p: usize,
        p_dim: usize,
        max_j: usize,
        j_dim: usize,
    ) -> Self {
        let mut t = vec![0.0f32; max_t * t_dim];
        let mut tm = vec![0.0f32; max_t * t_dim];
        let mut p = vec![0.0f32; max_p * p_dim];
        let mut pm = vec![0.0f32; max_p * p_dim];
        let mut j = vec![0.0f32; max_j * j_dim];
        let mut jm = vec![0.0f32; max_j * j_dim];

        for (k, row) in x.table.iter().enumerate().take(max_t) {
            let (off, len) = (k * t_dim, row.len().min(t_dim));
            t[off..off + len].copy_from_slice(&row[..len]);
            tm[off..off + t_dim].fill(1.0);
        }
        for (k, row) in x.pred.iter().enumerate().take(max_p) {
            let (off, len) = (k * p_dim, row.len().min(p_dim));
            p[off..off + len].copy_from_slice(&row[..len]);
            pm[off..off + p_dim].fill(1.0);
        }
        for (k, row) in x.join.iter().enumerate().take(max_j) {
            let (off, len) = (k * j_dim, row.len().min(j_dim));
            j[off..off + len].copy_from_slice(&row[..len]);
            jm[off..off + j_dim].fill(1.0);
        }

        Self::new(t, tm, p, pm, j, jm, y_val, x.has_unseen)
    }
}

/// Extract up to `max_samples` (features, target) pairs from the given files.
#[allow(clippy::too_many_arguments)]
pub fn extract_samples(
    files: &[PathBuf],
    max_samples: usize,
    featurizer: &Featurizer,
    max_t: usize,
    t_dim: usize,
    max_p: usize,
    p_dim: usize,
    max_j: usize,
    j_dim: usize,
    file_chunk: usize,
) -> (Vec<Sample>, Vec<SubplanRep>) {
    let mut samples = Vec::with_capacity(max_samples);
    let mut reps = Vec::with_capacity(max_samples);
    let mut done = false;

    'outer: for chunk in files.chunks(file_chunk) {
        let qreps = load_qdata(chunk);
        for qrep in &qreps {
            if done {
                break 'outer;
            }

            // Iterate subset_graph nodes — each yields (key, node)
            for (key, sub_node) in qrep.subset_graph.nodes() {
                let card = match &sub_node.cardinality {
                    Some(c) if c.actual >= 1.0 => c,
                    _ => continue,
                };

                let (x, y_val) = featurize_subplan(featurizer, qrep, key);
                samples.push(Sample::from_feature_dict(
                    &x, y_val, max_t, t_dim, max_p, p_dim, max_j, j_dim,
                ));

                // Build val_estimates metadata
                let alias_set: HashSet<&str> = key.aliases().iter().map(|s| s.as_str()).collect();

                let preds_json: Vec<serde_json::Value> = key
                    .aliases()
                    .iter()
                    .flat_map(|alias| {
                        qrep.join_graph
                            .node(alias)
                            .map(|node| {
                                node.pred_cols
                                    .iter()
                                    .zip(&node.pred_types)
                                    .zip(&node.pred_vals)
                                    .map(|((col, op), val)| {
                                        serde_json::json!({
                                            "column": col, "operator": op, "value": val
                                        })
                                    })
                                    .collect::<Vec<_>>()
                            })
                            .unwrap_or_default()
                    })
                    .collect();

                let joins_json: Vec<String> = qrep
                    .join_graph
                    .edges()
                    .filter(|(s, d, _)| alias_set.contains(s) && alias_set.contains(d))
                    .map(|(_, _, e)| e.join_condition.clone())
                    .collect();

                reps.push(SubplanRep {
                    query_name: qrep.name.clone(),
                    subplan_id: key.clone(),
                    query: serde_json::json!({
                        "tables":     key.aliases(),
                        "predicates": preds_json,
                        "joins":      joins_json,
                    }),
                    actual_cardinality: card.actual,
                    postgres_estimate: card.expected,
                });

                if samples.len() >= max_samples {
                    done = true;
                    break;
                }
            }
        }
    }

    (samples, reps)
}

// ---------------------------------------------------------------------------
// BatchBuf — flat f32 buffers for one minibatch
// ---------------------------------------------------------------------------

/// Pre-padded flat buffers for a minibatch, ready to be wrapped into Tensors.
pub struct BatchBuf {
    pub batch_size: usize,
    pub t: Vec<f32>,
    pub tm: Vec<f32>,
    pub p: Vec<f32>,
    pub pm: Vec<f32>,
    pub j: Vec<f32>,
    pub jm: Vec<f32>,
}

/// Assemble a minibatch from a list of sample indices.
/// Returns `(BatchBuf, targets, weights)`.
#[allow(clippy::too_many_arguments)]
pub fn make_batch(
    indices: &[usize],
    samples: &[Sample],
    max_t: usize,
    t_dim: usize,
    max_p: usize,
    p_dim: usize,
    max_j: usize,
    j_dim: usize,
) -> (BatchBuf, Vec<f32>, Vec<f32>) {
    let bs = indices.len();
    let mut t = vec![0.0f32; bs * max_t * t_dim];
    let mut tm = vec![0.0f32; bs * max_t * t_dim];
    let mut p = vec![0.0f32; bs * max_p * p_dim];
    let mut pm = vec![0.0f32; bs * max_p * p_dim];
    let mut j = vec![0.0f32; bs * max_j * j_dim];
    let mut jm = vec![0.0f32; bs * max_j * j_dim];
    let mut y = vec![0.0f32; bs];
    let mut w = vec![1.0f32; bs];

    for (bi, &si) in indices.iter().enumerate() {
        let s = &samples[si];
        let tt = max_t * t_dim;
        t[bi * tt..(bi + 1) * tt].copy_from_slice(&s.t);
        tm[bi * tt..(bi + 1) * tt].copy_from_slice(&s.tm);
        let pp = max_p * p_dim;
        p[bi * pp..(bi + 1) * pp].copy_from_slice(&s.p);
        pm[bi * pp..(bi + 1) * pp].copy_from_slice(&s.pm);
        let jj = max_j * j_dim;
        j[bi * jj..(bi + 1) * jj].copy_from_slice(&s.j);
        jm[bi * jj..(bi + 1) * jj].copy_from_slice(&s.jm);
        y[bi] = s.y;
        w[bi] = s.weight;
    }

    (
        BatchBuf {
            batch_size: bs,
            t,
            tm,
            p,
            pm,
            j,
            jm,
        },
        y,
        w,
    )
}

// ---------------------------------------------------------------------------
// Shuffle (LCG Fisher-Yates, no external dep)
// ---------------------------------------------------------------------------

pub fn shuffle_slice<T>(v: &mut [T]) {
    use std::sync::atomic::{AtomicU64, Ordering};
    static EPOCH_SEED: AtomicU64 = AtomicU64::new(0x4d595df4d0f33173);

    let n = v.len();
    if n <= 1 {
        return;
    }
    let mut state = EPOCH_SEED
        .fetch_add(0x9e3779b97f4a7c15, Ordering::Relaxed)
        .wrapping_add(0xbf58476d1ce4e5b9);
    for i in (1..n).rev() {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let j = (state >> 33) as usize % (i + 1);
        v.swap(i, j);
    }
}

pub fn shuffle(v: &mut [usize]) {
    shuffle_slice(v);
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

fn normalise_col(featurizer: &Featurizer, col: &str) -> String {
    if !featurizer.cfg.feat_separate_alias && !featurizer.cfg.db_name.contains("synth") {
        crate::featurizer::strip_col_instance_digits(col)
    } else {
        col.to_string()
    }
}

/// Build features and a normalised target for one subplan.
fn featurize_subplan(
    featurizer: &Featurizer,
    qrep: &QueryRep,
    key: &SubplanKey,
) -> (FeatureDict, f32) {
    let alias_set: HashSet<&str> = key.aliases().iter().map(|s| s.as_str()).collect();

    // Collect predicates from the join_graph nodes in this subplan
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
                            operator: node.pred_types.get(ci).cloned().unwrap_or_default(),
                            value: node
                                .pred_vals
                                .get(ci)
                                .map(value_to_pred_value)
                                .unwrap_or(PredicateValue::Null),
                        })
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default()
        })
        .collect();

    // Collect join conditions between aliases in this subplan
    let joins: Vec<String> = qrep
        .join_graph
        .edges()
        .filter(|(s, d, _)| alias_set.contains(s) && alias_set.contains(d))
        .map(|(_, _, e)| e.join_condition.clone())
        .collect();

    // get_features_from_json takes &[String] for tables
    let tables: Vec<String> = key.aliases().to_vec();
    let feat_dict = featurizer.get_features_from_json(None, &tables, &predicates, &joins);

    // Look up cardinality from the subset_graph using the typed key
    let sub_node = qrep.subset_graph.node(key);
    let actual = sub_node
        .and_then(|n| n.cardinality.as_ref())
        .map(|c| c.actual)
        .unwrap_or(1.0);
    let total = sub_node
        .and_then(|n| n.cardinality.as_ref())
        .and_then(|c| c.total);
    let y = featurizer.normalize_val(actual, total) as f32;

    (feat_dict, y)
}

/// Extract total samples, randomly shuffle them, and then split into train and val.
#[allow(clippy::too_many_arguments)]
pub fn extract_samples_random_split(
    files: &[PathBuf],
    train_samples: usize,
    val_samples: usize,
    featurizer: &Featurizer,
    max_t: usize,
    t_dim: usize,
    max_p: usize,
    p_dim: usize,
    max_j: usize,
    j_dim: usize,
    file_chunk: usize,
) -> (Vec<Sample>, Vec<SubplanRep>, Vec<Sample>, Vec<SubplanRep>) {
    let max_samples = train_samples + val_samples;
    let (all_samples, all_reps) = extract_samples(
        files,
        max_samples,
        featurizer,
        max_t,
        t_dim,
        max_p,
        p_dim,
        max_j,
        j_dim,
        file_chunk,
    );

    // Zip, shuffle, and unzip
    let mut combined: Vec<_> = all_samples.into_iter().zip(all_reps).collect();
    use rand::seq::SliceRandom;
    use rand::thread_rng;
    combined.shuffle(&mut thread_rng());

    let mut all_samples_shuffled = Vec::with_capacity(combined.len());
    let mut all_reps_shuffled = Vec::with_capacity(combined.len());
    for (s, r) in combined {
        all_samples_shuffled.push(s);
        all_reps_shuffled.push(r);
    }

    let split_idx = std::cmp::min(train_samples, all_samples_shuffled.len());

    let val_samples_split = all_samples_shuffled.split_off(split_idx);
    let val_reps_split = all_reps_shuffled.split_off(split_idx);

    (
        all_samples_shuffled,
        all_reps_shuffled,
        val_samples_split,
        val_reps_split,
    )
}

/// Extract QueryExperience objects (one per query JSON), containing all of its subplan samples.
#[allow(clippy::too_many_arguments)]
pub fn extract_query_experiences(
    files: &[PathBuf],
    featurizer: &Featurizer,
    max_t: usize,
    t_dim: usize,
    max_p: usize,
    p_dim: usize,
    max_j: usize,
    j_dim: usize,
    file_chunk: usize,
) -> Vec<crate::replay_buffer::QueryExperience> {
    let mut experiences = Vec::new();

    for chunk in files.chunks(file_chunk) {
        let qreps = load_qdata(chunk);
        for (q_idx, qrep) in qreps.into_iter().enumerate() {
            let mut query_samples = Vec::new();

            for (key, sub_node) in qrep.subset_graph.nodes() {
                let _card = match &sub_node.cardinality {
                    Some(c) if c.actual >= 1.0 => c,
                    _ => continue,
                };

                let (x, y_val) = featurize_subplan(featurizer, &qrep, key);
                query_samples.push(Sample::from_feature_dict(
                    &x, y_val, max_t, t_dim, max_p, p_dim, max_j, j_dim,
                ));
            }

            if !query_samples.is_empty() {
                let q_id = if !qrep.name.is_empty() {
                    qrep.name.clone()
                } else {
                    format!("query_{}", q_idx)
                };
                experiences.push(crate::replay_buffer::QueryExperience::new(
                    q_id.clone(),
                    Some(q_id),
                    query_samples,
                    experiences.len() as u64,
                ));
            }
        }
    }

    experiences
}

/// A query-level training sample for Flow Loss containing its FlowGraph and ordered subplan samples.
#[derive(Debug, Clone)]
pub struct QueryFlowSample {
    pub name: String,
    pub graph: FlowGraph,
    pub samples: Vec<Sample>,
}

/// Build a `QueryFlowSample` from a single `QueryRep`, optionally skipping graphs above `max_nodes`.
#[allow(clippy::too_many_arguments)]
pub fn extract_query_flow_sample_from_qrep(
    qrep: &QueryRep,
    q_idx: usize,
    featurizer: &Featurizer,
    max_t: usize,
    t_dim: usize,
    max_p: usize,
    p_dim: usize,
    max_j: usize,
    j_dim: usize,
    cost_model: FlowCostModel,
    max_nodes: Option<usize>,
) -> Option<QueryFlowSample> {
    if let Some(limit) = max_nodes
        && qrep.subset_graph.node_count() > limit
    {
        return None;
    }

    let graph = FlowGraph::from_qrep(qrep, featurizer.min_val, featurizer.max_val, cost_model)?;

    // Featurize samples in the exact order of graph.nodes
    let mut samples = Vec::with_capacity(graph.nodes.len());
    for key in &graph.nodes {
        let sub_node = qrep.subset_graph.node(key)?;
        let card = sub_node.cardinality.as_ref()?;
        if card.actual < 1.0 {
            return None;
        }

        let (x, y_val) = featurize_subplan(featurizer, qrep, key);
        samples.push(Sample::from_feature_dict(
            &x, y_val, max_t, t_dim, max_p, p_dim, max_j, j_dim,
        ));
    }

    if samples.len() == graph.nodes.len() {
        let q_id = if !qrep.name.is_empty() {
            qrep.name.clone()
        } else {
            format!("query_{}", q_idx)
        };
        Some(QueryFlowSample {
            name: q_id,
            graph,
            samples,
        })
    } else {
        None
    }
}

/// Extract QueryFlowSample objects (one per multi-table query JSON) for Flow Loss training.
#[allow(clippy::too_many_arguments)]
pub fn extract_query_flow_samples(
    files: &[PathBuf],
    featurizer: &Featurizer,
    max_t: usize,
    t_dim: usize,
    max_p: usize,
    p_dim: usize,
    max_j: usize,
    j_dim: usize,
    cost_model: FlowCostModel,
    file_chunk: usize,
) -> Vec<QueryFlowSample> {
    let mut flow_samples = Vec::new();

    for chunk in files.chunks(file_chunk) {
        let qreps = load_qdata(chunk);
        for (q_idx, qrep) in qreps.into_iter().enumerate() {
            if let Some(qfs) = extract_query_flow_sample_from_qrep(
                &qrep, q_idx, featurizer, max_t, t_dim, max_p, p_dim, max_j, j_dim, cost_model,
                None,
            ) {
                flow_samples.push(qfs);
            }
        }
    }

    flow_samples
}

/// Extract QueryFlowSample objects, randomly shuffle, and split into train and val.
#[allow(clippy::too_many_arguments)]
pub fn extract_query_flow_samples_random_split(
    files: &[PathBuf],
    train_queries: usize,
    val_queries: usize,
    featurizer: &Featurizer,
    max_t: usize,
    t_dim: usize,
    max_p: usize,
    p_dim: usize,
    max_j: usize,
    j_dim: usize,
    cost_model: FlowCostModel,
    file_chunk: usize,
) -> (Vec<QueryFlowSample>, Vec<QueryFlowSample>) {
    let mut all_queries = extract_query_flow_samples(
        files, featurizer, max_t, t_dim, max_p, p_dim, max_j, j_dim, cost_model, file_chunk,
    );
    use rand::seq::SliceRandom;
    use rand::thread_rng;
    all_queries.shuffle(&mut thread_rng());

    let split_idx = if train_queries > 0 && train_queries < all_queries.len() {
        train_queries
    } else {
        let total = all_queries.len();
        if val_queries > 0 && val_queries < total {
            total.saturating_sub(val_queries)
        } else {
            (total * 8) / 10
        }
    };

    let val_split = all_queries.split_off(split_idx);
    (all_queries, val_split)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::featurizer::FeaturizerConfig;

    #[test]
    fn shuffle_slice_varies_across_calls() {
        let mut a: Vec<usize> = (0..32).collect();
        let mut b: Vec<usize> = (0..32).collect();
        shuffle_slice(&mut a);
        shuffle_slice(&mut b);
        assert_ne!(a, (0..32).collect::<Vec<_>>());
        assert_ne!(a, b);
    }

    #[test]
    fn update_column_stats_keeps_string_cols_non_continuous_and_json_safe() {
        let json = r#"{
            "name": "q_str",
            "sql": "SELECT * FROM company_name cn WHERE cn.name LIKE '%Warner%'",
            "join_graph": {
                "directed": false,
                "nodes": [{
                    "id": "cn",
                    "real_name": "company_name",
                    "predicates": ["cn.name LIKE '%Warner%'"],
                    "pred_cols": ["cn.name"],
                    "pred_types": ["like"],
                    "pred_vals": ["%Warner%"]
                }],
                "adjacency": [[]]
            },
            "subset_graph": {"directed": true, "nodes": [], "adjacency": []}
        }"#;
        let tmp = std::env::temp_dir().join("optd_update_col_stats_str_test.json");
        std::fs::write(&tmp, json).expect("write temp qrep");
        let qrep: QueryRep = crate::qrep::load_qrep(&tmp).expect("load synthetic qrep");
        let _ = std::fs::remove_file(&tmp);
        let mut f = Featurizer::new(FeaturizerConfig::default());

        update_column_stats(&mut f, std::slice::from_ref(&qrep));
        assert!(!f.column_stats["cn.name"].continuous);

        update_column_stats(&mut f, std::slice::from_ref(&qrep));
        assert!(!f.column_stats["cn.name"].continuous);

        // Verify JSON checkpoint roundtrip works without `null` f64 failures.
        let serialized = serde_json::to_string(&f.to_state()).expect("serialize featurizer state");
        let _: crate::featurizer::FeaturizerState =
            serde_json::from_str(&serialized).expect("deserialize featurizer state");
    }
}
