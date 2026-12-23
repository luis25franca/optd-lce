use std::borrow::Cow;
use std::collections::HashMap;
use std::path::PathBuf;

use candle_core::Device;
use serde::{Deserialize, Serialize};

use crate::featurizer::{FeaturizerConfig, FeaturizerState, Predicate};
use crate::flow_loss::FlowCostModel;
use crate::jgmp_featurizer::JgmpFeaturizer;
use crate::model::{ModelConfig, ModelType};

pub use crate::featurizer::{Predicate as EstimatorPredicate, PredicateValue as EstimatorValue};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BitmapType {
    None,
    Sample,
    Join,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum LossType {
    #[default]
    Mse,
    FlowLoss,
}

#[derive(Debug, Clone)]
pub struct EstimatorConfig {
    /// Directory of JSON query-rep files for training.
    pub train_dir: PathBuf,
    /// Directory of JSON query-rep files for validation.
    pub val_dir: PathBuf,
    /// Maximum training samples to extract (default 100 000).
    pub train_samples: usize,
    /// Maximum validation samples to extract (default 20 000).
    pub val_samples: usize,
    /// Training epochs (default 100).
    pub epochs: usize,
    /// Minibatch size (default 1024).
    pub batch_size: usize,
    /// AdamW learning rate (default 1e-4).
    pub lr: f64,
    /// MSCN hidden units (default 128).
    pub hidden_size: i64,
    /// MLP hidden layers per branch (default 2).
    pub num_layers: i64,
    /// Files per chunk during stat-building (default 100).
    pub file_chunk_size: usize,
    /// Featurizer config.
    pub featurizer: FeaturizerConfig,
    /// Print progress every N epochs; 0 = silent.
    pub log_every: usize,
    /// Device to train and infer on.
    pub device: Device,
    /// Early stopping patience (0 to disable).
    pub early_stopping_patience: usize,
    /// Random split of samples when `train_dir == val_dir` (default true).
    pub random_split: bool,
    /// Loss function to use during training: MSE (default) or FlowLoss.
    pub loss_type: LossType,
    /// Cost model for Flow Loss (HashJoin or C).
    pub flow_cost_model: FlowCostModel,
    /// Whether to normalize Flow Loss by optimal loss with true cardinalities.
    pub normalize_flow_loss: bool,
    /// Weight applied to the Flow Loss term when `loss_type == LossType::FlowLoss`.
    pub flow_weight: f64,
    /// Weight applied to an auxiliary MSE cardinality anchor during Flow Loss training (default 0.0).
    pub flow_mse_weight: f64,
    /// Query batch size when using Flow Loss (default 1).
    pub flow_batch_size: usize,
    /// Model architecture type (MSCN or JGMP).
    pub model_type: ModelType,
    /// JGMP sample bitmap dimension (default 64).
    pub jgmp_bitmap_size: usize,
    /// Weight for self-supervised monotonicity `loss_relation` on JGMP (default 1.0; override via `OPTD_JGMP_SELFSUPERVISED_FACTOR`).
    pub selfsupervised_factor: f64,
    /// Optional catalog table names to pre-register in the featurizer vocabulary
    /// (schema-only; no test labels or predicates are leaked).
    pub extra_tables: Vec<String>,
    /// Optional in-memory table sample context used during training and inference.
    /// When `Some`, training avoids probing CSV sample directories on disk.
    pub sample_context: Option<std::sync::Arc<crate::sample_evaluator::SampleContext>>,
    /// Optional exact base-table row counts installed on `JgmpFeaturizer` before training.
    pub table_row_counts: HashMap<String, f64>,
    /// Optional single-column primary keys `(table, column)` installed on `JgmpFeaturizer` before training.
    pub primary_keys: Vec<(String, String)>,
    /// Optional single-column foreign keys `(fk_table, fk_col, pk_table, pk_col)` installed on `JgmpFeaturizer` before training.
    pub foreign_keys: Vec<(String, String, String, String)>,
}

/// Reads `OPTD_LOSS_TYPE` (`flow` / `flowloss` / `flow_loss`, defaulting to `Mse`).
pub fn default_loss_type() -> LossType {
    std::env::var("OPTD_LOSS_TYPE")
        .map(|v| {
            if v.eq_ignore_ascii_case("flow")
                || v.eq_ignore_ascii_case("flowloss")
                || v.eq_ignore_ascii_case("flow_loss")
            {
                LossType::FlowLoss
            } else {
                LossType::Mse
            }
        })
        .unwrap_or(LossType::Mse)
}

/// Reads `OPTD_FLOW_COST_MODEL` (`hashjoin` or `c`, defaulting to `HashJoin` for DataFusion).
pub fn default_flow_cost_model() -> FlowCostModel {
    std::env::var("OPTD_FLOW_COST_MODEL")
        .map(|v| {
            if v.eq_ignore_ascii_case("c") {
                FlowCostModel::C
            } else {
                FlowCostModel::HashJoin
            }
        })
        .unwrap_or(FlowCostModel::HashJoin)
}

/// Reads `OPTD_FLOW_WEIGHT` (defaulting to `1.0`).
pub fn default_flow_weight() -> f64 {
    std::env::var("OPTD_FLOW_WEIGHT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1.0)
}

/// Reads `OPTD_FLOW_MSE_WEIGHT` (defaulting to `0.0`).
pub fn default_flow_mse_weight() -> f64 {
    std::env::var("OPTD_FLOW_MSE_WEIGHT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.0)
}

/// Reads `OPTD_FLOW_BATCH_SIZE` (defaulting to `8` to smooth single-query FlowLoss updates).
pub fn default_flow_batch_size() -> usize {
    std::env::var("OPTD_FLOW_BATCH_SIZE")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .map(|n| n.max(1))
        .unwrap_or(8)
}

pub(super) fn default_selfsupervised_factor() -> f64 {
    std::env::var("OPTD_JGMP_SELFSUPERVISED_FACTOR")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1.0)
}

pub fn default_device() -> Device {
    std::env::var("OPTD_LCE_DEVICE")
        .map(|v| {
            if v.eq_ignore_ascii_case("cpu") {
                Device::Cpu
            } else if v.eq_ignore_ascii_case("cuda") || candle_core::utils::cuda_is_available() {
                Device::new_cuda(0).unwrap_or(Device::Cpu)
            } else {
                Device::Cpu
            }
        })
        .unwrap_or_else(|_| {
            if candle_core::utils::cuda_is_available() {
                Device::new_cuda(0).unwrap_or(Device::Cpu)
            } else {
                Device::Cpu
            }
        })
}

pub(super) fn default_enable_cache() -> bool {
    std::env::var("OPTD_LCE_CACHE")
        .map(|v| v != "0" && v.to_lowercase() != "false")
        .unwrap_or(true)
}

impl Default for EstimatorConfig {
    fn default() -> Self {
        let paths = crate::paths::lce_paths();
        Self {
            train_dir: paths.train_dir,
            val_dir: paths.val_dir,
            train_samples: 100_000,
            val_samples: 20_000,
            epochs: 100,
            batch_size: 1024,
            lr: 1e-4,
            hidden_size: 128,
            num_layers: 2,
            file_chunk_size: 100,
            featurizer: FeaturizerConfig::default(),
            log_every: 5,
            device: default_device(),
            early_stopping_patience: 0,
            random_split: true,
            loss_type: default_loss_type(),
            flow_cost_model: std::env::var("OPTD_FLOW_COST_MODEL")
                .map(|v| {
                    if v.eq_ignore_ascii_case("c") {
                        FlowCostModel::C
                    } else {
                        FlowCostModel::HashJoin
                    }
                })
                .unwrap_or(FlowCostModel::HashJoin),
            normalize_flow_loss: std::env::var("OPTD_FLOW_NORMALIZE")
                .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
                .unwrap_or(true),
            flow_weight: default_flow_weight(),
            flow_mse_weight: default_flow_mse_weight(),
            flow_batch_size: default_flow_batch_size(),
            model_type: std::env::var("OPTD_MODEL_TYPE")
                .map(|v| match v.to_lowercase().as_str() {
                    "jgmp" => ModelType::Jgmp,
                    _ => ModelType::Mscn,
                })
                .unwrap_or(ModelType::Mscn),
            jgmp_bitmap_size: std::env::var("OPTD_JGMP_BITMAP_SIZE")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(crate::jgmp_featurizer::DEFAULT_BITMAP_SIZE),
            selfsupervised_factor: default_selfsupervised_factor(),
            extra_tables: Vec::new(),
            sample_context: None,
            table_row_counts: HashMap::new(),
            primary_keys: Vec::new(),
            foreign_keys: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubplanQuery {
    pub query_name: Option<String>,
    /// Table aliases present in this subplan (e.g. `["t", "ci"]`).
    pub tables: Vec<String>,
    /// Filter predicates.
    pub predicates: Vec<Predicate>,
    /// Join conditions, e.g. `"t.id = ci.movie_id"`.
    pub joins: Vec<String>,
}

/// Current serialized checkpoint format version.
///
/// Version 2 reserves ID `0` (`UNKNOWN_ID`) for unseen tables and joins in `JgmpFeaturizer`.
pub const CHECKPOINT_FORMAT_VERSION: u32 = 2;

#[derive(Serialize, Deserialize)]
pub(super) struct Checkpoint {
    #[serde(default)]
    pub format_version: u32,
    pub model_cfg: ModelConfig,
    pub featurizer: FeaturizerState,
    #[serde(default)]
    pub featurizer_cfg: Option<FeaturizerConfig>,
    #[serde(default)]
    pub fallback_unseen: Option<bool>,
    #[serde(default)]
    pub check_experience: Option<bool>,
    #[serde(default)]
    pub jgmp_featurizer: Option<JgmpFeaturizer>,
    #[serde(default)]
    pub sample_context: Option<crate::sample_evaluator::SampleContext>,
    /// Model state dict.
    pub weights: HashMap<String, Vec<f32>>,
    pub trained_at: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct EvalMetrics {
    pub val_loss: f64,
    pub q50: f64,
    pub q90: f64,
    pub q95: f64,
    pub q99: f64,
    pub qmax: f64,
    pub qmean: f64,
}

fn canonical_join_cow(join: &str) -> Cow<'_, str> {
    let trimmed = join.trim();
    if let Some((raw_l, raw_r)) = trimmed.split_once('=')
        && !raw_r.contains('=')
    {
        let l = raw_l.trim();
        let r = raw_r.trim();
        if l <= r
            && raw_l.ends_with(' ')
            && raw_r.starts_with(' ')
            && trimmed.len() == l.len() + 3 + r.len()
        {
            return Cow::Borrowed(trimmed);
        }
        let (a, b) = if l <= r { (l, r) } else { (r, l) };
        let mut out = String::with_capacity(a.len() + 3 + b.len());
        out.push_str(a);
        out.push_str(" = ");
        out.push_str(b);
        return Cow::Owned(out);
    }
    Cow::Borrowed(trimmed)
}

/// Canonicalize a join condition (e.g. `"b = a"` -> `"a = b"`).
pub fn canonical_join(join: &str) -> String {
    canonical_join_cow(join).into_owned()
}

fn write_canonical_predicate(p: &Predicate, out: &mut String) {
    out.push_str(&p.column);
    out.push(':');
    if p.operator.bytes().any(|b| b.is_ascii_uppercase()) {
        for ch in p.operator.chars() {
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
        }
    } else {
        out.push_str(&p.operator);
    }
    out.push(':');
    p.value.write_canonical(out);
}

/// Canonicalize a single predicate into a deterministic string.
pub fn canonical_predicate(p: &Predicate) -> String {
    let mut out = String::with_capacity(p.column.len() + p.operator.len() + 16);
    write_canonical_predicate(p, &mut out);
    out
}

/// Build a canonical cache key from subplan query features.
pub fn canonical_cache_key(query: &SubplanQuery) -> String {
    let mut tables: Vec<&str> = query.tables.iter().map(String::as_str).collect();
    tables.sort_unstable();
    tables.dedup();

    let mut joins: Vec<Cow<'_, str>> = query.joins.iter().map(|j| canonical_join_cow(j)).collect();
    joins.sort_unstable();
    joins.dedup();

    let mut preds: Vec<String> = query.predicates.iter().map(canonical_predicate).collect();
    preds.sort_unstable();
    preds.dedup();

    let est_cap = tables.iter().map(|s| s.len() + 1).sum::<usize>()
        + joins.iter().map(|s| s.len() + 1).sum::<usize>()
        + preds.iter().map(|s| s.len() + 1).sum::<usize>()
        + 8;
    let mut key = String::with_capacity(est_cap);
    key.push('t');
    for t in tables {
        key.push('\x1f');
        key.push_str(t);
    }
    key.push('\x1e');
    key.push('j');
    for j in joins {
        key.push('\x1f');
        key.push_str(&j);
    }
    key.push('\x1e');
    key.push('p');
    for p in preds {
        key.push('\x1f');
        key.push_str(&p);
    }
    key
}
