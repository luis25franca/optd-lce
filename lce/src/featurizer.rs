use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::OnceLock;

fn fallback_unseen_override() -> bool {
    static FALLBACK_UNSEEN: OnceLock<bool> = OnceLock::new();
    *FALLBACK_UNSEEN.get_or_init(|| {
        std::env::var("OPTD_FALLBACK_UNSEEN")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(false)
    })
}

use crate::is_lce_verbose;
use crate::utils::*;

// ---------------------------------------------------------------------------
// Public data types used as inputs
// ---------------------------------------------------------------------------

pub fn normalize_cmp_op(op: &str) -> &str {
    match op.trim() {
        "=" | "==" => "eq",
        "<" => "lt",
        "<=" => "lte",
        ">" => "gt",
        ">=" => "gte",
        "!=" | "<>" => "neq",
        "~~" => "like",
        "!~~" => "not_like",
        "~~*" => "ilike",
        "!~~*" => "not_ilike",
        other => other,
    }
}

/// Statistics for a single column, computed from training queries.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ColumnStat {
    pub min_value: f64,
    pub max_value: f64,
    pub num_values: usize,
    pub continuous: bool,
}

/// A single predicate from an incoming query (JSON mode).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Predicate {
    pub column: String,
    pub operator: String,
    pub value: PredicateValue,
}

/// Flexible value type for predicates.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum PredicateValue {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    List(Vec<PredicateValue>),
    Dict(HashMap<String, PredicateValue>),
}

impl PredicateValue {
    /// Extract a flat list of scalar strings from any nesting.
    pub fn flatten(&self) -> Vec<String> {
        match self {
            PredicateValue::Null => vec![],
            PredicateValue::Bool(b) => vec![b.to_string()],
            PredicateValue::Int(i) => vec![i.to_string()],
            PredicateValue::Float(f) => vec![f.to_string()],
            PredicateValue::Str(s) => vec![s.clone()],
            PredicateValue::List(items) => items.iter().flat_map(|v| v.flatten()).collect(),
            PredicateValue::Dict(map) => {
                if let Some(lit) = map.get("literal") {
                    lit.flatten()
                } else {
                    vec![]
                }
            }
        }
    }

    /// Append a canonical string representation of this value directly to `out`
    /// without intermediate allocations for scalar values.
    pub fn write_canonical(&self, out: &mut String) {
        use std::fmt::Write as _;
        match self {
            PredicateValue::Null => out.push_str("null"),
            PredicateValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            PredicateValue::Int(i) => {
                let _ = write!(out, "{i}");
            }
            PredicateValue::Float(f) => {
                let _ = write!(out, "{f:.6}");
            }
            PredicateValue::Str(s) => out.push_str(s),
            PredicateValue::List(items) => {
                let mut str_items: Vec<String> =
                    items.iter().map(|it| it.to_canonical_string()).collect();
                str_items.sort_unstable();
                out.push('[');
                for (i, item) in str_items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push_str(item);
                }
                out.push(']');
            }
            PredicateValue::Dict(map) => {
                let mut pairs: Vec<String> = map
                    .iter()
                    .map(|(k, v)| {
                        let mut pair = String::with_capacity(k.len() + 1);
                        pair.push_str(k);
                        pair.push(':');
                        v.write_canonical(&mut pair);
                        pair
                    })
                    .collect();
                pairs.sort_unstable();
                out.push('{');
                for (i, pair) in pairs.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push_str(pair);
                }
                out.push('}');
            }
        }
    }

    /// Extract a flat canonical string representation for cache keys.
    pub fn to_canonical_string(&self) -> String {
        let mut out = String::new();
        self.write_canonical(&mut out);
        out
    }

    pub fn try_as_f64(&self) -> Option<f64> {
        match self {
            PredicateValue::Int(i) => Some(*i as f64),
            PredicateValue::Float(f) => Some(*f),
            PredicateValue::Str(s) => s.parse::<f64>().ok(),
            _ => None,
        }
    }

    pub fn as_str_pair(&self) -> Option<(Option<f64>, Option<f64>)> {
        match self {
            PredicateValue::List(items) if items.len() == 2 => {
                let lo = items[0].try_as_f64();
                let hi = items[1].try_as_f64();
                Some((lo, hi))
            }
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------
// Feature output
// ---------------------------------------------------------------------------

/// Strips trailing self-join instance suffix (`_2`, `_3`, ...) from a table alias before `.`
/// only when `base` is present in `known_tables`, preserving table names that genuinely end
/// in digits (e.g. `sales_2024.k` and `sales_2025.k` stay distinct when `sales` is absent).
pub fn strip_col_instance_digits_with_tables(col: &str, known_tables: &HashSet<String>) -> String {
    let col = col.trim();
    if let Some((alias, col_name)) = col.rsplit_once('.') {
        if let Some((prefix, suffix)) = alias.rsplit_once('_')
            && !prefix.is_empty()
            && !suffix.is_empty()
            && suffix.bytes().all(|b| b.is_ascii_digit())
            && known_tables.contains(prefix)
        {
            return format!("{prefix}.{col_name}");
        }
        format!("{alias}.{col_name}")
    } else {
        col.to_string()
    }
}

/// Strips trailing self-join instance suffixes on each side of a join equality only when
/// the unsuffixed base table exists in `known_tables`.
pub fn strip_join_instance_digits_with_tables(
    join: &str,
    known_tables: &HashSet<String>,
) -> String {
    join.split('=')
        .map(|s| strip_col_instance_digits_with_tables(s, known_tables))
        .collect::<Vec<_>>()
        .join("=")
}

/// Strips trailing instance digits only from the table alias before `.` on a column reference,
/// preserving digits in column names (e.g. `t_2.k1` -> `t.k1`, `t1.k2` -> `t.k2`, `t.k1` -> `t.k1`).
pub fn strip_col_instance_digits(col: &str) -> String {
    let col = col.trim();
    if let Some((alias, col_name)) = col.rsplit_once('.') {
        let norm_alias = if let Some((prefix, suffix)) = alias.rsplit_once('_')
            && !prefix.is_empty()
            && !suffix.is_empty()
            && suffix.bytes().all(|b| b.is_ascii_digit())
        {
            prefix
        } else {
            let trimmed = alias.trim_end_matches(|c: char| c.is_ascii_digit());
            if trimmed.is_empty() { alias } else { trimmed }
        };
        format!("{norm_alias}.{col_name}")
    } else {
        col.to_string()
    }
}

/// Strips trailing instance digits only from the table alias before `.` on each side of a
/// join equality, preserving digits in column names (e.g. `t_2.k1 = u_3.k2` -> `t.k1=u.k2`).
pub fn strip_join_instance_digits(join: &str) -> String {
    join.split('=')
        .map(strip_col_instance_digits)
        .collect::<Vec<_>>()
        .join("=")
}

/// The feature dict returned for a subplan, mirroring Python's `featdict`.
#[derive(Debug, Clone)]
pub struct FeatureDict {
    pub table: Vec<Vec<f32>>,
    pub join: Vec<Vec<f32>>,
    pub pred: Vec<Vec<f32>>,
    pub flow: Vec<Vec<f32>>,
    pub has_unseen: bool,
    pub unseen_tables: u64,
    pub unseen_joins: u64,
    pub unseen_predicates: u64,
}

// ---------------------------------------------------------------------------
// Y-normalisation mode
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum YNormalization {
    Log,
    Minmax,
    Whitening,
    LogWhitening,
    Selectivity,
    SelectivityLog,
    LogSelectivity,
}

impl YNormalization {
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(s: &str) -> Self {
        match s {
            "logwhitening" => Self::LogWhitening,
            "whitening" => Self::Whitening,
            "log" => Self::Log,
            "minmax" => Self::Minmax,
            "selectivity" => Self::Selectivity,
            "selectivity-log" => Self::SelectivityLog,
            "log-selectivity" => Self::LogSelectivity,
            _ => Self::Log,
        }
    }
}

// ---------------------------------------------------------------------------
// Featurizer configuration
// ---------------------------------------------------------------------------

/// Builder / configuration struct – mirrors the kwargs in `setup()`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FeaturizerConfig {
    pub db_name: String,
    pub ynormalization: YNormalization,
    pub clamp_timeouts: bool,
    pub max_discrete_featurizing_buckets: usize,
    pub max_like_featurizing_buckets: usize,
    pub feat_separate_alias: bool,
    pub feat_onlyseen_preds: bool,
    pub like_char_features: bool,
    pub table_features: bool,
    pub pred_features: bool,
    pub join_features: bool,
    pub num_tables_feature: bool,
    pub join_bitmap: bool,
    pub sample_bitmap: bool,
    pub sample_bitmap_num: usize,
    pub sample_bitmap_buckets: usize,
    pub bitmap_onehotmask: bool,
}

impl Default for FeaturizerConfig {
    fn default() -> Self {
        Self {
            db_name: "imdb".into(),
            ynormalization: YNormalization::Log,
            clamp_timeouts: true,
            max_discrete_featurizing_buckets: 10,
            max_like_featurizing_buckets: 10,
            feat_separate_alias: false,
            feat_onlyseen_preds: true,
            like_char_features: false,
            table_features: true,
            pred_features: true,
            join_features: true,
            num_tables_feature: false,
            join_bitmap: false,
            sample_bitmap: false,
            sample_bitmap_num: 16,
            sample_bitmap_buckets: 16,
            bitmap_onehotmask: false,
        }
    }
}

// ---------------------------------------------------------------------------
// Featurizer – learned statistics
// ---------------------------------------------------------------------------

/// The main featurizer, holding all learned statistics and index mappings.
#[derive(Debug, Clone)]
pub struct Featurizer {
    // config
    pub cfg: FeaturizerConfig,

    // in-memory CSV samples
    pub sample_context: Option<std::sync::Arc<crate::sample_evaluator::SampleContext>>,

    // column stats
    pub column_stats: HashMap<String, ColumnStat>,

    // workload-level sets
    pub tables: HashSet<String>,
    pub joins: HashSet<String>,
    pub aliases: HashMap<String, String>,
    pub cmp_ops: HashSet<String>,
    pub seen_preds: HashMap<String, HashSet<String>>,
    pub seen_like_preds: HashMap<String, HashSet<String>>,
    pub seen_tabs: HashSet<String>,
    pub seen_joins: HashSet<String>,

    // feature dimension metadata
    pub max_tables: usize,
    pub max_joins: usize,
    pub max_preds: usize,
    pub max_pred_vals: usize,
    pub table_features_len: usize,
    pub join_features_len: usize,
    pub max_pred_len: usize,
    pub continuous_feature_size: usize,

    // experience tracking
    pub check_experience: bool,

    // index maps
    pub table_featurizer: HashMap<String, usize>,
    pub join_featurizer: HashMap<String, usize>,
    pub cmp_ops_onehot: HashMap<String, usize>,
    pub columns_onehot_idx: HashMap<String, usize>,
    pub real_join_col_mapping: HashMap<String, usize>,
    pub join_col_map: HashMap<String, String>,

    // featurizer_type_idxs: name -> (start, len)
    pub featurizer_type_idxs: HashMap<String, (usize, usize)>,

    // y stats
    pub max_val: f64,
    pub min_val: f64,
    pub meany: f64,
    pub stdy: f64,

    pub templates: Vec<String>,
}

impl Featurizer {
    /// Create a new, empty featurizer with the given config.
    ///
    /// When `cfg.sample_bitmap` or `cfg.join_bitmap` is enabled, attempts to load CSV
    /// samples from the configured startup directories. Prefer
    /// [`Self::new_with_sample_context`] when supplying samples in memory or avoiding disk I/O.
    pub fn new(cfg: FeaturizerConfig) -> Self {
        let sample_context = if cfg.sample_bitmap || cfg.join_bitmap {
            match crate::sample_evaluator::find_and_load_samples() {
                Ok(ctx) => Some(std::sync::Arc::new(ctx)),
                Err(e) => {
                    if is_lce_verbose() {
                        eprintln!("[LCE] Warning: Failed to load CSV samples: {:?}", e);
                    }
                    None
                }
            }
        } else {
            None
        };
        Self::new_with_sample_context(cfg, sample_context)
    }

    /// Create a new, empty featurizer with an explicit optional `SampleContext`
    /// without probing the filesystem.
    pub fn new_with_sample_context(
        cfg: FeaturizerConfig,
        sample_context: Option<std::sync::Arc<crate::sample_evaluator::SampleContext>>,
    ) -> Self {
        Self {
            cfg,
            sample_context,
            column_stats: HashMap::new(),
            tables: HashSet::new(),
            joins: HashSet::new(),
            aliases: HashMap::new(),
            cmp_ops: HashSet::new(),
            seen_preds: HashMap::new(),
            seen_like_preds: HashMap::new(),
            seen_tabs: HashSet::new(),
            seen_joins: HashSet::new(),
            check_experience: false,
            max_tables: 0,
            max_joins: 0,
            max_preds: 0,
            max_pred_vals: 0,
            table_features_len: 0,
            join_features_len: 0,
            max_pred_len: 0,
            continuous_feature_size: 2,
            table_featurizer: HashMap::new(),
            join_featurizer: HashMap::new(),
            cmp_ops_onehot: HashMap::new(),
            columns_onehot_idx: HashMap::new(),
            real_join_col_mapping: HashMap::new(),
            join_col_map: HashMap::new(),
            featurizer_type_idxs: HashMap::new(),
            max_val: 1.0,
            min_val: 0.0,
            meany: 0.0,
            stdy: 1.0,
            templates: Vec::new(),
        }
    }

    // -----------------------------------------------------------------------
    // Normalisation helpers
    // -----------------------------------------------------------------------

    pub fn normalize_val(&self, val: f64, total: Option<f64>) -> f64 {
        let val = if !val.is_finite() || val <= 0.0 {
            1.0
        } else {
            val
        };
        let safe_stdy = if self.stdy.is_finite() && self.stdy.abs() > 1e-12 {
            self.stdy
        } else {
            1.0
        };
        match &self.cfg.ynormalization {
            YNormalization::LogWhitening => (val.ln() - self.meany) / safe_stdy,
            YNormalization::Whitening => (val - self.meany) / safe_stdy,
            YNormalization::Log => {
                if self.max_val > self.min_val {
                    (val.ln() - self.min_val) / (self.max_val - self.min_val)
                } else {
                    0.0
                }
            }
            YNormalization::Minmax => {
                if self.max_val > self.min_val {
                    (val - self.min_val) / (self.max_val - self.min_val)
                } else {
                    0.0
                }
            }
            YNormalization::Selectivity => {
                let total = total.unwrap_or(1.0).max(1e-12);
                let sel = val / total;
                if self.max_val > self.min_val {
                    (sel - self.min_val) / (self.max_val - self.min_val)
                } else {
                    0.0
                }
            }
            YNormalization::SelectivityLog => {
                let total = total.unwrap_or(1.0).max(1e-12);
                let sel = (val / total).max(1e-12);
                sel.ln()
            }
            YNormalization::LogSelectivity => {
                let total = total.unwrap_or(2.0).max(2.0);
                val.ln() / total.ln()
            }
        }
    }

    pub fn unnormalize(&self, y: f64, total: Option<f64>) -> f64 {
        let y = if y.is_finite() { y } else { 0.0 };
        match &self.cfg.ynormalization {
            YNormalization::LogWhitening => ((y * self.stdy) + self.meany).clamp(-20.0, 30.0).exp(),
            YNormalization::Whitening => {
                let v = (y * self.stdy) + self.meany;
                if !v.is_finite() || v <= 0.0 { 1.0 } else { v }
            }
            YNormalization::Log => {
                let y_clamped = y.clamp(0.0, 1.0);
                ((y_clamped * (self.max_val - self.min_val)) + self.min_val)
                    .clamp(-20.0, 30.0)
                    .exp()
            }
            YNormalization::Minmax => {
                (y.clamp(0.0, 1.0) * (self.max_val - self.min_val)) + self.min_val
            }
            YNormalization::Selectivity => {
                let total = total.unwrap_or(1.0).max(1e-12);
                let sel = (y.clamp(0.0, 1.0) * (self.max_val - self.min_val)) + self.min_val;
                (sel * total).max(1.0)
            }
            YNormalization::SelectivityLog => {
                let total = total.unwrap_or(1.0).max(1e-12);
                (y.clamp(-30.0, 30.0).exp() * total).max(1.0)
            }
            YNormalization::LogSelectivity => {
                let total = total.unwrap_or(2.0).max(2.0);
                (y.clamp(0.0, 1.5) * total.ln()).clamp(-20.0, 30.0).exp()
            }
        }
    }

    // -----------------------------------------------------------------------
    // join_str helpers
    // -----------------------------------------------------------------------

    /// Translate an alias-based join string like "t.id=ci.movie_id" to the
    /// real table join string "title.id=cast_info.movie_id".
    pub fn join_str_to_real_join(&self, joinstr: &str) -> String {
        let mut parts: Vec<String> = joinstr
            .split('=')
            .map(|jt| {
                let jt = jt.replace(' ', "");
                let (alias, col) = jt.rsplit_once('.').unwrap_or((jt.as_str(), ""));
                let real_table = self
                    .aliases
                    .get(alias)
                    .cloned()
                    .unwrap_or_else(|| crate::resolve_table_alias(alias).to_string());
                format!("{}.{}", real_table, col)
            })
            .collect();
        parts.sort();
        parts.join("=")
    }

    // -----------------------------------------------------------------------
    // init_feature_mapping
    // -----------------------------------------------------------------------

    pub fn init_feature_mapping(&mut self) {
        // Table featurizer
        let mut sorted_tables: Vec<String> = self.tables.iter().cloned().collect();
        sorted_tables.sort();
        self.table_featurizer = sorted_tables
            .iter()
            .enumerate()
            .map(|(i, t)| (t.clone(), i))
            .collect();

        // Table features length
        if self.cfg.sample_bitmap {
            self.table_features_len = sorted_tables.len() + self.cfg.sample_bitmap_num;
        } else {
            self.table_features_len = sorted_tables.len().max(2);
        }

        // Join featurizer
        let mut sorted_joins: Vec<String> = self.joins.iter().cloned().collect();
        sorted_joins.sort();
        self.join_featurizer = sorted_joins
            .iter()
            .enumerate()
            .map(|(i, j)| (j.clone(), i))
            .collect();

        self.featurizer_type_idxs
            .insert("join_onehot".to_string(), (0, sorted_joins.len()));

        // Real join column mapping (only needed when `join_bitmap` is enabled).
        // TODO: derive join-column equivalence classes from catalog constraints instead of
        // falling back to offline JOB/TPC-H benchmark join maps.
        if self.cfg.join_bitmap && self.join_col_map.is_empty() {
            self.join_col_map = if self.cfg.db_name.contains("tpch") {
                crate::constants::build_join_map_tpch()
            } else {
                crate::constants::build_join_map_imdb()
            };
        }
        let real_join_cols: BTreeSet<String> = self
            .join_col_map
            .values()
            .map(|v| strip_digits(v))
            .collect();
        self.real_join_col_mapping = real_join_cols
            .iter()
            .enumerate()
            .map(|(i, rc)| (rc.clone(), i))
            .collect();

        if self.cfg.join_bitmap {
            if self.max_tables == 0 {
                self.max_tables = sorted_tables.len().max(10);
            }
            self.join_features_len = self.max_tables
                + self.table_featurizer.len()
                + self.real_join_col_mapping.len()
                + self.cfg.sample_bitmap_buckets;
        } else {
            self.join_features_len = sorted_joins.len().max(2);
        }

        // Column one-hot index mapping
        let mut all_cols: Vec<String> = self.column_stats.keys().cloned().collect();
        all_cols.sort();

        let mut real_col_idxs: HashMap<String, usize> = HashMap::new();
        let mut ridx = 0usize;
        for col_name in &all_cols {
            let Some((col_alias, bare_col)) = col_name.rsplit_once('.') else {
                continue;
            };
            if !self.aliases.contains_key(col_alias) {
                continue;
            }
            let real_col = format!("{}.{}", self.aliases[col_alias], bare_col);
            let idx = if let Some(&existing) = real_col_idxs.get(&real_col) {
                existing
            } else {
                let new_idx = ridx;
                real_col_idxs.insert(real_col, new_idx);
                ridx += 1;
                new_idx
            };
            self.columns_onehot_idx.insert(col_name.clone(), idx);
        }

        // cmp_ops_onehot
        let mut sorted_ops: Vec<String> = self.cmp_ops.iter().cloned().collect();
        sorted_ops.sort();
        self.cmp_ops_onehot = sorted_ops
            .iter()
            .enumerate()
            .map(|(i, op)| (op.clone(), i))
            .collect();

        // Pred feature vector layout
        let num_cmp_ops = self.cmp_ops.len();
        let num_cols = self.column_stats.len();
        let discrete_buckets = self.cfg.max_discrete_featurizing_buckets;
        let like_buckets =
            self.cfg.max_like_featurizing_buckets + if self.cfg.like_char_features { 2 } else { 0 };

        let mut pred_len = 0usize;
        self.featurizer_type_idxs
            .insert("cmp_op".to_string(), (pred_len, num_cmp_ops));
        pred_len += num_cmp_ops;

        self.featurizer_type_idxs
            .insert("col_onehot".to_string(), (pred_len, num_cols));
        pred_len += num_cols;

        if self.cfg.num_tables_feature {
            self.featurizer_type_idxs
                .insert("num_tables".to_string(), (pred_len, 1));
            pred_len += 1;
        }

        self.featurizer_type_idxs.insert(
            "constant_continuous".to_string(),
            (pred_len, self.continuous_feature_size),
        );
        pred_len += self.continuous_feature_size;

        self.featurizer_type_idxs
            .insert("constant_like".to_string(), (pred_len, like_buckets));
        pred_len += like_buckets;

        self.featurizer_type_idxs.insert(
            "constant_discrete".to_string(),
            (pred_len, discrete_buckets),
        );
        pred_len += discrete_buckets;

        self.max_pred_len = pred_len;
    }

    // -----------------------------------------------------------------------
    // update_column_stats
    // -----------------------------------------------------------------------

    /// Build column stats from raw column/value pairs observed in training queries.
    /// Call this before `init_feature_mapping`.
    pub fn observe_column_value(&mut self, col_raw: &str, val_str: &str) {
        let col = if !self.cfg.feat_separate_alias && !self.cfg.db_name.contains("synth") {
            strip_col_instance_digits(col_raw)
        } else {
            col_raw.to_string()
        };

        let entry = self
            .column_stats
            .entry(col.clone())
            .or_insert_with(|| ColumnStat {
                min_value: f64::INFINITY,
                max_value: f64::NEG_INFINITY,
                num_values: 0,
                continuous: false,
            });

        entry.num_values += 1;
        if let Ok(fv) = val_str.parse::<f64>() {
            if fv < entry.min_value {
                entry.min_value = fv;
            }
            if fv > entry.max_value {
                entry.max_value = fv;
            }
        }
    }

    /// Finalise column stats: set `continuous` flag and clamp infinities.
    pub fn finalise_column_stats(&mut self) {
        for (col, stat) in self.column_stats.iter_mut() {
            let valid_range =
                stat.min_value != f64::INFINITY && stat.max_value != f64::NEG_INFINITY;
            if valid_range && !is_id_like_column(col) {
                stat.continuous = true;
            } else {
                stat.continuous = false;
                stat.min_value = 0.0;
                stat.max_value = 0.0;
            }
        }
    }

    /// Resolve a raw predicate column name (e.g. `title.production_year` or `t1.production_year`)
    /// to the canonical key present in `self.column_stats`, if available.
    pub fn resolve_pred_col(&self, raw_col: &str) -> String {
        let col = if !self.cfg.feat_separate_alias && !self.cfg.db_name.contains("synth") {
            strip_col_instance_digits_with_tables(raw_col, &self.tables)
        } else {
            raw_col.to_string()
        };

        if self.column_stats.contains_key(&col) {
            return col;
        }

        if let Some((raw_prefix, raw_col_name)) = raw_col.rsplit_once('.') {
            let resolved_raw = self
                .aliases
                .get(raw_prefix)
                .map(String::as_str)
                .unwrap_or_else(|| crate::resolve_table_alias(raw_prefix));
            let candidate = format!("{resolved_raw}.{raw_col_name}");
            if self.column_stats.contains_key(&candidate) {
                return candidate;
            }
        }

        if let Some((prefix, col_name)) = col.rsplit_once('.') {
            // Forward lookup: alias -> real table name (e.g., t -> title)
            if let Some(real_table) = self.aliases.get(prefix) {
                let candidate = format!("{}.{}", real_table, col_name);
                if self.column_stats.contains_key(&candidate) {
                    return candidate;
                }
            }

            // Reverse lookup: real table name -> canonical alias (e.g., title -> t)
            let mut best_match: Option<String> = None;
            for (alias, real_table) in &self.aliases {
                if real_table == prefix {
                    let norm_alias =
                        if !self.cfg.feat_separate_alias && !self.cfg.db_name.contains("synth") {
                            strip_digits(alias)
                        } else {
                            alias.clone()
                        };
                    let candidate = format!("{}.{}", norm_alias, col_name);
                    if self.column_stats.contains_key(&candidate)
                        && best_match
                            .as_ref()
                            .is_none_or(|prev| (candidate.len(), &candidate) < (prev.len(), prev))
                    {
                        best_match = Some(candidate);
                    }
                }
            }
            if let Some(matched) = best_match {
                return matched;
            }
        }

        col
    }

    /// Record newly observed executed tables and joins to track experience for cold-start fallback.
    pub fn record_experienced_features(&mut self, tables: &[String], joins: &[String]) -> bool {
        self.record_experienced_subplan(tables, joins, &[])
    }

    /// Record newly observed executed tables, joins, and predicates to track online experience.
    pub fn record_experienced_subplan(
        &mut self,
        tables: &[String],
        joins: &[String],
        predicates: &[Predicate],
    ) -> bool {
        let mut added = false;
        for t in tables {
            let real_t = self
                .aliases
                .get(t.as_str())
                .cloned()
                .unwrap_or_else(|| t.clone());
            if self.seen_tabs.insert(real_t) {
                added = true;
            }
        }
        for j in joins {
            let real_j = self.join_str_to_real_join(j);
            let key_join = if !self.cfg.feat_separate_alias {
                let norm_join = strip_join_instance_digits_with_tables(&real_j, &self.tables);
                let mut keys: Vec<&str> = norm_join.split('=').collect();
                keys.sort();
                keys.join(",")
            } else {
                let mut keys: Vec<&str> = real_j.split('=').collect();
                keys.sort();
                keys.join(",")
            };
            if self.seen_joins.insert(key_join) {
                added = true;
            }
            if self.seen_joins.insert(real_j) {
                added = true;
            }
        }
        for p in predicates {
            let col = self.resolve_pred_col(&p.column);
            let seen = self.seen_preds.entry(col.clone()).or_default();
            for v in p.value.flatten() {
                if seen.insert(v) {
                    added = true;
                }
            }
            if normalize_cmp_op(&p.operator).contains("like") {
                let like = self.seen_like_preds.entry(col).or_default();
                if let Some(v) = p.value.flatten().into_iter().next()
                    && like.insert(v)
                {
                    added = true;
                }
            }
        }
        added
    }

    // -----------------------------------------------------------------------
    // Feature-vector helpers
    // -----------------------------------------------------------------------

    fn update_set_column_features(&self, col: &str, pfeats: &mut [f32]) {
        if let Some(&(feat_start, _)) = self.featurizer_type_idxs.get("col_onehot")
            && let Some(&cidx) = self.columns_onehot_idx.get(col)
        {
            pfeats[feat_start + cidx] = 1.0;
        }
    }

    fn handle_continuous_feature(
        &self,
        pfeats: &mut [f32],
        pred_idx_start: usize,
        col: &str,
        val: &PredicateValue,
    ) {
        let col_info = match self.column_stats.get(col) {
            Some(c) => c,
            None => return,
        };
        let min_val = col_info.min_value;
        let max_val = col_info.max_value;

        // synth: single value
        if self.cfg.db_name.contains("synth") {
            let scalars = val.flatten();
            let v = scalars
                .first()
                .and_then(|s| s.parse::<f64>().ok())
                .unwrap_or(min_val);
            let norm = if max_val > min_val {
                ((v - min_val) / (max_val - min_val)).clamp(0.0, 1.0)
            } else {
                0.0
            };
            pfeats[pred_idx_start] = norm as f32;
            return;
        }

        // General: expects [lo, hi] or scalar
        let vals: Vec<Option<f64>> = match val {
            PredicateValue::List(items) if items.len() >= 2 => {
                vec![items[0].try_as_f64(), items[1].try_as_f64()]
            }
            other => {
                let v = other.try_as_f64();
                vec![None, v]
            }
        };

        for (vi, v_opt) in vals.iter().enumerate() {
            let v = match v_opt {
                Some(v) => *v,
                None => {
                    if vi == 0 {
                        min_val
                    } else {
                        max_val
                    }
                }
            };
            let norm = if max_val > min_val {
                ((v - min_val) / (max_val - min_val)).clamp(0.0, 1.0)
            } else {
                0.0
            };
            pfeats[pred_idx_start + vi] = norm as f32;
        }
    }

    fn handle_categorical_feature(
        &self,
        pfeats: &mut [f32],
        pred_idx_start: usize,
        col: &str,
        val: &PredicateValue,
    ) {
        let num_buckets = self.cfg.max_discrete_featurizing_buckets;

        if self.cfg.feat_onlyseen_preds && !self.seen_preds.contains_key(col) {
            return;
        }

        let flat = val.flatten();
        for v in &flat {
            if self.cfg.feat_onlyseen_preds
                && let Some(seen) = self.seen_preds.get(col)
                && !seen.contains(v.as_str())
            {
                continue;
            }
            let pred_idx = deterministic_hash(v) % num_buckets;
            pfeats[pred_idx_start + pred_idx] = 1.0;
        }
    }

    fn handle_ilike_feature(
        &self,
        pfeats: &mut [f32],
        pred_idx_start: usize,
        col: &str,
        val: &PredicateValue,
    ) {
        if self.cfg.feat_onlyseen_preds && !self.seen_like_preds.contains_key(col) {
            return;
        }
        let num_buckets = self.cfg.max_like_featurizing_buckets;
        let flat = val.flatten();
        let raw = flat.first().cloned().unwrap_or_default();
        let regex_val = raw.replace('%', "");

        let pred_idx = deterministic_hash(&regex_val) % num_buckets;
        pfeats[pred_idx_start + pred_idx] = 1.0;

        if self.cfg.like_char_features {
            let chars: Vec<char> = regex_val.chars().collect();
            for c in &chars {
                let idx = deterministic_hash(&c.to_string()) % num_buckets;
                pfeats[pred_idx_start + idx] = 1.0;
            }
            for i in 0..chars.len().saturating_sub(1) {
                let bigram = format!("{}{}", chars[i], chars[i + 1]);
                let idx = deterministic_hash(&bigram) % num_buckets;
                pfeats[pred_idx_start + idx] = 1.0;
            }
            for i in 0..chars.len().saturating_sub(2) {
                let trigram = format!("{}{}{}", chars[i], chars[i + 1], chars[i + 2]);
                let idx = deterministic_hash(&trigram) % num_buckets;
                pfeats[pred_idx_start + idx] = 1.0;
            }
            pfeats[pred_idx_start + num_buckets] = regex_val.len() as f32;
            if regex_val.chars().any(|c| c.is_ascii_digit()) {
                pfeats[pred_idx_start + num_buckets + 1] = 1.0;
            }
        }
    }

    fn handle_single_col(
        &self,
        col: &str,
        val: &PredicateValue,
        cmp_op: &str,
        continuous: bool,
        is_job_query: bool,
    ) -> Vec<Vec<f32>> {
        let mut pfeats = vec![0.0f32; self.max_pred_len];

        if self.cfg.feat_onlyseen_preds && !self.seen_preds.contains_key(col) {
            return vec![pfeats];
        }

        self.update_set_column_features(col, &mut pfeats);

        let norm_op = normalize_cmp_op(cmp_op);
        if let Some(&(cmp_start, _)) = self.featurizer_type_idxs.get("cmp_op")
            && let Some(&cmp_idx) = self
                .cmp_ops_onehot
                .get(cmp_op)
                .or_else(|| self.cmp_ops_onehot.get(norm_op))
        {
            pfeats[cmp_start + cmp_idx] = 1.0;
        }

        if continuous {
            if let Some(&(cstart, _)) = self.featurizer_type_idxs.get("constant_continuous") {
                self.handle_continuous_feature(&mut pfeats, cstart, col, val);
            }
        } else if norm_op.contains("like") {
            if !is_job_query
                && let Some(&(lstart, _)) = self.featurizer_type_idxs.get("constant_like")
            {
                self.handle_ilike_feature(&mut pfeats, lstart, col, val);
            }
        } else {
            if let Some(&(dstart, _)) = self.featurizer_type_idxs.get("constant_discrete") {
                self.handle_categorical_feature(&mut pfeats, dstart, col, val);
            }
        }

        vec![pfeats]
    }

    fn handle_join_features(&self, join_str: &str) -> Vec<f32> {
        let join_str = join_str.replace(' ', "");
        let mut jfeats = vec![0.0f32; self.join_features_len];

        let join_str2 = if !self.cfg.feat_separate_alias {
            strip_join_instance_digits_with_tables(&join_str, &self.tables)
        } else {
            join_str.clone()
        };

        let mut keys: Vec<&str> = join_str2.split('=').collect();
        keys.sort();
        let key = keys.join(",");

        if let Some(&idx) = self.join_featurizer.get(&key) {
            jfeats[idx] = 1.0;
        }
        jfeats
    }

    // -----------------------------------------------------------------------
    // Public API: get_features_from_json
    // -----------------------------------------------------------------------

    /// Featurize a query specified as tables / predicates / joins (JSON/Rust mode).
    /// This mirrors `get_features_from_json` from the Python class.
    pub fn get_features_from_json(
        &self,
        _query_name: Option<&str>,
        tables: &[String],
        predicates: &[Predicate],
        joins: &[String],
    ) -> FeatureDict {
        let mut table_feats: Vec<Vec<f32>> = Vec::new();
        let mut join_feats: Vec<Vec<f32>> = Vec::new();
        let mut pred_feats: Vec<Vec<f32>> = Vec::new();
        let mut unseen_tables: Vec<String> = Vec::new();
        let mut unseen_joins: Vec<String> = Vec::new();
        let mut unseen_cols: Vec<String> = Vec::new();
        let mut unseen_pred_vals: Vec<String> = Vec::new();

        // --- Load JSON Bitmaps if needed ---
        /* [DO NOT REMOVE, COMMENTED OUT FOR DYNAMIC BITMAP TIME MEASUREMENT WITHOUT MODEL COMPATIBILITY]
        let mut join_bitmaps_json: Option<HashMap<String, HashMap<String, Vec<usize>>>> = None;
        let mut sample_bitmaps_json: Option<HashMap<String, HashMap<String, Vec<usize>>>> = None;

        if let Some(qname) = query_name {
            if self.cfg.join_bitmap {
                let j_path = std::path::PathBuf::from(format!("../queries_json/allbitmaps/job/join_bitmap/{}.json", qname));
                if j_path.exists() {
                    if let Ok(file) = std::fs::File::open(&j_path) {
                        if let Ok(json_val) = serde_json::from_reader::<_, HashMap<String, HashMap<String, Vec<usize>>>>(file) {
                            let mut parsed = HashMap::new();
                            for (k, v) in json_val {
                                let t_name = k.trim_matches(|c| c == '(' || c == ')' || c == '\'' || c == ',' || c == ' ');
                                parsed.insert(t_name.to_string(), v);
                            }
                            join_bitmaps_json = Some(parsed);
                        }
                    }
                }
            }
            if self.cfg.sample_bitmap {
                let s_path = std::path::PathBuf::from(format!("../queries_json/allbitmaps/job/sample_bitmap/{}.json", qname));
                if s_path.exists() {
                    if let Ok(file) = std::fs::File::open(&s_path) {
                        if let Ok(json_val) = serde_json::from_reader::<_, HashMap<String, HashMap<String, Vec<usize>>>>(file) {
                            let mut parsed = HashMap::new();
                            for (k, v) in json_val {
                                let t_name = k.trim_matches(|c| c == '(' || c == ')' || c == '\'' || c == ',' || c == ' ');
                                parsed.insert(t_name.to_string(), v);
                            }
                            sample_bitmaps_json = Some(parsed);
                        }
                    }
                }
            }
        }
        */

        // --- Dynamic In-Memory Bitmap Calculation & Measurement ---
        let table_alias_set: HashSet<&str> = tables.iter().map(|s| s.as_str()).collect();
        let filter_preds_for_table = |target: &str, real_t: &str| -> Vec<Predicate> {
            let mut out = Vec::new();
            for p in predicates {
                let owner_opt = if p.operator.eq_ignore_ascii_case("or") {
                    Some(p.column.as_str())
                } else {
                    p.column.rsplit_once('.').map(|(tbl, _)| tbl)
                };
                if let Some(owner) = owner_opt {
                    if owner == target {
                        out.push(p.clone());
                    } else if !table_alias_set.contains(owner) {
                        let pred_real = self
                            .aliases
                            .get(owner)
                            .map(String::as_str)
                            .unwrap_or_else(|| crate::resolve_table_alias(owner));
                        if pred_real == real_t {
                            out.push(p.clone());
                        }
                    }
                } else if tables.len() == 1 {
                    out.push(p.clone());
                }
            }
            out
        };

        let mut sample_bitmaps: HashMap<String, Vec<f32>> = HashMap::new();
        if self.cfg.sample_bitmap
            && let Some(ctx) = &self.sample_context
        {
            let start_time = std::time::Instant::now();
            for t in tables {
                let real_t = self
                    .aliases
                    .get(t.as_str())
                    .map(String::as_str)
                    .unwrap_or_else(|| crate::resolve_table_alias(t.as_str()))
                    .to_string();
                let t_preds = filter_preds_for_table(t, &real_t);
                if let Some(sample) = ctx.samples.get(&real_t) {
                    let bm = sample.evaluate_strided_bitmap(&t_preds, self.cfg.sample_bitmap_num);
                    sample_bitmaps.insert(t.clone(), bm);
                }
            }
            let _duration = start_time.elapsed();
        }

        // --- Table features ---
        if self.cfg.table_features {
            for t in tables {
                let real_t = self
                    .aliases
                    .get(t.as_str())
                    .map(String::as_str)
                    .unwrap_or_else(|| crate::resolve_table_alias(t.as_str()))
                    .to_string();
                let mut tfeats = vec![0.0f32; self.table_features_len];
                if let Some(&idx) = self.table_featurizer.get(&real_t) {
                    tfeats[idx] = 1.0;

                    if self.cfg.sample_bitmap {
                        let startidx = self.table_featurizer.len();
                        if let Some(bm) = sample_bitmaps.get(t.as_str()) {
                            let n = bm.len().min(tfeats.len().saturating_sub(startidx));
                            tfeats[startidx..startidx + n].copy_from_slice(&bm[..n]);
                        }
                    }

                    let check_exp = self.check_experience || fallback_unseen_override();
                    if check_exp && !self.seen_tabs.contains(&real_t) {
                        unseen_tables.push(real_t.clone());
                    }
                } else {
                    unseen_tables.push(real_t.clone());
                }
                table_feats.push(tfeats);
            }
            if table_feats.is_empty() {
                table_feats.push(vec![0.0f32; self.table_features_len]);
            }
        }

        // --- Join features ---
        if self.cfg.join_features {
            if !self.cfg.join_bitmap {
                for j in joins {
                    let real_j = self.join_str_to_real_join(j);
                    let key_join = if !self.cfg.feat_separate_alias {
                        let norm_join =
                            strip_join_instance_digits_with_tables(&real_j, &self.tables);
                        let mut keys: Vec<&str> = norm_join.split('=').collect();
                        keys.sort();
                        keys.join(",")
                    } else {
                        let mut keys: Vec<&str> = real_j.split('=').collect();
                        keys.sort();
                        keys.join(",")
                    };
                    if !self.join_featurizer.contains_key(&key_join) {
                        unseen_joins.push(real_j.clone());
                    } else {
                        let check_exp = self.check_experience || fallback_unseen_override();
                        if check_exp
                            && !self.seen_joins.contains(&key_join)
                            && !self.seen_joins.contains(&real_j)
                        {
                            unseen_joins.push(real_j.clone());
                        }
                    }
                    join_feats.push(self.handle_join_features(&real_j));
                }
            } else {
                let mut real_join_tabs: HashMap<String, Vec<String>> = HashMap::new();
                let mut real_join_cols: HashMap<String, Vec<HashSet<usize>>> = HashMap::new();

                let alias_to_real: HashMap<String, String> = tables
                    .iter()
                    .map(|alias| {
                        (
                            alias.clone(),
                            self.aliases
                                .get(alias.as_str())
                                .map(String::as_str)
                                .unwrap_or_else(|| crate::resolve_table_alias(alias.as_str()))
                                .to_string(),
                        )
                    })
                    .collect();

                let mut table_preds: HashMap<String, Vec<Predicate>> = HashMap::new();
                for t in tables {
                    let real_t = alias_to_real
                        .get(t.as_str())
                        .map(String::as_str)
                        .unwrap_or(t.as_str());
                    table_preds.insert(t.clone(), filter_preds_for_table(t, real_t));
                }

                let mut join_key_cache: HashMap<(String, String), HashSet<usize>> = HashMap::new();
                let mut seen_alias_join_keys: HashSet<(String, String)> = HashSet::new();
                for join_str in joins {
                    for raw_side in join_str.split('=') {
                        let raw_side = raw_side.trim().trim_matches('"');
                        let Some((raw_alias, col_name)) = raw_side.rsplit_once('.') else {
                            continue;
                        };
                        let raw_alias = raw_alias.trim();
                        let col_name = col_name.trim().to_string();
                        let table_name = alias_to_real
                            .get(raw_alias)
                            .cloned()
                            .or_else(|| self.aliases.get(raw_alias).cloned())
                            .or_else(|| self.aliases.get(&strip_digits(raw_alias)).cloned())
                            .unwrap_or_else(|| strip_digits(raw_alias));

                        let real_col = format!("{}.{}", table_name, col_name);
                        let Some(real_join_key) = self.join_col_map.get(&real_col).cloned() else {
                            continue;
                        };

                        let curalias = if alias_to_real.contains_key(raw_alias) {
                            Some(raw_alias.to_string())
                        } else {
                            alias_to_real
                                .iter()
                                .find(|(_, real_name)| *real_name == &table_name)
                                .map(|(alias, _)| alias.clone())
                        };

                        if let Some(alias) = curalias {
                            if !seen_alias_join_keys
                                .insert((raw_alias.to_string(), real_join_key.clone()))
                            {
                                continue;
                            }
                            real_join_tabs
                                .entry(real_join_key.clone())
                                .or_default()
                                .push(table_name.clone());

                            let alias_preds: Vec<Predicate> = if raw_alias != alias {
                                filter_preds_for_table(raw_alias, &table_name)
                            } else {
                                Vec::new()
                            };
                            let empty_preds = Vec::new();
                            let t_preds = if !alias_preds.is_empty() {
                                &alias_preds
                            } else {
                                table_preds
                                    .get(&alias)
                                    .or_else(|| table_preds.get(&table_name))
                                    .unwrap_or(&empty_preds)
                            };
                            if let Some(ctx) = &self.sample_context {
                                let bitmap_set = join_key_cache
                                    .entry((raw_alias.to_string(), col_name.clone()))
                                    .or_insert_with(|| {
                                        ctx.evaluate_join_keys(&table_name, t_preds, &col_name)
                                    })
                                    .clone();
                                real_join_cols
                                    .entry(real_join_key)
                                    .or_default()
                                    .push(bitmap_set);
                            }
                        }
                    }
                }

                let mut sorted_keys: Vec<String> = real_join_cols.keys().cloned().collect();
                sorted_keys.sort();

                for rc in sorted_keys {
                    let bitmap_sets = real_join_cols.remove(&rc).unwrap_or_default();
                    let mut features = vec![0.0f32; self.join_features_len];
                    let alltabs = real_join_tabs.get(&rc).cloned().unwrap_or_default();

                    let mut cur_idx = 0;
                    if !alltabs.is_empty() {
                        let nt_idx = (alltabs.len() - 1).min(self.max_tables.saturating_sub(1));
                        if cur_idx + nt_idx < features.len() {
                            features[cur_idx + nt_idx] = 1.0;
                        }
                    }
                    cur_idx += self.max_tables;

                    for table in &alltabs {
                        if let Some(&idx) = self.table_featurizer.get(table)
                            && cur_idx + idx < features.len()
                        {
                            features[cur_idx + idx] = 1.0;
                        }
                    }
                    cur_idx += self.table_featurizer.len();

                    let rc_orig = strip_digits(&rc);
                    if let Some(&jcol_idx) = self.real_join_col_mapping.get(&rc_orig)
                        && cur_idx + jcol_idx < features.len()
                    {
                        features[cur_idx + jcol_idx] = 1.0;
                    }
                    cur_idx += self.real_join_col_mapping.len();

                    if !bitmap_sets.is_empty() {
                        let mut iter = bitmap_sets.into_iter();
                        let mut intersection = iter.next().unwrap();
                        for set in iter {
                            intersection.retain(|e| set.contains(e));
                        }
                        for val in intersection {
                            let bitmapidx = val % self.cfg.sample_bitmap_buckets;
                            if cur_idx + bitmapidx < features.len() {
                                features[cur_idx + bitmapidx] = 1.0;
                            }
                        }
                    }
                    join_feats.push(features);
                }
            }

            if join_feats.is_empty() {
                join_feats.push(vec![0.0f32; self.join_features_len]);
            }
        }

        // --- Predicate features ---
        if self.cfg.pred_features {
            for p in predicates {
                let col = self.resolve_pred_col(&p.column);

                if !self.column_stats.contains_key(&col) {
                    unseen_cols.push(col);
                    continue;
                }

                let norm_op = normalize_cmp_op(&p.operator);
                if self.cfg.feat_onlyseen_preds {
                    if norm_op.contains("like") {
                        if !self.seen_like_preds.contains_key(&col) {
                            unseen_pred_vals.push(format!("{} (like)", p.column));
                        }
                    } else {
                        if let Some(seen) = self.seen_preds.get(&col) {
                            for v in p.value.flatten() {
                                if !seen.contains(v.as_str()) {
                                    unseen_pred_vals.push(format!("{}={}", p.column, v));
                                    break;
                                }
                            }
                        } else {
                            unseen_pred_vals.push(format!("{} (no-seen-preds)", p.column));
                        }
                    }
                }

                let stat = &self.column_stats[&col];
                let continuous = stat.continuous;

                // Wrap scalar values using directional bounds for >, <, = so range inequalities
                // produce distinct [v, max], [min, v], and [v, v] intervals.
                let val = if continuous {
                    match &p.value {
                        PredicateValue::List(_) => p.value.clone(),
                        other => match norm_op {
                            "gt" | "gte" => PredicateValue::List(vec![
                                other.clone(),
                                PredicateValue::Float(stat.max_value),
                            ]),
                            "lt" | "lte" => PredicateValue::List(vec![
                                PredicateValue::Float(stat.min_value),
                                other.clone(),
                            ]),
                            _ => PredicateValue::List(vec![other.clone(), other.clone()]),
                        },
                    }
                } else {
                    match &p.value {
                        PredicateValue::List(_) => p.value.clone(),
                        other => PredicateValue::List(vec![other.clone()]),
                    }
                };

                let feats = self.handle_single_col(&col, &val, &p.operator, continuous, false);
                pred_feats.extend(feats);
            }
            if pred_feats.is_empty() {
                pred_feats.push(vec![0.0f32; self.max_pred_len]);
            }
        }

        if !unseen_tables.is_empty() {
            unseen_tables.sort();
            unseen_tables.dedup();
            if is_lce_verbose() {
                eprintln!("[MSCN] Unseen table features: {}", unseen_tables.join(", "));
            }
        }
        if !unseen_joins.is_empty() {
            unseen_joins.sort();
            unseen_joins.dedup();
            if is_lce_verbose() {
                eprintln!("[MSCN] Unseen join features: {}", unseen_joins.join(" | "));
            }
        }
        if !unseen_cols.is_empty() {
            unseen_cols.sort();
            unseen_cols.dedup();
            if is_lce_verbose() {
                eprintln!(
                    "[MSCN] Unseen predicate columns: {}",
                    unseen_cols.join(", ")
                );
            }
        }
        if !unseen_pred_vals.is_empty() {
            unseen_pred_vals.sort();
            unseen_pred_vals.dedup();
            if is_lce_verbose() {
                eprintln!(
                    "[MSCN] Unseen predicate values: {}",
                    unseen_pred_vals.join(" | ")
                );
            }
        }

        let unseen_table_count = unseen_tables.len() as u64;
        let unseen_join_count = unseen_joins.len() as u64;
        let unseen_pred_count = (unseen_cols.len() + unseen_pred_vals.len()) as u64;
        let has_unseen = unseen_table_count > 0 || unseen_join_count > 0 || unseen_pred_count > 0;

        FeatureDict {
            table: table_feats,
            join: join_feats,
            pred: pred_feats,
            flow: Vec::new(),
            has_unseen,
            unseen_tables: unseen_table_count,
            unseen_joins: unseen_join_count,
            unseen_predicates: unseen_pred_count,
        }
    }
}

// ---------------------------------------------------------------------------
// Serialization support for saved featurizer state
// ---------------------------------------------------------------------------

/// Serialisable snapshot of the featurizer (for saving/loading).
#[derive(Debug, Serialize, Deserialize)]
pub struct FeaturizerState {
    pub column_stats: HashMap<String, ColumnStat>,
    pub tables: Vec<String>,
    pub joins: Vec<String>,
    pub aliases: HashMap<String, String>,
    pub cmp_ops: Vec<String>,
    pub seen_preds: HashMap<String, Vec<String>>,
    pub seen_like_preds: HashMap<String, Vec<String>>,
    pub seen_tabs: Vec<String>,
    pub seen_joins: Vec<String>,
    pub max_tables: usize,
    pub max_joins: usize,
    pub max_preds: usize,
    pub max_pred_vals: usize,
    pub max_val: f64,
    pub min_val: f64,
    pub meany: f64,
    pub stdy: f64,
    pub templates: Vec<String>,
}

impl Featurizer {
    pub fn to_state(&self) -> FeaturizerState {
        FeaturizerState {
            column_stats: self.column_stats.clone(),
            tables: self.tables.iter().cloned().collect(),
            joins: self.joins.iter().cloned().collect(),
            aliases: self.aliases.clone(),
            cmp_ops: self.cmp_ops.iter().cloned().collect(),
            seen_preds: self
                .seen_preds
                .iter()
                .map(|(k, v)| (k.clone(), v.iter().cloned().collect()))
                .collect(),
            seen_like_preds: self
                .seen_like_preds
                .iter()
                .map(|(k, v)| (k.clone(), v.iter().cloned().collect()))
                .collect(),
            seen_tabs: self.seen_tabs.iter().cloned().collect(),
            seen_joins: self.seen_joins.iter().cloned().collect(),
            max_tables: self.max_tables,
            max_joins: self.max_joins,
            max_preds: self.max_preds,
            max_pred_vals: self.max_pred_vals,
            max_val: self.max_val,
            min_val: self.min_val,
            meany: self.meany,
            stdy: self.stdy,
            templates: self.templates.clone(),
        }
    }

    fn populate_from_state(f: &mut Self, state: FeaturizerState) {
        f.column_stats = state.column_stats;
        f.tables = state.tables.into_iter().collect();
        f.joins = state.joins.into_iter().collect();
        f.aliases = state.aliases;
        f.cmp_ops = state.cmp_ops.into_iter().collect();
        f.seen_preds = state
            .seen_preds
            .into_iter()
            .map(|(k, v)| (k, v.into_iter().collect()))
            .collect();
        f.seen_like_preds = state
            .seen_like_preds
            .into_iter()
            .map(|(k, v)| (k, v.into_iter().collect()))
            .collect();
        f.seen_tabs = state.seen_tabs.into_iter().collect();
        f.seen_joins = state.seen_joins.into_iter().collect();
        f.max_tables = state.max_tables;
        f.max_joins = state.max_joins;
        f.max_preds = state.max_preds;
        f.max_pred_vals = state.max_pred_vals;
        f.max_val = state.max_val;
        f.min_val = state.min_val;
        f.meany = state.meany;
        f.stdy = state.stdy;
        f.templates = state.templates;
    }

    /// Restore a featurizer from a saved state (must call `init_feature_mapping`
    /// afterwards with the correct workload/template_name values).
    pub fn from_state(state: FeaturizerState, cfg: FeaturizerConfig) -> Self {
        let mut f = Featurizer::new(cfg);
        Self::populate_from_state(&mut f, state);
        f
    }

    /// Restore a featurizer from a saved state with an explicit optional `SampleContext`
    /// without probing the filesystem.
    pub fn from_state_with_sample_context(
        state: FeaturizerState,
        cfg: FeaturizerConfig,
        sample_context: Option<std::sync::Arc<crate::sample_evaluator::SampleContext>>,
    ) -> Self {
        let mut f = Featurizer::new_with_sample_context(cfg, sample_context);
        Self::populate_from_state(&mut f, state);
        f
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sample_evaluator::{SampleContext, TableSample};

    #[test]
    fn test_join_bitmap_self_join_alias_disambiguation() {
        let cfg = FeaturizerConfig {
            join_bitmap: true,
            sample_bitmap_buckets: 16,
            ..Default::default()
        };

        let mut f = Featurizer::new(cfg);
        f.tables.insert("movie_companies".to_string());
        f.tables.insert("title".to_string());
        f.aliases
            .insert("mc1".to_string(), "movie_companies".to_string());
        f.aliases
            .insert("mc2".to_string(), "movie_companies".to_string());
        f.aliases.insert("t".to_string(), "title".to_string());
        f.join_col_map.insert(
            "movie_companies.movie_id".to_string(),
            "movie_id".to_string(),
        );
        f.max_tables = 3;
        f.max_joins = 2;
        f.max_preds = 2;
        f.init_feature_mapping();

        let mut cols = HashMap::new();
        cols.insert(
            "company_type_id".to_string(),
            vec![
                Some("1".to_string()),
                Some("2".to_string()),
                Some("1".to_string()),
            ],
        );
        cols.insert(
            "movie_id".to_string(),
            vec![
                Some("10".to_string()),
                Some("11".to_string()),
                Some("12".to_string()),
            ],
        );
        let mut id_cols = HashMap::new();
        id_cols.insert("movie_id".to_string(), vec![Some(10), Some(11), Some(12)]);
        let mc_sample = TableSample {
            name: "movie_companies".to_string(),
            num_rows: 3,
            columns: cols,
            id_columns: id_cols,
        };
        let mut samples = HashMap::new();
        samples.insert("movie_companies".to_string(), mc_sample);
        f.sample_context = Some(std::sync::Arc::new(SampleContext {
            samples,
            ..Default::default()
        }));

        // mc1 requires company_type_id = 1 (movie_ids {10, 12}),
        // mc2 requires company_type_id = 2 (movie_id {11}); intersection must be empty!
        let fd = f.get_features_from_json(
            None,
            &["mc1".to_string(), "mc2".to_string()],
            &[
                Predicate {
                    column: "mc1.company_type_id".to_string(),
                    operator: "=".to_string(),
                    value: PredicateValue::Int(1),
                },
                Predicate {
                    column: "mc2.company_type_id".to_string(),
                    operator: "=".to_string(),
                    value: PredicateValue::Int(2),
                },
            ],
            &["mc1.movie_id = mc2.movie_id".to_string()],
        );

        assert_eq!(fd.join.len(), 1);
        let jv = &fd.join[0];
        // nt_idx == 1 (2 participating table instances mc1 & mc2)
        assert_eq!(
            jv[1], 1.0,
            "Self-join must preserve nt_idx=1 for 2 instances"
        );
        // Bitmap buckets start after max_tables + num_tables + num_real_join_cols
        let bm_start = f.max_tables + f.table_featurizer.len() + f.real_join_col_mapping.len();
        assert!(
            jv[bm_start..].iter().all(|&b| b == 0.0),
            "Intersection of disjoint self-join predicates must have all-zero bitmap, got {:?}",
            &jv[bm_start..]
        );
    }

    #[test]
    fn test_sample_bitmap_resolves_alias_predicates() {
        let cfg = FeaturizerConfig {
            sample_bitmap: true,
            sample_bitmap_num: 4,
            sample_bitmap_buckets: 4,
            ..Default::default()
        };
        let mut f = Featurizer::new(cfg);
        f.tables.insert("title".to_string());
        f.aliases.insert("t".to_string(), "title".to_string());
        f.max_tables = 2;
        f.init_feature_mapping();

        let mut cols = HashMap::new();
        cols.insert(
            "production_year".to_string(),
            vec![
                Some("1990".to_string()),
                Some("2012".to_string()),
                Some("1995".to_string()),
            ],
        );
        let t_sample = TableSample {
            name: "title".to_string(),
            num_rows: 3,
            columns: cols,
            id_columns: HashMap::new(),
        };
        let mut samples = HashMap::new();
        samples.insert("title".to_string(), t_sample);
        f.sample_context = Some(std::sync::Arc::new(SampleContext {
            samples,
            ..Default::default()
        }));

        // Inference passes canonical base table `"title"`, while predicate carries alias `"t.production_year"`.
        let fd = f.get_features_from_json(
            None,
            &["title".to_string()],
            &[Predicate {
                column: "t.production_year".to_string(),
                operator: ">".to_string(),
                value: PredicateValue::Int(2000),
            }],
            &[],
        );

        let bm_start = f.table_featurizer.len();
        let bm = &fd.table[0][bm_start..];
        assert_eq!(bm, &[0.0, 1.0, 0.0, 0.0]);
    }

    #[test]
    fn test_join_str_to_real_join_resolves_numbered_table_aliases() {
        let featurizer = Featurizer::new(FeaturizerConfig::default());
        assert_eq!(
            featurizer.join_str_to_real_join("title2.id = title.id"),
            "title.id=title.id"
        );
        assert_eq!(
            featurizer.join_str_to_real_join("company_name2.id = mc.company_id"),
            "company_name.id=movie_companies.company_id"
        );
    }

    #[test]
    fn test_cmp_op_normalization_and_directional_continuous_bounds() {
        let mut f = Featurizer::new(FeaturizerConfig {
            feat_onlyseen_preds: false,
            ..Default::default()
        });
        f.tables.insert("title".to_string());
        f.cmp_ops.insert("eq".to_string());
        f.cmp_ops.insert("gt".to_string());
        f.cmp_ops.insert("lt".to_string());
        f.column_stats.insert(
            "title.production_year".to_string(),
            ColumnStat {
                min_value: 1900.0,
                max_value: 2020.0,
                num_values: 100,
                continuous: true,
            },
        );
        f.max_tables = 1;
        f.max_preds = 1;
        f.init_feature_mapping();

        let make_pred = |op: &str| Predicate {
            column: "title.production_year".to_string(),
            operator: op.to_string(),
            value: PredicateValue::Int(2000),
        };
        let fd_sym_eq = f.get_features_from_json(None, &["title".into()], &[make_pred("=")], &[]);
        let fd_word_eq = f.get_features_from_json(None, &["title".into()], &[make_pred("eq")], &[]);
        let fd_gt = f.get_features_from_json(None, &["title".into()], &[make_pred(">")], &[]);
        let fd_lt = f.get_features_from_json(None, &["title".into()], &[make_pred("<")], &[]);

        assert_eq!(fd_sym_eq.pred, fd_word_eq.pred);
        assert_ne!(fd_gt.pred, fd_lt.pred);
        assert_ne!(fd_gt.pred, fd_sym_eq.pred);
    }

    #[test]
    fn test_target_normalization_roundtrips_and_nan_guard() {
        let mut f_sel = Featurizer::new(FeaturizerConfig {
            ynormalization: YNormalization::Selectivity,
            ..Default::default()
        });
        f_sel.min_val = 0.1;
        f_sel.max_val = 0.9;
        let y_sel = f_sel.normalize_val(50.0, Some(100.0));
        let back_sel = f_sel.unnormalize(y_sel, Some(100.0));
        assert!((back_sel - 50.0).abs() < 1e-6, "got {back_sel}");

        let f_slog = Featurizer::new(FeaturizerConfig {
            ynormalization: YNormalization::SelectivityLog,
            ..Default::default()
        });
        let y_slog = f_slog.normalize_val(25.0, Some(100.0));
        assert!(
            y_slog < 0.0,
            "expected negative log selectivity, got {y_slog}"
        );
        let back_slog = f_slog.unnormalize(y_slog, Some(100.0));
        assert!((back_slog - 25.0).abs() < 1e-6, "got {back_slog}");

        let f_log = Featurizer::new(FeaturizerConfig {
            ynormalization: YNormalization::Log,
            ..Default::default()
        });
        assert!(f_log.unnormalize(f64::NAN, None).is_finite());
    }

    #[test]
    fn test_resolve_pred_col_underscore_numbered_non_job_alias() {
        let mut f = Featurizer::new(FeaturizerConfig::default());
        f.column_stats.insert(
            "users.age".to_string(),
            ColumnStat {
                min_value: 18.0,
                max_value: 99.0,
                num_values: 80,
                continuous: true,
            },
        );
        assert_eq!(f.resolve_pred_col("users_2.age"), "users.age");
    }

    #[test]
    fn test_strip_join_instance_digits_preserves_column_digits() {
        assert_eq!(strip_join_instance_digits("t.k1 = u.k1"), "t.k1=u.k1");
        assert_eq!(strip_join_instance_digits("t.k1 = u.k2"), "t.k1=u.k2");
        assert_ne!(
            strip_join_instance_digits("t.k1 = u.k1"),
            strip_join_instance_digits("t.k1 = u.k2")
        );
        assert_eq!(strip_join_instance_digits("t_2.k1 = u_3.k1"), "t.k1=u.k1");
        assert_eq!(strip_join_instance_digits("t1.k1 = u2.k2"), "t.k1=u.k2");
    }

    #[test]
    fn test_strip_col_instance_digits_preserves_column_digits() {
        assert_eq!(strip_col_instance_digits("t.k"), "t.k");
        assert_eq!(strip_col_instance_digits("t.k1"), "t.k1");
        assert_eq!(strip_col_instance_digits("t.k2"), "t.k2");
        assert_ne!(
            strip_col_instance_digits("t.k"),
            strip_col_instance_digits("t.k1")
        );
        assert_ne!(
            strip_col_instance_digits("t.k1"),
            strip_col_instance_digits("t.k2")
        );
        assert_eq!(strip_col_instance_digits("t_2.k1"), "t.k1");
        assert_eq!(strip_col_instance_digits("t1.k2"), "t.k2");

        let mut known = HashSet::new();
        known.insert("title".to_string());
        known.insert("sales_2024".to_string());
        known.insert("sales_2025".to_string());
        assert_eq!(
            strip_col_instance_digits_with_tables("title_2.id", &known),
            "title.id"
        );
        assert_eq!(
            strip_col_instance_digits_with_tables("sales_2024.k", &known),
            "sales_2024.k"
        );
        assert_eq!(
            strip_col_instance_digits_with_tables("sales_2025.k", &known),
            "sales_2025.k"
        );
        assert_ne!(
            strip_join_instance_digits_with_tables("sales_2024.k = dim.k", &known),
            strip_join_instance_digits_with_tables("sales_2025.k = dim.k", &known)
        );
    }
}
