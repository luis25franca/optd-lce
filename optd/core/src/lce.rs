//! Learned cardinality estimation (MSCN & JGMP) integration for `optd-core`.

use std::any::Any;
use std::borrow::Cow;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use crate::analysis::{
    Analysis, AnalysisResult, Analyzable, AvailableColumns, CachedAnalysis,
    CardinalityEstimationV1, CardinalityProfile, LogicalFactsAnalysis, OperatorAnalysisState,
    estimate_aggregation_from_input, estimate_join_from_inputs, estimate_limit_from_input,
    typed_analysis,
};
use crate::{
    AnalysisContext, BinaryOp, Column, Expr, ExprData, NaryOp, Operator, OperatorData,
    QueryContext, ScalarValue, UnaryOp,
};
use lce::estimator::{BitmapType, CardinalityEstimator, SubplanQuery};
use lce::featurizer::{Predicate, PredicateValue};
use lce::replay_buffer::ReservoirReplayBuffer;

// 0 = unset (read `OPTD_USE_LCE` once, default enabled), 1 = disabled, 2 = enabled.
static USE_LCE_STATE: AtomicU8 = AtomicU8::new(0);
// Fast-path flag tracking whether an estimator is currently installed in `LCE_STATE`.
static HAS_ESTIMATOR: AtomicBool = AtomicBool::new(false);
// Ensures `OPTD_LCE_MODEL_PATH` is checked once lazily even before `lce_global_state()` is called.
static STARTUP_LCE_CHECKED: AtomicBool = AtomicBool::new(false);

#[inline]
fn ensure_startup_model_checked() {
    if !STARTUP_LCE_CHECKED.load(Ordering::Relaxed) {
        STARTUP_LCE_CHECKED.store(true, Ordering::Relaxed);
        if lce::paths::lce_paths().model_path.is_some() {
            let _ = lce_global_state();
        }
    }
}

// Lock-free instrumentation counters for LCE hit/fallback/passthrough diagnostics.
static LCE_HITS: AtomicU64 = AtomicU64::new(0);
static LCE_FALLBACKS: AtomicU64 = AtomicU64::new(0);
static LCE_PASSTHROUGHS: AtomicU64 = AtomicU64::new(0);

// Benchmark-only control mode (`v1_light`): uses V1 row counts with the same lightweight
// `unknown_for_columns` output profile and cross-query canonical-signature cache as LCE.
static V1_LIGHT_MODE: AtomicBool = AtomicBool::new(false);
static V1_LIGHT_CACHE: OnceLock<RwLock<std::collections::HashMap<String, f64>>> = OnceLock::new();

/// Shared map recording the optimizer's raw cardinality estimate per IR `Operator` handle.
///
/// Storing only `(Operator, f64)` during planning avoids feature extraction and signature
/// construction on the timed optimization path; call [`materialize_recorded_estimates`]
/// after planning completes.
pub type EstimateRecorder = Arc<Mutex<std::collections::HashMap<Operator, f64>>>;

/// Isolated, per-context LCE runtime holding the active estimator, `v1_light` control state,
/// instrumentation counters, and optional estimate recorder.
///
/// Attaching an [`LceRuntime`] to an [`AnalysisContext`] or `OptdRunner` avoids all process-global
/// statics so concurrent sessions and tests remain completely isolated.
pub struct LceRuntime {
    estimator: RwLock<Option<Arc<CardinalityEstimator>>>,
    hits: AtomicU64,
    fallbacks: AtomicU64,
    passthroughs: AtomicU64,
    v1_light_mode: AtomicBool,
    v1_light_cache: RwLock<std::collections::HashMap<String, f64>>,
    estimate_recorder: RwLock<Option<EstimateRecorder>>,
}

impl Default for LceRuntime {
    fn default() -> Self {
        Self::new()
    }
}

impl LceRuntime {
    /// Creates an empty runtime with LCE and `v1_light` disabled.
    pub fn new() -> Self {
        Self {
            estimator: RwLock::new(None),
            hits: AtomicU64::new(0),
            fallbacks: AtomicU64::new(0),
            passthroughs: AtomicU64::new(0),
            v1_light_mode: AtomicBool::new(false),
            v1_light_cache: RwLock::new(std::collections::HashMap::new()),
            estimate_recorder: RwLock::new(None),
        }
    }

    /// Creates a runtime pre-configured with a shared learned estimator.
    pub fn with_estimator(estimator: Arc<CardinalityEstimator>) -> Self {
        let rt = Self::new();
        rt.set_estimator(Some(estimator));
        rt
    }

    /// Creates a runtime pre-configured for benchmark `v1_light` control mode.
    pub fn with_v1_light_mode(enabled: bool) -> Self {
        let rt = Self::new();
        rt.set_v1_light_mode(enabled);
        rt
    }

    /// Installs or clears the active learned estimator for this runtime.
    pub fn set_estimator(&self, estimator: Option<Arc<CardinalityEstimator>>) {
        *self
            .estimator
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = estimator;
    }

    /// Returns the active learned estimator for this runtime, if any.
    #[inline]
    pub fn estimator(&self) -> Option<Arc<CardinalityEstimator>> {
        self.estimator
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Enables or disables `v1_light` control mode for this runtime.
    pub fn set_v1_light_mode(&self, enabled: bool) {
        self.v1_light_mode.store(enabled, Ordering::Relaxed);
    }

    /// Returns whether `v1_light` control mode is enabled for this runtime.
    #[inline]
    pub fn is_v1_light_mode(&self) -> bool {
        self.v1_light_mode.load(Ordering::Relaxed)
    }

    /// Clears this runtime's `v1_light` cross-query cache.
    pub fn clear_v1_light_cache(&self) {
        self.v1_light_cache
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
    }

    fn v1_light_get(&self, sig: &str) -> Option<f64> {
        self.v1_light_cache
            .read()
            .ok()
            .and_then(|g| g.get(sig).copied())
    }

    fn v1_light_insert(&self, sig: String, rows: f64) {
        if let Ok(mut g) = self.v1_light_cache.write() {
            g.insert(sig, rows);
        }
    }

    /// Installs or clears the subplan estimate recorder for this runtime.
    pub fn set_estimate_recorder(&self, recorder: Option<EstimateRecorder>) {
        *self
            .estimate_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = recorder;
    }

    /// Returns the subplan estimate recorder for this runtime, if any.
    pub fn estimate_recorder(&self) -> Option<EstimateRecorder> {
        self.estimate_recorder
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Returns true when this runtime has either `v1_light` or a learned estimator enabled.
    #[inline]
    pub fn is_active(&self) -> bool {
        self.is_v1_light_mode() || self.estimator().is_some()
    }

    /// Returns isolated lookup and unseen-feature counters for this runtime.
    pub fn stats(&self) -> LceStats {
        let unseen = self
            .estimator()
            .map(|e| e.unseen_stats())
            .unwrap_or_default();
        LceStats {
            hits: self.hits.load(Ordering::Relaxed),
            fallbacks: self.fallbacks.load(Ordering::Relaxed),
            passthroughs: self.passthroughs.load(Ordering::Relaxed),
            unseen_tables: unseen.tables,
            unseen_joins: unseen.joins,
            unseen_predicates: unseen.predicates,
        }
    }

    /// Resets this runtime's lookup counters and (if installed) its estimator's unseen counters.
    pub fn reset_stats(&self) {
        self.hits.store(0, Ordering::Relaxed);
        self.fallbacks.store(0, Ordering::Relaxed);
        self.passthroughs.store(0, Ordering::Relaxed);
        if let Some(est) = self.estimator() {
            est.reset_unseen_stats();
        }
    }
}

/// Enables or disables benchmark-only `v1_light` control mode.
///
/// Off by default; standard `CardinalityEstimationV1` behavior is untouched when disabled.
pub fn set_v1_light_mode(enabled: bool) {
    V1_LIGHT_MODE.store(enabled, Ordering::Relaxed);
}

/// Returns whether benchmark-only `v1_light` control mode is enabled.
#[inline]
pub fn is_v1_light_mode() -> bool {
    V1_LIGHT_MODE.load(Ordering::Relaxed)
}

/// Clears the cross-query canonical cache used by `v1_light` control mode.
pub fn clear_v1_light_cache() {
    if let Some(cache) = V1_LIGHT_CACHE.get()
        && let Ok(mut guard) = cache.write()
    {
        guard.clear();
    }
}

fn v1_light_cache() -> &'static RwLock<std::collections::HashMap<String, f64>> {
    V1_LIGHT_CACHE.get_or_init(|| RwLock::new(std::collections::HashMap::new()))
}

/// Build `(full_signature, table_set_key)` while preserving distinct table names and
/// self-join instances (`<table>`, `<table>_2`, ...) without applying benchmark alias
/// rewrites.
///
/// When a subplan contains consecutive self-join instances (`base`, `base_2`, ...), those
/// instances are deterministically ordered by their local predicate and incident join-column
/// fingerprint so symmetric self-join permutations yield identical signatures while distinct
/// self-join subplans never collide.
pub fn canonical_resolved_signature(
    tables: &[String],
    joins: &[String],
    predicates: &[Predicate],
) -> (String, String) {
    let table_set: std::collections::HashSet<&str> = tables.iter().map(String::as_str).collect();

    // Detect consecutive self-join instance groups (`base`, `base_2`, `base_3`, ...).
    // Requires both unsuffixed `base` and `base_2` so unrelated names like `sales_2024`
    // and `sales_2025` are never collapsed together.
    let mut self_join_groups: std::collections::BTreeMap<String, Vec<String>> =
        std::collections::BTreeMap::new();
    for t in &table_set {
        if t.contains('_')
            && let Some((base, suffix)) = t.rsplit_once('_')
            && !base.is_empty()
            && suffix == "2"
            && table_set.contains(base)
        {
            let mut members = vec![base.to_string(), (*t).to_string()];
            let mut k = 3usize;
            loop {
                let next = format!("{base}_{k}");
                if table_set.contains(next.as_str()) {
                    members.push(next);
                    k += 1;
                } else {
                    break;
                }
            }
            self_join_groups.insert(base.to_string(), members);
        }
    }

    let mut rename_map: std::collections::HashMap<String, String> =
        std::collections::HashMap::new();
    if !self_join_groups.is_empty() {
        // Precompute local fingerprints (local predicates + incident join columns) per instance.
        let mut local_preds: std::collections::HashMap<&str, Vec<String>> =
            std::collections::HashMap::new();
        for p in predicates {
            if p.operator.eq_ignore_ascii_case("or") {
                let mut vals = p.value.flatten();
                vals.sort();
                local_preds
                    .entry(p.column.as_str())
                    .or_default()
                    .push(format!(":{}:{}", p.operator.to_lowercase(), vals.join(",")));
            } else if let Some((tbl, col)) = p.column.rsplit_once('.') {
                let mut vals = p.value.flatten();
                vals.sort();
                local_preds.entry(tbl).or_default().push(format!(
                    "{}:{}:{}",
                    col.to_lowercase(),
                    p.operator.to_lowercase(),
                    vals.join(",")
                ));
            }
        }
        let mut incident_cols: std::collections::HashMap<&str, Vec<String>> =
            std::collections::HashMap::new();
        for j in joins {
            if let Some((l, r)) = j.split_once('=') {
                for side in [l.trim(), r.trim()] {
                    if let Some((tbl, col)) = side.rsplit_once('.') {
                        incident_cols
                            .entry(tbl)
                            .or_default()
                            .push(col.to_lowercase());
                    }
                }
            }
        }

        struct InstanceFingerprint<'a> {
            preds: Vec<String>,
            cols: Vec<String>,
            name: &'a str,
        }

        for (base, members) in &self_join_groups {
            let mut scored: Vec<InstanceFingerprint<'_>> = members
                .iter()
                .map(|m| {
                    let mut preds = local_preds.get(m.as_str()).cloned().unwrap_or_default();
                    preds.sort();
                    let mut cols = incident_cols.get(m.as_str()).cloned().unwrap_or_default();
                    cols.sort();
                    InstanceFingerprint {
                        preds,
                        cols,
                        name: m.as_str(),
                    }
                })
                .collect();
            scored.sort_by(|a, b| {
                a.preds
                    .cmp(&b.preds)
                    .then_with(|| a.cols.cmp(&b.cols))
                    .then_with(|| a.name.cmp(b.name))
            });
            for (rank, entry) in scored.into_iter().enumerate() {
                let new_name = if rank == 0 {
                    base.clone()
                } else {
                    format!("{base}_{}", rank + 1)
                };
                rename_map.insert(entry.name.to_string(), new_name);
            }
        }
    }

    let remap_table =
        |t: &str| -> String { rename_map.get(t).cloned().unwrap_or_else(|| t.to_string()) };
    let remap_col = |col: &str| -> String {
        if let Some((tbl, name)) = col.rsplit_once('.') {
            format!("{}.{name}", remap_table(tbl))
        } else {
            col.to_string()
        }
    };

    let mut resolved_tables: Vec<String> = tables.iter().map(|t| remap_table(t)).collect();
    resolved_tables.sort();
    let table_key = resolved_tables.join(",");

    let mut resolved_joins: Vec<String> = joins
        .iter()
        .map(|j| {
            if let Some((l, r)) = j.split_once('=') {
                let l_res = remap_col(l.trim());
                let r_res = remap_col(r.trim());
                lce::estimator::canonical_join(&format!("{l_res} = {r_res}"))
            } else {
                j.trim().to_string()
            }
        })
        .collect();
    resolved_joins.sort();
    resolved_joins.dedup();

    let resolved_preds: Vec<Predicate> = predicates
        .iter()
        .map(|p| Predicate {
            column: if p.operator.eq_ignore_ascii_case("or") {
                remap_table(&p.column)
            } else {
                remap_col(&p.column)
            },
            operator: p.operator.clone(),
            value: p.value.clone(),
        })
        .collect();

    let full_sig =
        lce::canonical_subplan_signature(&resolved_tables, &resolved_joins, &resolved_preds);
    (full_sig, table_key)
}

fn active_recorder(analyses: &AnalysisContext) -> Option<EstimateRecorder> {
    if let Some(rec) = analyses.estimate_recorder() {
        return Some(Arc::clone(rec));
    }
    analyses.lce_runtime().and_then(|rt| rt.estimate_recorder())
}

/// Records a raw `(Operator, rows)` estimate when an `estimate_recorder` is attached.
///
/// Performs no feature extraction or signature allocation so timed planning overhead stays minimal.
#[inline]
pub fn record_raw_estimate(analyses: &AnalysisContext, op: Operator, rows: f64) {
    if let Some(recorder) = active_recorder(analyses)
        && let Ok(mut guard) = recorder.lock()
    {
        guard.insert(op, rows.max(1.0));
    }
}

/// Converts raw `(Operator, rows)` estimates recorded during planning into canonical
/// subplan signatures suitable for Q-error scoring.
///
/// Call this **after** planning timers stop so feature extraction and sorting are excluded
/// from measured optimization latency.
pub fn materialize_recorded_estimates(
    ctx: &QueryContext,
    raw: &std::collections::HashMap<Operator, f64>,
) -> std::collections::HashMap<String, f64> {
    let mut out = std::collections::HashMap::with_capacity(raw.len());
    for (&op, &rows) in raw {
        let features = LceFeatureExtractor::extract(op, ctx);
        if !features.unsupported && !features.tables.is_empty() {
            let (sig, _) = canonical_resolved_signature(
                &features.tables,
                &features.joins,
                &features.predicates,
            );
            out.insert(sig, rows.max(1.0));
        }
    }
    out
}

/// Snapshot of LCE estimation lookup counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LceStats {
    pub hits: u64,
    pub fallbacks: u64,
    pub passthroughs: u64,
    pub unseen_tables: u64,
    pub unseen_joins: u64,
    pub unseen_predicates: u64,
}

impl LceStats {
    /// Fraction of modeled lookups served by the learned estimator (`hits / (hits + fallbacks)`).
    pub fn hit_rate(&self) -> f64 {
        let denom = self.hits + self.fallbacks;
        if denom == 0 {
            0.0
        } else {
            self.hits as f64 / denom as f64
        }
    }
}

/// Returns the current LCE instrumentation counters.
pub fn lce_stats() -> LceStats {
    let unseen = lce::estimator::unseen_stats();
    LceStats {
        hits: LCE_HITS.load(Ordering::Relaxed),
        fallbacks: LCE_FALLBACKS.load(Ordering::Relaxed),
        passthroughs: LCE_PASSTHROUGHS.load(Ordering::Relaxed),
        unseen_tables: unseen.tables,
        unseen_joins: unseen.joins,
        unseen_predicates: unseen.predicates,
    }
}

/// Resets all LCE instrumentation counters to zero.
pub fn reset_lce_stats() {
    LCE_HITS.store(0, Ordering::Relaxed);
    LCE_FALLBACKS.store(0, Ordering::Relaxed);
    LCE_PASSTHROUGHS.store(0, Ordering::Relaxed);
    lce::estimator::reset_unseen_stats();
}

/// Sets whether learned cardinality estimation (MSCN / JGMP) is enabled in-process.
///
/// Updates a lock-free atomic read on every hot-path cost/cardinality lookup.
pub fn set_use_lce(enabled: bool) {
    USE_LCE_STATE.store(if enabled { 2 } else { 1 }, Ordering::Relaxed);
}

/// Returns whether learned cardinality estimation is enabled (`set_use_lce` or
/// `OPTD_USE_LCE`). Defaults to `true` when unset.
pub fn is_use_lce_enabled() -> bool {
    match USE_LCE_STATE.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            static ENV_DEFAULT: OnceLock<bool> = OnceLock::new();
            *ENV_DEFAULT.get_or_init(|| {
                if let Ok(v) = std::env::var("OPTD_USE_LCE") {
                    return v != "0" && !v.eq_ignore_ascii_case("false");
                }
                true
            })
        }
    }
}

/// Returns `true` when LCE is enabled AND a learned estimator is currently installed.
#[inline]
pub fn is_lce_active() -> bool {
    if !is_use_lce_enabled() {
        return false;
    }
    ensure_startup_model_checked();
    HAS_ESTIMATOR.load(Ordering::Relaxed)
}

/// Returns `true` when LCE is active for `analyses`.
///
/// When a context-local [`LceRuntime`] is attached, it is consulted exclusively and global
/// statics are never read.
#[inline]
pub fn is_lce_active_for(analyses: &AnalysisContext) -> bool {
    if let Some(rt) = analyses.lce_runtime() {
        return rt.is_active();
    }
    if is_v1_light_mode() {
        return true;
    }
    if !is_use_lce_enabled() {
        return false;
    }
    if analyses.lce_estimator().is_some() {
        return true;
    }
    ensure_startup_model_checked();
    HAS_ESTIMATOR.load(Ordering::Relaxed)
}

/// Lightweight borrowed `alias -> real table instance` tracker populated bottom-up
/// from `Rename` / `Scan` subtrees, assigning `<table>_2`, `<table>_3`, ... on self-joins.
///
/// Avoids per-call `HashMap`/`HashSet` creation and per-column `String` clones on the
/// hot cardinality-estimation path.
struct AliasResolution<'a> {
    instances: Vec<Cow<'a, str>>,
    alias_to_instance: Vec<(&'a str, u16)>,
    scans: Vec<(Operator, u16)>,
    col_to_instance: Vec<(Column, u16)>,
    has_self_join: bool,
}

impl<'a> Default for AliasResolution<'a> {
    fn default() -> Self {
        Self {
            instances: Vec::with_capacity(8),
            alias_to_instance: Vec::with_capacity(8),
            scans: Vec::with_capacity(8),
            col_to_instance: Vec::new(),
            has_self_join: false,
        }
    }
}

#[inline]
fn join_qual_col(prefix: &str, name: &str) -> String {
    let mut out = String::with_capacity(prefix.len() + 1 + name.len());
    out.push_str(prefix);
    out.push('.');
    out.push_str(name);
    out
}

impl<'a> AliasResolution<'a> {
    fn alloc_instance(&mut self, base_table: Cow<'a, str>) -> u16 {
        if !self
            .instances
            .iter()
            .any(|s| s.as_ref() == base_table.as_ref())
        {
            let id = self.instances.len() as u16;
            self.instances.push(base_table);
            return id;
        }
        self.has_self_join = true;
        let mut k = 2usize;
        loop {
            let candidate = format!("{base_table}_{k}");
            if !self
                .instances
                .iter()
                .any(|s| s.as_ref() == candidate.as_str())
            {
                let id = self.instances.len() as u16;
                self.instances.push(Cow::Owned(candidate));
                return id;
            }
            k += 1;
        }
    }

    #[inline]
    fn record_alias(&mut self, alias: &'a str, inst_id: u16) {
        if let Some((_, existing)) = self.alias_to_instance.iter_mut().find(|(a, _)| *a == alias) {
            *existing = inst_id;
        } else {
            self.alias_to_instance.push((alias, inst_id));
        }
    }

    fn resolve_column_instance(&self, col: Column, ctx: &QueryContext) -> Option<u16> {
        if !self.col_to_instance.is_empty()
            && let Some(&(_, inst_id)) = self.col_to_instance.iter().find(|(c, _)| *c == col)
        {
            return Some(inst_id);
        }
        let qual = col.get(ctx).qualifier.as_deref();
        if let Some(q) = qual
            && let Some(&(_, inst_id)) = self.alias_to_instance.iter().find(|(a, _)| *a == q)
        {
            return Some(inst_id);
        }
        if self.has_self_join {
            for &(scan_op, inst_id) in &self.scans {
                if let OperatorData::Scan(s) = scan_op.get(ctx)
                    && s.columns.contains(&col)
                {
                    return Some(inst_id);
                }
            }
        }
        if let Some(q) = qual
            && let Some(idx) = self.instances.iter().position(|s| s.as_ref() == q)
        {
            return Some(idx as u16);
        }
        None
    }

    fn resolve_column(&self, col: Column, ctx: &QueryContext, single_inst: Option<u16>) -> String {
        let data = col.get(ctx);
        if let Some(id) = single_inst {
            return join_qual_col(&self.instances[id as usize], &data.name);
        }
        if let Some(id) = self.resolve_column_instance(col, ctx) {
            return join_qual_col(&self.instances[id as usize], &data.name);
        }
        match &data.qualifier {
            Some(qual) => join_qual_col(qual, &data.name),
            None => data.name.clone(),
        }
    }
}

/// Extracted relational features for learned cardinality estimation.
#[derive(Debug, Default, Clone)]
pub struct LceFeatures {
    pub tables: Vec<String>,
    pub joins: Vec<String>,
    pub predicates: Vec<Predicate>,
    /// `true` when the subtree contains operators outside SPJ inner-join scope
    /// (`Aggregation`, `Limit`, `TableFunction`, `ConstScan`, or non-inner `Join`).
    pub unsupported: bool,
}

/// Helper for extracting relational features from optd IR.
pub struct LceFeatureExtractor;

impl LceFeatureExtractor {
    /// Extracts MSCN/JGMP features from an operator subtree in `ctx`.
    pub fn extract(op: Operator, ctx: &QueryContext) -> LceFeatures {
        let mut features = LceFeatures::default();
        let mut aliases = AliasResolution::default();
        Self::extract_inner(op, ctx, None, &mut aliases, &mut features);
        features.tables = aliases.instances.into_iter().map(Cow::into_owned).collect();
        features.tables.sort_unstable();
        features.joins.sort_unstable();
        features.joins.dedup();
        features
    }

    fn extract_inner<'a>(
        op: Operator,
        ctx: &'a QueryContext,
        active_alias: Option<&'a str>,
        aliases: &mut AliasResolution<'a>,
        features: &mut LceFeatures,
    ) -> Option<u16> {
        match op.get(ctx) {
            OperatorData::Scan(scan) => {
                let table_name = format_table_ref_for_lce(&scan.table);
                let inst_id = aliases.alloc_instance(table_name);
                aliases.scans.push((op, inst_id));
                if let Some(alias) = active_alias {
                    aliases.record_alias(alias, inst_id);
                }
                Some(inst_id)
            }
            OperatorData::Selection(sel) => {
                let child_inst =
                    Self::extract_inner(sel.input, ctx, active_alias, aliases, features);
                Self::extract_predicates_from_expr(
                    sel.predicate,
                    ctx,
                    aliases,
                    child_inst,
                    features,
                );
                child_inst
            }
            OperatorData::Join(join) => {
                if join.join_type != crate::JoinType::Inner {
                    features.unsupported = true;
                    return None;
                }
                Self::extract_inner(join.outer, ctx, None, aliases, features);
                Self::extract_inner(join.inner, ctx, None, aliases, features);
                Self::extract_join_conditions(join.on, ctx, aliases, features);
                None
            }
            OperatorData::CrossProduct(cross) => {
                Self::extract_inner(cross.outer, ctx, None, aliases, features);
                Self::extract_inner(cross.inner, ctx, None, aliases, features);
                None
            }
            OperatorData::Map(map) => {
                Self::extract_inner(map.input, ctx, active_alias, aliases, features)
            }
            OperatorData::Aggregation(_)
            | OperatorData::Limit(_)
            | OperatorData::TableFunction(_)
            | OperatorData::ConstScan(_) => {
                features.unsupported = true;
                None
            }
            OperatorData::Sort(sort) => {
                Self::extract_inner(sort.input, ctx, active_alias, aliases, features)
            }
            OperatorData::Projection(proj) => {
                Self::extract_inner(proj.input, ctx, active_alias, aliases, features)
            }
            OperatorData::Output(out) => {
                Self::extract_inner(out.input, ctx, active_alias, aliases, features)
            }
            OperatorData::Rename(rename) => {
                let child_inst =
                    Self::extract_inner(rename.input, ctx, Some(&rename.alias), aliases, features);
                if let Some(inst_id) = child_inst {
                    aliases.record_alias(&rename.alias, inst_id);
                    Some(inst_id)
                } else {
                    for &(renamed_col, orig_col) in &rename.defs {
                        if let Some(inst_id) = aliases.resolve_column_instance(orig_col, ctx) {
                            aliases.col_to_instance.push((renamed_col, inst_id));
                        }
                    }
                    None
                }
            }
            OperatorData::Gather(gather) => {
                Self::extract_inner(gather.input, ctx, active_alias, aliases, features)
            }
            OperatorData::GatherMerge(gather) => {
                Self::extract_inner(gather.input, ctx, active_alias, aliases, features)
            }
        }
    }

    fn try_extract_in_list(
        exprs: &[Expr],
        ctx: &QueryContext,
    ) -> Option<(Column, Vec<PredicateValue>)> {
        if exprs.is_empty() {
            return None;
        }
        let mut target_col: Option<Column> = None;
        let mut values = Vec::with_capacity(exprs.len());

        for e in exprs {
            if let ExprData::Binary {
                op: BinaryOp::Eq,
                left,
                right,
            } = e.get(ctx)
            {
                let col_opt = Self::unwrap_column_ref(*left, ctx)
                    .or_else(|| Self::unwrap_column_ref(*right, ctx));
                let lit_opt =
                    Self::unwrap_literal(*right, ctx).or_else(|| Self::unwrap_literal(*left, ctx));

                if let (Some(col), Some(lit)) = (col_opt, lit_opt) {
                    if let Some(prev_col) = target_col {
                        if prev_col != col {
                            return None;
                        }
                    } else {
                        target_col = Some(col);
                    }
                    if let Some(val) = Self::scalar_to_predicate_value(lit.as_ref()) {
                        values.push(val);
                    } else {
                        return None;
                    }
                } else {
                    return None;
                }
            } else {
                return None;
            }
        }

        target_col.map(|col| (col, values))
    }

    fn try_extract_general_or(
        exprs: &[Expr],
        ctx: &QueryContext,
        aliases: &AliasResolution<'_>,
        single_inst: Option<u16>,
    ) -> Option<Predicate> {
        if exprs.is_empty() {
            return None;
        }
        let mut owner: Option<String> = None;
        let mut encoded_branches = Vec::with_capacity(exprs.len());

        for &branch in exprs {
            let mut branch_feats = LceFeatures::default();
            Self::extract_predicates_from_expr(
                branch,
                ctx,
                aliases,
                single_inst,
                &mut branch_feats,
            );
            if branch_feats.unsupported || branch_feats.predicates.is_empty() {
                return None;
            }
            let mut encoded_preds = Vec::with_capacity(branch_feats.predicates.len());
            for p in branch_feats.predicates {
                let tbl = p
                    .column
                    .rsplit_once('.')
                    .map(|(t, _)| t)
                    .unwrap_or(p.column.as_str())
                    .to_string();
                match &owner {
                    Some(existing) if existing != &tbl => return None,
                    None => owner = Some(tbl),
                    _ => {}
                }
                let mut map = std::collections::HashMap::new();
                map.insert("col".to_string(), PredicateValue::Str(p.column));
                map.insert("op".to_string(), PredicateValue::Str(p.operator));
                map.insert("val".to_string(), p.value);
                encoded_preds.push(PredicateValue::Dict(map));
            }
            encoded_branches.push(PredicateValue::List(encoded_preds));
        }

        Some(Predicate {
            column: owner?,
            operator: "or".to_string(),
            value: PredicateValue::List(encoded_branches),
        })
    }

    fn extract_predicates_from_expr(
        expr: Expr,
        ctx: &QueryContext,
        aliases: &AliasResolution<'_>,
        single_inst: Option<u16>,
        features: &mut LceFeatures,
    ) {
        match expr.get(ctx) {
            ExprData::Nary {
                op: NaryOp::And,
                exprs,
            } => {
                for e in exprs {
                    Self::extract_predicates_from_expr(*e, ctx, aliases, single_inst, features);
                }
            }
            ExprData::Nary {
                op: NaryOp::Or,
                exprs,
            } => {
                if let Some((col, values)) = Self::try_extract_in_list(exprs, ctx) {
                    let col_name = aliases.resolve_column(col, ctx, single_inst);
                    features.predicates.push(Predicate {
                        column: col_name,
                        operator: "in".to_string(),
                        value: PredicateValue::List(values),
                    });
                } else if let Some(or_pred) =
                    Self::try_extract_general_or(exprs, ctx, aliases, single_inst)
                {
                    features.predicates.push(or_pred);
                } else {
                    features.unsupported = true;
                }
            }
            ExprData::Unary { op, expr: inner } => match op {
                UnaryOp::Not => {
                    if let ExprData::Nary {
                        op: NaryOp::Or,
                        exprs,
                    } = inner.get(ctx)
                        && let Some((col, values)) = Self::try_extract_in_list(exprs, ctx)
                    {
                        let col_name = aliases.resolve_column(col, ctx, single_inst);
                        features.predicates.push(Predicate {
                            column: col_name,
                            operator: "not_in".to_string(),
                            value: PredicateValue::List(values),
                        });
                    } else {
                        features.unsupported = true;
                    }
                }
                UnaryOp::IsNull => {
                    if let Some(col) = Self::unwrap_column_ref(*inner, ctx) {
                        let col_name = aliases.resolve_column(col, ctx, single_inst);
                        features.predicates.push(Predicate {
                            column: col_name,
                            operator: "is_null".to_string(),
                            value: PredicateValue::Null,
                        });
                    } else {
                        features.unsupported = true;
                    }
                }
                UnaryOp::IsNotNull => {
                    if let Some(col) = Self::unwrap_column_ref(*inner, ctx) {
                        let col_name = aliases.resolve_column(col, ctx, single_inst);
                        features.predicates.push(Predicate {
                            column: col_name,
                            operator: "is_not_null".to_string(),
                            value: PredicateValue::Null,
                        });
                    } else {
                        features.unsupported = true;
                    }
                }
                _ => {
                    features.unsupported = true;
                }
            },
            ExprData::Binary { op, left, right } => {
                let (col_opt, lit_opt, flipped) = if let (Some(col), Some(lit)) = (
                    Self::unwrap_column_ref(*left, ctx),
                    Self::unwrap_literal(*right, ctx),
                ) {
                    (Some(col), Some(lit), false)
                } else if let (Some(col), Some(lit)) = (
                    Self::unwrap_column_ref(*right, ctx),
                    Self::unwrap_literal(*left, ctx),
                ) {
                    (Some(col), Some(lit), true)
                } else {
                    (None, None, false)
                };

                let op_str = match op {
                    BinaryOp::Eq => "=",
                    BinaryOp::NotEq => "!=",
                    BinaryOp::Lt => {
                        if flipped {
                            ">"
                        } else {
                            "<"
                        }
                    }
                    BinaryOp::LtEq => {
                        if flipped {
                            ">="
                        } else {
                            "<="
                        }
                    }
                    BinaryOp::Gt => {
                        if flipped {
                            "<"
                        } else {
                            ">"
                        }
                    }
                    BinaryOp::GtEq => {
                        if flipped {
                            "<="
                        } else {
                            ">="
                        }
                    }
                    _ => {
                        features.unsupported = true;
                        return;
                    }
                };

                if let (Some(col), Some(lit)) = (col_opt, lit_opt) {
                    let col_name = aliases.resolve_column(col, ctx, single_inst);
                    if let Some(val) = Self::scalar_to_predicate_value(lit.as_ref()) {
                        features.predicates.push(Predicate {
                            column: col_name,
                            operator: op_str.to_string(),
                            value: val,
                        });
                    } else {
                        features.unsupported = true;
                    }
                } else {
                    features.unsupported = true;
                }
            }
            ExprData::Like {
                negated,
                expr: inner_expr,
                pattern,
                case_insensitive,
            } => {
                let col = Self::unwrap_column_ref(*inner_expr, ctx);
                let lit = Self::unwrap_literal(*pattern, ctx);
                if let (Some(col), Some(lit)) = (col, lit) {
                    let col_name = aliases.resolve_column(col, ctx, single_inst);
                    let op_str = match (*negated, *case_insensitive) {
                        (false, false) => "like",
                        (true, false) => "not_like",
                        (false, true) => "ilike",
                        (true, true) => "not_ilike",
                    };
                    if let Some(val) = Self::scalar_to_predicate_value(lit.as_ref()) {
                        features.predicates.push(Predicate {
                            column: col_name,
                            operator: op_str.to_string(),
                            value: val,
                        });
                    } else {
                        features.unsupported = true;
                    }
                } else {
                    features.unsupported = true;
                }
            }
            _ => {
                features.unsupported = true;
            }
        }
    }

    fn extract_join_conditions(
        expr: Expr,
        ctx: &QueryContext,
        aliases: &AliasResolution<'_>,
        features: &mut LceFeatures,
    ) {
        match expr.get(ctx) {
            ExprData::Nary {
                op: NaryOp::And,
                exprs,
            } => {
                for e in exprs {
                    Self::extract_join_conditions(*e, ctx, aliases, features);
                }
            }
            ExprData::Binary {
                op: BinaryOp::Eq,
                left,
                right,
            } => {
                let col1 = Self::unwrap_column_ref(*left, ctx);
                let col2 = Self::unwrap_column_ref(*right, ctx);
                if let (Some(c1), Some(c2)) = (col1, col2) {
                    let mut col1_name = aliases.resolve_column(c1, ctx, None);
                    let mut col2_name = aliases.resolve_column(c2, ctx, None);
                    if col1_name <= col2_name {
                        col1_name.reserve(3 + col2_name.len());
                        col1_name.push_str(" = ");
                        col1_name.push_str(&col2_name);
                        features.joins.push(col1_name);
                    } else {
                        col2_name.reserve(3 + col1_name.len());
                        col2_name.push_str(" = ");
                        col2_name.push_str(&col1_name);
                        features.joins.push(col2_name);
                    }
                } else {
                    Self::extract_predicates_from_expr(expr, ctx, aliases, None, features);
                }
            }
            _ => {
                Self::extract_predicates_from_expr(expr, ctx, aliases, None, features);
            }
        }
    }

    fn unwrap_column_ref(expr: Expr, ctx: &QueryContext) -> Option<Column> {
        match expr.get(ctx) {
            ExprData::ColumnRef(col) => Some(*col),
            ExprData::Cast { expr: inner, ty } => {
                let col = Self::unwrap_column_ref(*inner, ctx)?;
                let from_ty = Self::expr_data_type(*inner, ctx)?;
                is_widening_cast(&from_ty, ty).then_some(col)
            }
            _ => None,
        }
    }

    fn unwrap_literal(expr: Expr, ctx: &QueryContext) -> Option<Cow<'_, ScalarValue>> {
        match expr.get(ctx) {
            ExprData::Literal(lit) => Some(Cow::Borrowed(lit)),
            ExprData::Cast { expr: inner, ty } => {
                let inner_val = Self::unwrap_literal(*inner, ctx)?;
                if let (ScalarValue::Utf8(s), arrow_schema::DataType::Date32) =
                    (inner_val.as_ref(), ty)
                {
                    return parse_iso_date_to_days(s)
                        .map(|days| Cow::Owned(ScalarValue::Date32(days)));
                }
                let from_ty = scalar_data_type(inner_val.as_ref())?;
                is_widening_cast(&from_ty, ty).then_some(inner_val)
            }
            _ => None,
        }
    }

    fn expr_data_type(expr: Expr, ctx: &QueryContext) -> Option<arrow_schema::DataType> {
        match expr.get(ctx) {
            ExprData::ColumnRef(col) => Some(col.get(ctx).ty.clone()),
            ExprData::Literal(lit) => scalar_data_type(lit),
            ExprData::Cast { ty, .. } => Some(ty.clone()),
            _ => None,
        }
    }

    fn scalar_to_predicate_value(scalar: &ScalarValue) -> Option<PredicateValue> {
        match scalar {
            ScalarValue::Int32(v) => Some(PredicateValue::Int(*v as i64)),
            ScalarValue::Int64(v) => Some(PredicateValue::Int(*v)),
            ScalarValue::Float64(v) => Some(PredicateValue::Float(*v)),
            ScalarValue::Decimal128 { value, scale, .. } => {
                let f = *value as f64 / 10f64.powi(*scale as i32);
                Some(PredicateValue::Float(f))
            }
            ScalarValue::Utf8(v) => Some(PredicateValue::Str(v.clone())),
            ScalarValue::Date32(v) => Some(PredicateValue::Int(*v as i64)),
            ScalarValue::Boolean(b) => Some(PredicateValue::Int(if *b { 1 } else { 0 })),
            _ => None,
        }
    }
}

/// Returns `true` when casting from `from` to `to` is guaranteed lossless (identity or widening).
pub fn is_widening_cast(from: &arrow_schema::DataType, to: &arrow_schema::DataType) -> bool {
    use arrow_schema::DataType as DT;
    if from == to {
        return true;
    }
    match (from, to) {
        (DT::Int8, DT::Int16 | DT::Int32 | DT::Int64)
        | (DT::Int16, DT::Int32 | DT::Int64)
        | (DT::Int32, DT::Int64) => true,
        (DT::UInt8, DT::UInt16 | DT::UInt32 | DT::UInt64)
        | (DT::UInt16, DT::UInt32 | DT::UInt64)
        | (DT::UInt32, DT::UInt64) => true,
        (DT::UInt8, DT::Int16 | DT::Int32 | DT::Int64)
        | (DT::UInt16, DT::Int32 | DT::Int64)
        | (DT::UInt32, DT::Int64) => true,
        (DT::Float32, DT::Float64) => true,
        (DT::Int8 | DT::Int16 | DT::Int32 | DT::UInt8 | DT::UInt16 | DT::UInt32, DT::Float64) => {
            true
        }
        (DT::Int8 | DT::Int16 | DT::UInt8 | DT::UInt16, DT::Float32) => true,
        (DT::Utf8, DT::LargeUtf8 | DT::Utf8View) | (DT::LargeUtf8, DT::Utf8View) => true,
        (DT::Decimal128(p1, s1), DT::Decimal128(p2, s2)) => s1 == s2 && p2 >= p1,
        _ => false,
    }
}

fn scalar_data_type(scalar: &ScalarValue) -> Option<arrow_schema::DataType> {
    use arrow_schema::DataType as DT;
    match scalar {
        ScalarValue::Null(ty) => Some(ty.clone()),
        ScalarValue::Boolean(_) => Some(DT::Boolean),
        ScalarValue::Int32(_) => Some(DT::Int32),
        ScalarValue::Int64(_) => Some(DT::Int64),
        ScalarValue::Float64(_) => Some(DT::Float64),
        ScalarValue::Decimal128 {
            precision, scale, ..
        } => Some(DT::Decimal128(*precision, *scale)),
        ScalarValue::Date32(_) => Some(DT::Date32),
        ScalarValue::Utf8(_) => Some(DT::Utf8),
        _ => None,
    }
}

/// Parses an ISO-8601 date (`YYYY-MM-DD`) into days since the UNIX epoch (1970-01-01).
pub fn parse_iso_date_to_days(s: &str) -> Option<i32> {
    let s = s.trim();
    let mut parts = s.split('-');
    let y: i32 = parts.next()?.parse().ok()?;
    let m: u32 = parts.next()?.parse().ok()?;
    let d: u32 = parts.next()?.parse().ok()?;
    if parts.next().is_some() || !(1..=12).contains(&m) || !(1..=31).contains(&d) {
        return None;
    }
    let is_leap = (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0);
    let max_d = match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap {
                29
            } else {
                28
            }
        }
        _ => return None,
    };
    if d > max_d {
        return None;
    }
    let y = i64::from(y) - i64::from(m <= 2);
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let m = i64::from(m);
    let d = i64::from(d);
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;
    i32::try_from(days).ok()
}

fn format_table_ref_for_lce<'a>(table_ref: &'a crate::TableRef) -> Cow<'a, str> {
    let table = table_ref.table();
    let schema = table_ref
        .schema()
        .filter(|s| !s.eq_ignore_ascii_case("public"));
    let catalog = table_ref
        .catalog()
        .filter(|c| !c.eq_ignore_ascii_case("datafusion"));
    match (catalog, schema) {
        (Some(cat), Some(sch)) => Cow::Owned(format!("{cat}.{sch}.{table}")),
        (Some(cat), None) => Cow::Owned(format!(
            "{cat}.{}.{table}",
            table_ref.schema().unwrap_or("public")
        )),
        (None, Some(sch)) => Cow::Owned(format!("{sch}.{table}")),
        (None, None) => Cow::Borrowed(table),
    }
}

/// Single-column primary-key constraint `(table, column)`.
pub type PrimaryKeySpec = (String, String);

/// Single-column foreign-key constraint `(fk_table, fk_col, pk_table, pk_col)`.
pub type ForeignKeySpec = (String, String, String, String);

fn parse_table_ref(table: &str) -> crate::TableRef {
    let parts: Vec<&str> = table.split('.').map(str::trim).collect();
    match parts.as_slice() {
        [cat, sch, tbl] if !cat.is_empty() && !sch.is_empty() && !tbl.is_empty() => {
            crate::TableRef::full(*cat, *sch, *tbl)
        }
        [sch, tbl] if !sch.is_empty() && !tbl.is_empty() => crate::TableRef::partial(*sch, *tbl),
        _ => crate::TableRef::bare(table.trim()),
    }
}

/// Extracts single-column unique/primary-key and foreign-key relationships from
/// `catalog` for the requested table names (bare, `schema.table`, or `catalog.schema.table`).
///
/// Returns `(primary_keys, foreign_keys)` where:
/// - `primary_keys` holds `(table_name, column_name)` pairs.
/// - `foreign_keys` holds `(fk_table, fk_col, pk_table, pk_col)` tuples.
pub fn extract_catalog_key_constraints(
    catalog: &dyn crate::Catalog,
    tables: &[String],
) -> (Vec<PrimaryKeySpec>, Vec<ForeignKeySpec>) {
    let mut primary_keys = Vec::new();
    let mut foreign_keys = Vec::new();

    for table in tables {
        let table_ref = parse_table_ref(table);
        let Ok(meta) = catalog.table_by_ref(&table_ref) else {
            continue;
        };
        let Some(ref stats) = meta.statistics else {
            continue;
        };
        let bare_table = table_ref.table().to_string();
        for uk in &stats.constraints.unique_keys {
            if let [col] = uk.columns() {
                primary_keys.push((bare_table.clone(), col.clone()));
            }
        }
        for fk in &stats.constraints.foreign_keys {
            if let ([local_col], [ref_col]) = (fk.columns(), fk.referenced_columns()) {
                foreign_keys.push((
                    bare_table.clone(),
                    local_col.clone(),
                    fk.referenced_table.table().to_string(),
                    ref_col.clone(),
                ));
            }
        }
    }

    (primary_keys, foreign_keys)
}

/// Global LCE state maintaining the shared MSCN/JGMP model and replay buffer.
pub struct LceGlobalState {
    pub estimator: RwLock<Option<Arc<CardinalityEstimator>>>,
    pub replay_buffer: Mutex<ReservoirReplayBuffer>,
}

impl Default for LceGlobalState {
    fn default() -> Self {
        Self::new()
    }
}

impl LceGlobalState {
    pub fn new() -> Self {
        let capacity = std::env::var("OPTD_REPLAY_CAPACITY")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1_000);
        let retrain_interval = std::env::var("OPTD_RETRAIN_INTERVAL")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(10);

        let estimator = lce::paths::lce_paths().model_path.and_then(|path| {
            if !path.exists() {
                eprintln!("[LCE] OPTD_LCE_MODEL_PATH does not exist: {:?}", path);
                return None;
            }
            match CardinalityEstimator::load_checkpoint(&path) {
                Ok(est) => Some(Arc::new(est)),
                Err(e) => {
                    eprintln!("[LCE] Failed to load OPTD_LCE_MODEL_PATH {:?}: {e}", path);
                    None
                }
            }
        });

        HAS_ESTIMATOR.store(estimator.is_some(), Ordering::Relaxed);

        Self {
            estimator: RwLock::new(estimator),
            replay_buffer: Mutex::new(ReservoirReplayBuffer::new(capacity, retrain_interval)),
        }
    }

    /// Returns a cloned handle to the currently installed global estimator, if any.
    #[inline]
    pub fn estimator(&self) -> Option<Arc<CardinalityEstimator>> {
        self.estimator.read().unwrap().clone()
    }

    /// Installs or clears the active learned cardinality estimator.
    pub fn set_estimator(&self, estimator: Option<CardinalityEstimator>) {
        self.set_shared_estimator(estimator.map(Arc::new));
    }

    /// Installs or clears a shared learned cardinality estimator handle.
    pub fn set_shared_estimator(&self, estimator: Option<Arc<CardinalityEstimator>>) {
        HAS_ESTIMATOR.store(estimator.is_some(), Ordering::Relaxed);
        *self.estimator.write().unwrap() = estimator;
    }

    /// Loads an MSCN/JGMP model from disk and installs it as the active estimator.
    pub fn load_model(&self, path: &str, bitmap_type: BitmapType) -> Result<(), String> {
        let est = CardinalityEstimator::load(path, bitmap_type).map_err(|e| e.to_string())?;
        self.set_estimator(Some(est));
        Ok(())
    }
}

static LCE_STATE: OnceLock<LceGlobalState> = OnceLock::new();

/// Returns the process-wide shared LCE state.
pub fn lce_global_state() -> &'static LceGlobalState {
    LCE_STATE.get_or_init(LceGlobalState::new)
}

/// Lazily reconstructs a column-complete profile for a child of a downstream operator
/// (`Aggregation`, `Limit`, non-inner `Join`) while preserving any LCE-estimated row count.
///
/// Inner-join SPJ subplans stay lightweight (`unknown_for_columns`) until a downstream operator
/// actually needs column NDVs or equivalence classes.
fn resolve_child_profile_for_downstream(
    ctx: &QueryContext,
    analyses: &mut AnalysisContext,
    child: Operator,
) -> AnalysisResult<Arc<CardinalityProfile>> {
    let v1_prof = CardinalityEstimationV1::get_shared(ctx, analyses, child)?;
    let lce_prof = LceCardinalityEstimation::get_shared(ctx, analyses, child)?;
    if (lce_prof.rows.value - v1_prof.rows.value).abs() <= f64::EPSILON {
        return Ok(v1_prof);
    }
    // Only rescale if the LCE profile actually replaced V1's column profiles with unknowns.
    if lce_prof.equivalence_classes.is_empty() && !v1_prof.columns.is_empty() {
        return Ok(Arc::new(v1_prof.with_rescaled_rows(lce_prof.rows.value)));
    }
    Ok(lce_prof)
}

/// An `Analyzable` pass providing learned MSCN/JGMP cardinality estimation.
///
/// Inner-join SPJ subplans emit lightweight `unknown_for_columns` profiles during join
/// enumeration so column-profile cloning overhead is avoided. Downstream operators outside
/// SPJ scope (`Aggregation`, `Limit`, non-inner `Join`) lazily reconstruct and rescale V1
/// column profiles to match the LCE-estimated child row count.
#[derive(Default)]
pub struct LceCardinalityEstimation {
    state: OperatorAnalysisState<Arc<CardinalityProfile>>,
}

impl CachedAnalysis for LceCardinalityEstimation {
    type Output = Arc<CardinalityProfile>;

    fn state(&self) -> &OperatorAnalysisState<Self::Output> {
        &self.state
    }

    fn compute(
        &self,
        ctx: &QueryContext,
        analyses: &mut AnalysisContext,
        op: Operator,
    ) -> AnalysisResult<Self::Output> {
        let rt = analyses.lce_runtime().cloned();
        let record_passthrough = || {
            if let Some(ref r) = rt {
                r.passthroughs.fetch_add(1, Ordering::Relaxed);
            } else {
                LCE_PASSTHROUGHS.fetch_add(1, Ordering::Relaxed);
            }
        };
        let record_hit = || {
            if let Some(ref r) = rt {
                r.hits.fetch_add(1, Ordering::Relaxed);
            } else {
                LCE_HITS.fetch_add(1, Ordering::Relaxed);
            }
        };
        let record_fallback = || {
            if let Some(ref r) = rt {
                r.fallbacks.fetch_add(1, Ordering::Relaxed);
            } else {
                LCE_FALLBACKS.fetch_add(1, Ordering::Relaxed);
            }
        };

        // Operators outside MSCN/JGMP scope: lazily reconstruct child column profiles
        // rescaled to the child's LCE row count when applicable.
        match op.get(ctx) {
            OperatorData::Aggregation(data) => {
                record_passthrough();
                let input = resolve_child_profile_for_downstream(ctx, analyses, data.input)?;
                let input_facts = LogicalFactsAnalysis::get_shared(ctx, analyses, data.input)?;
                let config = analyses.cardinality_estimation_config();
                return Ok(Arc::new(estimate_aggregation_from_input(
                    &input,
                    &input_facts,
                    data,
                    ctx,
                    &config,
                )));
            }
            OperatorData::Limit(data) => {
                record_passthrough();
                let input = resolve_child_profile_for_downstream(ctx, analyses, data.input)?;
                return Ok(Arc::new(estimate_limit_from_input(&input, data)));
            }
            OperatorData::ConstScan(_) | OperatorData::TableFunction(_) => {
                record_passthrough();
                return CardinalityEstimationV1::get_shared(ctx, analyses, op);
            }
            _ => {}
        }

        let features = LceFeatureExtractor::extract(op, ctx);
        if features.unsupported {
            record_passthrough();
            if let OperatorData::Join(data) = op.get(ctx) {
                let left = resolve_child_profile_for_downstream(ctx, analyses, data.outer)?;
                let right = resolve_child_profile_for_downstream(ctx, analyses, data.inner)?;
                return Ok(Arc::new(estimate_join_from_inputs(
                    &left, &right, data, ctx, analyses,
                )));
            }
            return CardinalityEstimationV1::get_shared(ctx, analyses, op);
        }

        let use_v1_light = match &rt {
            Some(r) => r.is_v1_light_mode() && r.estimator().is_none(),
            None => is_v1_light_mode() && analyses.lce_estimator().is_none(),
        };
        if use_v1_light && !features.tables.is_empty() {
            let (sig, _) = canonical_resolved_signature(
                &features.tables,
                &features.joins,
                &features.predicates,
            );
            let cached = match &rt {
                Some(r) => r.v1_light_get(&sig),
                None => v1_light_cache()
                    .read()
                    .ok()
                    .and_then(|g| g.get(&sig).copied()),
            };
            let clamped_rows = if let Some(rows) = cached {
                record_hit();
                rows.max(1.0)
            } else {
                record_fallback();
                let prof = CardinalityEstimationV1::get_shared(ctx, analyses, op)?;
                let rows = prof.rows.value.max(1.0);
                match &rt {
                    Some(r) => r.v1_light_insert(sig, rows),
                    None => {
                        if let Ok(mut g) = v1_light_cache().write() {
                            g.insert(sig, rows);
                        }
                    }
                }
                rows
            };
            record_raw_estimate(analyses, op, clamped_rows);
            let output_columns = analyses.get::<AvailableColumns>(ctx, op)?;
            return Ok(Arc::new(CardinalityProfile::unknown_for_columns(
                clamped_rows,
                output_columns,
            )));
        }

        let pred_rows = if !features.tables.is_empty() {
            let estimator = match &rt {
                Some(r) => r.estimator(),
                None => analyses
                    .lce_estimator()
                    .cloned()
                    .or_else(|| lce_global_state().estimator()),
            };
            if let Some(estimator) = estimator {
                let query = SubplanQuery {
                    query_name: None,
                    tables: features.tables.clone(),
                    predicates: features.predicates.clone(),
                    joins: features.joins.clone(),
                };
                estimator.estimate_one(&query).ok()
            } else {
                None
            }
        } else {
            None
        };

        if let Some(pred_rows) = pred_rows {
            record_hit();
            let clamped_rows = pred_rows.max(1.0);
            record_raw_estimate(analyses, op, clamped_rows);
            let output_columns = analyses.get::<AvailableColumns>(ctx, op)?;
            return Ok(Arc::new(CardinalityProfile::unknown_for_columns(
                clamped_rows,
                output_columns,
            )));
        }

        record_fallback();
        // Fallback to V1 analytical estimates.
        let prof = CardinalityEstimationV1::get_shared(ctx, analyses, op)?;
        record_raw_estimate(analyses, op, prof.rows.value);
        Ok(prof)
    }
}

impl Analysis for LceCardinalityEstimation {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn clear(&self) {
        self.clear_cache();
    }
}

impl Analyzable for LceCardinalityEstimation {
    type Value = CardinalityProfile;

    fn get(
        ctx: &QueryContext,
        analyses: &mut AnalysisContext,
        op: Operator,
    ) -> AnalysisResult<Self::Value> {
        Ok(Self::get_shared(ctx, analyses, op)?.as_ref().clone())
    }
}

impl LceCardinalityEstimation {
    pub(crate) fn get_shared(
        ctx: &QueryContext,
        analyses: &mut AnalysisContext,
        op: Operator,
    ) -> AnalysisResult<Arc<CardinalityProfile>> {
        let analysis = analyses.registry_entry::<Self>();
        typed_analysis::<Self>(&analysis)?.get_cached(ctx, analyses, op)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ColumnData, DataType, MemoryCatalog, Scan, Selection, TableRef};

    #[test]
    fn test_extract_in_list_and_unary_predicates() {
        let mut ctx = QueryContext::new();
        let col_data =
            ColumnData::with_qualifier("genre".to_string(), DataType::Utf8, "t".to_string());
        let col = col_data.add(&mut ctx);

        let col_ref = ExprData::ColumnRef(col).add(&mut ctx);
        let lit1 = ExprData::Literal(ScalarValue::Utf8("action".to_string())).add(&mut ctx);
        let lit2 = ExprData::Literal(ScalarValue::Utf8("thriller".to_string())).add(&mut ctx);

        let eq1 = ExprData::Binary {
            op: BinaryOp::Eq,
            left: col_ref,
            right: lit1,
        }
        .add(&mut ctx);
        let eq2 = ExprData::Binary {
            op: BinaryOp::Eq,
            left: col_ref,
            right: lit2,
        }
        .add(&mut ctx);

        let or_in = ExprData::Nary {
            op: NaryOp::Or,
            exprs: vec![eq1, eq2],
        }
        .add(&mut ctx);

        let aliases = AliasResolution::default();
        let mut features = LceFeatures::default();
        LceFeatureExtractor::extract_predicates_from_expr(
            or_in,
            &ctx,
            &aliases,
            None,
            &mut features,
        );
        assert_eq!(features.predicates.len(), 1);
        assert_eq!(features.predicates[0].operator, "in");
        assert_eq!(features.predicates[0].column, "t.genre");

        let is_not_null = ExprData::Unary {
            op: UnaryOp::IsNotNull,
            expr: col_ref,
        }
        .add(&mut ctx);
        let mut unary_feats = LceFeatures::default();
        LceFeatureExtractor::extract_predicates_from_expr(
            is_not_null,
            &ctx,
            &aliases,
            None,
            &mut unary_feats,
        );
        assert_eq!(unary_feats.predicates.len(), 1);
        assert_eq!(unary_feats.predicates[0].operator, "is_not_null");
    }

    #[test]
    fn test_mscn_cardinality_estimation_fallback_and_cache() {
        let mut ctx = QueryContext::new();
        let col = ColumnData::with_qualifier("id".to_string(), DataType::Int64, "t".to_string())
            .add(&mut ctx);
        let scan = OperatorData::Scan(Scan {
            execution: crate::Execution::Logical,
            table: TableRef::bare("title"),
            columns: vec![col],
        })
        .add(&mut ctx);
        let pred = ExprData::Binary {
            op: BinaryOp::Gt,
            left: ExprData::ColumnRef(col).add(&mut ctx),
            right: ExprData::Literal(ScalarValue::Int64(10)).add(&mut ctx),
        }
        .add(&mut ctx);
        let sel = OperatorData::Selection(Selection {
            execution: crate::Execution::Logical,
            predicate: pred,
            input: scan,
        })
        .add(&mut ctx);

        let catalog = Arc::new(MemoryCatalog::new("default", "public"));
        let schema = Arc::new(arrow_schema::Schema::new(vec![arrow_schema::Field::new(
            "id",
            DataType::Int64,
            false,
        )]));
        crate::Catalog::create_table(catalog.as_ref(), TableRef::bare("title"), schema, None)
            .unwrap();
        let mut analyses = AnalysisContext::new(catalog);

        // With no estimator installed (or cleared), LceCardinalityEstimation falls back to V1.
        let est = CardinalityEstimator::new_cold_start_from_schema(
            &["title".to_string()],
            std::collections::HashMap::new(),
            &[],
            BitmapType::None,
            Some(16),
            Some(1),
        );
        let state = lce_global_state();
        state.set_estimator(Some(est));
        assert!(is_lce_active());

        let feats = LceFeatureExtractor::extract(sel, &ctx);
        assert_eq!(feats.tables, vec!["title".to_string()]);
        assert_eq!(feats.predicates.len(), 1);

        // Cold-start estimator marks unseen tables -> falls back cleanly to V1 without error.
        let prof1 = LceCardinalityEstimation::get_shared(&ctx, &mut analyses, sel).unwrap();
        let prof2 = LceCardinalityEstimation::get_shared(&ctx, &mut analyses, sel).unwrap();
        assert!(Arc::ptr_eq(&prof1, &prof2));

        // Clean up global state for other tests.
        state.set_estimator(None);
        assert!(!is_lce_active());
    }

    #[test]
    fn test_extract_resolves_custom_aliases_and_self_joins() {
        use crate::{Join, JoinType, Rename};

        // Case A: Join(Rename("u", Selection(u.age > 30, Scan("users"))), Rename("o", Scan("orders")))
        let mut ctx = QueryContext::new();
        let u_pk_raw =
            ColumnData::with_qualifier("user_pk".to_string(), DataType::Int64, "users".to_string())
                .add(&mut ctx);
        let u_age_raw =
            ColumnData::with_qualifier("age".to_string(), DataType::Int64, "users".to_string())
                .add(&mut ctx);
        let users_scan = OperatorData::Scan(Scan {
            execution: crate::Execution::Logical,
            table: TableRef::bare("users"),
            columns: vec![u_pk_raw, u_age_raw],
        })
        .add(&mut ctx);
        let u_pk =
            ColumnData::with_qualifier("user_pk".to_string(), DataType::Int64, "u".to_string())
                .add(&mut ctx);
        let u_age = ColumnData::with_qualifier("age".to_string(), DataType::Int64, "u".to_string())
            .add(&mut ctx);
        let users_renamed = OperatorData::Rename(Rename {
            execution: crate::Execution::Logical,
            alias: "u".to_string(),
            defs: vec![(u_pk, u_pk_raw), (u_age, u_age_raw)],
            input: users_scan,
        })
        .add(&mut ctx);
        let age_pred = ExprData::Binary {
            op: BinaryOp::Gt,
            left: ExprData::ColumnRef(u_age).add(&mut ctx),
            right: ExprData::Literal(ScalarValue::Int64(30)).add(&mut ctx),
        }
        .add(&mut ctx);
        let users_sel = OperatorData::Selection(Selection {
            execution: crate::Execution::Logical,
            predicate: age_pred,
            input: users_renamed,
        })
        .add(&mut ctx);

        let o_buyer_raw = ColumnData::with_qualifier(
            "buyer_id".to_string(),
            DataType::Int64,
            "orders".to_string(),
        )
        .add(&mut ctx);
        let orders_scan = OperatorData::Scan(Scan {
            execution: crate::Execution::Logical,
            table: TableRef::bare("orders"),
            columns: vec![o_buyer_raw],
        })
        .add(&mut ctx);
        let o_buyer =
            ColumnData::with_qualifier("buyer_id".to_string(), DataType::Int64, "o".to_string())
                .add(&mut ctx);
        let orders_renamed = OperatorData::Rename(Rename {
            execution: crate::Execution::Logical,
            alias: "o".to_string(),
            defs: vec![(o_buyer, o_buyer_raw)],
            input: orders_scan,
        })
        .add(&mut ctx);

        let join_on = ExprData::Binary {
            op: BinaryOp::Eq,
            left: ExprData::ColumnRef(u_pk).add(&mut ctx),
            right: ExprData::ColumnRef(o_buyer).add(&mut ctx),
        }
        .add(&mut ctx);
        let join_op = OperatorData::Join(Join {
            execution: crate::Execution::Logical,
            join_type: JoinType::Inner,
            on: join_on,
            outer: users_sel,
            inner: orders_renamed,
        })
        .add(&mut ctx);

        let feats = LceFeatureExtractor::extract(join_op, &ctx);
        assert_eq!(feats.tables, vec!["orders", "users"]);
        assert_eq!(feats.joins, vec!["orders.buyer_id = users.user_pk"]);
        assert_eq!(feats.predicates.len(), 1);
        assert_eq!(feats.predicates[0].column, "users.age");

        // Case B: Self-join with custom aliases u1 / u2
        let mut ctx2 = QueryContext::new();
        let pk1_raw =
            ColumnData::with_qualifier("user_pk".to_string(), DataType::Int64, "users".to_string())
                .add(&mut ctx2);
        let age1_raw =
            ColumnData::with_qualifier("age".to_string(), DataType::Int64, "users".to_string())
                .add(&mut ctx2);
        let scan1 = OperatorData::Scan(Scan {
            execution: crate::Execution::Logical,
            table: TableRef::bare("users"),
            columns: vec![pk1_raw, age1_raw],
        })
        .add(&mut ctx2);
        let p1 = ExprData::Binary {
            op: BinaryOp::Gt,
            left: ExprData::ColumnRef(age1_raw).add(&mut ctx2),
            right: ExprData::Literal(ScalarValue::Int64(30)).add(&mut ctx2),
        }
        .add(&mut ctx2);
        let sel1 = OperatorData::Selection(Selection {
            execution: crate::Execution::Logical,
            predicate: p1,
            input: scan1,
        })
        .add(&mut ctx2);
        let pk1 =
            ColumnData::with_qualifier("user_pk".to_string(), DataType::Int64, "u1".to_string())
                .add(&mut ctx2);
        let age1 = ColumnData::with_qualifier("age".to_string(), DataType::Int64, "u1".to_string())
            .add(&mut ctx2);
        let ren1 = OperatorData::Rename(Rename {
            execution: crate::Execution::Logical,
            alias: "u1".to_string(),
            defs: vec![(pk1, pk1_raw), (age1, age1_raw)],
            input: sel1,
        })
        .add(&mut ctx2);

        let mgr2_raw =
            ColumnData::with_qualifier("mgr_id".to_string(), DataType::Int64, "users".to_string())
                .add(&mut ctx2);
        let age2_raw =
            ColumnData::with_qualifier("age".to_string(), DataType::Int64, "users".to_string())
                .add(&mut ctx2);
        let scan2 = OperatorData::Scan(Scan {
            execution: crate::Execution::Logical,
            table: TableRef::bare("users"),
            columns: vec![mgr2_raw, age2_raw],
        })
        .add(&mut ctx2);
        let p2 = ExprData::Binary {
            op: BinaryOp::Lt,
            left: ExprData::ColumnRef(age2_raw).add(&mut ctx2),
            right: ExprData::Literal(ScalarValue::Int64(50)).add(&mut ctx2),
        }
        .add(&mut ctx2);
        let sel2 = OperatorData::Selection(Selection {
            execution: crate::Execution::Logical,
            predicate: p2,
            input: scan2,
        })
        .add(&mut ctx2);
        let mgr2 =
            ColumnData::with_qualifier("mgr_id".to_string(), DataType::Int64, "u2".to_string())
                .add(&mut ctx2);
        let age2 = ColumnData::with_qualifier("age".to_string(), DataType::Int64, "u2".to_string())
            .add(&mut ctx2);
        let ren2 = OperatorData::Rename(Rename {
            execution: crate::Execution::Logical,
            alias: "u2".to_string(),
            defs: vec![(mgr2, mgr2_raw), (age2, age2_raw)],
            input: sel2,
        })
        .add(&mut ctx2);

        let self_on = ExprData::Binary {
            op: BinaryOp::Eq,
            left: ExprData::ColumnRef(pk1).add(&mut ctx2),
            right: ExprData::ColumnRef(mgr2).add(&mut ctx2),
        }
        .add(&mut ctx2);
        let self_join = OperatorData::Join(Join {
            execution: crate::Execution::Logical,
            join_type: JoinType::Inner,
            on: self_on,
            outer: ren1,
            inner: ren2,
        })
        .add(&mut ctx2);

        let self_feats = LceFeatureExtractor::extract(self_join, &ctx2);
        assert_eq!(self_feats.tables, vec!["users", "users_2"]);
        assert_eq!(self_feats.joins, vec!["users.user_pk = users_2.mgr_id"]);
        let mut pred_cols: Vec<&str> = self_feats
            .predicates
            .iter()
            .map(|p| p.column.as_str())
            .collect();
        pred_cols.sort();
        assert_eq!(pred_cols, vec!["users.age", "users_2.age"]);
    }

    #[test]
    fn test_extract_catalog_key_constraints() {
        use crate::{
            BoundedVec, Catalog, ForeignKey, TableConstraints, TableStatistics, UniqueKey,
        };

        let catalog = MemoryCatalog::new("default", "public");
        let users_schema = Arc::new(arrow_schema::Schema::new(vec![arrow_schema::Field::new(
            "user_pk",
            DataType::Int64,
            false,
        )]));
        let orders_schema = Arc::new(arrow_schema::Schema::new(vec![arrow_schema::Field::new(
            "buyer_id",
            DataType::Int64,
            false,
        )]));
        catalog
            .create_table(TableRef::bare("users"), users_schema, None)
            .unwrap();
        catalog
            .create_table(TableRef::bare("orders"), orders_schema, None)
            .unwrap();
        catalog
            .set_table_statistics(
                TableRef::bare("users"),
                TableStatistics {
                    row_count: Some(100),
                    size_bytes: None,
                    column_statistics: Default::default(),
                    constraints: TableConstraints {
                        unique_keys: BoundedVec::try_new(vec![
                            UniqueKey::try_new(vec!["user_pk".to_string()]).unwrap(),
                        ])
                        .unwrap(),
                        foreign_keys: BoundedVec::default(),
                    },
                },
            )
            .unwrap();
        catalog
            .set_table_statistics(
                TableRef::bare("orders"),
                TableStatistics {
                    row_count: Some(500),
                    size_bytes: None,
                    column_statistics: Default::default(),
                    constraints: TableConstraints {
                        unique_keys: BoundedVec::default(),
                        foreign_keys: BoundedVec::try_new(vec![
                            ForeignKey::try_new(
                                vec!["buyer_id".to_string()],
                                TableRef::bare("users"),
                                vec!["user_pk".to_string()],
                            )
                            .unwrap(),
                        ])
                        .unwrap(),
                    },
                },
            )
            .unwrap();

        let (pks, fks) =
            extract_catalog_key_constraints(&catalog, &["users".to_string(), "orders".to_string()]);
        assert_eq!(pks, vec![("users".to_string(), "user_pk".to_string())]);
        assert_eq!(
            fks,
            vec![(
                "orders".to_string(),
                "buyer_id".to_string(),
                "users".to_string(),
                "user_pk".to_string(),
            )]
        );
    }

    #[test]
    fn test_extract_unaliased_self_join_and_derived_table_rename() {
        use crate::{Join, JoinType, Rename};

        // Case 1: Unaliased self-join resolves distinct instances via scan.columns.
        let mut ctx = QueryContext::new();
        let c1 =
            ColumnData::with_qualifier("user_pk".to_string(), DataType::Int64, "users".to_string())
                .add(&mut ctx);
        let c2 =
            ColumnData::with_qualifier("mgr_id".to_string(), DataType::Int64, "users".to_string())
                .add(&mut ctx);
        let scan1 = OperatorData::Scan(Scan {
            execution: crate::Execution::Logical,
            table: TableRef::bare("users"),
            columns: vec![c1],
        })
        .add(&mut ctx);
        let scan2 = OperatorData::Scan(Scan {
            execution: crate::Execution::Logical,
            table: TableRef::bare("users"),
            columns: vec![c2],
        })
        .add(&mut ctx);
        let on = ExprData::Binary {
            op: BinaryOp::Eq,
            left: ExprData::ColumnRef(c1).add(&mut ctx),
            right: ExprData::ColumnRef(c2).add(&mut ctx),
        }
        .add(&mut ctx);
        let join = OperatorData::Join(Join {
            execution: crate::Execution::Logical,
            join_type: JoinType::Inner,
            on,
            outer: scan1,
            inner: scan2,
        })
        .add(&mut ctx);

        let feats = LceFeatureExtractor::extract(join, &ctx);
        assert_eq!(feats.tables, vec!["users", "users_2"]);
        assert_eq!(feats.joins, vec!["users.user_pk = users_2.mgr_id"]);

        // Case 2: Derived-table Rename("sub", Join(Rename("u", Scan("users")), Rename("o", Scan("orders"))))
        // with Selection(sub.age > 30) above Rename resolves sub.age -> users.age.
        let mut ctx2 = QueryContext::new();
        let u_pk_raw =
            ColumnData::with_qualifier("user_pk".to_string(), DataType::Int64, "users".to_string())
                .add(&mut ctx2);
        let u_age_raw =
            ColumnData::with_qualifier("age".to_string(), DataType::Int64, "users".to_string())
                .add(&mut ctx2);
        let u_scan = OperatorData::Scan(Scan {
            execution: crate::Execution::Logical,
            table: TableRef::bare("users"),
            columns: vec![u_pk_raw, u_age_raw],
        })
        .add(&mut ctx2);
        let u_pk =
            ColumnData::with_qualifier("user_pk".to_string(), DataType::Int64, "u".to_string())
                .add(&mut ctx2);
        let u_age = ColumnData::with_qualifier("age".to_string(), DataType::Int64, "u".to_string())
            .add(&mut ctx2);
        let u_ren = OperatorData::Rename(Rename {
            execution: crate::Execution::Logical,
            alias: "u".to_string(),
            defs: vec![(u_pk, u_pk_raw), (u_age, u_age_raw)],
            input: u_scan,
        })
        .add(&mut ctx2);

        let o_buyer_raw = ColumnData::with_qualifier(
            "buyer_id".to_string(),
            DataType::Int64,
            "orders".to_string(),
        )
        .add(&mut ctx2);
        let o_scan = OperatorData::Scan(Scan {
            execution: crate::Execution::Logical,
            table: TableRef::bare("orders"),
            columns: vec![o_buyer_raw],
        })
        .add(&mut ctx2);
        let o_buyer =
            ColumnData::with_qualifier("buyer_id".to_string(), DataType::Int64, "o".to_string())
                .add(&mut ctx2);
        let o_ren = OperatorData::Rename(Rename {
            execution: crate::Execution::Logical,
            alias: "o".to_string(),
            defs: vec![(o_buyer, o_buyer_raw)],
            input: o_scan,
        })
        .add(&mut ctx2);

        let j_on = ExprData::Binary {
            op: BinaryOp::Eq,
            left: ExprData::ColumnRef(u_pk).add(&mut ctx2),
            right: ExprData::ColumnRef(o_buyer).add(&mut ctx2),
        }
        .add(&mut ctx2);
        let inner_join = OperatorData::Join(Join {
            execution: crate::Execution::Logical,
            join_type: JoinType::Inner,
            on: j_on,
            outer: u_ren,
            inner: o_ren,
        })
        .add(&mut ctx2);

        let sub_age =
            ColumnData::with_qualifier("age".to_string(), DataType::Int64, "sub".to_string())
                .add(&mut ctx2);
        let derived_ren = OperatorData::Rename(Rename {
            execution: crate::Execution::Logical,
            alias: "sub".to_string(),
            defs: vec![(sub_age, u_age)],
            input: inner_join,
        })
        .add(&mut ctx2);
        let pred = ExprData::Binary {
            op: BinaryOp::Gt,
            left: ExprData::ColumnRef(sub_age).add(&mut ctx2),
            right: ExprData::Literal(ScalarValue::Int64(30)).add(&mut ctx2),
        }
        .add(&mut ctx2);
        let top_sel = OperatorData::Selection(Selection {
            execution: crate::Execution::Logical,
            predicate: pred,
            input: derived_ren,
        })
        .add(&mut ctx2);

        let derived_feats = LceFeatureExtractor::extract(top_sel, &ctx2);
        assert_eq!(derived_feats.tables, vec!["orders", "users"]);
        assert_eq!(derived_feats.joins, vec!["orders.buyer_id = users.user_pk"]);
        assert_eq!(derived_feats.predicates.len(), 1);
        assert_eq!(derived_feats.predicates[0].column, "users.age");
    }

    #[test]
    fn test_extract_marks_wrappers_above_agg_limit_and_non_inner_joins_unsupported() {
        use crate::{Aggregation, Join, JoinType, Limit, Output, Projection, Sort};

        let mut ctx = QueryContext::new();
        let a_id = ColumnData::with_qualifier("id".to_string(), DataType::Int64, "a".to_string())
            .add(&mut ctx);
        let b_id = ColumnData::with_qualifier("id".to_string(), DataType::Int64, "b".to_string())
            .add(&mut ctx);
        let scan_a = OperatorData::Scan(Scan {
            execution: crate::Execution::Logical,
            table: TableRef::bare("a"),
            columns: vec![a_id],
        })
        .add(&mut ctx);
        let scan_b = OperatorData::Scan(Scan {
            execution: crate::Execution::Logical,
            table: TableRef::bare("b"),
            columns: vec![b_id],
        })
        .add(&mut ctx);

        // Non-inner joins must be flagged unsupported.
        for jt in [JoinType::LeftOuter, JoinType::LeftSemi, JoinType::LeftAnti] {
            let on = ExprData::Binary {
                op: BinaryOp::Eq,
                left: ExprData::ColumnRef(a_id).add(&mut ctx),
                right: ExprData::ColumnRef(b_id).add(&mut ctx),
            }
            .add(&mut ctx);
            let join = OperatorData::Join(Join {
                execution: crate::Execution::Logical,
                join_type: jt.clone(),
                on,
                outer: scan_a,
                inner: scan_b,
            })
            .add(&mut ctx);
            let feats = LceFeatureExtractor::extract(join, &ctx);
            assert!(
                feats.unsupported,
                "expected {jt:?} join to be marked unsupported"
            );
        }

        // Output / Projection / Sort above Aggregation or Limit must be flagged unsupported.
        let agg = OperatorData::Aggregation(Aggregation {
            execution: crate::Execution::Logical,
            keys: vec![],
            aggregates: vec![],
            input: scan_a,
        })
        .add(&mut ctx);
        let out_agg = OperatorData::Output(Output {
            execution: crate::Execution::Logical,
            input: agg,
        })
        .add(&mut ctx);
        assert!(LceFeatureExtractor::extract(out_agg, &ctx).unsupported);

        let lim = OperatorData::Limit(Limit {
            execution: crate::Execution::Logical,
            offset: 0,
            fetch: Some(10),
            input: scan_a,
        })
        .add(&mut ctx);
        let proj_lim = OperatorData::Projection(Projection {
            execution: crate::Execution::Logical,
            columns: vec![a_id],
            input: lim,
        })
        .add(&mut ctx);
        let sort_lim = OperatorData::Sort(Sort {
            execution: crate::Execution::Logical,
            keys: vec![],
            input: proj_lim,
        })
        .add(&mut ctx);
        assert!(LceFeatureExtractor::extract(sort_lim, &ctx).unsupported);

        // Context-local estimator activates LCE without touching global state, and
        // still falls through to V1 for wrapped Limit.
        let catalog = Arc::new(MemoryCatalog::new("default", "public"));
        let schema = Arc::new(arrow_schema::Schema::new(vec![arrow_schema::Field::new(
            "id",
            DataType::Int64,
            false,
        )]));
        crate::Catalog::create_table(catalog.as_ref(), TableRef::bare("a"), schema, None).unwrap();
        let est = Arc::new(CardinalityEstimator::new_cold_start_from_schema(
            &["a".to_string()],
            std::collections::HashMap::new(),
            &[],
            BitmapType::None,
            Some(16),
            Some(1),
        ));
        let mut analyses = AnalysisContext::new(catalog).with_lce_estimator(Some(est));
        assert!(is_lce_active_for(&analyses));
        let v1_prof = CardinalityEstimationV1::get_shared(&ctx, &mut analyses, sort_lim).unwrap();
        let lce_prof = LceCardinalityEstimation::get_shared(&ctx, &mut analyses, sort_lim).unwrap();
        assert_eq!(lce_prof.rows.value, v1_prof.rows.value);
    }

    #[test]
    fn test_extract_marks_unmodeled_predicates_unsupported() {
        use crate::{Join, JoinType, Selection};

        let mut ctx = QueryContext::new();
        let dim_id =
            ColumnData::with_qualifier("dim_id".to_string(), DataType::Int64, "fact".to_string())
                .add(&mut ctx);
        let b = ColumnData::with_qualifier("b".to_string(), DataType::Int64, "fact".to_string())
            .add(&mut ctx);
        let pat = ColumnData::with_qualifier("pat".to_string(), DataType::Utf8, "fact".to_string())
            .add(&mut ctx);
        let s = ColumnData::with_qualifier("s".to_string(), DataType::Utf8, "fact".to_string())
            .add(&mut ctx);
        let dim_pk =
            ColumnData::with_qualifier("id".to_string(), DataType::Int64, "dim".to_string())
                .add(&mut ctx);
        let dim_a = ColumnData::with_qualifier("a".to_string(), DataType::Int64, "dim".to_string())
            .add(&mut ctx);

        let scan_fact = OperatorData::Scan(Scan {
            execution: crate::Execution::Logical,
            table: TableRef::bare("fact"),
            columns: vec![dim_id, b, pat, s],
        })
        .add(&mut ctx);
        let scan_dim = OperatorData::Scan(Scan {
            execution: crate::Execution::Logical,
            table: TableRef::bare("dim"),
            columns: vec![dim_pk, dim_a],
        })
        .add(&mut ctx);

        // 1. Arithmetic predicate: b + dim_id = 3
        let b_ref = ExprData::ColumnRef(b).add(&mut ctx);
        let dim_id_ref = ExprData::ColumnRef(dim_id).add(&mut ctx);
        let add_expr = ExprData::Binary {
            op: BinaryOp::Add,
            left: b_ref,
            right: dim_id_ref,
        }
        .add(&mut ctx);
        let three = ExprData::Literal(ScalarValue::Int64(3)).add(&mut ctx);
        let arith_pred = ExprData::Binary {
            op: BinaryOp::Eq,
            left: add_expr,
            right: three,
        }
        .add(&mut ctx);
        let f_arith = OperatorData::Selection(Selection {
            execution: crate::Execution::Logical,
            predicate: arith_pred,
            input: scan_fact,
        })
        .add(&mut ctx);
        assert!(
            LceFeatureExtractor::extract(f_arith, &ctx).unsupported,
            "arithmetic predicate b + dim_id = 3 must be marked unsupported"
        );

        // 2. Non-literal LIKE pattern: s LIKE pat
        let s_ref = ExprData::ColumnRef(s).add(&mut ctx);
        let pat_ref = ExprData::ColumnRef(pat).add(&mut ctx);
        let like_expr = ExprData::Like {
            negated: false,
            expr: s_ref,
            pattern: pat_ref,
            case_insensitive: false,
        }
        .add(&mut ctx);
        let f_like = OperatorData::Selection(Selection {
            execution: crate::Execution::Logical,
            predicate: like_expr,
            input: scan_fact,
        })
        .add(&mut ctx);
        assert!(
            LceFeatureExtractor::extract(f_like, &ctx).unsupported,
            "non-literal LIKE pattern must be marked unsupported"
        );

        // 3. Unsupported binary operator: b + 1
        let one = ExprData::Literal(ScalarValue::Int64(1)).add(&mut ctx);
        let unsupported_bin = ExprData::Binary {
            op: BinaryOp::Add,
            left: ExprData::ColumnRef(b).add(&mut ctx),
            right: one,
        }
        .add(&mut ctx);
        let f_bin = OperatorData::Selection(Selection {
            execution: crate::Execution::Logical,
            predicate: unsupported_bin,
            input: scan_fact,
        })
        .add(&mut ctx);
        assert!(
            LceFeatureExtractor::extract(f_bin, &ctx).unsupported,
            "unsupported binary op must be marked unsupported"
        );

        // 4. Non-equi join residual: fact.b + dim.a = 3
        let join_sum = ExprData::Binary {
            op: BinaryOp::Add,
            left: ExprData::ColumnRef(b).add(&mut ctx),
            right: ExprData::ColumnRef(dim_a).add(&mut ctx),
        }
        .add(&mut ctx);
        let join_on_arith = ExprData::Binary {
            op: BinaryOp::Eq,
            left: join_sum,
            right: ExprData::Literal(ScalarValue::Int64(3)).add(&mut ctx),
        }
        .add(&mut ctx);
        let j_arith = OperatorData::Join(Join {
            execution: crate::Execution::Logical,
            join_type: JoinType::Inner,
            on: join_on_arith,
            outer: scan_dim,
            inner: scan_fact,
        })
        .add(&mut ctx);
        assert!(
            LceFeatureExtractor::extract(j_arith, &ctx).unsupported,
            "non-equi join residual must be marked unsupported"
        );

        // 5. Cross-table OR predicate: dim.a = 1 OR fact.b = 2
        let eq_on = ExprData::Binary {
            op: BinaryOp::Eq,
            left: ExprData::ColumnRef(dim_pk).add(&mut ctx),
            right: ExprData::ColumnRef(dim_id).add(&mut ctx),
        }
        .add(&mut ctx);
        let j_inner = OperatorData::Join(Join {
            execution: crate::Execution::Logical,
            join_type: JoinType::Inner,
            on: eq_on,
            outer: scan_dim,
            inner: scan_fact,
        })
        .add(&mut ctx);
        let dim_eq = ExprData::Binary {
            op: BinaryOp::Eq,
            left: ExprData::ColumnRef(dim_a).add(&mut ctx),
            right: ExprData::Literal(ScalarValue::Int64(1)).add(&mut ctx),
        }
        .add(&mut ctx);
        let fact_eq = ExprData::Binary {
            op: BinaryOp::Eq,
            left: ExprData::ColumnRef(b).add(&mut ctx),
            right: ExprData::Literal(ScalarValue::Int64(2)).add(&mut ctx),
        }
        .add(&mut ctx);
        let cross_or = ExprData::Nary {
            op: NaryOp::Or,
            exprs: vec![dim_eq, fact_eq],
        }
        .add(&mut ctx);
        let f_or = OperatorData::Selection(Selection {
            execution: crate::Execution::Logical,
            predicate: cross_or,
            input: j_inner,
        })
        .add(&mut ctx);
        assert!(
            LceFeatureExtractor::extract(f_or, &ctx).unsupported,
            "cross-table OR predicate must be marked unsupported"
        );
    }

    #[test]
    fn test_estimate_recorder_and_v1_light_mode() {
        let mut ctx = QueryContext::new();
        let a_id =
            ColumnData::with_qualifier("id".to_string(), DataType::Int64, "items".to_string())
                .add(&mut ctx);
        let scan = OperatorData::Scan(Scan {
            execution: crate::Execution::Logical,
            table: TableRef::bare("items"),
            columns: vec![a_id],
        })
        .add(&mut ctx);
        ctx.set_root(scan);

        let catalog = Arc::new(MemoryCatalog::new("default", "public"));
        let schema = Arc::new(arrow_schema::Schema::new(vec![arrow_schema::Field::new(
            "id",
            DataType::Int64,
            false,
        )]));
        crate::Catalog::create_table(catalog.as_ref(), TableRef::bare("items"), schema, None)
            .unwrap();
        crate::Catalog::set_table_statistics(
            catalog.as_ref(),
            TableRef::bare("items"),
            crate::TableStatistics {
                row_count: Some(250),
                size_bytes: None,
                column_statistics: Default::default(),
                constraints: Default::default(),
            },
        )
        .unwrap();

        // 1. Recorder captures raw V1 estimate inside CardinalityEstimationV1::compute.
        let rec: EstimateRecorder = Arc::new(Mutex::new(std::collections::HashMap::new()));
        let mut analyses = AnalysisContext::new(Arc::clone(&catalog) as Arc<dyn crate::Catalog>)
            .with_estimate_recorder(Some(Arc::clone(&rec)));
        let _v1_prof = CardinalityEstimationV1::get_shared(&ctx, &mut analyses, scan).unwrap();
        let (expected_sig, _) = canonical_resolved_signature(&["items".to_string()], &[], &[]);
        let materialized = materialize_recorded_estimates(&ctx, &rec.lock().unwrap());
        assert_eq!(materialized.get(&expected_sig).copied(), Some(250.0));

        // 2. v1_light mode returns unknown_for_columns and caches across AnalysisContexts.
        clear_v1_light_cache();
        set_v1_light_mode(true);
        let rec2: EstimateRecorder = Arc::new(Mutex::new(std::collections::HashMap::new()));
        let mut light_analyses =
            AnalysisContext::new(catalog).with_estimate_recorder(Some(Arc::clone(&rec2)));
        assert!(is_lce_active_for(&light_analyses));
        let light_prof =
            LceCardinalityEstimation::get_shared(&ctx, &mut light_analyses, scan).unwrap();
        set_v1_light_mode(false);
        clear_v1_light_cache();

        assert_eq!(light_prof.rows.value, 250.0);
        let materialized2 = materialize_recorded_estimates(&ctx, &rec2.lock().unwrap());
        assert_eq!(materialized2.get(&expected_sig).copied(), Some(250.0));
    }

    #[test]
    fn test_lce_runtime_isolates_concurrent_contexts() {
        let mut ctx = QueryContext::new();
        let id = ColumnData::with_qualifier("id".to_string(), DataType::Int64, "items".to_string())
            .add(&mut ctx);
        let scan = OperatorData::Scan(Scan {
            execution: crate::Execution::Logical,
            table: TableRef::bare("items"),
            columns: vec![id],
        })
        .add(&mut ctx);
        ctx.set_root(scan);

        let catalog = Arc::new(MemoryCatalog::new("default", "public"));
        let schema = Arc::new(arrow_schema::Schema::new(vec![arrow_schema::Field::new(
            "id",
            DataType::Int64,
            false,
        )]));
        crate::Catalog::create_table(catalog.as_ref(), TableRef::bare("items"), schema, None)
            .unwrap();
        crate::Catalog::set_table_statistics(
            catalog.as_ref(),
            TableRef::bare("items"),
            crate::TableStatistics {
                row_count: Some(500),
                size_bytes: None,
                column_statistics: Default::default(),
                constraints: Default::default(),
            },
        )
        .unwrap();

        let est = Arc::new(CardinalityEstimator::new_cold_start_from_schema(
            &["other_tbl".to_string()],
            std::collections::HashMap::new(),
            &[],
            BitmapType::None,
            Some(16),
            Some(1),
        ));

        let rt_light = Arc::new(LceRuntime::with_v1_light_mode(true));
        let rt_est = Arc::new(LceRuntime::with_estimator(Arc::clone(&est)));
        let rec_est: EstimateRecorder = Arc::new(Mutex::new(std::collections::HashMap::new()));
        rt_est.set_estimate_recorder(Some(Arc::clone(&rec_est)));

        let cat1 = Arc::clone(&catalog) as Arc<dyn crate::Catalog>;
        let cat2 = Arc::clone(&catalog) as Arc<dyn crate::Catalog>;
        let ctx1 = ctx.clone();
        let ctx2 = ctx.clone();
        let rt1 = Arc::clone(&rt_light);
        let rt2 = Arc::clone(&rt_est);

        let h1 = std::thread::spawn(move || {
            let mut a = AnalysisContext::new(cat1).with_lce_runtime(Some(rt1));
            assert!(is_lce_active_for(&a));
            let p1 = LceCardinalityEstimation::get_shared(&ctx1, &mut a, scan).unwrap();
            let a2 = a.fork();
            let mut a2 = a2;
            let p2 = LceCardinalityEstimation::get_shared(&ctx1, &mut a2, scan).unwrap();
            (p1.rows.value, p2.rows.value)
        });
        let h2 = std::thread::spawn(move || {
            let mut a = AnalysisContext::new(cat2).with_lce_runtime(Some(rt2));
            assert!(is_lce_active_for(&a));
            let p = LceCardinalityEstimation::get_shared(&ctx2, &mut a, scan).unwrap();
            p.rows.value
        });

        let (r1, r2) = h1.join().unwrap();
        let r_est = h2.join().unwrap();
        assert_eq!((r1, r2), (500.0, 500.0));
        assert!(r_est >= 1.0);

        let s_light = rt_light.stats();
        assert_eq!(s_light.fallbacks, 1);
        assert_eq!(s_light.hits, 1);
        assert_eq!(s_light.unseen_tables, 0);

        let s_est = rt_est.stats();
        assert!(s_est.unseen_tables >= 1);
        assert!(!rec_est.lock().unwrap().is_empty());
    }

    #[test]
    fn test_downstream_aggregation_and_limit_lazily_preserve_column_profiles() {
        use crate::{Aggregation, Limit};

        let mut ctx = QueryContext::new();
        let grp = ColumnData::with_qualifier("grp".to_string(), DataType::Int64, "t".to_string())
            .add(&mut ctx);
        let scan = OperatorData::Scan(Scan {
            execution: crate::Execution::Logical,
            table: TableRef::bare("t"),
            columns: vec![grp],
        })
        .add(&mut ctx);
        let key_expr = ExprData::ColumnRef(grp).add(&mut ctx);
        let agg = OperatorData::Aggregation(Aggregation {
            execution: crate::Execution::Logical,
            keys: vec![key_expr],
            aggregates: vec![],
            input: scan,
        })
        .add(&mut ctx);
        let lim = OperatorData::Limit(Limit {
            execution: crate::Execution::Logical,
            offset: 0,
            fetch: Some(1_000),
            input: scan,
        })
        .add(&mut ctx);
        ctx.set_root(agg);

        let catalog = Arc::new(MemoryCatalog::new("default", "public"));
        let schema = Arc::new(arrow_schema::Schema::new(vec![arrow_schema::Field::new(
            "grp",
            DataType::Int64,
            false,
        )]));
        crate::Catalog::create_table(catalog.as_ref(), TableRef::bare("t"), schema, None).unwrap();
        let mut col_stats = std::collections::BTreeMap::new();
        col_stats.insert(
            "grp".to_string(),
            crate::ColumnStatistics {
                lower_bound: None,
                upper_bound: None,
                frequency: Some(10_000),
                distinct: Some(500),
                distribution: None,
                sketches: None,
            },
        );
        crate::Catalog::set_table_statistics(
            catalog.as_ref(),
            TableRef::bare("t"),
            crate::TableStatistics {
                row_count: Some(10_000),
                size_bytes: None,
                column_statistics: col_stats,
                constraints: Default::default(),
            },
        )
        .unwrap();

        let mut est = CardinalityEstimator::new_cold_start_from_schema(
            &["t".to_string()],
            std::collections::HashMap::new(),
            &[],
            BitmapType::None,
            Some(16),
            Some(1),
        );
        est.set_fallback_unseen(false);
        est.set_check_experience(false);
        let rt = Arc::new(LceRuntime::with_estimator(Arc::new(est)));

        let mut analyses = AnalysisContext::new(catalog).with_lce_runtime(Some(rt));
        let scan_lce = LceCardinalityEstimation::get_shared(&ctx, &mut analyses, scan).unwrap();
        let agg_lce = LceCardinalityEstimation::get_shared(&ctx, &mut analyses, agg).unwrap();
        let lim_lce = LceCardinalityEstimation::get_shared(&ctx, &mut analyses, lim).unwrap();

        // Inner SPJ scan stays lightweight (unknown_for_columns caps NDV at 100.0).
        assert_eq!(
            scan_lce.columns.get(&grp).unwrap().distinct.value,
            100.0_f64.min(scan_lce.rows.value)
        );
        // Aggregation above scan lazily reconstructs catalog NDV (500), capped by LCE's row count.
        let expected_agg_rows = scan_lce.rows.value.clamp(1.0, 500.0);
        assert!(
            (agg_lce.rows.value - expected_agg_rows).abs() < 1e-6,
            "expected agg rows {expected_agg_rows}, got {} (scan_lce={})",
            agg_lce.rows.value,
            scan_lce.rows.value
        );
        // Limit above scan respects LCE's row count capped by fetch.
        assert!((lim_lce.rows.value - scan_lce.rows.value.min(1_000.0)).abs() < 1e-6);
    }

    #[test]
    fn test_canonical_resolved_signature_preserves_self_joins_and_table_names() {
        // 1. Self-join instances must NOT collapse into a single table.
        let (self_sig, self_key) = canonical_resolved_signature(
            &["movie_companies".into(), "movie_companies_2".into()],
            &["movie_companies.movie_id = movie_companies_2.movie_id".into()],
            &[Predicate {
                column: "movie_companies_2.company_type_id".into(),
                operator: "=".into(),
                value: PredicateValue::Int(2),
            }],
        );
        let (single_sig, single_key) = canonical_resolved_signature(
            &["movie_companies".into()],
            &[],
            &[Predicate {
                column: "movie_companies.company_type_id".into(),
                operator: "=".into(),
                value: PredicateValue::Int(2),
            }],
        );
        assert_eq!(self_key, "movie_companies,movie_companies_2");
        assert_eq!(single_key, "movie_companies");
        assert_ne!(self_sig, single_sig);

        // 2. Symmetric self-join instance numbering produces identical signatures.
        let (perm_sig, _) = canonical_resolved_signature(
            &["movie_companies_2".into(), "movie_companies".into()],
            &["movie_companies_2.movie_id = movie_companies.movie_id".into()],
            &[Predicate {
                column: "movie_companies.company_type_id".into(),
                operator: "=".into(),
                value: PredicateValue::Int(2),
            }],
        );
        assert_eq!(self_sig, perm_sig);

        // 3. Non-benchmark tables ending in digits or matching JOB/TPC-H shorthands stay distinct.
        let (s24, k24) = canonical_resolved_signature(&["sales_2024".into()], &[], &[]);
        let (s25, k25) = canonical_resolved_signature(&["sales_2025".into()], &[], &[]);
        assert_eq!(k24, "sales_2024");
        assert_eq!(k25, "sales_2025");
        assert_ne!(s24, s25);

        let (sc, kc) = canonical_resolved_signature(&["c".into()], &[], &[]);
        let (scust, kcust) = canonical_resolved_signature(&["customer".into()], &[], &[]);
        assert_eq!(kc, "c");
        assert_eq!(kcust, "customer");
        assert_ne!(sc, scust);

        // 4. v1_light cache must not alias `sales_2024` and `sales_2025` or `c` and `customer`.
        let rt = LceRuntime::with_v1_light_mode(true);
        rt.v1_light_insert(s24.clone(), 100.0);
        rt.v1_light_insert(s25.clone(), 200.0);
        assert_eq!(rt.v1_light_get(&s24), Some(100.0));
        assert_eq!(rt.v1_light_get(&s25), Some(200.0));
        rt.v1_light_insert(sc.clone(), 50.0);
        rt.v1_light_insert(scust.clone(), 500.0);
        assert_eq!(rt.v1_light_get(&sc), Some(50.0));
        assert_eq!(rt.v1_light_get(&scust), Some(500.0));
    }
}
