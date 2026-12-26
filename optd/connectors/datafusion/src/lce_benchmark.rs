//! Local benchmark harness comparing analytical `CardinalityEstimationV1`
//! (default and full-scan sketches) against learned cardinality estimators
//! (`mscn_sample_bm` and `jgmp`) using DataFusion 56 execution telemetry and
//! grouped/interleaved K-fold cross-validation or offline QueryRep training.

use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use datafusion::execution::memory_pool::GreedyMemoryPool;
use datafusion::execution::runtime_env::RuntimeEnvBuilder;
use datafusion::prelude::{SessionConfig, SessionContext};
pub use optd_core::lce::canonical_resolved_signature;
use optd_core::lce::{
    EstimateRecorder, LceRuntime, LceStats, clear_v1_light_cache, lce_global_state,
    reset_lce_stats, set_use_lce, set_v1_light_mode,
};
use serde::{Deserialize, Serialize};

use crate::cardinality_regression::{QuerySpec, load_query_specs};
use crate::config::OptdExtensionConfig;
use crate::runner::{ExecutedPlanResult, OptdRunner};
use crate::setup::{JOB_TABLES, TPCH_TABLES, register_parquet_tables_from_dir};
use crate::telemetry::{
    LceModelKind, OnlineLceTrainer, RawQueryTelemetry, TableNameResolver,
    collect_raw_query_telemetry_with_resolver, populate_sample_context_from_session,
};

/// Built-in benchmark dataset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BenchmarkDataset {
    Job,
    Tpch,
}

impl BenchmarkDataset {
    /// Short lowercase dataset label.
    pub fn name(self) -> &'static str {
        match self {
            Self::Job => "job",
            Self::Tpch => "tpch",
        }
    }

    /// Table list for this dataset.
    pub fn tables(self) -> &'static [&'static str] {
        match self {
            Self::Job => JOB_TABLES,
            Self::Tpch => TPCH_TABLES,
        }
    }

    /// Default relative Parquet directory candidates.
    pub fn default_data_candidates(self) -> &'static [&'static str] {
        match self {
            Self::Job => &[
                "optd/connectors/datafusion/data/job",
                "data/imdb",
                "../data/imdb",
            ],
            Self::Tpch => &[
                "optd/connectors/datafusion/data/tpch/sf-0.1",
                "data/tpch",
                "../data/tpch",
            ],
        }
    }

    /// Default relative SLT query directory.
    pub fn default_queries_path(self) -> PathBuf {
        match self {
            Self::Job => PathBuf::from("optd/connectors/datafusion/tests/slt/job/results"),
            Self::Tpch => PathBuf::from("optd/connectors/datafusion/tests/slt/tpch/results"),
        }
    }
}

/// Cross-validation fold assignment strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SplitMode {
    Grouped,
    Interleaved,
}

/// Cardinality estimation strategy evaluated by the harness.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BenchmarkStrategy {
    V1Default,
    V1Light,
    V1Sketches,
    MscnSampleBm,
    Jgmp,
}

impl BenchmarkStrategy {
    /// Canonical CLI/report label.
    pub fn label(self) -> &'static str {
        match self {
            Self::V1Default => "v1_default",
            Self::V1Light => "v1_light",
            Self::V1Sketches => "v1_sketches",
            Self::MscnSampleBm => "mscn_sample_bm",
            Self::Jgmp => "jgmp",
        }
    }
}

/// Parse a comma-separated strategy list into unique, ordered [`BenchmarkStrategy`] values.
pub fn parse_strategies(spec: &str) -> Result<Vec<BenchmarkStrategy>, String> {
    let mut strategies = Vec::new();
    for raw in spec.split(',') {
        let token = raw.trim().to_ascii_lowercase();
        if token.is_empty() {
            continue;
        }
        let parsed = match token.as_str() {
            "v1_default" => BenchmarkStrategy::V1Default,
            "v1_light" => BenchmarkStrategy::V1Light,
            "v1_sketches" => BenchmarkStrategy::V1Sketches,
            "mscn_sample_bm" => BenchmarkStrategy::MscnSampleBm,
            "jgmp" => BenchmarkStrategy::Jgmp,
            other => {
                return Err(format!(
                    "unknown strategy '{other}' (expected one of: v1_default, v1_light, v1_sketches, mscn_sample_bm, jgmp)"
                ));
            }
        };
        if !strategies.contains(&parsed) {
            strategies.push(parsed);
        }
    }
    if strategies.is_empty() {
        return Err("at least one strategy must be specified".to_string());
    }
    Ok(strategies)
}

/// Configuration for one local LCE benchmark run.
#[derive(Debug, Clone)]
pub struct LceBenchmarkConfig {
    pub dataset: BenchmarkDataset,
    pub data_dir: PathBuf,
    pub query_path: PathBuf,
    pub folds: usize,
    pub split: SplitMode,
    pub epochs: usize,
    pub limit: Option<usize>,
    pub timeout: Duration,
    pub memory_limit_mb: usize,
    pub sample_rows: usize,
    pub online: bool,
    pub lr: f64,
    pub batch_size: usize,
    pub strategies: Vec<BenchmarkStrategy>,
    pub train_json_dir: Option<PathBuf>,
    pub train_samples: usize,
    pub val_samples: usize,
    pub repeat: usize,
}

/// Timing snapshot for one repeat of a strategy.
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct RepeatTiming {
    pub opt_secs: f64,
    pub exec_secs: f64,
    pub e2e_secs: f64,
}

/// Raw per-strategy execution and Q-error accumulators.
#[derive(Debug, Default, Clone)]
pub struct StrategySummary {
    pub ok: usize,
    pub fail: usize,
    pub timeout: usize,
    pub train_time: Duration,
    pub opt_time: Duration,
    pub exec_time: Duration,
    pub exec_times_ms: Vec<f64>,
    pub q_errors: Vec<f64>,
    pub q_errors_by_key: HashMap<(String, String), f64>,
    pub covered_subplans: usize,
    pub total_subplans: usize,
    pub lce_stats: LceStats,
    pub per_query: HashMap<String, (Duration, Duration)>,
    pub repeat_timings: Vec<RepeatTiming>,
}

/// Serializable metrics for one evaluated strategy.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StrategyReport {
    pub strategy: String,
    pub ok: usize,
    pub fail: usize,
    pub timeout: usize,
    pub train_secs: f64,
    pub opt_secs: f64,
    pub exec_secs: f64,
    pub e2e_secs: f64,
    #[serde(default)]
    pub opt_secs_min: Option<f64>,
    #[serde(default)]
    pub opt_secs_max: Option<f64>,
    #[serde(default)]
    pub exec_secs_min: Option<f64>,
    #[serde(default)]
    pub exec_secs_max: Option<f64>,
    #[serde(default)]
    pub e2e_secs_min: Option<f64>,
    #[serde(default)]
    pub e2e_secs_max: Option<f64>,
    pub p50_exec_ms: Option<f64>,
    pub p90_exec_ms: Option<f64>,
    pub q50: Option<f64>,
    pub q90: Option<f64>,
    pub q95: Option<f64>,
    pub qmax: Option<f64>,
    #[serde(default)]
    pub covered_subplans: usize,
    #[serde(default)]
    pub total_subplans: usize,
    #[serde(default)]
    pub subplan_coverage: Option<f64>,
    pub lce_hits: u64,
    pub lce_fallbacks: u64,
    pub lce_passthroughs: u64,
    pub lce_hit_rate: Option<f64>,
    #[serde(default)]
    pub unseen_tables: u64,
    #[serde(default)]
    pub unseen_joins: u64,
    #[serde(default)]
    pub unseen_predicates: u64,
}

/// Serializable apples-to-apples timings on queries that succeeded in all strategies.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CommonOkReport {
    pub strategy: String,
    pub opt_secs: f64,
    pub exec_secs: f64,
    pub e2e_secs: f64,
}

/// Serializable apples-to-apples Q-errors on subplans covered by all strategies.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CommonQErrorReport {
    pub strategy: String,
    pub q50: Option<f64>,
    pub q90: Option<f64>,
    pub q95: Option<f64>,
    pub qmax: Option<f64>,
}

/// Serializable top-level benchmark report written to `report.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LceBenchmarkReport {
    pub dataset: String,
    pub query_count: usize,
    pub folds: usize,
    pub split: SplitMode,
    pub epochs: usize,
    pub batch_size: usize,
    pub lr: f64,
    pub memory_limit_mb: usize,
    pub timeout_secs: u64,
    pub data_dir: String,
    pub train_json_dir: Option<String>,
    #[serde(default)]
    pub repeats: usize,
    pub strategies: Vec<StrategyReport>,
    pub common_ok_count: usize,
    pub common_ok: Vec<CommonOkReport>,
    #[serde(default)]
    pub common_qerror_count: usize,
    #[serde(default)]
    pub common_qerror: Vec<CommonQErrorReport>,
}

/// Complete output of [`run_lce_benchmark`].
#[derive(Debug, Clone)]
pub struct LceBenchmarkResult {
    pub report: LceBenchmarkReport,
    pub summaries: Vec<(BenchmarkStrategy, StrategySummary)>,
}

/// Nearest-rank percentile on an already-sorted slice.
pub fn percentile(sorted: &[f64], p: f64) -> Option<f64> {
    if sorted.is_empty() {
        return None;
    }
    let idx = ((sorted.len() - 1) as f64 * p.clamp(0.0, 1.0)).round() as usize;
    Some(sorted[idx.min(sorted.len() - 1)])
}

/// Extract template prefix from a benchmark query name (e.g. `10c` -> `10`).
pub fn query_group_key(name: &str) -> &str {
    let trimmed = name.trim_end_matches(|c: char| c.is_ascii_alphabetic());
    if trimmed.is_empty() { name } else { trimmed }
}

/// Assign each query to a fold index in `0..folds`.
///
/// Under [`SplitMode::Grouped`], queries sharing [`query_group_key`] stay in the same fold
/// to prevent JOB template leakage.
pub fn assign_folds(queries: &[QuerySpec], folds: usize, mode: SplitMode) -> Vec<usize> {
    let folds = folds.max(1);
    match mode {
        SplitMode::Interleaved => (0..queries.len()).map(|i| i % folds).collect(),
        SplitMode::Grouped => {
            let mut groups: Vec<&str> = Vec::new();
            let mut group_to_fold: HashMap<&str, usize> = HashMap::new();
            queries
                .iter()
                .map(|q| {
                    let g = query_group_key(&q.name);
                    if let Some(&f) = group_to_fold.get(g) {
                        f
                    } else {
                        let f = groups.len() % folds;
                        groups.push(g);
                        group_to_fold.insert(g, f);
                        f
                    }
                })
                .collect()
        }
    }
}

/// Fixed reference set of complete subplans and their true cardinalities per query.
#[derive(Debug, Default, Clone)]
pub struct ReferenceSubplans {
    pub per_query: HashMap<String, Vec<(String, f64)>>,
}

impl ReferenceSubplans {
    /// Records the canonical `(signature, true_rows)` pairs from a complete reference run.
    pub fn insert_from_telemetry(&mut self, query_name: &str, raw: &RawQueryTelemetry) {
        let mut entries = Vec::with_capacity(raw.subtrees.len());
        let mut seen = HashSet::new();
        for sub in &raw.subtrees {
            let (sig, _) = canonical_resolved_signature(&sub.tables, &sub.joins, &sub.predicates);
            if seen.insert(sig.clone()) {
                entries.push((sig, sub.actual_rows.max(1.0)));
            }
        }
        self.per_query.insert(query_name.to_string(), entries);
    }

    /// Total number of reference subplans across all queries.
    pub fn total_subplans(&self) -> usize {
        self.per_query.values().map(Vec::len).sum()
    }
}

/// Score a strategy's optimizer-recorded estimates against a fixed set of reference subplans.
///
/// Returns `(covered_q_errors, matched_sig_to_q_error)`. Subplans with no recorded estimate
/// are omitted and counted as uncovered by the caller.
pub fn score_recorded_estimates(
    refs: &[(String, f64)],
    recorded: &HashMap<String, f64>,
) -> (Vec<f64>, HashMap<String, f64>) {
    let mut errs = Vec::new();
    let mut by_sig = HashMap::new();
    for (sig, actual_rows) in refs {
        if let Some(&est) = recorded.get(sig)
            && est.is_finite()
        {
            let actual = (*actual_rows).max(1.0);
            let clamped = est.max(1.0);
            let qerr = (clamped / actual).max(actual / clamped);
            errs.push(qerr);
            by_sig.insert(sig.clone(), qerr);
        }
    }
    (errs, by_sig)
}

/// Rotate `strategies` so each repeat starts with a different strategy.
pub fn rotated_strategies(
    strategies: &[BenchmarkStrategy],
    repeat_idx: usize,
) -> Vec<BenchmarkStrategy> {
    if strategies.is_empty() {
        return Vec::new();
    }
    let shift = repeat_idx % strategies.len();
    strategies[shift..]
        .iter()
        .chain(strategies[..shift].iter())
        .copied()
        .collect()
}

fn median_and_spread(vals: &[f64]) -> (f64, Option<f64>, Option<f64>) {
    if vals.is_empty() {
        return (0.0, None, None);
    }
    let mut sorted = vals.to_vec();
    sorted.sort_by(f64::total_cmp);
    let min = sorted[0];
    let max = sorted[sorted.len() - 1];
    let mid = sorted.len() / 2;
    let med = if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        0.5 * (sorted[mid - 1] + sorted[mid])
    };
    (med, Some(min), Some(max))
}

fn new_session(memory_limit_mb: usize) -> Result<SessionContext, Box<dyn Error>> {
    let cfg = crate::telemetry::disable_dynamic_filters(
        SessionConfig::new()
            .with_information_schema(true)
            .with_option_extension(OptdExtensionConfig::default()),
    );
    let pool_bytes = memory_limit_mb.saturating_mul(1024 * 1024);
    let runtime = RuntimeEnvBuilder::new()
        .with_memory_pool(Arc::new(GreedyMemoryPool::new(pool_bytes)))
        .build_arc()?;
    Ok(SessionContext::new_with_config_rt(cfg, runtime))
}

fn score_query_recorder(
    reference: Option<&ReferenceSubplans>,
    recorder: Option<EstimateRecorder>,
    query_ctx: Option<optd_core::QueryContext>,
    query_name: &str,
    summary: &mut StrategySummary,
) {
    if let (Some(ref_subplans), Some(rec), Some(ctx)) = (reference, recorder, query_ctx)
        && let Some(refs) = ref_subplans.per_query.get(query_name)
    {
        let raw = rec
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        if raw.is_empty() {
            return;
        }
        let recorded = optd_core::lce::materialize_recorded_estimates(&ctx, &raw);
        let (qerrs, by_sig) = score_recorded_estimates(refs, &recorded);
        summary.covered_subplans += qerrs.len();
        summary.q_errors.extend(qerrs);
        for (sig, qe) in by_sig {
            summary
                .q_errors_by_key
                .insert((query_name.to_string(), sig), qe);
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn evaluate_queries<F>(
    runner: &OptdRunner,
    resolver: &TableNameResolver,
    strategy: BenchmarkStrategy,
    queries: &[(usize, &QuerySpec)],
    timeout: Duration,
    record_summary: bool,
    reference: Option<&ReferenceSubplans>,
    summary: &mut StrategySummary,
    mut on_ok: F,
) where
    F: FnMut(usize, &QuerySpec, &ExecutedPlanResult, RawQueryTelemetry),
{
    for &(idx, q) in queries {
        let recorder: Option<EstimateRecorder> = if record_summary && reference.is_some() {
            let rec: EstimateRecorder = Arc::new(std::sync::Mutex::new(HashMap::new()));
            runner.set_estimate_recorder(Some(Arc::clone(&rec)));
            Some(rec)
        } else {
            runner.set_estimate_recorder(None);
            None
        };

        let result = tokio::time::timeout(timeout, runner.plan_and_execute_sql(&q.sql)).await;
        runner.set_estimate_recorder(None);

        if record_summary {
            let query_ctx = runner.take_last_query_context();
            score_query_recorder(reference, recorder, query_ctx, &q.name, summary);
        }

        match result {
            Ok(Ok(exec)) => {
                let raw = collect_raw_query_telemetry_with_resolver(
                    &exec.physical_plan,
                    exec.row_count,
                    Some(resolver),
                );
                if record_summary {
                    summary.ok += 1;
                    summary.opt_time += exec.opt_time;
                    summary.exec_time += exec.exec_time;
                    summary
                        .exec_times_ms
                        .push(exec.exec_time.as_secs_f64() * 1000.0);
                    summary
                        .per_query
                        .insert(q.name.clone(), (exec.opt_time, exec.exec_time));
                }
                on_ok(idx, q, &exec, raw);
            }
            Ok(Err(e)) => {
                if record_summary {
                    summary.fail += 1;
                }
                eprintln!("[{}] FAIL {}: {e}", strategy.label(), q.name);
            }
            Err(_) => {
                if record_summary {
                    summary.timeout += 1;
                }
                eprintln!("[{}] TIMEOUT {}", strategy.label(), q.name);
            }
        }
    }
}

fn build_report(
    cfg: &LceBenchmarkConfig,
    query_count: usize,
    summaries: &mut [(BenchmarkStrategy, StrategySummary)],
) -> LceBenchmarkReport {
    let repeats = cfg.repeat.max(1);
    let mut strategy_reports = Vec::with_capacity(summaries.len());
    for (strategy, s) in summaries.iter_mut() {
        s.exec_times_ms.sort_by(f64::total_cmp);
        s.q_errors.sort_by(f64::total_cmp);
        let (opt_secs, opt_min, opt_max) = if !s.repeat_timings.is_empty() {
            let vals: Vec<f64> = s.repeat_timings.iter().map(|t| t.opt_secs).collect();
            median_and_spread(&vals)
        } else {
            let v = s.opt_time.as_secs_f64();
            (v, Some(v), Some(v))
        };
        let (exec_secs, exec_min, exec_max) = if !s.repeat_timings.is_empty() {
            let vals: Vec<f64> = s.repeat_timings.iter().map(|t| t.exec_secs).collect();
            median_and_spread(&vals)
        } else {
            let v = s.exec_time.as_secs_f64();
            (v, Some(v), Some(v))
        };
        let (e2e_secs, e2e_min, e2e_max) = if !s.repeat_timings.is_empty() {
            let vals: Vec<f64> = s.repeat_timings.iter().map(|t| t.e2e_secs).collect();
            median_and_spread(&vals)
        } else {
            let v = (s.opt_time + s.exec_time).as_secs_f64();
            (v, Some(v), Some(v))
        };
        let hit_rate = if s.lce_stats.hits + s.lce_stats.fallbacks > 0 {
            Some(s.lce_stats.hit_rate())
        } else {
            None
        };
        let subplan_coverage = if s.total_subplans > 0 {
            Some(s.covered_subplans as f64 / s.total_subplans as f64)
        } else {
            None
        };
        strategy_reports.push(StrategyReport {
            strategy: strategy.label().to_string(),
            ok: s.ok,
            fail: s.fail,
            timeout: s.timeout,
            train_secs: s.train_time.as_secs_f64(),
            opt_secs,
            exec_secs,
            e2e_secs,
            opt_secs_min: opt_min,
            opt_secs_max: opt_max,
            exec_secs_min: exec_min,
            exec_secs_max: exec_max,
            e2e_secs_min: e2e_min,
            e2e_secs_max: e2e_max,
            p50_exec_ms: percentile(&s.exec_times_ms, 0.50),
            p90_exec_ms: percentile(&s.exec_times_ms, 0.90),
            q50: percentile(&s.q_errors, 0.50),
            q90: percentile(&s.q_errors, 0.90),
            q95: percentile(&s.q_errors, 0.95),
            qmax: s.q_errors.last().copied(),
            covered_subplans: s.covered_subplans,
            total_subplans: s.total_subplans,
            subplan_coverage,
            lce_hits: s.lce_stats.hits,
            lce_fallbacks: s.lce_stats.fallbacks,
            lce_passthroughs: s.lce_stats.passthroughs,
            lce_hit_rate: hit_rate,
            unseen_tables: s.lce_stats.unseen_tables,
            unseen_joins: s.lce_stats.unseen_joins,
            unseen_predicates: s.lce_stats.unseen_predicates,
        });
    }

    let mut common: Option<HashSet<String>> = None;
    for (_, s) in summaries.iter() {
        let keys: HashSet<String> = s.per_query.keys().cloned().collect();
        common = Some(match common {
            None => keys,
            Some(prev) => prev.intersection(&keys).cloned().collect(),
        });
    }
    let common_set = common.unwrap_or_default();
    let mut common_ok = Vec::new();
    if !common_set.is_empty() {
        for (strategy, s) in summaries.iter() {
            let (mut opt_t, mut exec_t) = (Duration::ZERO, Duration::ZERO);
            for q in &common_set {
                let (o, e) = s.per_query[q];
                opt_t += o;
                exec_t += e;
            }
            common_ok.push(CommonOkReport {
                strategy: strategy.label().to_string(),
                opt_secs: opt_t.as_secs_f64(),
                exec_secs: exec_t.as_secs_f64(),
                e2e_secs: (opt_t + exec_t).as_secs_f64(),
            });
        }
    }

    let mut common_qkeys: Option<HashSet<(String, String)>> = None;
    for (_, s) in summaries.iter() {
        let keys: HashSet<(String, String)> = s.q_errors_by_key.keys().cloned().collect();
        common_qkeys = Some(match common_qkeys {
            None => keys,
            Some(prev) => prev.intersection(&keys).cloned().collect(),
        });
    }
    let common_qset = common_qkeys.unwrap_or_default();
    let mut common_qerror = Vec::new();
    if !common_qset.is_empty() {
        for (strategy, s) in summaries.iter() {
            let mut vals: Vec<f64> = common_qset.iter().map(|k| s.q_errors_by_key[k]).collect();
            vals.sort_by(f64::total_cmp);
            common_qerror.push(CommonQErrorReport {
                strategy: strategy.label().to_string(),
                q50: percentile(&vals, 0.50),
                q90: percentile(&vals, 0.90),
                q95: percentile(&vals, 0.95),
                qmax: vals.last().copied(),
            });
        }
    }

    LceBenchmarkReport {
        dataset: cfg.dataset.name().to_string(),
        query_count,
        folds: cfg.folds.max(2),
        split: cfg.split,
        epochs: cfg.epochs,
        batch_size: cfg.batch_size,
        lr: cfg.lr,
        memory_limit_mb: cfg.memory_limit_mb,
        timeout_secs: cfg.timeout.as_secs(),
        data_dir: cfg.data_dir.display().to_string(),
        train_json_dir: cfg.train_json_dir.as_ref().map(|p| p.display().to_string()),
        repeats,
        strategies: strategy_reports,
        common_ok_count: common_set.len(),
        common_ok,
        common_qerror_count: common_qset.len(),
        common_qerror,
    }
}

/// Run the configured local LCE benchmark across all selected strategies.
pub async fn run_lce_benchmark(
    cfg: &LceBenchmarkConfig,
) -> Result<LceBenchmarkResult, Box<dyn Error>> {
    let folds = cfg.folds.max(2);
    let table_list = cfg.dataset.tables();

    let mut queries = load_query_specs(&cfg.query_path)?;
    if let Some(limit) = cfg.limit {
        queries.truncate(limit);
    }
    if queries.is_empty() {
        return Err(format!("no queries found at {}", cfg.query_path.display()).into());
    }
    let fold_assignments = assign_folds(&queries, folds, cfg.split);

    eprintln!(
        "lce-benchmark: {} queries, {} folds ({:?}), {} epochs, bs={}, lr={}, mem={}MB, timeout={}s, data_dir={}",
        queries.len(),
        folds,
        cfg.split,
        cfg.epochs,
        cfg.batch_size,
        cfg.lr,
        cfg.memory_limit_mb,
        cfg.timeout.as_secs(),
        cfg.data_dir.display()
    );

    let ref_mem_mb = cfg.memory_limit_mb.max(4096);
    let base_session = new_session(ref_mem_mb)?;
    let registered_tables =
        register_parquet_tables_from_dir(&base_session, table_list, &cfg.data_dir).await?;
    let sample_start = Instant::now();
    let sample_meta =
        populate_sample_context_from_session(&base_session, &registered_tables, cfg.sample_rows)
            .await?;
    eprintln!(
        "Reservoir sampling ready for {} tables in {:.2}s ({} column stats)",
        registered_tables.len(),
        sample_start.elapsed().as_secs_f64(),
        sample_meta.column_stats.len()
    );

    let dataset_constraints = match cfg.dataset {
        BenchmarkDataset::Job => crate::setup::job_key_constraints(),
        BenchmarkDataset::Tpch => crate::setup::tpch_key_constraints(),
    };
    let (dataset_pks, dataset_fks) = crate::setup::key_constraint_pairs(&dataset_constraints);
    let mut reference = ReferenceSubplans::default();
    let mut cached_telemetry: HashMap<usize, RawQueryTelemetry> = HashMap::new();
    let all_indexed: Vec<(usize, &QuerySpec)> = queries.iter().enumerate().collect();

    // Pre-warm runtime statistics once outside timed evaluation and collect reference labels.
    let warmed_runtime_stats = {
        set_v1_light_mode(false);
        clear_v1_light_cache();
        lce_global_state().set_estimator(None);
        set_use_lce(false);
        reset_lce_stats();
        let base_resolver = TableNameResolver::from_session(&base_session).await;
        let base_runner =
            OptdRunner::new(base_session).with_lce_runtime(Some(Arc::new(LceRuntime::new())));

        let warm_start = Instant::now();
        base_runner
            .warm_runtime_statistics(&registered_tables)
            .await
            .map_err(|e| format!("failed to pre-warm runtime statistics: {e}"))?;
        eprintln!(
            "Runtime statistics pre-warmed for {} tables in {:.2}s",
            registered_tables.len(),
            warm_start.elapsed().as_secs_f64()
        );

        eprintln!("Phase 1: collecting reference labels with v1_default (dynamic filters off)...");
        let mut ref_summary = StrategySummary::default();
        evaluate_queries(
            &base_runner,
            &base_resolver,
            BenchmarkStrategy::V1Default,
            &all_indexed,
            cfg.timeout,
            false,
            None,
            &mut ref_summary,
            |idx, q, _, raw| {
                reference.insert_from_telemetry(&q.name, &raw);
                cached_telemetry.insert(idx, raw);
            },
        )
        .await;
        base_runner.runtime_statistics_cache()
    };

    let mut warmed_sketch_stats = None;
    let total_ref_subplans = reference.total_subplans();
    let repeats = cfg.repeat.max(1);
    let mut summary_map: HashMap<BenchmarkStrategy, StrategySummary> = cfg
        .strategies
        .iter()
        .map(|&st| (st, StrategySummary::default()))
        .collect();

    for repeat_idx in 0..repeats {
        let order = rotated_strategies(&cfg.strategies, repeat_idx);
        if repeats > 1 {
            eprintln!(
                "Repeat {}/{repeats}: order={:?}",
                repeat_idx + 1,
                order.iter().map(|s| s.label()).collect::<Vec<_>>()
            );
        }

        for strategy in order {
            eprintln!("Evaluating strategy: {}", strategy.label());
            let mut summary = StrategySummary {
                total_subplans: total_ref_subplans,
                ..Default::default()
            };

            set_v1_light_mode(false);
            clear_v1_light_cache();
            lce_global_state().set_estimator(None);
            set_use_lce(false);
            reset_lce_stats();

            match strategy {
                BenchmarkStrategy::V1Default => {
                    let session = new_session(cfg.memory_limit_mb)?;
                    register_parquet_tables_from_dir(&session, table_list, &cfg.data_dir).await?;
                    let resolver = TableNameResolver::from_session(&session).await;
                    let runner = OptdRunner::new(session)
                        .with_runtime_statistics_cache(warmed_runtime_stats.clone())
                        .with_lce_runtime(Some(Arc::new(LceRuntime::new())));
                    evaluate_queries(
                        &runner,
                        &resolver,
                        strategy,
                        &all_indexed,
                        cfg.timeout,
                        true,
                        Some(&reference),
                        &mut summary,
                        |_, _, _, _| {},
                    )
                    .await;
                }
                BenchmarkStrategy::V1Light => {
                    let rt = Arc::new(LceRuntime::with_v1_light_mode(true));
                    let session = new_session(cfg.memory_limit_mb)?;
                    register_parquet_tables_from_dir(&session, table_list, &cfg.data_dir).await?;
                    let resolver = TableNameResolver::from_session(&session).await;
                    let runner = OptdRunner::new(session)
                        .with_runtime_statistics_cache(warmed_runtime_stats.clone())
                        .with_lce_runtime(Some(Arc::clone(&rt)));
                    evaluate_queries(
                        &runner,
                        &resolver,
                        strategy,
                        &all_indexed,
                        cfg.timeout,
                        true,
                        Some(&reference),
                        &mut summary,
                        |_, _, _, _| {},
                    )
                    .await;
                    summary.lce_stats = rt.stats();
                }
                BenchmarkStrategy::V1Sketches => {
                    // Full-scan sketches materialize entire Parquet tables in memory.
                    let sketch_mem_mb = cfg.memory_limit_mb.max(8192);
                    let session = new_session(sketch_mem_mb)?;
                    register_parquet_tables_from_dir(&session, table_list, &cfg.data_dir).await?;
                    let resolver = TableNameResolver::from_session(&session).await;
                    let runner = OptdRunner::with_full_scan_sketches(session)
                        .with_runtime_statistics_cache(warmed_sketch_stats.clone())
                        .with_lce_runtime(Some(Arc::new(LceRuntime::new())));
                    if warmed_sketch_stats.is_none() {
                        let warm_start = Instant::now();
                        for q in &queries {
                            if let Err(e) = runner.warm_runtime_statistics_for_sql(&q.sql).await {
                                eprintln!(
                                    "[{}] sketch pre-warm warning on {}: {e}",
                                    strategy.label(),
                                    q.name
                                );
                            }
                        }
                        eprintln!(
                            "[{}] full-scan sketches pre-warmed in {:.2}s",
                            strategy.label(),
                            warm_start.elapsed().as_secs_f64()
                        );
                        warmed_sketch_stats = runner.runtime_statistics_cache();
                    }
                    evaluate_queries(
                        &runner,
                        &resolver,
                        strategy,
                        &all_indexed,
                        cfg.timeout,
                        true,
                        Some(&reference),
                        &mut summary,
                        |_, _, _, _| {},
                    )
                    .await;
                }
                BenchmarkStrategy::MscnSampleBm | BenchmarkStrategy::Jgmp => {
                    let session = new_session(cfg.memory_limit_mb)?;
                    register_parquet_tables_from_dir(&session, table_list, &cfg.data_dir).await?;
                    let resolver = TableNameResolver::from_session(&session).await;
                    let rt = Arc::new(LceRuntime::new());
                    let runner = OptdRunner::new(session)
                        .with_runtime_statistics_cache(warmed_runtime_stats.clone())
                        .with_lce_runtime(Some(Arc::clone(&rt)));

                    if let Some(ref train_dir) = cfg.train_json_dir {
                        let est_cfg = lce::estimator::EstimatorConfig {
                            train_dir: train_dir.clone(),
                            val_dir: train_dir.clone(),
                            random_split: true,
                            train_samples: cfg.train_samples,
                            val_samples: cfg.val_samples,
                            epochs: cfg.epochs,
                            batch_size: cfg.batch_size,
                            lr: cfg.lr,
                            model_type: match strategy {
                                BenchmarkStrategy::MscnSampleBm => lce::model::ModelType::Mscn,
                                BenchmarkStrategy::Jgmp => lce::model::ModelType::Jgmp,
                                _ => unreachable!(),
                            },
                            jgmp_bitmap_size: 16,
                            featurizer: lce::featurizer::FeaturizerConfig {
                                sample_bitmap: matches!(strategy, BenchmarkStrategy::MscnSampleBm),
                                sample_bitmap_num: 16,
                                feat_onlyseen_preds: false,
                                ..Default::default()
                            },
                            extra_tables: registered_tables.clone(),
                            sample_context: Some(Arc::clone(&sample_meta.sample_context)),
                            table_row_counts: sample_meta.table_row_counts.clone(),
                            primary_keys: dataset_pks.clone(),
                            foreign_keys: dataset_fks.clone(),
                            ..Default::default()
                        };
                        let t0 = Instant::now();
                        let mut est = lce::estimator::CardinalityEstimator::train(est_cfg)?;
                        est.set_check_experience(false);
                        est.set_fallback_unseen(false);
                        est.clear_cache();
                        summary.train_time = t0.elapsed();
                        eprintln!(
                            "[{}] trained offline on {:?} in {:.2}s (fallback_unseen=false)",
                            strategy.label(),
                            train_dir,
                            summary.train_time.as_secs_f64()
                        );
                        rt.set_estimator(Some(Arc::new(est)));

                        evaluate_queries(
                            &runner,
                            &resolver,
                            strategy,
                            &all_indexed,
                            cfg.timeout,
                            true,
                            Some(&reference),
                            &mut summary,
                            |_, _, _, _| {},
                        )
                        .await;
                        summary.lce_stats = rt.stats();
                    } else {
                        let kind = match strategy {
                            BenchmarkStrategy::MscnSampleBm => LceModelKind::MscnSampleBm,
                            BenchmarkStrategy::Jgmp => LceModelKind::Jgmp,
                            _ => unreachable!(),
                        };

                        for fold_id in 0..folds {
                            // Never reuse the previous fold's model if this fold fails.
                            rt.set_estimator(None);
                            lce_global_state().set_estimator(None);

                            let train_data: Vec<(&str, &RawQueryTelemetry)> = queries
                                .iter()
                                .enumerate()
                                .filter(|(i, _)| fold_assignments[*i] != fold_id)
                                .filter_map(|(i, q)| {
                                    cached_telemetry.get(&i).map(|r| (q.name.as_str(), r))
                                })
                                .collect();

                            if train_data.is_empty() {
                                lce_global_state().set_estimator(None);
                                set_use_lce(false);
                                return Err(format!(
                                    "[{} fold {fold_id}] training failed: no training telemetry available",
                                    strategy.label()
                                )
                                .into());
                            }

                            let mut trainer = OnlineLceTrainer::new(
                                kind,
                                registered_tables.clone(),
                                Arc::clone(&sample_meta.sample_context),
                                sample_meta.column_stats.clone(),
                                crate::telemetry::DEFAULT_RESERVOIR_CAPACITY.max(train_data.len()),
                                10,
                            )
                            .with_table_row_counts(sample_meta.table_row_counts.clone())
                            .with_constraints(dataset_pks.clone(), dataset_fks.clone())
                            .with_table_name_resolver(resolver.clone())
                            .with_fallback_unseen(Some(false));
                            let t0 = Instant::now();
                            match trainer.train_on_telemetry(
                                &train_data,
                                cfg.epochs,
                                cfg.lr,
                                cfg.batch_size,
                            ) {
                                Ok(m) => {
                                    eprintln!(
                                        "[{} fold {fold_id}] trained on {} queries in {:.2}s (train q50={:.2} q95={:.2} qmax={:.2})",
                                        strategy.label(),
                                        train_data.len(),
                                        t0.elapsed().as_secs_f64(),
                                        m.q50,
                                        m.q95,
                                        m.qmax
                                    );
                                }
                                Err(e) => {
                                    lce_global_state().set_estimator(None);
                                    set_use_lce(false);
                                    return Err(format!(
                                        "[{} fold {fold_id}] training failed: {e}",
                                        strategy.label()
                                    )
                                    .into());
                                }
                            }
                            summary.train_time += t0.elapsed();
                            rt.set_estimator(trainer.estimator.clone());

                            let test_queries: Vec<(usize, &QuerySpec)> = queries
                                .iter()
                                .enumerate()
                                .filter(|(i, _)| fold_assignments[*i] == fold_id)
                                .collect();

                            let online = cfg.online;
                            let online_epochs = (cfg.epochs / 4).max(5);
                            let lr = cfg.lr;
                            let batch_size = cfg.batch_size;
                            evaluate_queries(
                                &runner,
                                &resolver,
                                strategy,
                                &test_queries,
                                cfg.timeout,
                                true,
                                Some(&reference),
                                &mut summary,
                                |_, q, exec, _| {
                                    if online {
                                        match trainer.ingest_plan_and_maybe_retrain(
                                            &exec.physical_plan,
                                            &q.name,
                                            exec.row_count,
                                            online_epochs,
                                            lr,
                                            batch_size,
                                        ) {
                                            Ok(Some(m)) => {
                                                eprintln!(
                                                    "[{}] online retrained after {} (q50={:.2} q95={:.2} qmax={:.2})",
                                                    strategy.label(),
                                                    q.name,
                                                    m.q50,
                                                    m.q95,
                                                    m.qmax
                                                );
                                                rt.set_estimator(trainer.estimator.clone());
                                            }
                                            Ok(None) => {}
                                            Err(e) => {
                                                eprintln!(
                                                    "[{}] online retrain FAILED on {}: {e}",
                                                    strategy.label(),
                                                    q.name
                                                );
                                            }
                                        }
                                    }
                                },
                            )
                            .await;
                        }
                        summary.lce_stats = rt.stats();
                    }
                }
            }

            lce_global_state().set_estimator(None);
            set_use_lce(false);
            set_v1_light_mode(false);

            let timing = RepeatTiming {
                opt_secs: summary.opt_time.as_secs_f64(),
                exec_secs: summary.exec_time.as_secs_f64(),
                e2e_secs: (summary.opt_time + summary.exec_time).as_secs_f64(),
            };
            let entry = summary_map.entry(strategy).or_default();
            let mut prev_timings = std::mem::take(&mut entry.repeat_timings);
            prev_timings.push(timing);
            *entry = summary;
            entry.repeat_timings = prev_timings;
        }
    }

    let mut summaries: Vec<(BenchmarkStrategy, StrategySummary)> = cfg
        .strategies
        .iter()
        .filter_map(|st| summary_map.remove(st).map(|s| (*st, s)))
        .collect();
    let report = build_report(cfg, queries.len(), &mut summaries);
    Ok(LceBenchmarkResult { report, summaries })
}

fn print_diff_breakdown(
    candidate_name: &str,
    candidate: &HashMap<String, (Duration, Duration)>,
    baseline_name: &str,
    baseline: &HashMap<String, (Duration, Duration)>,
) {
    let mut deltas: Vec<(&str, f64, f64, f64)> = Vec::new();
    for (qname, &(_, c_exec)) in candidate {
        if let Some(&(_, b_exec)) = baseline.get(qname) {
            let c_ms = c_exec.as_secs_f64() * 1000.0;
            let b_ms = b_exec.as_secs_f64() * 1000.0;
            deltas.push((qname.as_str(), c_ms - b_ms, c_ms, b_ms));
        }
    }
    if deltas.is_empty() {
        return;
    }
    deltas.sort_by(|a, b| a.1.total_cmp(&b.1));
    println!("\n[{candidate_name} vs {baseline_name}] Top 5 speedups (exec ms):");
    for (q, d, c, b) in deltas.iter().take(5) {
        println!("  {q:<6}: {b:>8.1} -> {c:>8.1} ({d:>+8.1} ms)");
    }
    println!("[{candidate_name} vs {baseline_name}] Top 5 slowdowns (exec ms):");
    for (q, d, c, b) in deltas.iter().rev().take(5) {
        println!("  {q:<6}: {b:>8.1} -> {c:>8.1} ({d:>+8.1} ms)");
    }
}

/// Print the formatted summary table, Common-OK subset, and per-query diffs to stdout.
pub fn print_summary(result: &LceBenchmarkResult) {
    println!();
    println!(
        "{:<15} | {:>11} | {:>8} | {:>8} | {:>8} | {:>8} | {:>8} | {:>8} | {:>8} | {:>8} | {:>8} | {:>10} | {:>8}",
        "Strategy",
        "OK/F/T",
        "Train(s)",
        "Opt(s)",
        "Exec(s)",
        "E2E(s)",
        "P50(ms)",
        "P90(ms)",
        "Q50",
        "Q90",
        "Q95",
        "Qmax",
        "LCE Hit%"
    );
    println!("{}", "-".repeat(148));
    for s in &result.report.strategies {
        let hit_pct = match s.lce_hit_rate {
            Some(r) => format!("{:>7.1}%", r * 100.0),
            None => "     n/a".to_string(),
        };
        println!(
            "{:<15} | {:>3}/{:>3}/{:>3} | {:>8.2} | {:>8.2} | {:>8.2} | {:>8.2} | {:>8.1} | {:>8.1} | {:>8.2} | {:>8.2} | {:>8.2} | {:>10.2} | {}",
            s.strategy,
            s.ok,
            s.fail,
            s.timeout,
            s.train_secs,
            s.opt_secs,
            s.exec_secs,
            s.e2e_secs,
            s.p50_exec_ms.unwrap_or(f64::NAN),
            s.p90_exec_ms.unwrap_or(f64::NAN),
            s.q50.unwrap_or(f64::NAN),
            s.q90.unwrap_or(f64::NAN),
            s.q95.unwrap_or(f64::NAN),
            s.qmax.unwrap_or(f64::NAN),
            hit_pct,
        );
        if s.lce_hits + s.lce_fallbacks + s.lce_passthroughs > 0 || s.total_subplans > 0 {
            eprintln!(
                "  [{}] coverage={}/{} ({:.1}%) LCE stats: hits={} fallbacks={} passthroughs={} hit_rate={:.1}% unseen(t={}, j={}, p={})",
                s.strategy,
                s.covered_subplans,
                s.total_subplans,
                s.subplan_coverage.unwrap_or(0.0) * 100.0,
                s.lce_hits,
                s.lce_fallbacks,
                s.lce_passthroughs,
                s.lce_hit_rate.unwrap_or(0.0) * 100.0,
                s.unseen_tables,
                s.unseen_joins,
                s.unseen_predicates,
            );
        }
        if result.report.repeats > 1
            && let (Some(omin), Some(omax), Some(emin), Some(emax)) = (
                s.opt_secs_min,
                s.opt_secs_max,
                s.exec_secs_min,
                s.exec_secs_max,
            )
        {
            eprintln!(
                "  [{}] {} repeats spread: opt=[{omin:.2}s, {omax:.2}s] exec=[{emin:.2}s, {emax:.2}s]",
                s.strategy, result.report.repeats
            );
        }
    }

    if result.report.common_qerror_count > 0 {
        println!(
            "\nCommon-covered Q-error subset ({} subplans covered by all strategies):",
            result.report.common_qerror_count
        );
        println!(
            "{:<15} | {:>8} | {:>8} | {:>8} | {:>10}",
            "Strategy", "Q50", "Q90", "Q95", "Qmax"
        );
        println!("{}", "-".repeat(60));
        for c in &result.report.common_qerror {
            println!(
                "{:<15} | {:>8.2} | {:>8.2} | {:>8.2} | {:>10.2}",
                c.strategy,
                c.q50.unwrap_or(f64::NAN),
                c.q90.unwrap_or(f64::NAN),
                c.q95.unwrap_or(f64::NAN),
                c.qmax.unwrap_or(f64::NAN),
            );
        }
    }

    if result.report.common_ok_count > 0 {
        println!(
            "\nCommon-OK subset ({} queries succeeded in all strategies):",
            result.report.common_ok_count
        );
        println!(
            "{:<15} | {:>8} | {:>8} | {:>8}",
            "Strategy", "Opt(s)", "Exec(s)", "E2E(s)"
        );
        println!("{}", "-".repeat(48));
        for c in &result.report.common_ok {
            println!(
                "{:<15} | {:>8.2} | {:>8.2} | {:>8.2}",
                c.strategy, c.opt_secs, c.exec_secs, c.e2e_secs
            );
        }
    }

    let find = |target: BenchmarkStrategy| {
        result
            .summaries
            .iter()
            .find(|(st, _)| *st == target)
            .map(|(_, s)| s)
    };
    for cand_st in [BenchmarkStrategy::MscnSampleBm, BenchmarkStrategy::Jgmp] {
        if let Some(cand) = find(cand_st) {
            if let Some(v1d) = find(BenchmarkStrategy::V1Default) {
                print_diff_breakdown(
                    cand_st.label(),
                    &cand.per_query,
                    BenchmarkStrategy::V1Default.label(),
                    &v1d.per_query,
                );
            }
            if let Some(v1s) = find(BenchmarkStrategy::V1Sketches) {
                print_diff_breakdown(
                    cand_st.label(),
                    &cand.per_query,
                    BenchmarkStrategy::V1Sketches.label(),
                    &v1s.per_query,
                );
            }
        }
    }
}

/// Write a structured JSON benchmark report to `<output_dir>/report.json`.
pub fn write_report(
    report: &LceBenchmarkReport,
    output_dir: &Path,
) -> Result<PathBuf, Box<dyn Error>> {
    fs::create_dir_all(output_dir)?;
    let path = output_dir.join("report.json");
    let json = serde_json::to_string_pretty(report)?;
    fs::write(&path, json)?;
    Ok(path)
}

/// Metadata describing a full-dataset trained and saved LCE checkpoint.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainedModelArtifact {
    pub strategy: String,
    pub dataset: String,
    pub path: PathBuf,
    pub train_queries: usize,
    pub train_secs: f64,
    pub train_q50: f64,
    pub train_q95: f64,
    pub train_qmax: f64,
}

/// Resolves the output file path for a saved model checkpoint.
///
/// When saving a single model and `base` has a `.json` extension, writes directly to
/// `base`; otherwise treats `base` as a directory and writes
/// `<base>/<strategy>_<dataset>.json`.
pub fn resolve_model_save_path(
    base: &Path,
    strategy: BenchmarkStrategy,
    dataset: BenchmarkDataset,
    single_model: bool,
) -> PathBuf {
    if single_model
        && base
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
    {
        base.to_path_buf()
    } else {
        base.join(format!("{}_{}.json", strategy.label(), dataset.name()))
    }
}

/// Trains learned model(s) on 100% of the configured dataset (either full execution
/// telemetry from all queries in `cfg.query_path`, or offline QueryRep JSONs from
/// `cfg.train_json_dir`) and saves self-contained checkpoints to `output_path`.
pub async fn train_and_save_dataset_models(
    cfg: &LceBenchmarkConfig,
    output_path: &Path,
) -> Result<Vec<TrainedModelArtifact>, Box<dyn Error>> {
    let mut learned_strategies: Vec<BenchmarkStrategy> = cfg
        .strategies
        .iter()
        .copied()
        .filter(|s| matches!(s, BenchmarkStrategy::MscnSampleBm | BenchmarkStrategy::Jgmp))
        .collect();
    if learned_strategies.is_empty() {
        learned_strategies = vec![BenchmarkStrategy::MscnSampleBm, BenchmarkStrategy::Jgmp];
    }

    let table_list = cfg.dataset.tables();
    let pool_mb = cfg.memory_limit_mb.max(4096);
    let session = new_session(pool_mb)?;
    let registered_tables =
        register_parquet_tables_from_dir(&session, table_list, &cfg.data_dir).await?;
    let sample_start = Instant::now();
    let sample_meta =
        populate_sample_context_from_session(&session, &registered_tables, cfg.sample_rows).await?;
    eprintln!(
        "train-and-save: reservoir sampling ready for {} tables in {:.2}s ({} column stats)",
        registered_tables.len(),
        sample_start.elapsed().as_secs_f64(),
        sample_meta.column_stats.len()
    );

    let mut queries = Vec::new();
    let mut cached_telemetry: HashMap<usize, RawQueryTelemetry> = HashMap::new();
    if cfg.train_json_dir.is_none() {
        queries = load_query_specs(&cfg.query_path)?;
        if let Some(limit) = cfg.limit {
            queries.truncate(limit);
        }
        if queries.is_empty() {
            return Err(format!("no queries found at {}", cfg.query_path.display()).into());
        }

        lce_global_state().set_estimator(None);
        set_use_lce(false);
        reset_lce_stats();
        let resolver = TableNameResolver::from_session(&session).await;
        let runner = OptdRunner::new(session);
        let all_indexed: Vec<(usize, &QuerySpec)> = queries.iter().enumerate().collect();
        eprintln!(
            "train-and-save: collecting execution telemetry for {} {} queries (mem={}MB)...",
            queries.len(),
            cfg.dataset.name(),
            pool_mb
        );
        let mut dummy_summary = StrategySummary::default();
        evaluate_queries(
            &runner,
            &resolver,
            BenchmarkStrategy::V1Default,
            &all_indexed,
            cfg.timeout,
            true,
            None,
            &mut dummy_summary,
            |idx, _, _, raw| {
                cached_telemetry.insert(idx, raw);
            },
        )
        .await;
        if cached_telemetry.is_empty() {
            return Err("no query telemetry collected for training".into());
        }
        eprintln!(
            "train-and-save: collected telemetry from {}/{} queries (fail={}, timeout={})",
            cached_telemetry.len(),
            queries.len(),
            dummy_summary.fail,
            dummy_summary.timeout
        );
    }

    let single_model = learned_strategies.len() == 1;
    let mut artifacts = Vec::with_capacity(learned_strategies.len());

    for strategy in learned_strategies {
        let save_path = resolve_model_save_path(output_path, strategy, cfg.dataset, single_model);
        if let Some(parent) = save_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }

        let t0 = Instant::now();
        let (train_queries, metrics) = if let Some(ref train_dir) = cfg.train_json_dir {
            let dataset_constraints = match cfg.dataset {
                BenchmarkDataset::Job => crate::setup::job_key_constraints(),
                BenchmarkDataset::Tpch => crate::setup::tpch_key_constraints(),
            };
            let (dataset_pks, dataset_fks) =
                crate::setup::key_constraint_pairs(&dataset_constraints);
            let est_cfg = lce::estimator::EstimatorConfig {
                train_dir: train_dir.clone(),
                val_dir: train_dir.clone(),
                random_split: true,
                train_samples: cfg.train_samples,
                val_samples: cfg.val_samples,
                epochs: cfg.epochs,
                batch_size: cfg.batch_size,
                lr: cfg.lr,
                model_type: match strategy {
                    BenchmarkStrategy::MscnSampleBm => lce::model::ModelType::Mscn,
                    BenchmarkStrategy::Jgmp => lce::model::ModelType::Jgmp,
                    _ => unreachable!(),
                },
                jgmp_bitmap_size: 16,
                featurizer: lce::featurizer::FeaturizerConfig {
                    sample_bitmap: matches!(strategy, BenchmarkStrategy::MscnSampleBm),
                    sample_bitmap_num: 16,
                    feat_onlyseen_preds: false,
                    ..Default::default()
                },
                extra_tables: registered_tables.clone(),
                sample_context: Some(Arc::clone(&sample_meta.sample_context)),
                table_row_counts: sample_meta.table_row_counts.clone(),
                primary_keys: dataset_pks,
                foreign_keys: dataset_fks,
                ..Default::default()
            };
            let mut est = lce::estimator::CardinalityEstimator::train(est_cfg)?;
            est.set_check_experience(false);
            est.set_fallback_unseen(false);
            est.clear_cache();
            est.save(&save_path)?;
            (0usize, lce::estimator::EvalMetrics::default())
        } else {
            let kind = match strategy {
                BenchmarkStrategy::MscnSampleBm => LceModelKind::MscnSampleBm,
                BenchmarkStrategy::Jgmp => LceModelKind::Jgmp,
                _ => unreachable!(),
            };
            let train_data: Vec<(&str, &RawQueryTelemetry)> = queries
                .iter()
                .enumerate()
                .filter_map(|(i, q)| cached_telemetry.get(&i).map(|r| (q.name.as_str(), r)))
                .collect();
            let count = train_data.len();

            let dataset_constraints = match cfg.dataset {
                BenchmarkDataset::Job => crate::setup::job_key_constraints(),
                BenchmarkDataset::Tpch => crate::setup::tpch_key_constraints(),
            };
            let (dataset_pks, dataset_fks) =
                crate::setup::key_constraint_pairs(&dataset_constraints);
            let mut trainer = OnlineLceTrainer::new(
                kind,
                registered_tables.clone(),
                Arc::clone(&sample_meta.sample_context),
                sample_meta.column_stats.clone(),
                crate::telemetry::DEFAULT_RESERVOIR_CAPACITY.max(train_data.len()),
                10,
            )
            .with_table_row_counts(sample_meta.table_row_counts.clone())
            .with_constraints(dataset_pks, dataset_fks);
            let metrics =
                trainer.train_on_telemetry(&train_data, cfg.epochs, cfg.lr, cfg.batch_size)?;
            trainer.save_estimator(&save_path)?;
            (count, metrics)
        };

        let train_secs = t0.elapsed().as_secs_f64();
        eprintln!(
            "train-and-save [{}]: saved {} in {:.2}s (queries={train_queries}, train q50={:.2} q95={:.2} qmax={:.2})",
            strategy.label(),
            save_path.display(),
            train_secs,
            metrics.q50,
            metrics.q95,
            metrics.qmax
        );
        artifacts.push(TrainedModelArtifact {
            strategy: strategy.label().to_string(),
            dataset: cfg.dataset.name().to_string(),
            path: save_path,
            train_queries,
            train_secs,
            train_q50: metrics.q50,
            train_q95: metrics.q95,
            train_qmax: metrics.qmax,
        });
    }

    lce_global_state().set_estimator(None);
    set_use_lce(false);
    Ok(artifacts)
}

/// Trains a single learned cardinality model (`MscnSampleBm` or `Jgmp`) on the entire
/// Join Order Benchmark (JOB) dataset and writes the self-contained checkpoint to `output_path`.
pub async fn train_and_save_job_model(
    kind: LceModelKind,
    output_path: impl AsRef<Path>,
) -> Result<TrainedModelArtifact, Box<dyn Error>> {
    let strategy = match kind {
        LceModelKind::MscnSampleBm => BenchmarkStrategy::MscnSampleBm,
        LceModelKind::Jgmp => BenchmarkStrategy::Jgmp,
    };
    let dataset = BenchmarkDataset::Job;
    let cfg = LceBenchmarkConfig {
        dataset,
        data_dir: lce::paths::resolve_relative_path(dataset.default_data_candidates()),
        query_path: dataset.default_queries_path(),
        folds: 1,
        split: SplitMode::Grouped,
        epochs: 100,
        limit: None,
        timeout: Duration::from_secs(60),
        memory_limit_mb: 4096,
        sample_rows: 1000,
        online: false,
        lr: 0.0005,
        batch_size: 32,
        strategies: vec![strategy],
        train_json_dir: None,
        train_samples: 30_000,
        val_samples: 5_000,
        repeat: 1,
    };
    let mut artifacts = train_and_save_dataset_models(&cfg, output_path.as_ref()).await?;
    artifacts
        .pop()
        .ok_or_else(|| "expected one trained JOB artifact".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::telemetry::SubtreeTelemetry;
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use lce::estimator::SubplanQuery;

    fn dummy_specs(names: &[&str]) -> Vec<QuerySpec> {
        names
            .iter()
            .map(|n| QuerySpec {
                name: (*n).to_string(),
                sql: "SELECT 1".to_string(),
            })
            .collect()
    }

    #[test]
    fn query_group_key_strips_trailing_variant_letters() {
        assert_eq!(query_group_key("1a"), "1");
        assert_eq!(query_group_key("10c"), "10");
        assert_eq!(query_group_key("29b"), "29");
        assert_eq!(query_group_key("q17"), "q17");
        assert_eq!(query_group_key("abc"), "abc");
    }

    #[test]
    fn assign_folds_groups_template_variants_and_interleaves() {
        let specs = dummy_specs(&["1a", "1b", "2a", "2b", "3a", "4a"]);
        let grouped = assign_folds(&specs, 2, SplitMode::Grouped);
        assert_eq!(grouped[0], grouped[1], "1a and 1b must share a fold");
        assert_eq!(grouped[2], grouped[3], "2a and 2b must share a fold");
        assert_ne!(grouped[0], grouped[2], "group 1 and 2 must alternate folds");

        let interleaved = assign_folds(&specs, 3, SplitMode::Interleaved);
        assert_eq!(interleaved, vec![0, 1, 2, 0, 1, 2]);
    }

    #[test]
    fn percentile_handles_empty_singleton_and_sorted_slices() {
        assert_eq!(percentile(&[], 0.5), None);
        assert_eq!(percentile(&[42.0], 0.95), Some(42.0));
        let vals = [1.0, 2.0, 3.0, 4.0, 5.0];
        assert_eq!(percentile(&vals, 0.0), Some(1.0));
        assert_eq!(percentile(&vals, 0.5), Some(3.0));
        assert_eq!(percentile(&vals, 1.0), Some(5.0));
    }

    #[test]
    fn parse_strategies_dedups_and_rejects_unknown() {
        let parsed =
            parse_strategies("v1_default, v1_light, jgmp, v1_default, mscn_sample_bm").unwrap();
        assert_eq!(
            parsed,
            vec![
                BenchmarkStrategy::V1Default,
                BenchmarkStrategy::V1Light,
                BenchmarkStrategy::Jgmp,
                BenchmarkStrategy::MscnSampleBm,
            ]
        );
        assert!(parse_strategies("").is_err());
        assert!(parse_strategies("v1_default,bogus").is_err());
    }

    #[test]
    fn rotated_strategies_and_spread_helpers() {
        let strats = [
            BenchmarkStrategy::V1Default,
            BenchmarkStrategy::V1Light,
            BenchmarkStrategy::Jgmp,
        ];
        assert_eq!(
            rotated_strategies(&strats, 1),
            vec![
                BenchmarkStrategy::V1Light,
                BenchmarkStrategy::Jgmp,
                BenchmarkStrategy::V1Default,
            ]
        );
        let (med, min, max) = median_and_spread(&[3.0, 1.0, 2.0]);
        assert!((med - 2.0).abs() < 1e-9);
        assert_eq!((min, max), (Some(1.0), Some(3.0)));
    }

    #[test]
    fn canonical_resolved_signature_normalizes_join_order_without_alias_rewriting() {
        let (sig1, key1) = canonical_resolved_signature(
            &["title".into(), "cast_info".into()],
            &["title.id = cast_info.movie_id".into()],
            &[],
        );
        let (sig2, key2) = canonical_resolved_signature(
            &["cast_info".into(), "title".into()],
            &["cast_info.movie_id = title.id".into()],
            &[],
        );
        assert_eq!(key1, "cast_info,title");
        assert_eq!(key1, key2);
        assert_eq!(sig1, sig2);
    }

    #[test]
    fn score_recorded_estimates_uses_shared_reference_set_and_reports_coverage() {
        let mut refs = ReferenceSubplans::default();
        let raw = RawQueryTelemetry {
            subtrees: vec![
                SubtreeTelemetry {
                    tables: vec!["users".into()],
                    joins: vec![],
                    predicates: vec![],
                    actual_rows: 100.0,
                },
                SubtreeTelemetry {
                    tables: vec!["orders".into()],
                    joins: vec![],
                    predicates: vec![],
                    actual_rows: 500.0,
                },
            ],
            plan_has_limit: false,
        };
        refs.insert_from_telemetry("q1", &raw);
        let q1_refs = &refs.per_query["q1"];
        assert_eq!(refs.total_subplans(), 2);

        let (users_sig, _) = canonical_resolved_signature(&["users".into()], &[], &[]);
        let (orders_sig, _) = canonical_resolved_signature(&["orders".into()], &[], &[]);

        let mut rec_a = HashMap::new();
        rec_a.insert(users_sig.clone(), 200.0);
        rec_a.insert(orders_sig.clone(), 250.0);
        let (errs_a, map_a) = score_recorded_estimates(q1_refs, &rec_a);
        assert_eq!(errs_a.len(), 2);
        assert!((map_a[&users_sig] - 2.0).abs() < 1e-6);
        assert!((map_a[&orders_sig] - 2.0).abs() < 1e-6);

        let mut rec_b = HashMap::new();
        rec_b.insert(users_sig.clone(), 50.0);
        let (errs_b, map_b) = score_recorded_estimates(q1_refs, &rec_b);
        assert_eq!(errs_b.len(), 1, "missing subplan must remain uncovered");
        assert!((map_b[&users_sig] - 2.0).abs() < 1e-6);
        assert!(!map_b.contains_key(&orders_sig));
    }

    #[test]
    fn write_report_roundtrips_json() {
        let tmp = tempfile::tempdir().unwrap();
        let report = LceBenchmarkReport {
            dataset: "job".into(),
            query_count: 113,
            folds: 5,
            split: SplitMode::Grouped,
            epochs: 100,
            batch_size: 32,
            lr: 0.0005,
            memory_limit_mb: 2048,
            timeout_secs: 60,
            data_dir: "data/imdb".into(),
            train_json_dir: None,
            repeats: 1,
            strategies: vec![StrategyReport {
                strategy: "jgmp".into(),
                ok: 113,
                fail: 0,
                timeout: 0,
                train_secs: 200.0,
                opt_secs: 75.0,
                exec_secs: 14.0,
                e2e_secs: 89.0,
                opt_secs_min: Some(75.0),
                opt_secs_max: Some(75.0),
                exec_secs_min: Some(14.0),
                exec_secs_max: Some(14.0),
                e2e_secs_min: Some(89.0),
                e2e_secs_max: Some(89.0),
                p50_exec_ms: Some(115.0),
                p90_exec_ms: Some(220.0),
                q50: Some(2.8),
                q90: Some(93.0),
                q95: Some(364.0),
                qmax: Some(1000.0),
                covered_subplans: 100,
                total_subplans: 100,
                subplan_coverage: Some(1.0),
                lce_hits: 100,
                lce_fallbacks: 0,
                lce_passthroughs: 0,
                lce_hit_rate: Some(1.0),
                unseen_tables: 0,
                unseen_joins: 0,
                unseen_predicates: 0,
            }],
            common_ok_count: 113,
            common_ok: vec![CommonOkReport {
                strategy: "jgmp".into(),
                opt_secs: 75.0,
                exec_secs: 14.0,
                e2e_secs: 89.0,
            }],
            common_qerror_count: 0,
            common_qerror: vec![],
        };
        let path = write_report(&report, tmp.path()).unwrap();
        let text = fs::read_to_string(&path).unwrap();
        let restored: LceBenchmarkReport = serde_json::from_str(&text).unwrap();
        assert_eq!(restored.dataset, "job");
        assert_eq!(restored.strategies.len(), 1);
        assert_eq!(restored.strategies[0].ok, 113);
    }

    #[test]
    fn resolve_model_save_path_handles_file_and_directory() {
        let file_path = Path::new("models/job_jgmp.json");
        assert_eq!(
            resolve_model_save_path(
                file_path,
                BenchmarkStrategy::Jgmp,
                BenchmarkDataset::Job,
                true
            ),
            PathBuf::from("models/job_jgmp.json")
        );
        assert_eq!(
            resolve_model_save_path(
                Path::new("models"),
                BenchmarkStrategy::MscnSampleBm,
                BenchmarkDataset::Job,
                false
            ),
            PathBuf::from("models/mscn_sample_bm_job.json")
        );
        assert_eq!(
            resolve_model_save_path(
                Path::new("models/out.json"),
                BenchmarkStrategy::Jgmp,
                BenchmarkDataset::Job,
                false
            ),
            PathBuf::from("models/out.json/jgmp_job.json")
        );
    }

    #[tokio::test]
    async fn train_and_save_dataset_models_writes_reloadable_checkpoints() {
        use datafusion::arrow::array::Int64Array;
        use datafusion::arrow::record_batch::RecordBatch;
        use datafusion::dataframe::DataFrameWriteOptions;
        use datafusion::datasource::MemTable;

        let tmp = tempfile::tempdir().unwrap();
        let data_dir = tmp.path().join("data");
        fs::create_dir_all(&data_dir).unwrap();
        let out_dir = tmp.path().join("models");

        // Write minimal TPC-H-named Parquet tables so `BenchmarkDataset::Tpch` can run
        // without external fixtures.
        let session = SessionContext::new();
        let write_table =
            |name: &'static str,
             cols: Vec<Field>,
             arrs: Vec<Arc<dyn datafusion::arrow::array::Array>>| {
                let schema = Arc::new(Schema::new(cols));
                let batch = RecordBatch::try_new(schema.clone(), arrs).unwrap();
                let mem = MemTable::try_new(schema, vec![vec![batch]]).unwrap();
                let path = data_dir.join(format!("{name}.parquet"));
                let session = session.clone();
                async move {
                    session.register_table(name, Arc::new(mem)).unwrap();
                    session
                        .table(name)
                        .await
                        .unwrap()
                        .write_parquet(path.to_str().unwrap(), DataFrameWriteOptions::new(), None)
                        .await
                        .unwrap();
                }
            };

        for tbl in TPCH_TABLES {
            let (cols, arrs): (Vec<Field>, Vec<Arc<dyn datafusion::arrow::array::Array>>) =
                match *tbl {
                    "nation" => (
                        vec![
                            Field::new("n_nationkey", DataType::Int64, false),
                            Field::new("n_regionkey", DataType::Int64, false),
                        ],
                        vec![
                            Arc::new(Int64Array::from(vec![1, 2, 3])),
                            Arc::new(Int64Array::from(vec![10, 10, 20])),
                        ],
                    ),
                    "region" => (
                        vec![Field::new("r_regionkey", DataType::Int64, false)],
                        vec![Arc::new(Int64Array::from(vec![10, 20]))],
                    ),
                    _ => (
                        vec![Field::new("k", DataType::Int64, false)],
                        vec![Arc::new(Int64Array::from(vec![1]))],
                    ),
                };
            write_table(tbl, cols, arrs).await;
        }

        let sql_path = tmp.path().join("q1.sql");
        fs::write(
            &sql_path,
            "SELECT n.n_nationkey FROM nation n JOIN region r ON n.n_regionkey = r.r_regionkey WHERE n.n_nationkey > 1",
        )
        .unwrap();

        let cfg = LceBenchmarkConfig {
            dataset: BenchmarkDataset::Tpch,
            data_dir,
            query_path: sql_path,
            folds: 1,
            split: SplitMode::Grouped,
            epochs: 2,
            limit: None,
            timeout: Duration::from_secs(30),
            memory_limit_mb: 512,
            sample_rows: 100,
            online: false,
            lr: 0.001,
            batch_size: 4,
            strategies: vec![BenchmarkStrategy::MscnSampleBm, BenchmarkStrategy::Jgmp],
            train_json_dir: None,
            train_samples: 100,
            val_samples: 100,
            repeat: 1,
        };

        let artifacts = train_and_save_dataset_models(&cfg, &out_dir).await.unwrap();
        assert_eq!(artifacts.len(), 2);

        let probe = SubplanQuery {
            query_name: None,
            tables: vec!["nation".into(), "region".into()],
            predicates: vec![],
            joins: vec!["nation.n_regionkey = region.r_regionkey".into()],
        };
        for artifact in artifacts {
            assert!(artifact.path.exists(), "missing {:?}", artifact.path);
            let loaded =
                lce::estimator::CardinalityEstimator::load_checkpoint(&artifact.path).unwrap();
            let est = loaded.estimate_one(&probe).unwrap();
            assert!(est.is_finite() && est >= 1.0, "bad estimate {est}");
        }
    }

    #[tokio::test]
    async fn run_lce_benchmark_fails_fast_when_fold_has_no_training_telemetry() {
        use datafusion::arrow::array::Int64Array;
        use datafusion::arrow::datatypes::{DataType, Field, Schema};
        use datafusion::arrow::record_batch::RecordBatch;
        use datafusion::dataframe::DataFrameWriteOptions;
        use datafusion::datasource::MemTable;

        let tmp = tempfile::tempdir().unwrap();
        let data_dir = tmp.path().join("data");
        fs::create_dir_all(&data_dir).unwrap();
        let session = SessionContext::new();
        for tbl in TPCH_TABLES {
            let schema = Arc::new(Schema::new(vec![Field::new("k", DataType::Int64, false)]));
            let batch =
                RecordBatch::try_new(schema.clone(), vec![Arc::new(Int64Array::from(vec![1]))])
                    .unwrap();
            let mem = MemTable::try_new(schema, vec![vec![batch]]).unwrap();
            session.register_table(*tbl, Arc::new(mem)).unwrap();
            session
                .table(*tbl)
                .await
                .unwrap()
                .write_parquet(
                    data_dir.join(format!("{tbl}.parquet")).to_str().unwrap(),
                    DataFrameWriteOptions::new(),
                    None,
                )
                .await
                .unwrap();
        }

        // Only 1 query with 2 folds means fold 0 has 0 training queries -> must fail fast.
        // Also ensure LIMIT 1 produces no complete telemetry anyway.
        let sql_path = tmp.path().join("q1.sql");
        fs::write(&sql_path, "SELECT k FROM lineitem LIMIT 1").unwrap();

        let cfg = LceBenchmarkConfig {
            dataset: BenchmarkDataset::Tpch,
            data_dir,
            query_path: sql_path,
            folds: 2,
            split: SplitMode::Grouped,
            epochs: 1,
            limit: None,
            timeout: Duration::from_secs(30),
            memory_limit_mb: 512,
            sample_rows: 100,
            online: false,
            lr: 0.001,
            batch_size: 4,
            strategies: vec![BenchmarkStrategy::MscnSampleBm],
            train_json_dir: None,
            train_samples: 100,
            val_samples: 100,
            repeat: 1,
        };

        let res = run_lce_benchmark(&cfg).await;
        assert!(
            res.is_err(),
            "expected fold with empty training data to fail fast"
        );
        assert!(
            lce_global_state().estimator().is_none(),
            "global estimator must be cleared on fold failure"
        );
    }

    #[test]
    fn score_query_recorder_scores_estimates_even_on_execution_failure() {
        let mut refs = ReferenceSubplans::default();
        refs.insert_from_telemetry(
            "oom_q",
            &RawQueryTelemetry {
                subtrees: vec![SubtreeTelemetry {
                    tables: vec!["orders".into()],
                    joins: vec![],
                    predicates: vec![],
                    actual_rows: 100.0,
                }],
                plan_has_limit: false,
            },
        );
        let (sig, _) = canonical_resolved_signature(&["orders".into()], &[], &[]);
        let mut ctx = optd_core::QueryContext::new();
        let col =
            optd_core::ColumnData::new("o_orderkey", datafusion::arrow::datatypes::DataType::Int64)
                .add(&mut ctx);
        let scan = optd_core::OperatorData::Scan(optd_core::Scan {
            execution: optd_core::Execution::Logical,
            table: optd_core::TableRef::bare("orders"),
            columns: vec![col],
        })
        .add(&mut ctx);
        let rec: EstimateRecorder = Arc::new(std::sync::Mutex::new(HashMap::new()));
        rec.lock().unwrap().insert(scan, 400.0);

        let mut summary = StrategySummary::default();
        score_query_recorder(Some(&refs), Some(rec), Some(ctx), "oom_q", &mut summary);
        assert_eq!(summary.covered_subplans, 1);
        assert_eq!(summary.q_errors.len(), 1);
        assert!((summary.q_errors[0] - 4.0).abs() < 1e-6);
        assert!((summary.q_errors_by_key[&("oom_q".into(), sig)] - 4.0).abs() < 1e-6);
    }
}
