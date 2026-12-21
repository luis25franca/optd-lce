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
use lce::estimator::SubplanQuery;
use optd_core::lce::{
    LceFeatureExtractor, LceStats, lce_global_state, lce_stats, reset_lce_stats, set_use_lce,
};
use optd_core::{CardinalityEstimationV1, PlannedQuery, Relation};
use serde::{Deserialize, Serialize};

use crate::cardinality_regression::{QuerySpec, load_query_specs};
use crate::config::OptdExtensionConfig;
use crate::runner::{ExecutedPlanResult, OptdRunner};
use crate::setup::{JOB_TABLES, TPCH_TABLES, register_parquet_tables_from_dir};
use crate::telemetry::{
    LceModelKind, OnlineLceTrainer, RawQueryTelemetry, collect_raw_query_telemetry,
    populate_sample_context_from_session,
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
    V1Sketches,
    MscnSampleBm,
    Jgmp,
}

impl BenchmarkStrategy {
    /// Canonical CLI/report label.
    pub fn label(self) -> &'static str {
        match self {
            Self::V1Default => "v1_default",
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
            "v1_sketches" => BenchmarkStrategy::V1Sketches,
            "mscn_sample_bm" => BenchmarkStrategy::MscnSampleBm,
            "jgmp" => BenchmarkStrategy::Jgmp,
            other => {
                return Err(format!(
                    "unknown strategy '{other}' (expected one of: v1_default, v1_sketches, mscn_sample_bm, jgmp)"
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
    pub lce_stats: LceStats,
    pub per_query: HashMap<String, (Duration, Duration)>,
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
    pub p50_exec_ms: Option<f64>,
    pub p90_exec_ms: Option<f64>,
    pub q50: Option<f64>,
    pub q90: Option<f64>,
    pub q95: Option<f64>,
    pub qmax: Option<f64>,
    pub lce_hits: u64,
    pub lce_fallbacks: u64,
    pub lce_passthroughs: u64,
    pub lce_hit_rate: Option<f64>,
}

/// Serializable apples-to-apples timings on queries that succeeded in all strategies.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CommonOkReport {
    pub strategy: String,
    pub opt_secs: f64,
    pub exec_secs: f64,
    pub e2e_secs: f64,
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
    pub strategies: Vec<StrategyReport>,
    pub common_ok_count: usize,
    pub common_ok: Vec<CommonOkReport>,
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

fn resolve_qualified_col(col: &str) -> String {
    if let Some((tbl, name)) = col.split_once('.') {
        format!("{}.{}", lce::resolve_table_alias(tbl), name)
    } else {
        col.to_string()
    }
}

/// Build `(full_signature, table_set_key)` after normalizing table aliases and join order.
pub fn canonical_resolved_signature(
    tables: &[String],
    joins: &[String],
    predicates: &[lce::featurizer::Predicate],
) -> (String, String) {
    let mut resolved_tables: Vec<String> = tables
        .iter()
        .map(|t| lce::resolve_table_alias(t).to_string())
        .collect();
    resolved_tables.sort();
    resolved_tables.dedup();
    let table_key = resolved_tables.join(",");

    let mut resolved_joins: Vec<String> = joins
        .iter()
        .map(|j| {
            if let Some((l, r)) = j.split_once('=') {
                let l_res = resolve_qualified_col(l.trim());
                let r_res = resolve_qualified_col(r.trim());
                lce::estimator::canonical_join(&format!("{l_res} = {r_res}"))
            } else {
                j.trim().to_string()
            }
        })
        .collect();
    resolved_joins.sort();
    resolved_joins.dedup();

    let resolved_preds: Vec<lce::featurizer::Predicate> = predicates
        .iter()
        .map(|p| lce::featurizer::Predicate {
            column: resolve_qualified_col(&p.column),
            operator: p.operator.clone(),
            value: p.value.clone(),
        })
        .collect();

    let full_sig =
        lce::canonical_subplan_signature(&resolved_tables, &resolved_joins, &resolved_preds);
    (full_sig, table_key)
}

fn collect_v1_estimates_by_sig(
    planned: &PlannedQuery,
) -> (HashMap<String, f64>, HashMap<String, f64>) {
    let mut exact_map = HashMap::new();
    let mut table_map = HashMap::new();
    let Some(root) = planned.query.root() else {
        return (exact_map, table_map);
    };
    let mut analyses = planned.analyze();
    let mut stack = vec![root];
    let mut visited = HashSet::new();
    while let Some(op) = stack.pop() {
        if !visited.insert(op) {
            continue;
        }
        let feats = LceFeatureExtractor::extract(op, &planned.query);
        if !feats.unsupported
            && !feats.tables.is_empty()
            && let Ok(prof) = analyses.get::<CardinalityEstimationV1>(&planned.query, op)
        {
            let est = prof.rows.value.max(1.0);
            let (full_sig, table_key) =
                canonical_resolved_signature(&feats.tables, &feats.joins, &feats.predicates);
            exact_map.entry(full_sig).or_insert(est);
            table_map.entry(table_key).or_insert(est);
        }
        for child in op.get(&planned.query).inputs() {
            stack.push(child);
        }
    }
    (exact_map, table_map)
}

/// Compute per-subtree Q-errors by matching executed physical-plan subtrees in `raw`
/// against the active strategy's estimates on `planned`.
pub fn compute_subtree_q_errors(
    strategy: BenchmarkStrategy,
    planned: &PlannedQuery,
    raw: &RawQueryTelemetry,
) -> Vec<f64> {
    let (exact_v1, table_v1) = collect_v1_estimates_by_sig(planned);
    let mut errs = Vec::with_capacity(raw.subtrees.len());
    for sub in &raw.subtrees {
        let actual = sub.actual_rows.max(1.0);
        let (full_sig, table_key) =
            canonical_resolved_signature(&sub.tables, &sub.joins, &sub.predicates);
        let v1_est = || {
            exact_v1
                .get(&full_sig)
                .or_else(|| table_v1.get(&table_key))
                .copied()
        };
        let est = match strategy {
            BenchmarkStrategy::V1Default | BenchmarkStrategy::V1Sketches => v1_est(),
            BenchmarkStrategy::MscnSampleBm | BenchmarkStrategy::Jgmp => {
                let learned = lce_global_state().estimator().and_then(|e| {
                    let q = SubplanQuery {
                        query_name: None,
                        tables: sub.tables.clone(),
                        predicates: sub.predicates.clone(),
                        joins: sub.joins.clone(),
                    };
                    e.estimate_one(&q).ok()
                });
                learned.or_else(v1_est)
            }
        };
        if let Some(e) = est
            && e.is_finite()
        {
            let clamped = e.max(1.0);
            errs.push((clamped / actual).max(actual / clamped));
        }
    }
    errs
}

fn new_session(memory_limit_mb: usize) -> Result<SessionContext, Box<dyn Error>> {
    let cfg = SessionConfig::new()
        .with_information_schema(true)
        .with_option_extension(OptdExtensionConfig::default());
    let pool_bytes = memory_limit_mb.saturating_mul(1024 * 1024);
    let runtime = RuntimeEnvBuilder::new()
        .with_memory_pool(Arc::new(GreedyMemoryPool::new(pool_bytes)))
        .build_arc()?;
    Ok(SessionContext::new_with_config_rt(cfg, runtime))
}

async fn evaluate_queries<F>(
    runner: &OptdRunner,
    strategy: BenchmarkStrategy,
    queries: &[(usize, &QuerySpec)],
    timeout: Duration,
    record_summary: bool,
    summary: &mut StrategySummary,
    mut on_ok: F,
) where
    F: FnMut(usize, &QuerySpec, &ExecutedPlanResult, RawQueryTelemetry),
{
    for &(idx, q) in queries {
        match tokio::time::timeout(timeout, runner.plan_and_execute_sql(&q.sql)).await {
            Ok(Ok(exec)) => {
                let raw = collect_raw_query_telemetry(&exec.physical_plan, exec.row_count);
                if record_summary {
                    let qerrs = compute_subtree_q_errors(strategy, &exec.planned_query, &raw);
                    summary.ok += 1;
                    summary.opt_time += exec.opt_time;
                    summary.exec_time += exec.exec_time;
                    summary
                        .exec_times_ms
                        .push(exec.exec_time.as_secs_f64() * 1000.0);
                    summary.q_errors.extend(qerrs);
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
    let mut strategy_reports = Vec::with_capacity(summaries.len());
    for (strategy, s) in summaries.iter_mut() {
        s.exec_times_ms.sort_by(f64::total_cmp);
        s.q_errors.sort_by(f64::total_cmp);
        let e2e = s.opt_time + s.exec_time;
        let hit_rate = if s.lce_stats.hits + s.lce_stats.fallbacks > 0 {
            Some(s.lce_stats.hit_rate())
        } else {
            None
        };
        strategy_reports.push(StrategyReport {
            strategy: strategy.label().to_string(),
            ok: s.ok,
            fail: s.fail,
            timeout: s.timeout,
            train_secs: s.train_time.as_secs_f64(),
            opt_secs: s.opt_time.as_secs_f64(),
            exec_secs: s.exec_time.as_secs_f64(),
            e2e_secs: e2e.as_secs_f64(),
            p50_exec_ms: percentile(&s.exec_times_ms, 0.50),
            p90_exec_ms: percentile(&s.exec_times_ms, 0.90),
            q50: percentile(&s.q_errors, 0.50),
            q90: percentile(&s.q_errors, 0.90),
            q95: percentile(&s.q_errors, 0.95),
            qmax: s.q_errors.last().copied(),
            lce_hits: s.lce_stats.hits,
            lce_fallbacks: s.lce_stats.fallbacks,
            lce_passthroughs: s.lce_stats.passthroughs,
            lce_hit_rate: hit_rate,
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
        strategies: strategy_reports,
        common_ok_count: common_set.len(),
        common_ok,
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

    let base_session = new_session(cfg.memory_limit_mb)?;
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

    let run_v1_default = cfg.strategies.contains(&BenchmarkStrategy::V1Default);
    let run_learned = cfg.strategies.contains(&BenchmarkStrategy::MscnSampleBm)
        || cfg.strategies.contains(&BenchmarkStrategy::Jgmp);
    let need_telemetry = run_v1_default || (run_learned && cfg.train_json_dir.is_none());

    let mut summaries: Vec<(BenchmarkStrategy, StrategySummary)> = Vec::new();
    let mut cached_telemetry: HashMap<usize, RawQueryTelemetry> = HashMap::new();
    let all_indexed: Vec<(usize, &QuerySpec)> = queries.iter().enumerate().collect();

    if need_telemetry {
        lce_global_state().set_estimator(None);
        set_use_lce(false);
        reset_lce_stats();
        let base_runner = OptdRunner::new(base_session);

        eprintln!("Phase 1: running v1_default across all queries to collect telemetry...");
        let mut v1_summary = StrategySummary::default();
        evaluate_queries(
            &base_runner,
            BenchmarkStrategy::V1Default,
            &all_indexed,
            cfg.timeout,
            run_v1_default,
            &mut v1_summary,
            |idx, _, _, raw| {
                cached_telemetry.insert(idx, raw);
            },
        )
        .await;
        if run_v1_default {
            summaries.push((BenchmarkStrategy::V1Default, v1_summary));
        }
    }

    for &strategy in &cfg.strategies {
        if strategy == BenchmarkStrategy::V1Default {
            continue;
        }
        eprintln!("Evaluating strategy: {}", strategy.label());
        let mut summary = StrategySummary::default();

        match strategy {
            BenchmarkStrategy::V1Sketches => {
                lce_global_state().set_estimator(None);
                set_use_lce(false);
                reset_lce_stats();
                // Full-scan sketches materialize entire Parquet tables in memory.
                let sketch_mem_mb = cfg.memory_limit_mb.max(8192);
                let session = new_session(sketch_mem_mb)?;
                register_parquet_tables_from_dir(&session, table_list, &cfg.data_dir).await?;
                let runner = OptdRunner::with_full_scan_sketches(session);
                evaluate_queries(
                    &runner,
                    strategy,
                    &all_indexed,
                    cfg.timeout,
                    true,
                    &mut summary,
                    |_, _, _, _| {},
                )
                .await;
            }
            BenchmarkStrategy::MscnSampleBm | BenchmarkStrategy::Jgmp => {
                reset_lce_stats();
                let session = new_session(cfg.memory_limit_mb)?;
                register_parquet_tables_from_dir(&session, table_list, &cfg.data_dir).await?;
                let runner = OptdRunner::new(session);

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
                    lce_global_state().set_estimator(Some(est));
                    set_use_lce(true);

                    evaluate_queries(
                        &runner,
                        strategy,
                        &all_indexed,
                        cfg.timeout,
                        true,
                        &mut summary,
                        |_, _, _, _| {},
                    )
                    .await;
                    summary.lce_stats = lce_stats();
                } else {
                    let kind = match strategy {
                        BenchmarkStrategy::MscnSampleBm => LceModelKind::MscnSampleBm,
                        BenchmarkStrategy::Jgmp => LceModelKind::Jgmp,
                        _ => unreachable!(),
                    };

                    for fold_id in 0..folds {
                        let train_data: Vec<(&str, &RawQueryTelemetry)> = queries
                            .iter()
                            .enumerate()
                            .filter(|(i, _)| fold_assignments[*i] != fold_id)
                            .filter_map(|(i, q)| {
                                cached_telemetry.get(&i).map(|r| (q.name.as_str(), r))
                            })
                            .collect();

                        let mut trainer = OnlineLceTrainer::new(
                            kind,
                            registered_tables.clone(),
                            Arc::clone(&sample_meta.sample_context),
                            sample_meta.column_stats.clone(),
                            100_000,
                            10,
                        )
                        .with_table_row_counts(sample_meta.table_row_counts.clone());
                        let t0 = Instant::now();
                        if !train_data.is_empty() {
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
                                    eprintln!(
                                        "[{} fold {fold_id}] training failed: {e}",
                                        strategy.label()
                                    );
                                }
                            }
                        }
                        summary.train_time += t0.elapsed();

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
                            strategy,
                            &test_queries,
                            cfg.timeout,
                            true,
                            &mut summary,
                            |_, q, exec, _| {
                                if online {
                                    let _ = trainer.ingest_plan_and_maybe_retrain(
                                        &exec.physical_plan,
                                        &q.name,
                                        exec.row_count,
                                        online_epochs,
                                        lr,
                                        batch_size,
                                    );
                                }
                            },
                        )
                        .await;
                    }
                    summary.lce_stats = lce_stats();
                }
            }
            BenchmarkStrategy::V1Default => unreachable!(),
        }

        lce_global_state().set_estimator(None);
        set_use_lce(false);
        summaries.push((strategy, summary));
    }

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
        if s.lce_hits + s.lce_fallbacks + s.lce_passthroughs > 0 {
            eprintln!(
                "  [{}] LCE stats: hits={} fallbacks={} passthroughs={} hit_rate={:.1}%",
                s.strategy,
                s.lce_hits,
                s.lce_fallbacks,
                s.lce_passthroughs,
                s.lce_hit_rate.unwrap_or(0.0) * 100.0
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
            BenchmarkStrategy::V1Default,
            &all_indexed,
            cfg.timeout,
            true,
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
                ..Default::default()
            };
            let mut est = lce::estimator::CardinalityEstimator::train(est_cfg)?;
            est.set_sample_context(Arc::clone(&sample_meta.sample_context));
            if matches!(strategy, BenchmarkStrategy::Jgmp)
                && !sample_meta.table_row_counts.is_empty()
            {
                est.set_jgmp_table_row_counts(sample_meta.table_row_counts.clone());
            }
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

            let mut trainer = OnlineLceTrainer::new(
                kind,
                registered_tables.clone(),
                Arc::clone(&sample_meta.sample_context),
                sample_meta.column_stats.clone(),
                100_000,
                10,
            )
            .with_table_row_counts(sample_meta.table_row_counts.clone());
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
    use optd_core::{
        Catalog, ColumnData, MemoryCatalog, OperatorData, QueryContext, Scan, TableRef,
        TableStatistics,
    };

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
        let parsed = parse_strategies("v1_default, jgmp, v1_default, mscn_sample_bm").unwrap();
        assert_eq!(
            parsed,
            vec![
                BenchmarkStrategy::V1Default,
                BenchmarkStrategy::Jgmp,
                BenchmarkStrategy::MscnSampleBm,
            ]
        );
        assert!(parse_strategies("").is_err());
        assert!(parse_strategies("v1_default,bogus").is_err());
    }

    #[test]
    fn canonical_resolved_signature_normalizes_aliases_and_join_order() {
        let (sig1, key1) = canonical_resolved_signature(
            &["t".into(), "ci".into()],
            &["t.id = ci.movie_id".into()],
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
    fn compute_subtree_q_errors_matches_v1_scan_estimate() {
        let mut ctx = QueryContext::new();
        let col = ColumnData::with_qualifier("id", DataType::Int64, "users").add(&mut ctx);
        let scan = OperatorData::Scan(Scan {
            execution: optd_core::Execution::Logical,
            table: TableRef::bare("users"),
            columns: vec![col],
        })
        .add(&mut ctx);
        ctx.set_root(scan);

        let catalog = Arc::new(MemoryCatalog::new("default", "public"));
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
        catalog
            .create_table(TableRef::bare("users"), schema, None)
            .unwrap();
        catalog
            .set_table_statistics(
                TableRef::bare("users"),
                TableStatistics {
                    row_count: Some(200),
                    size_bytes: None,
                    column_statistics: Default::default(),
                    constraints: Default::default(),
                },
            )
            .unwrap();
        let planned = PlannedQuery::new(ctx, catalog);
        let raw = RawQueryTelemetry {
            subtrees: vec![SubtreeTelemetry {
                tables: vec!["users".into()],
                joins: vec![],
                predicates: vec![],
                actual_rows: 100.0,
            }],
            plan_has_limit: false,
        };

        let errs = compute_subtree_q_errors(BenchmarkStrategy::V1Default, &planned, &raw);
        assert_eq!(errs.len(), 1);
        assert!(
            (errs[0] - 2.0).abs() < 1e-6,
            "expected q-error 2.0, got {:?}",
            errs
        );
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
            strategies: vec![StrategyReport {
                strategy: "jgmp".into(),
                ok: 113,
                fail: 0,
                timeout: 0,
                train_secs: 200.0,
                opt_secs: 75.0,
                exec_secs: 14.0,
                e2e_secs: 89.0,
                p50_exec_ms: Some(115.0),
                p90_exec_ms: Some(220.0),
                q50: Some(2.8),
                q90: Some(93.0),
                q95: Some(364.0),
                qmax: Some(1000.0),
                lce_hits: 100,
                lce_fallbacks: 0,
                lce_passthroughs: 0,
                lce_hit_rate: Some(1.0),
            }],
            common_ok_count: 113,
            common_ok: vec![CommonOkReport {
                strategy: "jgmp".into(),
                opt_secs: 75.0,
                exec_secs: 14.0,
                e2e_secs: 89.0,
            }],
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
}
