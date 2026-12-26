//! Local DataFusion physical execution telemetry and online LCE training loop.
//!
//! Traverses DataFusion `ExecutionPlan` trees post-execution, structurally inspecting
//! physical operators (`DataSourceExec`, `FilterExec`, `HashJoinExec`, `NestedLoopJoinExec`,
//! `CrossJoinExec`, `ProjectionExec`) and propagating per-column `(table, column_name)`
//! provenance bottom-up. Converts significant intermediate subplans into `lce::training::Sample`
//! entries with exact output row counts from DataFusion metrics.

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use datafusion::arrow::array::{Array, Date32Array, Float64Array};
use datafusion::arrow::compute::cast;
use datafusion::arrow::datatypes::DataType as ArrowDataType;
use datafusion::arrow::util::display::array_value_to_string;
use datafusion::common::JoinSide;
use datafusion::common::ScalarValue as DFScalarValue;
use datafusion::logical_expr::{JoinType as DFJoinType, Operator as DFLogicalOp};
use datafusion::physical_expr::expressions::{
    BinaryExpr, CastExpr, Column as PhysicalColumn, InListExpr, IsNotNullExpr, IsNullExpr,
    LikeExpr, Literal, NegativeExpr, NotExpr, TryCastExpr,
};
use datafusion::physical_plan::aggregates::AggregateExec;
use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
use datafusion::physical_plan::filter::FilterExec;
use datafusion::physical_plan::joins::utils::JoinFilter;
use datafusion::physical_plan::joins::{
    CrossJoinExec, HashJoinExec, NestedLoopJoinExec, PartitionMode,
};
use datafusion::physical_plan::limit::{GlobalLimitExec, LocalLimitExec};
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::physical_plan::sorts::sort_preserving_merge::SortPreservingMergeExec;
use datafusion::physical_plan::{ExecutionPlan, PhysicalExpr};
use datafusion::prelude::SessionContext;
use datafusion_datasource::file_scan_config::FileScanConfig;
use datafusion_datasource::memory::MemorySourceConfig;
use datafusion_datasource::source::DataSourceExec;
use futures::StreamExt;
use lce::estimator::{
    CardinalityEstimator, EvalMetrics, LossType, default_device, default_flow_batch_size,
    default_flow_cost_model, default_flow_mse_weight, default_flow_weight, default_loss_type,
};
use lce::featurizer::{
    ColumnStat, Featurizer, FeaturizerConfig, Predicate, PredicateValue, normalize_cmp_op,
};
use lce::flow_loss::{FlowCostModel, FlowGraph};
use lce::qrep::SubplanKey;
use lce::replay_buffer::{QueryExperience, ReservoirReplayBuffer};
use lce::sample_evaluator::{SampleContext, TableSample};
use lce::training::Sample;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

/// Disable DataFusion runtime dynamic filter pushdown so physical execution metrics
/// reflect true unpruned operator cardinalities during label collection.
///
/// Labels collected with dynamic filters enabled may be artificially lowered by runtime
/// row-group or page pruning and must not be used for training or Q-error evaluation.
pub fn disable_dynamic_filters(
    mut cfg: datafusion::prelude::SessionConfig,
) -> datafusion::prelude::SessionConfig {
    let opts = &mut cfg.options_mut().optimizer;
    opts.enable_dynamic_filter_pushdown = false;
    opts.enable_join_dynamic_filter_pushdown = false;
    opts.enable_topk_dynamic_filter_pushdown = false;
    opts.enable_aggregate_dynamic_filter_pushdown = false;
    cfg
}

/// Returns `true` if any DataFusion runtime dynamic filter pushdown option is enabled.
pub fn has_dynamic_filters_enabled(cfg: &datafusion::prelude::SessionConfig) -> bool {
    let opts = &cfg.options().optimizer;
    opts.enable_dynamic_filter_pushdown
        || opts.enable_join_dynamic_filter_pushdown
        || opts.enable_topk_dynamic_filter_pushdown
        || opts.enable_aggregate_dynamic_filter_pushdown
}

static UNRESOLVED_TABLE_SCANS: AtomicU64 = AtomicU64::new(0);

/// Returns the number of physical scans skipped because they could not be mapped
/// to a registered table name.
pub fn unresolved_table_scans() -> u64 {
    UNRESOLVED_TABLE_SCANS.load(Ordering::Relaxed)
}

/// Resets the unresolved physical table-scan counter to zero.
pub fn reset_unresolved_table_scans() {
    UNRESOLVED_TABLE_SCANS.store(0, Ordering::Relaxed);
}

/// Default maximum number of queries retained in the online retraining reservoir.
pub const DEFAULT_RESERVOIR_CAPACITY: usize = 1_000;

/// Formats a table name canonically relative to the session's default catalog and schema.
///
/// Tables in the default catalog and schema stay bare (`orders`), non-default schemas are
/// schema-qualified (`s2.items`), and non-default catalogs are fully qualified (`cat.s2.items`).
pub fn canonical_table_name(
    default_catalog: &str,
    default_schema: &str,
    catalog: &str,
    schema: &str,
    table: &str,
) -> String {
    if catalog.eq_ignore_ascii_case(default_catalog) {
        if schema.eq_ignore_ascii_case(default_schema) {
            table.to_string()
        } else {
            format!("{schema}.{table}")
        }
    } else {
        format!("{catalog}.{schema}.{table}")
    }
}

/// Maps physical DataFusion scan sources back to registered catalog table names.
///
/// Built from a `SessionContext`'s registered providers rather than guessing from file
/// stems or benchmark aliases.
#[derive(Debug, Clone, Default)]
pub struct TableNameResolver {
    /// `(normalized_url_prefix, table_name)` sorted longest-prefix first.
    path_prefixes: Vec<(String, String)>,
    /// Maps `Arc::as_ptr(&provider.schema()) as usize` to the unique registered table name
    /// (`None` when multiple tables share the exact same `Arc<Schema>` pointer).
    schema_ptrs: HashMap<usize, Option<String>>,
    /// Maps a `MemTable`'s first non-empty batch first-column `Arc` pointer to its unique
    /// registered table name, disambiguating tables that share the same `Arc<Schema>`.
    batch_ptrs: HashMap<usize, Option<String>>,
}

fn first_batch_col_ptr(batches: &[datafusion::arrow::record_batch::RecordBatch]) -> Option<usize> {
    for batch in batches {
        if batch.num_columns() > 0 {
            return Some(Arc::as_ptr(batch.column(0)) as *const () as usize);
        }
    }
    None
}

impl TableNameResolver {
    /// Inspects all registered tables across all catalogs and schemas (skipping
    /// `information_schema`) to build a resolver.
    pub async fn from_session(session: &SessionContext) -> Self {
        if has_dynamic_filters_enabled(&session.copied_config()) {
            eprintln!(
                "[LCE] WARNING: DataFusion dynamic filter pushdown is enabled on this session; \
                 collected telemetry labels may be undercounted. Call `disable_dynamic_filters` \
                 before creating the session for label collection."
            );
        }

        let mut path_prefixes: Vec<(String, String)> = Vec::new();
        let mut schema_ptrs: HashMap<usize, Option<String>> = HashMap::new();
        let mut batch_ptrs: HashMap<usize, Option<String>> = HashMap::new();

        let session_cfg = session.copied_config();
        let default_catalog = session_cfg.options().catalog.default_catalog.clone();
        let default_schema = session_cfg.options().catalog.default_schema.clone();

        for cat_name in session.catalog_names() {
            let Some(catalog) = session.catalog(&cat_name) else {
                continue;
            };
            for schema_name in catalog.schema_names() {
                if schema_name.eq_ignore_ascii_case("information_schema") {
                    continue;
                }
                let Some(schema) = catalog.schema(&schema_name) else {
                    continue;
                };
                for table_name in schema.table_names() {
                    let Ok(Some(provider)) = schema.table(&table_name).await else {
                        continue;
                    };
                    let qualified_name = canonical_table_name(
                        &default_catalog,
                        &default_schema,
                        &cat_name,
                        &schema_name,
                        &table_name,
                    );
                    if let Some(listing) =
                        provider.downcast_ref::<datafusion::datasource::listing::ListingTable>()
                    {
                        for url in listing.table_paths() {
                            let prefix = url.prefix().as_ref().trim_matches('/').to_string();
                            path_prefixes.push((prefix, qualified_name.clone()));
                        }
                    } else {
                        let ptr = Arc::as_ptr(&provider.schema()) as usize;
                        schema_ptrs
                            .entry(ptr)
                            .and_modify(|existing| {
                                if existing.as_deref() != Some(qualified_name.as_str()) {
                                    *existing = None;
                                }
                            })
                            .or_insert_with(|| Some(qualified_name.clone()));

                        if let Some(mem) =
                            provider.downcast_ref::<datafusion::datasource::MemTable>()
                        {
                            for partition in &mem.batches {
                                let guard = partition.read().await;
                                if let Some(bptr) = first_batch_col_ptr(&guard) {
                                    batch_ptrs
                                        .entry(bptr)
                                        .and_modify(|existing| {
                                            if existing.as_deref() != Some(qualified_name.as_str())
                                            {
                                                *existing = None;
                                            }
                                        })
                                        .or_insert_with(|| Some(qualified_name.clone()));
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }

        path_prefixes.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.0.cmp(&b.0)));
        Self {
            path_prefixes,
            schema_ptrs,
            batch_ptrs,
        }
    }

    /// Resolves a file object location string to a registered table name using longest-prefix match.
    pub fn resolve_file_location(&self, location: &str) -> Option<&str> {
        let loc = location.trim_matches('/');
        for (prefix, table_name) in &self.path_prefixes {
            if prefix.is_empty() {
                continue;
            }
            if loc == prefix
                || loc
                    .strip_prefix(prefix.as_str())
                    .is_some_and(|rest| rest.starts_with('/'))
            {
                return Some(table_name.as_str());
            }
        }
        None
    }

    /// Resolves a non-listing provider schema `Arc` pointer to its unique registered table name.
    pub fn resolve_schema_ptr(&self, ptr: usize) -> Option<&str> {
        self.schema_ptrs.get(&ptr).and_then(|v| v.as_deref())
    }

    /// Resolves a `MemTable` first-column batch pointer to its unique registered table name.
    pub fn resolve_batch_ptr(&self, ptr: usize) -> Option<&str> {
        self.batch_ptrs.get(&ptr).and_then(|v| v.as_deref())
    }
}

/// Intermediate telemetry extracted from a single physical subtree.
#[derive(Debug, Clone, Default)]
pub struct SubtreeTelemetry {
    pub tables: Vec<String>,
    pub joins: Vec<String>,
    pub predicates: Vec<Predicate>,
    pub actual_rows: f64,
}

/// Extracted, deduplicated subplan telemetry for one executed query.
#[derive(Debug, Clone, Default)]
pub struct RawQueryTelemetry {
    pub subtrees: Vec<SubtreeTelemetry>,
    pub plan_has_limit: bool,
}

type ColumnOrigin = (Option<String>, String);

struct SubtreeState {
    telem: SubtreeTelemetry,
    columns: Vec<ColumnOrigin>,
    /// Index in `out` if this subtree emitted a bare single-table scan (no predicates yet).
    bare_scan_out_idx: Option<usize>,
    /// `true` when this subtree includes operators outside SPJ inner-join scope
    /// (`AggregateExec`, `GlobalLimitExec`, `LocalLimitExec`, non-inner join, or unmodeled predicate).
    unsupported: bool,
    /// `true` when this subtree's output row count may not reflect its true cardinality
    /// (under a limit/`fetch`, or a join probe side that may have been skipped due to an
    /// empty build side or all-NULL build keys).
    incomplete: bool,
}

/// Model family managed by [`OnlineLceTrainer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LceModelKind {
    MscnSampleBm,
    Jgmp,
}

/// Registers benchmark shorthand aliases (JOB / TPC-H) into `featurizer` only when
/// their target table exists in `active_tables` and the alias does not collide with a
/// real table in `active_tables`.
///
/// Only for benchmark/demo workloads that use shorthand aliases; generic online training
/// resolves canonical registered table names directly via `LceFeatureExtractor` and
/// [`TableNameResolver`].
#[cfg(test)]
pub(crate) fn register_standard_aliases_for_tables(
    featurizer: &mut Featurizer,
    active_tables: &[String],
) {
    let active_set: HashSet<String> = active_tables
        .iter()
        .map(|t| t.trim().to_ascii_lowercase())
        .collect();
    for &(alias, table) in lce::STANDARD_BENCHMARK_ALIASES {
        if active_set.contains(table) && !active_set.contains(alias) {
            featurizer
                .aliases
                .entry(alias.to_string())
                .or_insert_with(|| table.to_string());
        }
    }
}

/// In-memory sample reservoir, global column statistics, and exact base-table row counts.
#[derive(Debug, Clone)]
pub struct SampleMetadata {
    pub sample_context: Arc<SampleContext>,
    pub column_stats: HashMap<String, ColumnStat>,
    pub table_row_counts: HashMap<String, f64>,
}

/// Streams every table in `session` using deterministic Algorithm R reservoir sampling
/// (`StdRng::seed_from_u64(42)`), returning an unbiased [`SampleContext`], global numeric
/// [`ColumnStat`] ranges (keyed by `table.col`), and exact base-table row counts.
pub async fn populate_sample_context_from_session(
    session: &SessionContext,
    tables: &[String],
    sample_rows: usize,
) -> Result<SampleMetadata, String> {
    let mut ctx = SampleContext::default();
    let mut column_stats: HashMap<String, ColumnStat> = HashMap::new();
    let mut table_row_counts: HashMap<String, f64> = HashMap::new();
    let limit = sample_rows.max(1);
    let mut rng = StdRng::seed_from_u64(42);

    for table in tables {
        let df = session
            .table(table.as_str())
            .await
            .map_err(|e| format!("failed to query sample for table {table}: {e}"))?;
        let schema = df.schema().inner().clone();
        let num_cols = schema.fields().len();
        let is_numeric_col: Vec<bool> = schema
            .fields()
            .iter()
            .map(|f| is_numeric_arrow_type(f.data_type()))
            .collect();

        let mut stream = df
            .execute_stream()
            .await
            .map_err(|e| format!("failed to stream sample for table {table}: {e}"))?;

        let mut reservoir: Vec<Vec<Option<String>>> =
            (0..num_cols).map(|_| Vec::with_capacity(limit)).collect();
        let mut col_min: Vec<Option<f64>> = vec![None; num_cols];
        let mut col_max: Vec<Option<f64>> = vec![None; num_cols];
        let mut col_distinct: Vec<HashSet<String>> =
            (0..num_cols).map(|_| HashSet::new()).collect();
        let mut total_rows = 0usize;

        while let Some(batch_res) = stream.next().await {
            let batch =
                batch_res.map_err(|e| format!("failed to read batch for table {table}: {e}"))?;
            let n = batch.num_rows();
            if n == 0 {
                continue;
            }

            // Compute exact global min/max for numeric columns across the full stream.
            for (ci, &is_num) in is_numeric_col.iter().enumerate() {
                if !is_num {
                    continue;
                }
                if let Some(arr) = batch.column(ci).as_any().downcast_ref::<Date32Array>() {
                    let mut bmin = col_min[ci];
                    let mut bmax = col_max[ci];
                    for row in 0..n {
                        if !arr.is_null(row) {
                            let v = arr.value(row) as f64;
                            bmin = Some(bmin.map_or(v, |m| m.min(v)));
                            bmax = Some(bmax.map_or(v, |m| m.max(v)));
                        }
                    }
                    col_min[ci] = bmin;
                    col_max[ci] = bmax;
                } else if let Ok(casted) = cast(batch.column(ci).as_ref(), &ArrowDataType::Float64)
                    && let Some(arr) = casted.as_any().downcast_ref::<Float64Array>()
                {
                    let mut bmin = col_min[ci];
                    let mut bmax = col_max[ci];
                    for row in 0..n {
                        if !arr.is_null(row) {
                            let v = arr.value(row);
                            if v.is_finite() {
                                bmin = Some(bmin.map_or(v, |m| m.min(v)));
                                bmax = Some(bmax.map_or(v, |m| m.max(v)));
                            }
                        }
                    }
                    col_min[ci] = bmin;
                    col_max[ci] = bmax;
                }
            }

            // Algorithm R reservoir sampling: stringify only rows accepted into the reservoir.
            for row in 0..n {
                let slot = if total_rows < limit {
                    Some(total_rows)
                } else {
                    let j = rng.gen_range(0..=total_rows);
                    if j < limit { Some(j) } else { None }
                };
                if let Some(target_idx) = slot {
                    for ci in 0..num_cols {
                        let arr = batch.column(ci);
                        let val = if arr.is_null(row) {
                            None
                        } else {
                            let s = if let Some(date_arr) =
                                arr.as_any().downcast_ref::<Date32Array>()
                            {
                                date_arr.value(row).to_string()
                            } else {
                                array_value_to_string(arr, row).unwrap_or_default()
                            };
                            if col_distinct[ci].len() < 10_000 {
                                col_distinct[ci].insert(s.clone());
                            }
                            Some(s)
                        };
                        if target_idx < reservoir[ci].len() {
                            reservoir[ci][target_idx] = val;
                        } else {
                            reservoir[ci].push(val);
                        }
                    }
                }
                total_rows += 1;
            }
        }

        let sampled_rows = total_rows.min(limit);
        let mut col_values: HashMap<String, Vec<Option<String>>> = HashMap::with_capacity(num_cols);
        let mut id_columns: HashMap<String, Vec<Option<usize>>> = HashMap::with_capacity(num_cols);
        for (ci, field) in schema.fields().iter().enumerate() {
            let col_name = field.name();
            let key = format!("{table}.{col_name}");
            let (min_value, max_value, continuous) = if is_numeric_col[ci]
                && let (Some(mn), Some(mx)) = (col_min[ci], col_max[ci])
                && mn.is_finite()
                && mx.is_finite()
                && mn <= mx
            {
                let cont = !lce::utils::is_id_like_column(col_name);
                (mn, mx, cont)
            } else {
                (1e300, -1e300, false)
            };
            let num_values = col_distinct[ci].len();
            column_stats.insert(
                key,
                ColumnStat {
                    min_value,
                    max_value,
                    continuous,
                    num_values,
                },
            );

            let vals = std::mem::take(&mut reservoir[ci]);
            let ids: Vec<Option<usize>> = vals
                .iter()
                .map(|opt| opt.as_ref().and_then(|s| s.parse::<usize>().ok()))
                .collect();
            id_columns.insert(col_name.clone(), ids);
            col_values.insert(col_name.clone(), vals);
        }

        table_row_counts.insert(table.clone(), total_rows as f64);
        ctx.samples.insert(
            table.clone(),
            TableSample {
                name: table.clone(),
                num_rows: sampled_rows,
                columns: col_values,
                id_columns,
            },
        );
    }

    Ok(SampleMetadata {
        sample_context: Arc::new(ctx),
        column_stats,
        table_row_counts,
    })
}

fn is_numeric_arrow_type(ty: &ArrowDataType) -> bool {
    matches!(
        ty,
        ArrowDataType::Int8
            | ArrowDataType::Int16
            | ArrowDataType::Int32
            | ArrowDataType::Int64
            | ArrowDataType::UInt8
            | ArrowDataType::UInt16
            | ArrowDataType::UInt32
            | ArrowDataType::UInt64
            | ArrowDataType::Float32
            | ArrowDataType::Float64
            | ArrowDataType::Decimal128(_, _)
            | ArrowDataType::Decimal256(_, _)
            | ArrowDataType::Date32
    )
}

/// Manages cold-start initialization, replay ingestion, and batch/online retraining
/// for a local MSCN (sample-bitmap) or JGMP learned cardinality estimator.
pub struct OnlineLceTrainer {
    pub kind: LceModelKind,
    pub tables: Vec<String>,
    pub sample_context: Arc<SampleContext>,
    pub base_column_stats: HashMap<String, ColumnStat>,
    pub table_row_counts: HashMap<String, f64>,
    pub primary_keys: Vec<(String, String)>,
    pub foreign_keys: Vec<(String, String, String, String)>,
    pub replay_buffer: ReservoirReplayBuffer,
    pub hidden_size: i64,
    pub num_layers: i64,
    pub jgmp_bitmap_size: usize,
    pub sample_bitmap_num: usize,
    pub query_mask_p: f64,
    /// When `true` and an estimator is already attached, online retraining continues
    /// fine-tuning from the existing weights instead of rebuilding from scratch.
    /// Defaults to `false`.
    pub continue_from_weights: bool,
    /// Explicit override for `estimator.fallback_unseen`. When `None`, the estimator's
    /// default (`true`, respecting `OPTD_FALLBACK_UNSEEN`) is preserved.
    pub fallback_unseen: Option<bool>,
    pub loss_type: LossType,
    pub flow_cost_model: FlowCostModel,
    pub flow_weight: f64,
    pub flow_mse_weight: f64,
    pub flow_batch_size: usize,
    /// Bounded Algorithm R reservoir of raw query telemetry retained for periodic retraining.
    pub raw_reservoir: Vec<(String, RawQueryTelemetry)>,
    queries_ingested: usize,
    online_queries_ingested: usize,
    reservoir_rng: StdRng,
    pub table_name_resolver: Option<TableNameResolver>,
    pub estimator: Option<Arc<CardinalityEstimator>>,
}

impl OnlineLceTrainer {
    pub fn new(
        kind: LceModelKind,
        tables: Vec<String>,
        sample_context: Arc<SampleContext>,
        base_column_stats: HashMap<String, ColumnStat>,
        capacity: usize,
        retrain_interval: usize,
    ) -> Self {
        Self {
            kind,
            tables,
            sample_context,
            base_column_stats,
            table_row_counts: HashMap::new(),
            primary_keys: Vec::new(),
            foreign_keys: Vec::new(),
            replay_buffer: ReservoirReplayBuffer::new(capacity, retrain_interval),
            hidden_size: 128,
            num_layers: 2,
            jgmp_bitmap_size: 16,
            sample_bitmap_num: 16,
            query_mask_p: 0.20,
            continue_from_weights: false,
            fallback_unseen: None,
            loss_type: default_loss_type(),
            flow_cost_model: default_flow_cost_model(),
            flow_weight: default_flow_weight(),
            flow_mse_weight: default_flow_mse_weight(),
            flow_batch_size: default_flow_batch_size(),
            raw_reservoir: Vec::new(),
            queries_ingested: 0,
            online_queries_ingested: 0,
            reservoir_rng: StdRng::seed_from_u64(42),
            table_name_resolver: None,
            estimator: None,
        }
    }

    /// Opt in to continuing online retraining from the currently attached estimator weights.
    pub fn with_continue_from_weights(mut self, enable: bool) -> Self {
        self.continue_from_weights = enable;
        self
    }

    /// Attach a pre-trained or checkpoint-loaded estimator (used when continuing from weights).
    pub fn with_estimator(mut self, estimator: Arc<CardinalityEstimator>) -> Self {
        self.estimator = Some(estimator);
        self
    }

    /// Override `fallback_unseen` on estimators produced by this trainer.
    pub fn with_fallback_unseen(mut self, enable: Option<bool>) -> Self {
        self.fallback_unseen = enable;
        self
    }

    /// Configure the training loss (`LossType::Mse` or `LossType::FlowLoss`) and FlowLoss weights.
    pub fn with_loss_config(
        mut self,
        loss_type: LossType,
        flow_cost_model: FlowCostModel,
        flow_weight: f64,
        flow_mse_weight: f64,
    ) -> Self {
        self.loss_type = loss_type;
        self.flow_cost_model = flow_cost_model;
        self.flow_weight = flow_weight.max(0.0);
        self.flow_mse_weight = flow_mse_weight.max(0.0);
        self
    }

    /// Attach a [`TableNameResolver`] used to map physical scans back to registered table names.
    pub fn with_table_name_resolver(mut self, resolver: TableNameResolver) -> Self {
        self.table_name_resolver = Some(resolver);
        self
    }

    /// Attach exact base-table row counts (used by JGMP node features).
    pub fn with_table_row_counts(mut self, counts: HashMap<String, f64>) -> Self {
        self.table_row_counts = counts;
        self
    }

    /// Attach explicit primary-key and foreign-key constraints for JGMP join-graph construction.
    pub fn with_constraints(
        mut self,
        primary_keys: Vec<(String, String)>,
        foreign_keys: Vec<(String, String, String, String)>,
    ) -> Self {
        self.primary_keys = primary_keys;
        self.foreign_keys = foreign_keys;
        self
    }

    /// Extract single-column PK/FK constraints for `self.tables` from an `optd-core` catalog.
    pub fn with_catalog_constraints(mut self, catalog: &dyn optd_core::Catalog) -> Self {
        let (pks, fks) = optd_core::lce::extract_catalog_key_constraints(catalog, &self.tables);
        self.primary_keys = pks;
        self.foreign_keys = fks;
        self
    }

    fn build_featurizer_from_telemetry(
        &self,
        telemetry: &[(&str, &RawQueryTelemetry)],
    ) -> Featurizer {
        let cfg = FeaturizerConfig {
            sample_bitmap: matches!(self.kind, LceModelKind::MscnSampleBm),
            join_bitmap: false,
            feat_onlyseen_preds: !matches!(self.kind, LceModelKind::MscnSampleBm),
            sample_bitmap_num: self.sample_bitmap_num,
            ..Default::default()
        };

        let mut featurizer =
            Featurizer::new_with_sample_context(cfg, Some(Arc::clone(&self.sample_context)));
        for t in &self.tables {
            let norm = t.trim().to_lowercase();
            featurizer.tables.insert(norm.clone());
            featurizer.aliases.entry(norm.clone()).or_insert(norm);
        }
        featurizer.column_stats = self.base_column_stats.clone();

        let mut max_t = 1usize;
        let mut max_p = 1usize;
        let mut max_j = 1usize;
        let mut min_log_y = f64::INFINITY;
        let mut max_log_y = f64::NEG_INFINITY;

        for &(_, raw) in telemetry {
            for sub in &raw.subtrees {
                max_t = max_t.max(sub.tables.len());
                max_p = max_p.max(sub.predicates.len());
                max_j = max_j.max(sub.joins.len());

                let y_log = sub.actual_rows.max(1.0).ln();
                min_log_y = min_log_y.min(y_log);
                max_log_y = max_log_y.max(y_log);

                for t in &sub.tables {
                    let real_t = featurizer
                        .aliases
                        .get(t.as_str())
                        .cloned()
                        .unwrap_or_else(|| lce::resolve_table_alias(t).to_string());
                    featurizer.tables.insert(real_t.clone());
                    featurizer.seen_tabs.insert(real_t);
                }

                for j in &sub.joins {
                    let real_j = featurizer.join_str_to_real_join(j);
                    let norm_join = lce::featurizer::strip_join_instance_digits_with_tables(
                        &real_j,
                        &featurizer.tables,
                    );
                    let mut parts: Vec<&str> = norm_join.split('=').collect();
                    parts.sort();
                    let key_join = parts.join(",");
                    featurizer.joins.insert(key_join.clone());
                    featurizer.seen_joins.insert(key_join);
                }

                for p in &sub.predicates {
                    let norm_op = normalize_cmp_op(&p.operator).to_string();
                    featurizer.cmp_ops.insert(norm_op.clone());
                    let col = featurizer.resolve_pred_col(&p.column);
                    if !featurizer.column_stats.contains_key(&col) {
                        featurizer.column_stats.insert(
                            col.clone(),
                            ColumnStat {
                                min_value: 1e300,
                                max_value: -1e300,
                                continuous: false,
                                num_values: 0,
                            },
                        );
                    }
                    // Expand numeric bounds if telemetry contains values outside the sample.
                    if let Some(stat) = featurizer.column_stats.get_mut(&col) {
                        let is_id = lce::utils::is_id_like_column(&col);
                        for v_str in p.value.flatten() {
                            if let Ok(fv) = v_str.parse::<f64>()
                                && fv.is_finite()
                                && !norm_op.contains("like")
                            {
                                if stat.min_value == 1e300 || fv < stat.min_value {
                                    stat.min_value = fv;
                                }
                                if stat.max_value == -1e300 || fv > stat.max_value {
                                    stat.max_value = fv;
                                }
                                if !is_id && stat.min_value <= stat.max_value {
                                    stat.continuous = true;
                                }
                            }
                        }
                    }
                    if norm_op.contains("like") {
                        let entry = featurizer.seen_like_preds.entry(col).or_default();
                        for v in p.value.flatten() {
                            entry.insert(v);
                        }
                    } else {
                        let entry = featurizer.seen_preds.entry(col).or_default();
                        for v in p.value.flatten() {
                            entry.insert(v);
                        }
                    }
                }
            }
        }

        if !min_log_y.is_finite() || !max_log_y.is_finite() {
            min_log_y = 0.0;
            max_log_y = 20.0;
        } else if (max_log_y - min_log_y).abs() < 1e-6 {
            max_log_y = min_log_y + 1.0;
        }

        featurizer.min_val = min_log_y;
        featurizer.max_val = max_log_y;
        featurizer.max_tables = max_t.max(8);
        featurizer.max_preds = max_p.max(16);
        featurizer.max_joins = max_j.max(8);
        featurizer.check_experience = true;
        featurizer.init_feature_mapping();
        featurizer
    }

    /// Trains a fresh cold-start estimator on the provided `(query_name, RawQueryTelemetry)` slice
    /// and installs it in `optd_core::lce::lce_global_state()`.
    pub fn train_on_telemetry(
        &mut self,
        telemetry: &[(&str, &RawQueryTelemetry)],
        epochs: usize,
        lr: f64,
        batch_size: usize,
    ) -> Result<EvalMetrics, String> {
        let featurizer = self.build_featurizer_from_telemetry(telemetry);

        let estimator = match self.kind {
            LceModelKind::MscnSampleBm => {
                let mut est = CardinalityEstimator::new_cold_start_from_featurizer(
                    featurizer,
                    Some(self.hidden_size),
                    Some(self.num_layers),
                );
                est.set_query_mask_p(self.query_mask_p);
                est
            }
            LceModelKind::Jgmp => {
                let mut joins = Vec::new();
                for &(_, raw) in telemetry {
                    for sub in &raw.subtrees {
                        for j in &sub.joins {
                            joins.push(j.clone());
                        }
                    }
                }
                let mut est =
                    CardinalityEstimator::new_cold_start_jgmp_from_schema_with_constraints(
                        &self.tables,
                        &joins,
                        self.jgmp_bitmap_size,
                        &self.primary_keys,
                        &self.foreign_keys,
                    );
                if !self.table_row_counts.is_empty() {
                    est.set_jgmp_table_row_counts(self.table_row_counts.clone());
                }
                est
            }
        };
        let metrics =
            self.fit_and_install_estimator(estimator, telemetry, epochs, lr, batch_size)?;

        // Seed the raw reservoir when called as an initial training run (not a retrain
        // snapshot from `self.raw_reservoir`).
        if self.raw_reservoir.is_empty() && !telemetry.is_empty() {
            for &(qname, raw) in telemetry {
                self.push_to_reservoir(qname, raw.clone());
            }
        }
        Ok(metrics)
    }

    fn push_to_reservoir(&mut self, query_name: &str, raw: RawQueryTelemetry) {
        let cap = self.replay_buffer.capacity.max(1);
        self.queries_ingested += 1;
        if self.raw_reservoir.len() < cap {
            self.raw_reservoir.push((query_name.to_string(), raw));
        } else {
            let j = self.reservoir_rng.gen_range(0..self.queries_ingested);
            if j < cap {
                self.raw_reservoir[j] = (query_name.to_string(), raw);
            }
        }
    }

    fn fit_and_install_estimator(
        &mut self,
        mut estimator: CardinalityEstimator,
        telemetry: &[(&str, &RawQueryTelemetry)],
        epochs: usize,
        lr: f64,
        batch_size: usize,
    ) -> Result<EvalMetrics, String> {
        estimator.set_sample_context(Arc::clone(&self.sample_context));
        estimator.set_loss_config(
            self.loss_type,
            self.flow_cost_model,
            true,
            self.flow_batch_size,
        );
        estimator.set_flow_loss_weights(self.flow_weight, self.flow_mse_weight);

        let mut buf = ReservoirReplayBuffer::new(
            self.replay_buffer.capacity,
            self.replay_buffer.retrain_interval,
        );
        let target_featurizer = estimator.featurizer().clone();
        let flow_cm = (self.loss_type == LossType::FlowLoss).then_some(self.flow_cost_model);
        if flow_cm.is_some() {
            // Merge subtrees across repeated executions sharing the same canonical root
            // signature so distinct CLI/online query names enrich each query's FlowGraph.
            let mut merged_order: Vec<String> = Vec::new();
            let mut merged_by_name: HashMap<String, RawQueryTelemetry> = HashMap::new();
            for &(qname, raw) in telemetry {
                let merge_key = flow_merge_key(qname, raw);
                let entry = merged_by_name.entry(merge_key.clone()).or_insert_with(|| {
                    merged_order.push(merge_key);
                    RawQueryTelemetry::default()
                });
                merge_raw_query_telemetry(entry, raw);
            }
            for (idx, merge_key) in merged_order.iter().enumerate() {
                let raw = &merged_by_name[merge_key];
                let exp = build_query_experience_from_raw_telemetry_with_flow(
                    raw,
                    merge_key,
                    &target_featurizer,
                    idx as u64,
                    flow_cm,
                );
                buf.add_query(exp);
            }
        } else {
            for (idx, &(qname, raw)) in telemetry.iter().enumerate() {
                let exp = build_query_experience_from_raw_telemetry_with_flow(
                    raw,
                    qname,
                    &target_featurizer,
                    idx as u64,
                    None,
                );
                buf.add_query(exp);
            }
        }

        let metrics = estimator
            .fine_tune_from_replay(&buf, epochs, lr, batch_size, default_device())
            .map_err(|e| e.to_string())?;
        if let Some(fb) = self.fallback_unseen {
            estimator.set_check_experience(fb);
            estimator.set_fallback_unseen(fb);
        }
        estimator.clear_cache();

        let shared = Arc::new(estimator);
        self.replay_buffer = buf;
        self.estimator = Some(Arc::clone(&shared));
        optd_core::lce::lce_global_state().set_shared_estimator(Some(shared));
        optd_core::lce::set_use_lce(true);
        Ok(metrics)
    }

    /// Fine-tunes a cloned copy of the existing estimator weights on `telemetry` without
    /// rebuilding the featurizer or discarding previously learned weights.
    fn fine_tune_existing_estimator(
        &mut self,
        prev: &Arc<CardinalityEstimator>,
        telemetry: &[(&str, &RawQueryTelemetry)],
        epochs: usize,
        lr: f64,
        batch_size: usize,
    ) -> Result<EvalMetrics, String> {
        let estimator = prev
            .clone_for_retrain(default_device())
            .map_err(|e| e.to_string())?;
        self.fit_and_install_estimator(estimator, telemetry, epochs, lr, batch_size)
    }

    /// Saves the most recently trained estimator checkpoint to `path`.
    pub fn save_estimator(&self, path: impl AsRef<Path>) -> Result<(), String> {
        let est = self
            .estimator
            .as_ref()
            .ok_or_else(|| "no trained estimator available to save".to_string())?;
        est.save(path).map_err(|e| e.to_string())
    }

    /// Periodic retraining step: extracts telemetry from an executed DataFusion plan,
    /// stores it in the bounded Algorithm R reservoir (`capacity`), and retrains from the
    /// reservoir snapshot when `retrain_interval` triggers.
    pub fn ingest_plan_and_maybe_retrain(
        &mut self,
        plan: &Arc<dyn ExecutionPlan>,
        query_name: &str,
        root_row_count: usize,
        epochs: usize,
        lr: f64,
        batch_size: usize,
    ) -> Result<Option<EvalMetrics>, String> {
        let raw = collect_raw_query_telemetry_with_resolver(
            plan,
            root_row_count,
            self.table_name_resolver.as_ref(),
        );
        self.ingest_raw_telemetry(query_name, raw, epochs, lr, batch_size)
    }

    fn ingest_raw_telemetry(
        &mut self,
        query_name: &str,
        raw: RawQueryTelemetry,
        epochs: usize,
        lr: f64,
        batch_size: usize,
    ) -> Result<Option<EvalMetrics>, String> {
        self.push_to_reservoir(query_name, raw);
        self.online_queries_ingested += 1;

        let interval = self.replay_buffer.retrain_interval.max(1);
        if self.online_queries_ingested.is_multiple_of(interval) {
            let snapshot: Vec<(String, RawQueryTelemetry)> = self.raw_reservoir.clone();
            let borrowed: Vec<(&str, &RawQueryTelemetry)> =
                snapshot.iter().map(|(n, r)| (n.as_str(), r)).collect();
            let metrics = if self.continue_from_weights
                && let Some(prev) = self.estimator.clone()
            {
                self.fine_tune_existing_estimator(&prev, &borrowed, epochs, lr, batch_size)?
            } else {
                self.train_on_telemetry(&borrowed, epochs, lr, batch_size)?
            };
            Ok(Some(metrics))
        } else {
            Ok(None)
        }
    }
}

/// Convert a featurized `FeatureDict` and target `y_val` into a standard padded `Sample`.
#[allow(clippy::too_many_arguments)]
pub fn sample_from_feature_dict(
    feat_dict: &lce::featurizer::FeatureDict,
    y_val: f32,
    max_t: usize,
    t_dim: usize,
    max_p: usize,
    p_dim: usize,
    max_j: usize,
    j_dim: usize,
) -> Sample {
    Sample::from_feature_dict(feat_dict, y_val, max_t, t_dim, max_p, p_dim, max_j, j_dim)
}

/// Recursively traverses a local DataFusion physical execution plan after execution,
/// extracting normalized, deduplicated subtree telemetry (`tables`, `joins`, `predicates`,
/// `actual_rows`) without a [`TableNameResolver`] (unresolvable scans are skipped and counted).
pub fn collect_raw_query_telemetry(
    plan: &Arc<dyn ExecutionPlan>,
    root_row_count: usize,
) -> RawQueryTelemetry {
    collect_raw_query_telemetry_with_resolver(plan, root_row_count, None)
}

/// Recursively traverses a local DataFusion physical execution plan after execution using
/// `resolver` to map physical scans back to registered table names.
pub fn collect_raw_query_telemetry_with_resolver(
    plan: &Arc<dyn ExecutionPlan>,
    root_row_count: usize,
    resolver: Option<&TableNameResolver>,
) -> RawQueryTelemetry {
    let mut subtrees = Vec::new();
    let root_state = collect_subtree_telemetry_inner(plan, &mut subtrees, false, resolver);

    let plan_has_limit = has_limit_operator(plan) || has_fetch_operator(plan);
    let plan_has_aggregate = has_aggregate_operator(plan);

    let mut deduped: Vec<SubtreeTelemetry> = Vec::new();
    let mut seen_idx: HashMap<String, usize> = HashMap::new();

    for mut sub in subtrees {
        if sub.tables.is_empty() {
            continue;
        }
        sub.tables.sort();
        sub.tables.dedup();
        sub.joins.sort();
        sub.joins.dedup();

        let sig = lce::canonical_subplan_signature(&sub.tables, &sub.joins, &sub.predicates);
        if let Some(&idx) = seen_idx.get(&sig) {
            deduped[idx] = sub;
        } else {
            seen_idx.insert(sig, deduped.len());
            deduped.push(sub);
        }
    }

    if deduped.is_empty()
        && !plan_has_limit
        && !plan_has_aggregate
        && !root_state.unsupported
        && !root_state.incomplete
    {
        let mut root_telem = root_state.telem;
        canonicalize_telemetry(&mut root_telem);
        if !root_telem.tables.is_empty() {
            deduped.push(SubtreeTelemetry {
                tables: root_telem.tables,
                joins: root_telem.joins,
                predicates: root_telem.predicates,
                actual_rows: (root_row_count.max(1)) as f64,
            });
        }
    }

    RawQueryTelemetry {
        subtrees: deduped,
        plan_has_limit,
    }
}

fn flow_merge_key(qname: &str, raw: &RawQueryTelemetry) -> String {
    raw.subtrees
        .iter()
        .filter(|s| s.tables.len() >= 2)
        .map(|s| {
            let (sig, _) =
                optd_core::lce::canonical_resolved_signature(&s.tables, &s.joins, &s.predicates);
            (s.tables.len(), sig)
        })
        .max()
        .map(|(_, sig)| sig)
        .unwrap_or_else(|| qname.to_string())
}

fn merge_raw_query_telemetry(dst: &mut RawQueryTelemetry, src: &RawQueryTelemetry) {
    let mut seen: HashMap<String, usize> = dst
        .subtrees
        .iter()
        .enumerate()
        .map(|(i, s)| {
            (
                lce::canonical_subplan_signature(&s.tables, &s.joins, &s.predicates),
                i,
            )
        })
        .collect();
    for sub in &src.subtrees {
        let sig = lce::canonical_subplan_signature(&sub.tables, &sub.joins, &sub.predicates);
        if let Some(&idx) = seen.get(&sig) {
            dst.subtrees[idx] = sub.clone();
        } else {
            seen.insert(sig, dst.subtrees.len());
            dst.subtrees.push(sub.clone());
        }
    }
    dst.plan_has_limit |= src.plan_has_limit;
}

/// Converts [`RawQueryTelemetry`] into an estimator-specific [`QueryExperience`] using `featurizer`.
pub fn build_query_experience_from_raw_telemetry(
    raw: &RawQueryTelemetry,
    query_name: &str,
    featurizer: &Featurizer,
    timestamp: u64,
) -> QueryExperience {
    build_query_experience_from_raw_telemetry_with_flow(
        raw, query_name, featurizer, timestamp, None,
    )
}

/// Converts [`RawQueryTelemetry`] into a [`QueryExperience`], optionally building and attaching
/// a [`FlowGraph`] (and node-aligned `flow_samples`) for `LossType::FlowLoss` training.
pub fn build_query_experience_from_raw_telemetry_with_flow(
    raw: &RawQueryTelemetry,
    query_name: &str,
    featurizer: &Featurizer,
    timestamp: u64,
    flow_cost_model: Option<FlowCostModel>,
) -> QueryExperience {
    let max_t = featurizer.max_tables;
    let t_dim = featurizer.table_features_len;
    let max_p = featurizer.max_preds;
    let p_dim = featurizer.max_pred_len;
    let max_j = featurizer.max_joins;
    let j_dim = featurizer.join_features_len;

    let mut samples: Vec<Sample> = Vec::with_capacity(raw.subtrees.len());
    let mut subplan_keys: Vec<(SubplanKey, f64)> = Vec::with_capacity(raw.subtrees.len());
    let mut sample_by_key: HashMap<SubplanKey, Sample> = HashMap::new();
    let mut all_tables = HashSet::new();
    let mut all_joins = HashSet::new();

    for sub in &raw.subtrees {
        for t in &sub.tables {
            all_tables.insert(t.clone());
        }
        for j in &sub.joins {
            all_joins.insert(j.clone());
        }

        let feat_dict = featurizer.get_features_from_json(
            Some(query_name),
            &sub.tables,
            &sub.predicates,
            &sub.joins,
        );
        let actual = sub.actual_rows.max(1.0);
        let y_val = featurizer.normalize_val(actual, None) as f32;

        let sample =
            sample_from_feature_dict(&feat_dict, y_val, max_t, t_dim, max_p, p_dim, max_j, j_dim)
                .with_query_features(
                    sub.tables.clone(),
                    sub.joins.clone(),
                    sub.predicates.clone(),
                );
        if flow_cost_model.is_some() && !sub.tables.is_empty() {
            let key = SubplanKey::new(sub.tables.clone());
            sample_by_key.insert(key.clone(), sample.clone());
            subplan_keys.push((key, actual));
        }
        samples.push(sample);
    }

    let mut exp = QueryExperience::new(
        query_name.to_string(),
        Some(query_name.to_string()),
        samples,
        timestamp,
    )
    .with_tables_and_joins(
        all_tables.iter().cloned().collect(),
        all_joins.iter().cloned().collect(),
    );

    if let Some(cm) = flow_cost_model {
        let joins_vec: Vec<String> = all_joins.into_iter().collect();
        if let Some(fg) = FlowGraph::from_subplans(
            &subplan_keys,
            &joins_vec,
            featurizer.min_val,
            featurizer.max_val,
            cm,
        ) {
            let flow_samples: Vec<Sample> = fg
                .nodes
                .iter()
                .filter_map(|k| sample_by_key.get(k).cloned())
                .collect();
            if flow_samples.len() == fg.nodes.len() {
                exp = exp.with_flow_data(fg, flow_samples);
            }
        }
    }

    exp
}

fn collect_subtree_telemetry_inner(
    plan: &Arc<dyn ExecutionPlan>,
    out: &mut Vec<SubtreeTelemetry>,
    ancestor_incomplete: bool,
    resolver: Option<&TableNameResolver>,
) -> SubtreeState {
    let any: &dyn std::any::Any = plan.as_ref();
    let is_limit_or_fetch = plan.fetch().is_some()
        || any.downcast_ref::<GlobalLimitExec>().is_some()
        || any.downcast_ref::<LocalLimitExec>().is_some();
    let node_incomplete = ancestor_incomplete || is_limit_or_fetch;

    let children = plan.children();
    let mut child_states = Vec::with_capacity(children.len());
    let mut current = SubtreeTelemetry::default();

    let is_hash_or_nl_join = any.downcast_ref::<HashJoinExec>().is_some()
        || any.downcast_ref::<NestedLoopJoinExec>().is_some();
    let mut probe_skipped_by_join = false;
    if is_hash_or_nl_join && children.len() == 2 {
        let left_state =
            collect_subtree_telemetry_inner(children[0], out, node_incomplete, resolver);
        let build_empty = output_rows_or_zero(children[0]) == 0.0;
        let probe_may_be_unread = match any.downcast_ref::<HashJoinExec>() {
            Some(hj) => {
                build_empty
                    || (!hj.on.is_empty()
                        && children[1]
                            .metrics()
                            .and_then(|m| m.output_rows())
                            .is_none_or(|r| r == 0))
            }
            None => {
                build_empty
                    || children[1]
                        .metrics()
                        .and_then(|m| m.output_rows())
                        .is_none()
            }
        };
        probe_skipped_by_join = probe_may_be_unread;
        let right_state = collect_subtree_telemetry_inner(
            children[1],
            out,
            node_incomplete || probe_may_be_unread,
            resolver,
        );
        for cs in [left_state, right_state] {
            for t in &cs.telem.tables {
                push_unique(&mut current.tables, t.clone());
            }
            for j in &cs.telem.joins {
                push_unique(&mut current.joins, j.clone());
            }
            current
                .predicates
                .extend(cs.telem.predicates.iter().cloned());
            child_states.push(cs);
        }
    } else {
        for child in &children {
            let cs = collect_subtree_telemetry_inner(child, out, node_incomplete, resolver);
            for t in &cs.telem.tables {
                push_unique(&mut current.tables, t.clone());
            }
            for j in &cs.telem.joins {
                push_unique(&mut current.joins, j.clone());
            }
            current
                .predicates
                .extend(cs.telem.predicates.iter().cloned());
            child_states.push(cs);
        }
    }

    let unsupported = child_states.iter().any(|c| c.unsupported);
    let reported_rows = plan.metrics().and_then(|m| m.output_rows());
    let has_rows_metric = reported_rows.is_some();
    current.actual_rows = reported_rows.map(|r| r as f64).unwrap_or(0.0);

    if let Some(ds_exec) = any.downcast_ref::<DataSourceExec>() {
        let (columns, resolved) =
            extract_datasource_state(ds_exec, plan.as_ref(), &mut current, resolver);
        let has_pushed_filter = (ds_exec.data_source().as_ref() as &dyn std::any::Any)
            .downcast_ref::<FileScanConfig>()
            .and_then(|fsc| fsc.file_source().filter())
            .is_some();
        canonicalize_telemetry(&mut current);
        let bare_idx = if resolved
            && has_rows_metric
            && !node_incomplete
            && !has_pushed_filter
            && !current.tables.is_empty()
        {
            let idx = out.len();
            out.push(current.clone());
            if current.predicates.is_empty() {
                Some(idx)
            } else {
                None
            }
        } else {
            None
        };
        return SubtreeState {
            telem: current,
            columns,
            bare_scan_out_idx: bare_idx,
            unsupported: !resolved,
            incomplete: node_incomplete,
        };
    }

    if let Some(filter_exec) = any.downcast_ref::<FilterExec>() {
        let child = child_states
            .into_iter()
            .next()
            .unwrap_or_else(|| SubtreeState {
                telem: SubtreeTelemetry::default(),
                columns: fallback_columns_from_schema(plan.schema().as_ref()),
                bare_scan_out_idx: None,
                unsupported: false,
                incomplete: node_incomplete,
            });
        let had_preds_before = !current.predicates.is_empty();
        let filter_schema = filter_exec.input().schema();
        let fully_modeled = extract_physical_predicates(
            filter_exec.predicate(),
            filter_schema.as_ref(),
            &child.columns,
            &mut current.predicates,
            &mut current.joins,
        );
        let filter_unsupported = unsupported || !fully_modeled;
        let filter_incomplete = node_incomplete || child.incomplete;
        let columns = if let Some(proj) = filter_exec.projection() {
            project_column_origins(&child.columns, proj)
        } else {
            child.columns
        };
        canonicalize_telemetry(&mut current);
        if has_rows_metric
            && !filter_unsupported
            && !filter_incomplete
            && !current.tables.is_empty()
        {
            if !had_preds_before
                && !current.predicates.is_empty()
                && current.tables.len() == 1
                && let Some(idx) = child.bare_scan_out_idx
            {
                out[idx] = current.clone();
            } else {
                out.push(current.clone());
            }
        }
        return SubtreeState {
            telem: current,
            columns,
            bare_scan_out_idx: None,
            unsupported: filter_unsupported,
            incomplete: filter_incomplete,
        };
    }

    if let Some(join_exec) = any.downcast_ref::<HashJoinExec>() {
        let mut iter = child_states.into_iter();
        let left = iter.next().expect("HashJoinExec left child");
        let mut right = iter.next().expect("HashJoinExec right child");
        let mut join_unsupported = unsupported
            || join_exec.join_type != DFJoinType::Inner
            || join_exec.mode == PartitionMode::Partitioned;
        let join_incomplete =
            node_incomplete || left.incomplete || (right.incomplete && !probe_skipped_by_join);
        if disambiguate_join_children(&left, &mut right) {
            rebuild_join_telemetry(&mut current, &left, &right);
        }

        let left_schema = join_exec.left().schema();
        let right_schema = join_exec.right().schema();
        for (l_expr, r_expr) in &join_exec.on {
            if let (Some(lc), Some(rc)) = (
                format_physical_column(l_expr, left_schema.as_ref(), &left.columns),
                format_physical_column(r_expr, right_schema.as_ref(), &right.columns),
            ) {
                push_canonical_join(&mut current.joins, lc, rc);
            } else {
                join_unsupported = true;
            }
        }
        if let Some(jf) = &join_exec.filter
            && !extract_join_filter_features(
                jf,
                &left.columns,
                &right.columns,
                &mut current.predicates,
                &mut current.joins,
            )
        {
            join_unsupported = true;
        }

        let columns = join_output_origins(
            &join_exec.join_type,
            &left.columns,
            &right.columns,
            join_exec.projection.as_deref(),
        );
        canonicalize_telemetry(&mut current);
        if has_rows_metric && !join_unsupported && !join_incomplete && !current.tables.is_empty() {
            out.push(current.clone());
        }
        return SubtreeState {
            telem: current,
            columns,
            bare_scan_out_idx: None,
            unsupported: join_unsupported,
            incomplete: join_incomplete,
        };
    }

    if let Some(nlj_exec) = any.downcast_ref::<NestedLoopJoinExec>() {
        let mut iter = child_states.into_iter();
        let left = iter.next().expect("NestedLoopJoinExec left child");
        let mut right = iter.next().expect("NestedLoopJoinExec right child");
        let mut join_unsupported = unsupported || *nlj_exec.join_type() != DFJoinType::Inner;
        let join_incomplete =
            node_incomplete || left.incomplete || (right.incomplete && !probe_skipped_by_join);
        if disambiguate_join_children(&left, &mut right) {
            rebuild_join_telemetry(&mut current, &left, &right);
        }

        if let Some(jf) = nlj_exec.filter()
            && !extract_join_filter_features(
                jf,
                &left.columns,
                &right.columns,
                &mut current.predicates,
                &mut current.joins,
            )
        {
            join_unsupported = true;
        }

        let columns = join_output_origins(
            nlj_exec.join_type(),
            &left.columns,
            &right.columns,
            nlj_exec.projection().as_deref(),
        );
        canonicalize_telemetry(&mut current);
        if has_rows_metric && !join_unsupported && !join_incomplete && !current.tables.is_empty() {
            out.push(current.clone());
        }
        return SubtreeState {
            telem: current,
            columns,
            bare_scan_out_idx: None,
            unsupported: join_unsupported,
            incomplete: join_incomplete,
        };
    }

    if any.downcast_ref::<CrossJoinExec>().is_some() {
        let mut iter = child_states.into_iter();
        let left = iter.next().expect("CrossJoinExec left child");
        let mut right = iter.next().expect("CrossJoinExec right child");
        let join_incomplete = node_incomplete || left.incomplete || right.incomplete;
        if disambiguate_join_children(&left, &mut right) {
            rebuild_join_telemetry(&mut current, &left, &right);
        }
        let mut columns = left.columns;
        columns.extend(right.columns);

        canonicalize_telemetry(&mut current);
        if has_rows_metric && !unsupported && !join_incomplete && !current.tables.is_empty() {
            out.push(current.clone());
        }
        return SubtreeState {
            telem: current,
            columns,
            bare_scan_out_idx: None,
            unsupported,
            incomplete: join_incomplete,
        };
    }

    if let Some(proj_exec) = any.downcast_ref::<ProjectionExec>() {
        let child_cols = child_states
            .first()
            .map(|c| c.columns.as_slice())
            .unwrap_or(&[]);
        let columns = proj_exec
            .expr()
            .iter()
            .map(|pe| {
                if let Some(col) = unwrap_projection_column(&pe.expr)
                    && let Some(origin) = child_cols.get(col.index())
                {
                    return origin.clone();
                }
                (None, pe.alias.clone())
            })
            .collect();
        let bare_idx = child_states.first().and_then(|c| c.bare_scan_out_idx);
        let proj_incomplete = node_incomplete || child_states.iter().any(|c| c.incomplete);
        canonicalize_telemetry(&mut current);
        return SubtreeState {
            telem: current,
            columns,
            bare_scan_out_idx: bare_idx,
            unsupported,
            incomplete: proj_incomplete,
        };
    }

    if is_passthrough_wrapper(any, plan.name()) && child_states.len() == 1 {
        let child = child_states.into_iter().next().unwrap();
        let wrap_incomplete = node_incomplete || child.incomplete;
        canonicalize_telemetry(&mut current);
        return SubtreeState {
            telem: current,
            columns: child.columns,
            bare_scan_out_idx: if wrap_incomplete {
                None
            } else {
                child.bare_scan_out_idx
            },
            unsupported,
            incomplete: wrap_incomplete,
        };
    }

    let columns = fallback_columns_from_schema(plan.schema().as_ref());
    if child_states.is_empty() {
        for (qual, _) in &columns {
            if let Some(q) = qual {
                push_unique(&mut current.tables, q.clone());
            }
        }
    }
    // Default-deny unrecognized operators (e.g. SortMergeJoinExec, UnionExec, future nodes)
    // so they cannot emit misleading labels as if they passed rows through unchanged.
    let node_unsupported = true;
    let other_incomplete = node_incomplete || child_states.iter().any(|c| c.incomplete);
    canonicalize_telemetry(&mut current);

    SubtreeState {
        telem: current,
        columns,
        bare_scan_out_idx: None,
        unsupported: node_unsupported,
        incomplete: other_incomplete,
    }
}

fn has_limit_operator(plan: &Arc<dyn ExecutionPlan>) -> bool {
    let any: &dyn std::any::Any = plan.as_ref();
    if any.downcast_ref::<GlobalLimitExec>().is_some()
        || any.downcast_ref::<LocalLimitExec>().is_some()
    {
        return true;
    }
    plan.children().iter().any(|c| has_limit_operator(c))
}

fn has_fetch_operator(plan: &Arc<dyn ExecutionPlan>) -> bool {
    if plan.fetch().is_some() {
        return true;
    }
    plan.children().iter().any(|c| has_fetch_operator(c))
}

fn has_aggregate_operator(plan: &Arc<dyn ExecutionPlan>) -> bool {
    let any: &dyn std::any::Any = plan.as_ref();
    if any.downcast_ref::<AggregateExec>().is_some() {
        return true;
    }
    plan.children().iter().any(|c| has_aggregate_operator(c))
}

fn output_rows_or_zero(plan: &Arc<dyn ExecutionPlan>) -> f64 {
    plan.metrics()
        .and_then(|m| m.output_rows())
        .map(|r| r as f64)
        .unwrap_or(0.0)
}

fn push_unique(vec: &mut Vec<String>, val: String) {
    if !vec.contains(&val) {
        vec.push(val);
    }
}

fn push_canonical_join(joins: &mut Vec<String>, c1: String, c2: String) {
    let join_str = if c1 <= c2 {
        format!("{c1} = {c2}")
    } else {
        format!("{c2} = {c1}")
    };
    push_unique(joins, join_str);
}

fn rewrite_qualified_alias(col: &str, renames: &HashMap<String, String>) -> String {
    if let Some(new_tbl) = renames.get(col) {
        return new_tbl.clone();
    }
    if let Some((prefix, rest)) = col.rsplit_once('.')
        && let Some(new_prefix) = renames.get(prefix)
    {
        return format!("{new_prefix}.{rest}");
    }
    col.to_string()
}

/// Disambiguates self-join children by renaming colliding table names on `right`
/// to fresh underscore-numbered aliases (e.g. `title` -> `title_2`), rewriting `right`'s columns,
/// tables, joins, and predicates so both sides stay distinct.
fn disambiguate_join_children(left: &SubtreeState, right: &mut SubtreeState) -> bool {
    let mut used: HashSet<String> = left.telem.tables.iter().cloned().collect();
    for t in &right.telem.tables {
        used.insert(t.clone());
    }
    let mut renames: HashMap<String, String> = HashMap::new();
    for t in &right.telem.tables {
        if left.telem.tables.contains(t) {
            let mut k = 2usize;
            let candidate = loop {
                let c = format!("{t}_{k}");
                if !used.contains(&c) {
                    break c;
                }
                k += 1;
            };
            used.insert(candidate.clone());
            renames.insert(t.clone(), candidate);
        }
    }
    if renames.is_empty() {
        return false;
    }
    for t in &mut right.telem.tables {
        if let Some(new_t) = renames.get(t) {
            *t = new_t.clone();
        }
    }
    for (qual, _) in &mut right.columns {
        if let Some(q) = qual
            && let Some(new_q) = renames.get(q)
        {
            *q = new_q.clone();
        }
    }
    for p in &mut right.telem.predicates {
        p.column = rewrite_qualified_alias(&p.column, &renames);
    }
    for j in &mut right.telem.joins {
        if let Some((l, r)) = j.split_once('=') {
            let l_new = rewrite_qualified_alias(l.trim(), &renames);
            let r_new = rewrite_qualified_alias(r.trim(), &renames);
            *j = if l_new <= r_new {
                format!("{l_new} = {r_new}")
            } else {
                format!("{r_new} = {l_new}")
            };
        }
    }
    true
}

fn rebuild_join_telemetry(
    current: &mut SubtreeTelemetry,
    left: &SubtreeState,
    right: &SubtreeState,
) {
    current.tables.clear();
    current.joins.clear();
    current.predicates.clear();
    for cs in [left, right] {
        for t in &cs.telem.tables {
            push_unique(&mut current.tables, t.clone());
        }
        for j in &cs.telem.joins {
            push_unique(&mut current.joins, j.clone());
        }
        current
            .predicates
            .extend(cs.telem.predicates.iter().cloned());
    }
}

fn canonicalize_telemetry(telem: &mut SubtreeTelemetry) {
    telem.tables.sort();
    telem.tables.dedup();
    telem.joins.sort();
    telem.joins.dedup();
}

fn is_passthrough_wrapper(any: &dyn std::any::Any, name: &str) -> bool {
    name.contains("CoalesceBatches")
        || name.contains("Cooperative")
        || any.downcast_ref::<RepartitionExec>().is_some()
        || any.downcast_ref::<SortExec>().is_some()
        || any.downcast_ref::<SortPreservingMergeExec>().is_some()
        || any.downcast_ref::<CoalescePartitionsExec>().is_some()
}

fn extract_datasource_state(
    ds_exec: &DataSourceExec,
    plan: &dyn ExecutionPlan,
    telem: &mut SubtreeTelemetry,
    resolver: Option<&TableNameResolver>,
) -> (Vec<ColumnOrigin>, bool) {
    let mut table_name: Option<String> = None;

    if let Some(resolver) = resolver {
        let ds_any: &dyn std::any::Any = ds_exec.data_source().as_ref();
        if let Some(fsc) = ds_any.downcast_ref::<FileScanConfig>() {
            'outer: for group in &fsc.file_groups {
                if let Some(file) = group.files().first() {
                    let loc = file.object_meta.location.as_ref();
                    if let Some(resolved) = resolver.resolve_file_location(loc) {
                        table_name = Some(resolved.to_string());
                        break 'outer;
                    }
                }
            }
        } else if let Some(msc) = ds_any.downcast_ref::<MemorySourceConfig>() {
            let ptr = Arc::as_ptr(&msc.original_schema()) as usize;
            if let Some(resolved) = resolver.resolve_schema_ptr(ptr) {
                table_name = Some(resolved.to_string());
            } else {
                for partition in msc.partitions() {
                    if let Some(bptr) = first_batch_col_ptr(partition)
                        && let Some(resolved) = resolver.resolve_batch_ptr(bptr)
                    {
                        table_name = Some(resolved.to_string());
                        break;
                    }
                }
            }
        }
    }

    let resolved = if let Some(ref tbl) = table_name {
        push_unique(&mut telem.tables, tbl.clone());
        true
    } else {
        UNRESOLVED_TABLE_SCANS.fetch_add(1, Ordering::Relaxed);
        false
    };

    let schema = plan.schema();
    let cols = schema
        .fields()
        .iter()
        .map(|field| {
            let fname = field.name();
            if let Some((q, col)) = fname.rsplit_once('.') {
                push_unique(&mut telem.tables, q.to_string());
                (Some(q.to_string()), col.to_string())
            } else {
                (table_name.clone(), fname.clone())
            }
        })
        .collect();
    (cols, resolved)
}

fn fallback_columns_from_schema(
    schema: &datafusion::arrow::datatypes::Schema,
) -> Vec<ColumnOrigin> {
    schema
        .fields()
        .iter()
        .map(|field| {
            let fname = field.name();
            if let Some((q, col)) = fname.rsplit_once('.') {
                (Some(q.to_string()), col.to_string())
            } else {
                (None, fname.clone())
            }
        })
        .collect()
}

fn project_column_origins(cols: &[ColumnOrigin], indices: &[usize]) -> Vec<ColumnOrigin> {
    indices
        .iter()
        .map(|&idx| {
            cols.get(idx)
                .cloned()
                .unwrap_or((None, format!("col_{idx}")))
        })
        .collect()
}

fn join_output_origins(
    join_type: &DFJoinType,
    left: &[ColumnOrigin],
    right: &[ColumnOrigin],
    projection: Option<&[usize]>,
) -> Vec<ColumnOrigin> {
    let mut combined = match join_type {
        DFJoinType::LeftSemi | DFJoinType::LeftAnti => left.to_vec(),
        DFJoinType::RightSemi | DFJoinType::RightAnti => right.to_vec(),
        DFJoinType::LeftMark => {
            let mut cols = left.to_vec();
            cols.push((None, "mark".to_string()));
            cols
        }
        DFJoinType::RightMark => {
            let mut cols = right.to_vec();
            cols.push((None, "mark".to_string()));
            cols
        }
        _ => {
            let mut cols = Vec::with_capacity(left.len() + right.len());
            cols.extend_from_slice(left);
            cols.extend_from_slice(right);
            cols
        }
    };
    if let Some(proj) = projection {
        combined = project_column_origins(&combined, proj);
    }
    combined
}

fn format_origin(origin: &ColumnOrigin) -> String {
    match &origin.0 {
        Some(q) => format!("{}.{}", q, origin.1),
        None => origin.1.clone(),
    }
}

fn unwrap_projection_column(expr: &Arc<dyn PhysicalExpr>) -> Option<&PhysicalColumn> {
    let any: &dyn std::any::Any = expr.as_ref();
    if let Some(col) = any.downcast_ref::<PhysicalColumn>() {
        Some(col)
    } else if let Some(cast) = any.downcast_ref::<CastExpr>() {
        unwrap_projection_column(cast.expr())
    } else if let Some(try_cast) = any.downcast_ref::<TryCastExpr>() {
        unwrap_projection_column(try_cast.expr())
    } else {
        None
    }
}

fn unwrap_widening_cast<'a>(
    expr: &'a Arc<dyn PhysicalExpr>,
    schema: &datafusion::arrow::datatypes::Schema,
) -> Option<&'a Arc<dyn PhysicalExpr>> {
    let any: &dyn std::any::Any = expr.as_ref();
    let (inner, to_ty) = if let Some(cast) = any.downcast_ref::<CastExpr>() {
        (cast.expr(), cast.cast_type())
    } else if let Some(try_cast) = any.downcast_ref::<TryCastExpr>() {
        (try_cast.expr(), try_cast.cast_type())
    } else {
        return None;
    };
    let from_ty = inner.data_type(schema).ok()?;
    optd_core::lce::is_widening_cast(&from_ty, to_ty).then_some(inner)
}

fn unwrap_physical_column<'a>(
    expr: &'a Arc<dyn PhysicalExpr>,
    schema: &datafusion::arrow::datatypes::Schema,
) -> Option<&'a PhysicalColumn> {
    if let Some(col) = (expr.as_ref() as &dyn std::any::Any).downcast_ref::<PhysicalColumn>() {
        Some(col)
    } else {
        unwrap_physical_column(unwrap_widening_cast(expr, schema)?, schema)
    }
}

fn unwrap_physical_literal(
    expr: &Arc<dyn PhysicalExpr>,
    schema: &datafusion::arrow::datatypes::Schema,
) -> Option<PredicateValue> {
    let any: &dyn std::any::Any = expr.as_ref();
    if let Some(lit) = any.downcast_ref::<Literal>() {
        df_scalar_to_predicate_value(lit.value())
    } else if let Some(inner) = unwrap_widening_cast(expr, schema) {
        unwrap_physical_literal(inner, schema)
    } else if let Some(neg) = any.downcast_ref::<NegativeExpr>() {
        match unwrap_physical_literal(neg.arg(), schema)? {
            PredicateValue::Int(i) => Some(PredicateValue::Int(-i)),
            PredicateValue::Float(f) => Some(PredicateValue::Float(-f)),
            _ => None,
        }
    } else {
        None
    }
}

fn format_physical_column(
    expr: &Arc<dyn PhysicalExpr>,
    schema: &datafusion::arrow::datatypes::Schema,
    origins: &[ColumnOrigin],
) -> Option<String> {
    let col = unwrap_physical_column(expr, schema)?;
    let origin = origins.get(col.index());
    Some(match origin {
        Some(orig) => format_origin(orig),
        None => col.name().to_string(),
    })
}

fn df_scalar_to_predicate_value(scalar: &DFScalarValue) -> Option<PredicateValue> {
    match scalar {
        DFScalarValue::Int8(Some(v)) => Some(PredicateValue::Int(*v as i64)),
        DFScalarValue::Int16(Some(v)) => Some(PredicateValue::Int(*v as i64)),
        DFScalarValue::Int32(Some(v)) => Some(PredicateValue::Int(*v as i64)),
        DFScalarValue::Int64(Some(v)) => Some(PredicateValue::Int(*v)),
        DFScalarValue::UInt8(Some(v)) => Some(PredicateValue::Int(*v as i64)),
        DFScalarValue::UInt16(Some(v)) => Some(PredicateValue::Int(*v as i64)),
        DFScalarValue::UInt32(Some(v)) => Some(PredicateValue::Int(*v as i64)),
        DFScalarValue::UInt64(Some(v)) => Some(PredicateValue::Int(*v as i64)),
        DFScalarValue::Float32(Some(v)) => Some(PredicateValue::Float(*v as f64)),
        DFScalarValue::Float64(Some(v)) => Some(PredicateValue::Float(*v)),
        DFScalarValue::Decimal128(Some(v), _, scale) => Some(PredicateValue::Float(
            *v as f64 / 10_f64.powi(*scale as i32),
        )),
        DFScalarValue::Utf8(Some(v))
        | DFScalarValue::LargeUtf8(Some(v))
        | DFScalarValue::Utf8View(Some(v)) => Some(PredicateValue::Str(v.clone())),
        DFScalarValue::Date32(Some(v)) => Some(PredicateValue::Int(*v as i64)),
        DFScalarValue::Boolean(Some(b)) => Some(PredicateValue::Int(if *b { 1 } else { 0 })),
        _ => None,
    }
}

fn extract_join_filter_features(
    jf: &JoinFilter,
    left_cols: &[ColumnOrigin],
    right_cols: &[ColumnOrigin],
    predicates: &mut Vec<Predicate>,
    joins: &mut Vec<String>,
) -> bool {
    let filter_origins: Vec<ColumnOrigin> = jf
        .column_indices()
        .iter()
        .map(|ci| match ci.side {
            JoinSide::Left => left_cols
                .get(ci.index)
                .cloned()
                .unwrap_or((None, format!("l_{}", ci.index))),
            JoinSide::Right => right_cols
                .get(ci.index)
                .cloned()
                .unwrap_or((None, format!("r_{}", ci.index))),
            JoinSide::None => (None, format!("col_{}", ci.index)),
        })
        .collect();
    extract_physical_predicates(
        jf.expression(),
        jf.schema().as_ref(),
        &filter_origins,
        predicates,
        joins,
    )
}

fn try_extract_physical_or_in_list(
    expr: &Arc<dyn PhysicalExpr>,
    schema: &datafusion::arrow::datatypes::Schema,
    origins: &[ColumnOrigin],
) -> Option<(String, Vec<PredicateValue>)> {
    let mut leaves = Vec::new();
    collect_or_branches(expr, &mut leaves);
    if leaves.len() < 2 {
        return None;
    }
    let mut target_col: Option<String> = None;
    let mut values = Vec::with_capacity(leaves.len());
    for leaf in leaves {
        let leaf_any: &dyn std::any::Any = leaf.as_ref();
        let bin = leaf_any.downcast_ref::<BinaryExpr>()?;
        if *bin.op() != DFLogicalOp::Eq {
            return None;
        }
        let (col, val) = if let (Some(c), Some(v)) = (
            format_physical_column(bin.left(), schema, origins),
            unwrap_physical_literal(bin.right(), schema),
        ) {
            (c, v)
        } else if let (Some(c), Some(v)) = (
            format_physical_column(bin.right(), schema, origins),
            unwrap_physical_literal(bin.left(), schema),
        ) {
            (c, v)
        } else {
            return None;
        };
        if let Some(ref prev) = target_col {
            if prev != &col {
                return None;
            }
        } else {
            target_col = Some(col);
        }
        values.push(val);
    }
    target_col.map(|col| (col, values))
}

fn collect_or_branches<'a>(
    expr: &'a Arc<dyn PhysicalExpr>,
    out: &mut Vec<&'a Arc<dyn PhysicalExpr>>,
) {
    let expr_any: &dyn std::any::Any = expr.as_ref();
    if let Some(bin) = expr_any.downcast_ref::<BinaryExpr>()
        && *bin.op() == DFLogicalOp::Or
    {
        collect_or_branches(bin.left(), out);
        collect_or_branches(bin.right(), out);
    } else {
        out.push(expr);
    }
}

fn try_extract_physical_general_or(
    expr: &Arc<dyn PhysicalExpr>,
    schema: &datafusion::arrow::datatypes::Schema,
    origins: &[ColumnOrigin],
) -> Option<Predicate> {
    let mut leaves = Vec::new();
    collect_or_branches(expr, &mut leaves);
    if leaves.is_empty() {
        return None;
    }

    let mut owner: Option<String> = None;
    let mut encoded_branches = Vec::with_capacity(leaves.len());

    for branch in leaves {
        let mut branch_preds = Vec::new();
        let mut branch_joins = Vec::new();
        if !extract_physical_predicates(
            branch,
            schema,
            origins,
            &mut branch_preds,
            &mut branch_joins,
        ) || !branch_joins.is_empty()
            || branch_preds.is_empty()
        {
            return None;
        }
        let mut encoded_preds = Vec::with_capacity(branch_preds.len());
        for p in branch_preds {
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
            let mut map = HashMap::new();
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

fn extract_physical_predicates(
    expr: &Arc<dyn PhysicalExpr>,
    schema: &datafusion::arrow::datatypes::Schema,
    origins: &[ColumnOrigin],
    predicates: &mut Vec<Predicate>,
    joins: &mut Vec<String>,
) -> bool {
    let any: &dyn std::any::Any = expr.as_ref();

    if let Some(bin) = any.downcast_ref::<BinaryExpr>() {
        match *bin.op() {
            DFLogicalOp::And => {
                let l_ok =
                    extract_physical_predicates(bin.left(), schema, origins, predicates, joins);
                let r_ok =
                    extract_physical_predicates(bin.right(), schema, origins, predicates, joins);
                return l_ok && r_ok;
            }
            DFLogicalOp::Or => {
                if let Some((column, values)) =
                    try_extract_physical_or_in_list(expr, schema, origins)
                {
                    predicates.push(Predicate {
                        column,
                        operator: "in".to_string(),
                        value: PredicateValue::List(values),
                    });
                    return true;
                }
                if let Some(or_pred) = try_extract_physical_general_or(expr, schema, origins) {
                    predicates.push(or_pred);
                    return true;
                }
                return false;
            }
            DFLogicalOp::Eq => {
                if let (Some(c1), Some(c2)) = (
                    format_physical_column(bin.left(), schema, origins),
                    format_physical_column(bin.right(), schema, origins),
                ) {
                    push_canonical_join(joins, c1, c2);
                    return true;
                }
            }
            DFLogicalOp::LikeMatch
            | DFLogicalOp::NotLikeMatch
            | DFLogicalOp::ILikeMatch
            | DFLogicalOp::NotILikeMatch => {
                if let (Some(col), Some(val)) = (
                    format_physical_column(bin.left(), schema, origins),
                    unwrap_physical_literal(bin.right(), schema),
                ) {
                    let op_str = match *bin.op() {
                        DFLogicalOp::LikeMatch => "like",
                        DFLogicalOp::NotLikeMatch => "not_like",
                        DFLogicalOp::ILikeMatch => "ilike",
                        DFLogicalOp::NotILikeMatch => "not_ilike",
                        _ => unreachable!(),
                    };
                    predicates.push(Predicate {
                        column: col,
                        operator: op_str.to_string(),
                        value: val,
                    });
                    return true;
                }
                return false;
            }
            _ => {}
        }

        let (col_opt, val_opt, flipped) = if let (Some(col), Some(val)) = (
            format_physical_column(bin.left(), schema, origins),
            unwrap_physical_literal(bin.right(), schema),
        ) {
            (Some(col), Some(val), false)
        } else if let (Some(col), Some(val)) = (
            format_physical_column(bin.right(), schema, origins),
            unwrap_physical_literal(bin.left(), schema),
        ) {
            (Some(col), Some(val), true)
        } else {
            (None, None, false)
        };

        let op_str = match *bin.op() {
            DFLogicalOp::Eq => "=",
            DFLogicalOp::NotEq => "!=",
            DFLogicalOp::Lt => {
                if flipped {
                    ">"
                } else {
                    "<"
                }
            }
            DFLogicalOp::LtEq => {
                if flipped {
                    ">="
                } else {
                    "<="
                }
            }
            DFLogicalOp::Gt => {
                if flipped {
                    "<"
                } else {
                    ">"
                }
            }
            DFLogicalOp::GtEq => {
                if flipped {
                    "<="
                } else {
                    ">="
                }
            }
            _ => return false,
        };

        if let (Some(column), Some(value)) = (col_opt, val_opt) {
            predicates.push(Predicate {
                column,
                operator: op_str.to_string(),
                value,
            });
            return true;
        }
        return false;
    }

    if let Some(in_list) = any.downcast_ref::<InListExpr>() {
        if let Some(column) = format_physical_column(in_list.expr(), schema, origins) {
            let vals: Option<Vec<PredicateValue>> = in_list
                .list()
                .iter()
                .map(|e| unwrap_physical_literal(e, schema))
                .collect();
            if let Some(values) = vals {
                predicates.push(Predicate {
                    column,
                    operator: if in_list.negated() {
                        "not_in".to_string()
                    } else {
                        "in".to_string()
                    },
                    value: PredicateValue::List(values),
                });
                return true;
            }
        }
        return false;
    }

    if let Some(like_expr) = any.downcast_ref::<LikeExpr>() {
        if let (Some(column), Some(value)) = (
            format_physical_column(like_expr.expr(), schema, origins),
            unwrap_physical_literal(like_expr.pattern(), schema),
        ) {
            let op_str = match (like_expr.negated(), like_expr.case_insensitive()) {
                (false, false) => "like",
                (true, false) => "not_like",
                (false, true) => "ilike",
                (true, true) => "not_ilike",
            };
            predicates.push(Predicate {
                column,
                operator: op_str.to_string(),
                value,
            });
            return true;
        }
        return false;
    }

    if let Some(is_null) = any.downcast_ref::<IsNullExpr>() {
        if let Some(column) = format_physical_column(is_null.arg(), schema, origins) {
            predicates.push(Predicate {
                column,
                operator: "is_null".to_string(),
                value: PredicateValue::Null,
            });
            return true;
        }
        return false;
    }

    if let Some(is_not_null) = any.downcast_ref::<IsNotNullExpr>() {
        if let Some(column) = format_physical_column(is_not_null.arg(), schema, origins) {
            predicates.push(Predicate {
                column,
                operator: "is_not_null".to_string(),
                value: PredicateValue::Null,
            });
            return true;
        }
        return false;
    }

    if let Some(not_expr) = any.downcast_ref::<NotExpr>()
        && let Some(in_list) =
            (not_expr.arg().as_ref() as &dyn std::any::Any).downcast_ref::<InListExpr>()
        && let Some(column) = format_physical_column(in_list.expr(), schema, origins)
    {
        let vals: Option<Vec<PredicateValue>> = in_list
            .list()
            .iter()
            .map(|e| unwrap_physical_literal(e, schema))
            .collect();
        if let Some(values) = vals {
            predicates.push(Predicate {
                column,
                operator: if in_list.negated() {
                    "in".to_string()
                } else {
                    "not_in".to_string()
                },
                value: PredicateValue::List(values),
            });
            return true;
        }
    }

    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::arrow::array::{Int64Array, RecordBatch, StringArray};
    use datafusion::arrow::datatypes::{Field, Schema};
    use datafusion::physical_plan::collect;

    fn lce_test_lock() -> &'static tokio::sync::Mutex<()> {
        static LOCK: std::sync::OnceLock<tokio::sync::Mutex<()>> = std::sync::OnceLock::new();
        LOCK.get_or_init(|| tokio::sync::Mutex::new(()))
    }

    #[tokio::test]
    async fn test_local_join_telemetry_extraction() {
        let _guard = lce_test_lock().lock().await;
        use datafusion::dataframe::DataFrameWriteOptions;
        use datafusion::prelude::ParquetReadOptions;

        let session = SessionContext::new();
        let tmp = tempfile::tempdir().unwrap();

        let title_schema = Arc::new(Schema::new(vec![
            Field::new("id", ArrowDataType::Int64, false),
            Field::new("production_year", ArrowDataType::Int64, false),
            Field::new("title", ArrowDataType::Utf8, false),
        ]));
        let title_batch = RecordBatch::try_new(
            title_schema.clone(),
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3, 4])),
                Arc::new(Int64Array::from(vec![1995, 2005, 2010, 2015])),
                Arc::new(StringArray::from(vec!["a", "b", "c", "d"])),
            ],
        )
        .unwrap();
        let title_path = tmp.path().join("title.parquet");
        session
            .read_batch(title_batch)
            .unwrap()
            .write_parquet(
                title_path.to_str().unwrap(),
                DataFrameWriteOptions::new().with_single_file_output(true),
                None,
            )
            .await
            .unwrap();
        session
            .register_parquet(
                "title",
                title_path.to_str().unwrap(),
                ParquetReadOptions::default(),
            )
            .await
            .unwrap();

        let ci_schema = Arc::new(Schema::new(vec![
            Field::new("movie_id", ArrowDataType::Int64, false),
            Field::new("role_id", ArrowDataType::Int64, false),
        ]));
        let ci_batch = RecordBatch::try_new(
            ci_schema.clone(),
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 2, 3, 4, 4])),
                Arc::new(Int64Array::from(vec![1, 1, 2, 1, 1, 2])),
            ],
        )
        .unwrap();
        let ci_path = tmp.path().join("cast_info.parquet");
        session
            .read_batch(ci_batch)
            .unwrap()
            .write_parquet(
                ci_path.to_str().unwrap(),
                DataFrameWriteOptions::new().with_single_file_output(true),
                None,
            )
            .await
            .unwrap();
        session
            .register_parquet(
                "cast_info",
                ci_path.to_str().unwrap(),
                ParquetReadOptions::default(),
            )
            .await
            .unwrap();

        let df = session
            .sql(
                "SELECT t.id, ci.role_id FROM title t \
                 JOIN cast_info ci ON t.id = ci.movie_id \
                 WHERE t.production_year > 2000",
            )
            .await
            .unwrap();
        let physical = df.create_physical_plan().await.unwrap();
        let batches = collect(Arc::clone(&physical), session.task_ctx())
            .await
            .unwrap();
        let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(total_rows, 5);

        let resolver = TableNameResolver::from_session(&session).await;
        let raw = collect_raw_query_telemetry_with_resolver(&physical, total_rows, Some(&resolver));
        assert!(
            !raw.subtrees.is_empty(),
            "expected non-empty telemetry subtrees"
        );
        let join_sub = raw
            .subtrees
            .iter()
            .find(|s| s.tables.len() == 2)
            .expect("expected 2-table join subtree");
        assert_eq!(join_sub.actual_rows, 5.0);
        assert!(
            !join_sub.joins.is_empty(),
            "expected canonical join edge on join subtree"
        );
        assert!(
            !join_sub.predicates.is_empty(),
            "expected pushed filter predicate in telemetry"
        );

        // Verify sample metadata extraction + cold-start online training loop
        let tables = vec!["title".to_string(), "cast_info".to_string()];
        let meta = populate_sample_context_from_session(&session, &tables, 100)
            .await
            .unwrap();
        assert_eq!(meta.sample_context.samples.len(), 2);
        assert_eq!(meta.table_row_counts.get("title").copied(), Some(4.0));
        assert_eq!(meta.table_row_counts.get("cast_info").copied(), Some(6.0));
        assert!(meta.column_stats.contains_key("title.production_year"));
        assert_eq!(meta.column_stats["title.production_year"].min_value, 1995.0);
        assert_eq!(meta.column_stats["title.production_year"].max_value, 2015.0);

        let mut trainer = OnlineLceTrainer::new(
            LceModelKind::MscnSampleBm,
            tables,
            meta.sample_context,
            meta.column_stats,
            1000,
            1,
        )
        .with_table_row_counts(meta.table_row_counts);
        trainer.hidden_size = 16;
        trainer.num_layers = 1;
        let metrics = trainer
            .train_on_telemetry(&[("q1", &raw)], 5, 1e-3, 16)
            .unwrap();
        assert!(metrics.q50.is_finite());

        // Cleanup global state so other tests stay isolated.
        optd_core::lce::lce_global_state().set_estimator(None);
    }

    #[tokio::test]
    async fn test_self_join_telemetry_disambiguation() {
        use datafusion::dataframe::DataFrameWriteOptions;
        use datafusion::prelude::ParquetReadOptions;

        let session = SessionContext::new();
        let tmp = tempfile::tempdir().unwrap();
        let title_schema = Arc::new(Schema::new(vec![
            Field::new("id", ArrowDataType::Int64, false),
            Field::new("production_year", ArrowDataType::Int64, false),
        ]));
        let title_batch = RecordBatch::try_new(
            title_schema,
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3])),
                Arc::new(Int64Array::from(vec![1999, 2005, 2012])),
            ],
        )
        .unwrap();
        let title_path = tmp.path().join("title.parquet");
        session
            .read_batch(title_batch)
            .unwrap()
            .write_parquet(
                title_path.to_str().unwrap(),
                DataFrameWriteOptions::new().with_single_file_output(true),
                None,
            )
            .await
            .unwrap();
        session
            .register_parquet(
                "title",
                title_path.to_str().unwrap(),
                ParquetReadOptions::default(),
            )
            .await
            .unwrap();

        let df = session
            .sql("SELECT t1.id FROM title t1 JOIN title t2 ON t1.id = t2.id")
            .await
            .unwrap();
        let physical = df.create_physical_plan().await.unwrap();
        let batches = collect(Arc::clone(&physical), session.task_ctx())
            .await
            .unwrap();
        let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(total_rows, 3);

        let resolver = TableNameResolver::from_session(&session).await;
        let raw = collect_raw_query_telemetry_with_resolver(&physical, total_rows, Some(&resolver));
        let join_sub = raw
            .subtrees
            .iter()
            .find(|s| s.tables.len() == 2)
            .expect("self-join must preserve two distinct tables");
        assert_eq!(join_sub.tables, vec!["title", "title_2"]);
        assert_eq!(join_sub.joins, vec!["title.id = title_2.id"]);
        assert_eq!(join_sub.actual_rows, 3.0);
    }

    #[tokio::test]
    async fn test_optd_ir_to_lce_roundtrip() {
        let _guard = lce_test_lock().lock().await;
        use crate::config::OptdExtensionConfig;
        use crate::runner::OptdRunner;
        use datafusion::dataframe::DataFrameWriteOptions;
        use datafusion::prelude::{ParquetReadOptions, SessionConfig};
        use optd_core::lce::{lce_global_state, lce_stats, reset_lce_stats, set_use_lce};

        let cfg = SessionConfig::new()
            .with_information_schema(true)
            .with_option_extension(OptdExtensionConfig::default());
        let session = SessionContext::new_with_config(cfg);
        let tmp = tempfile::tempdir().unwrap();

        let title_schema = Arc::new(Schema::new(vec![
            Field::new("id", ArrowDataType::Int64, false),
            Field::new("production_year", ArrowDataType::Int64, false),
        ]));
        let title_batch = RecordBatch::try_new(
            title_schema,
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3, 4])),
                Arc::new(Int64Array::from(vec![1995, 2005, 2010, 2015])),
            ],
        )
        .unwrap();
        let title_path = tmp.path().join("title.parquet");
        session
            .read_batch(title_batch)
            .unwrap()
            .write_parquet(
                title_path.to_str().unwrap(),
                DataFrameWriteOptions::new().with_single_file_output(true),
                None,
            )
            .await
            .unwrap();
        session
            .register_parquet(
                "title",
                title_path.to_str().unwrap(),
                ParquetReadOptions::default(),
            )
            .await
            .unwrap();

        let ci_schema = Arc::new(Schema::new(vec![
            Field::new("movie_id", ArrowDataType::Int64, false),
            Field::new("role_id", ArrowDataType::Int64, false),
        ]));
        let ci_batch = RecordBatch::try_new(
            ci_schema,
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 2, 3, 4, 4])),
                Arc::new(Int64Array::from(vec![1, 1, 2, 1, 1, 2])),
            ],
        )
        .unwrap();
        let ci_path = tmp.path().join("cast_info.parquet");
        session
            .read_batch(ci_batch)
            .unwrap()
            .write_parquet(
                ci_path.to_str().unwrap(),
                DataFrameWriteOptions::new().with_single_file_output(true),
                None,
            )
            .await
            .unwrap();
        session
            .register_parquet(
                "cast_info",
                ci_path.to_str().unwrap(),
                ParquetReadOptions::default(),
            )
            .await
            .unwrap();

        let tables = vec!["title".to_string(), "cast_info".to_string()];
        let meta = populate_sample_context_from_session(&session, &tables, 100)
            .await
            .unwrap();
        let resolver = TableNameResolver::from_session(&session).await;
        let runner = OptdRunner::new(session);
        let sql = "SELECT t.id, ci.role_id FROM title t \
                   JOIN cast_info ci ON t.id = ci.movie_id \
                   WHERE t.production_year > 2000";

        optd_core::lce::lce_global_state().set_estimator(None);
        optd_core::lce::set_use_lce(false);
        let exec = runner.plan_and_execute_sql(sql).await.unwrap();
        let raw = collect_raw_query_telemetry_with_resolver(
            &exec.physical_plan,
            exec.row_count,
            Some(&resolver),
        );

        for kind in [LceModelKind::MscnSampleBm, LceModelKind::Jgmp] {
            let mut trainer = OnlineLceTrainer::new(
                kind,
                tables.clone(),
                Arc::clone(&meta.sample_context),
                meta.column_stats.clone(),
                1000,
                10,
            )
            .with_table_row_counts(meta.table_row_counts.clone());
            trainer.hidden_size = 16;
            trainer.num_layers = 1;
            trainer
                .train_on_telemetry(&[("q1", &raw)], 5, 1e-3, 16)
                .unwrap();

            reset_lce_stats();
            let _ = runner.plan_and_execute_sql(sql).await.unwrap();
            let stats = lce_stats();
            assert!(
                stats.hits > 0,
                "{kind:?} expected LCE hits > 0, got {stats:?}"
            );
            assert_eq!(
                stats.fallbacks, 0,
                "{kind:?} expected zero LCE fallbacks, got {stats:?}"
            );
        }

        lce_global_state().set_estimator(None);
        set_use_lce(false);
    }

    #[tokio::test]
    async fn test_non_job_schema_end_to_end_lce_roundtrip() {
        let _guard = lce_test_lock().lock().await;
        use crate::config::OptdExtensionConfig;
        use crate::runner::OptdRunner;
        use datafusion::dataframe::DataFrameWriteOptions;
        use datafusion::prelude::{ParquetReadOptions, SessionConfig};
        use optd_core::lce::{lce_global_state, lce_stats, reset_lce_stats, set_use_lce};
        use optd_core::{
            BoundedVec, Catalog, ForeignKey, MemoryCatalog, TableConstraints, TableRef,
            TableStatistics, UniqueKey,
        };

        let cfg = SessionConfig::new()
            .with_information_schema(true)
            .with_option_extension(OptdExtensionConfig::default());
        let session = SessionContext::new_with_config(cfg);
        let tmp = tempfile::tempdir().unwrap();

        let users_schema = Arc::new(Schema::new(vec![
            Field::new("user_pk", ArrowDataType::Int64, false),
            Field::new("age", ArrowDataType::Int64, false),
        ]));
        let users_batch = RecordBatch::try_new(
            Arc::clone(&users_schema),
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3, 4])),
                Arc::new(Int64Array::from(vec![22, 35, 41, 58])),
            ],
        )
        .unwrap();
        let users_path = tmp.path().join("users.parquet");
        session
            .read_batch(users_batch)
            .unwrap()
            .write_parquet(
                users_path.to_str().unwrap(),
                DataFrameWriteOptions::new().with_single_file_output(true),
                None,
            )
            .await
            .unwrap();
        session
            .register_parquet(
                "users",
                users_path.to_str().unwrap(),
                ParquetReadOptions::default(),
            )
            .await
            .unwrap();

        let orders_schema = Arc::new(Schema::new(vec![
            Field::new("order_pk", ArrowDataType::Int64, false),
            Field::new("buyer_id", ArrowDataType::Int64, false),
        ]));
        let orders_batch = RecordBatch::try_new(
            Arc::clone(&orders_schema),
            vec![
                Arc::new(Int64Array::from(vec![10, 11, 12, 13, 14])),
                Arc::new(Int64Array::from(vec![1, 2, 2, 3, 4])),
            ],
        )
        .unwrap();
        let orders_path = tmp.path().join("orders.parquet");
        session
            .read_batch(orders_batch)
            .unwrap()
            .write_parquet(
                orders_path.to_str().unwrap(),
                DataFrameWriteOptions::new().with_single_file_output(true),
                None,
            )
            .await
            .unwrap();
        session
            .register_parquet(
                "orders",
                orders_path.to_str().unwrap(),
                ParquetReadOptions::default(),
            )
            .await
            .unwrap();

        let catalog = MemoryCatalog::new("default", "public");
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
                    row_count: Some(4),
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
                    row_count: Some(5),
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

        let tables = vec!["users".to_string(), "orders".to_string()];
        let meta = populate_sample_context_from_session(&session, &tables, 100)
            .await
            .unwrap();
        let resolver = TableNameResolver::from_session(&session).await;
        let runner = OptdRunner::new(session);
        let sql = "SELECT u.user_pk, o.order_pk FROM users u \
                   JOIN orders o ON u.user_pk = o.buyer_id \
                   WHERE u.age > 30";

        optd_core::lce::lce_global_state().set_estimator(None);
        optd_core::lce::set_use_lce(false);
        let exec = runner.plan_and_execute_sql(sql).await.unwrap();
        let raw = collect_raw_query_telemetry_with_resolver(
            &exec.physical_plan,
            exec.row_count,
            Some(&resolver),
        );

        for kind in [LceModelKind::MscnSampleBm, LceModelKind::Jgmp] {
            let mut trainer = OnlineLceTrainer::new(
                kind,
                tables.clone(),
                Arc::clone(&meta.sample_context),
                meta.column_stats.clone(),
                1000,
                10,
            )
            .with_table_row_counts(meta.table_row_counts.clone())
            .with_catalog_constraints(&catalog);
            trainer.hidden_size = 16;
            trainer.num_layers = 1;
            trainer
                .train_on_telemetry(&[("custom_q1", &raw)], 5, 1e-3, 16)
                .unwrap();

            reset_lce_stats();
            let _ = runner.plan_and_execute_sql(sql).await.unwrap();
            let stats = lce_stats();
            assert!(
                stats.hits > 0,
                "{kind:?} expected LCE hits > 0 on non-JOB schema, got {stats:?}"
            );
            assert_eq!(
                stats.fallbacks, 0,
                "{kind:?} expected zero LCE fallbacks on non-JOB schema, got {stats:?}"
            );
        }

        lce_global_state().set_estimator(None);
        set_use_lce(false);
    }

    #[tokio::test]
    async fn test_custom_aliases_do_not_collide_with_benchmark_shorthands_and_width_is_continuous()
    {
        use datafusion::arrow::array::{Float64Array, Int64Array};
        use datafusion::arrow::datatypes::{DataType, Field, Schema};
        use datafusion::arrow::record_batch::RecordBatch;
        use datafusion::datasource::MemTable;

        let session = SessionContext::new();
        let comments_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("width", DataType::Float64, false),
        ]));
        let comments_batch = RecordBatch::try_new(
            comments_schema.clone(),
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3])),
                Arc::new(Float64Array::from(vec![10.0, 20.0, 30.0])),
            ],
        )
        .unwrap();
        session
            .register_table(
                "comments",
                Arc::new(MemTable::try_new(comments_schema, vec![vec![comments_batch]]).unwrap()),
            )
            .unwrap();

        let posts_schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
        let posts_batch = RecordBatch::try_new(
            posts_schema.clone(),
            vec![Arc::new(Int64Array::from(vec![1, 2]))],
        )
        .unwrap();
        session
            .register_table(
                "posts",
                Arc::new(MemTable::try_new(posts_schema, vec![vec![posts_batch]]).unwrap()),
            )
            .unwrap();

        let tables = vec!["comments".to_string(), "posts".to_string()];
        let meta = populate_sample_context_from_session(&session, &tables, 100)
            .await
            .unwrap();

        // Numeric non-ID column `width` must be continuous, while `id` must not.
        assert!(meta.column_stats["comments.width"].continuous);
        assert!(!meta.column_stats["comments.id"].continuous);

        // Benchmark shorthands `c` -> `customer` and `p` -> `part` must NOT be registered.
        let mut featurizer = Featurizer::new_with_sample_context(
            FeaturizerConfig::default(),
            Some(Arc::clone(&meta.sample_context)),
        );
        register_standard_aliases_for_tables(&mut featurizer, &tables);
        assert!(!featurizer.aliases.contains_key("c"));
        assert!(!featurizer.aliases.contains_key("p"));
    }

    #[tokio::test]
    async fn test_telemetry_excludes_non_inner_joins_and_post_aggregate_subtrees() {
        use datafusion::arrow::array::Int64Array;
        use datafusion::arrow::datatypes::{DataType, Field, Schema};
        use datafusion::arrow::record_batch::RecordBatch;
        use datafusion::datasource::MemTable;

        let session = SessionContext::new();
        let schema_a = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("val", DataType::Int64, false),
        ]));
        let batch_a = RecordBatch::try_new(
            schema_a.clone(),
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3])),
                Arc::new(Int64Array::from(vec![10, 20, 30])),
            ],
        )
        .unwrap();
        session
            .register_table(
                "lhs",
                Arc::new(MemTable::try_new(schema_a, vec![vec![batch_a]]).unwrap()),
            )
            .unwrap();

        let schema_b = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
        let batch_b = RecordBatch::try_new(
            schema_b.clone(),
            vec![Arc::new(Int64Array::from(vec![1, 2]))],
        )
        .unwrap();
        session
            .register_table(
                "rhs",
                Arc::new(MemTable::try_new(schema_b, vec![vec![batch_b]]).unwrap()),
            )
            .unwrap();

        // LEFT JOIN + GROUP BY: base scans may appear, but no 2-table join subtree should be emitted.
        let df = session
            .sql("SELECT l.id, COUNT(*) FROM lhs l LEFT JOIN rhs r ON l.id = r.id GROUP BY l.id")
            .await
            .unwrap();
        let plan = df.create_physical_plan().await.unwrap();
        let batches = datafusion::physical_plan::collect(plan.clone(), session.task_ctx())
            .await
            .unwrap();
        let rows: usize = batches.iter().map(|b| b.num_rows()).sum();
        let resolver = TableNameResolver::from_session(&session).await;
        let raw = collect_raw_query_telemetry_with_resolver(&plan, rows, Some(&resolver));
        assert!(
            raw.subtrees.iter().all(|s| s.tables.len() < 2),
            "non-inner join subtree must not be emitted into SPJ telemetry: {:?}",
            raw.subtrees
        );
    }

    async fn setup_label_correctness_fixture(
        disable_dyn_filters: bool,
    ) -> (
        tempfile::TempDir,
        crate::runner::OptdRunner,
        TableNameResolver,
    ) {
        use datafusion::arrow::array::Int64Array;
        use datafusion::arrow::datatypes::{DataType, Field, Schema};
        use datafusion::arrow::record_batch::RecordBatch;
        use datafusion::parquet::arrow::ArrowWriter;
        use datafusion::prelude::SessionConfig;

        let dir = tempfile::tempdir().unwrap();

        // dim(id, a): 100 rows, id = 0..100, a = id
        let dim_path = dir.path().join("dim.parquet");
        let dim_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("a", DataType::Int64, false),
        ]));
        let dim_ids: Vec<i64> = (0..100).collect();
        let dim_batch = RecordBatch::try_new(
            dim_schema.clone(),
            vec![
                Arc::new(Int64Array::from(dim_ids.clone())),
                Arc::new(Int64Array::from(dim_ids)),
            ],
        )
        .unwrap();
        let mut w =
            ArrowWriter::try_new(std::fs::File::create(&dim_path).unwrap(), dim_schema, None)
                .unwrap();
        w.write(&dim_batch).unwrap();
        w.close().unwrap();

        // fact(dim_id, b): 100,000 rows sorted on dim_id (0..100, 1000 rows each),
        // b = row_idx % 10 (so b > 4 matches 50,000 rows), small row groups (1000 rows).
        let fact_path = dir.path().join("fact.parquet");
        let fact_schema = Arc::new(Schema::new(vec![
            Field::new("dim_id", DataType::Int64, false),
            Field::new("b", DataType::Int64, false),
        ]));
        let mut fw = ArrowWriter::try_new(
            std::fs::File::create(&fact_path).unwrap(),
            fact_schema.clone(),
            None,
        )
        .unwrap();
        for dim_id in 0..100i64 {
            let d_col = vec![dim_id; 1000];
            let b_col: Vec<i64> = (0..1000i64).map(|i| i % 10).collect();
            let batch = RecordBatch::try_new(
                fact_schema.clone(),
                vec![
                    Arc::new(Int64Array::from(d_col)),
                    Arc::new(Int64Array::from(b_col)),
                ],
            )
            .unwrap();
            fw.write(&batch).unwrap();
            fw.flush().unwrap();
        }
        fw.close().unwrap();

        let mut cfg = SessionConfig::new()
            .with_information_schema(true)
            .with_option_extension(crate::config::OptdExtensionConfig::default());
        if disable_dyn_filters {
            cfg = disable_dynamic_filters(cfg);
        }
        let session = SessionContext::new_with_config(cfg);
        crate::setup::register_parquet_tables_from_dir(&session, &["dim", "fact"], dir.path())
            .await
            .unwrap();
        let resolver = TableNameResolver::from_session(&session).await;
        let runner = crate::runner::OptdRunner::new(session);
        (dir, runner, resolver)
    }

    #[tokio::test]
    async fn test_telemetry_label_correctness_and_unmodeled_predicates() {
        let (_dir, runner, resolver) = setup_label_correctness_fixture(true).await;

        // 1. fact LIMIT 5 -> no `fact` subplan recorded
        let exec = runner
            .plan_and_execute_sql("SELECT dim_id, b FROM fact LIMIT 5")
            .await
            .unwrap();
        let raw = collect_raw_query_telemetry_with_resolver(
            &exec.physical_plan,
            exec.row_count,
            Some(&resolver),
        );
        assert!(
            raw.subtrees.is_empty(),
            "LIMIT 5 must not record any fact subplan label, got: {:?}",
            raw.subtrees
        );

        // 2. fact WHERE b > 4 LIMIT 5 -> no `fact, b > 4` subplan recorded
        let exec = runner
            .plan_and_execute_sql("SELECT dim_id, b FROM fact WHERE b > 4 LIMIT 5")
            .await
            .unwrap();
        let raw = collect_raw_query_telemetry_with_resolver(
            &exec.physical_plan,
            exec.row_count,
            Some(&resolver),
        );
        assert!(
            raw.subtrees.is_empty(),
            "WHERE b > 4 LIMIT 5 must not record any subplan label, got: {:?}",
            raw.subtrees
        );

        // 3. dim JOIN fact WHERE a = 7 AND b > 4 -> never record fact, b > 4 as < 50,000
        let exec = runner
            .plan_and_execute_sql(
                "SELECT fact.b FROM dim JOIN fact ON dim.id = fact.dim_id WHERE dim.a = 7 AND fact.b > 4",
            )
            .await
            .unwrap();
        let raw = collect_raw_query_telemetry_with_resolver(
            &exec.physical_plan,
            exec.row_count,
            Some(&resolver),
        );
        for s in &raw.subtrees {
            if s.tables == vec!["fact".to_string()] && !s.predicates.is_empty() {
                assert!(
                    (s.actual_rows - 50_000.0).abs() < 1.0,
                    "fact WHERE b > 4 must be 50,000 (or absent), got: {:?}",
                    s
                );
            }
        }

        // 4. Empty build side -> probe side fact subplan must NOT be recorded
        let exec = runner
            .plan_and_execute_sql(
                "SELECT fact.b FROM dim JOIN fact ON dim.id = fact.dim_id WHERE dim.a = -1 AND fact.b > 4",
            )
            .await
            .unwrap();
        let raw = collect_raw_query_telemetry_with_resolver(
            &exec.physical_plan,
            exec.row_count,
            Some(&resolver),
        );
        for s in &raw.subtrees {
            if s.tables == vec!["fact".to_string()] {
                panic!(
                    "unread probe-side fact subplan must not be recorded on empty build side: {:?}",
                    s
                );
            }
        }

        // 5. Cross-column OR: fact WHERE b = 1 OR dim_id > 90 -> NOT recorded as plain `fact`
        let exec = runner
            .plan_and_execute_sql("SELECT dim_id, b FROM fact WHERE b = 1 OR dim_id > 90")
            .await
            .unwrap();
        let raw = collect_raw_query_telemetry_with_resolver(
            &exec.physical_plan,
            exec.row_count,
            Some(&resolver),
        );
        for s in &raw.subtrees {
            if s.tables == vec!["fact".to_string()] && s.predicates.is_empty() {
                panic!(
                    "filtered fact (OR) must not be recorded as unfiltered plain fact: {:?}",
                    s
                );
            }
        }

        // 6. Arithmetic predicate: fact WHERE b + dim_id = 3 -> NOT recorded as plain `fact`
        let exec = runner
            .plan_and_execute_sql("SELECT dim_id, b FROM fact WHERE b + dim_id = 3")
            .await
            .unwrap();
        let raw = collect_raw_query_telemetry_with_resolver(
            &exec.physical_plan,
            exec.row_count,
            Some(&resolver),
        );
        for s in &raw.subtrees {
            if s.tables == vec!["fact".to_string()] {
                panic!(
                    "unmodeled arithmetic predicate must not record fact subplan: {:?}",
                    s
                );
            }
        }
    }

    #[tokio::test]
    async fn test_core_and_telemetry_signature_parity_for_ilike_and_or() {
        use datafusion::arrow::array::{Int64Array, StringArray};
        use datafusion::arrow::datatypes::{DataType, Field, Schema};
        use datafusion::arrow::record_batch::RecordBatch;
        use datafusion::parquet::arrow::ArrowWriter;
        use datafusion::prelude::SessionConfig;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("items.parquet");
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("kind", DataType::Int64, false),
            Field::new("label", DataType::Utf8, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3, 4])),
                Arc::new(Int64Array::from(vec![10, 20, 30, 40])),
                Arc::new(StringArray::from(vec!["Alpha", "beta", "GAMMA", "delta"])),
            ],
        )
        .unwrap();
        let mut w =
            ArrowWriter::try_new(std::fs::File::create(&path).unwrap(), schema, None).unwrap();
        w.write(&batch).unwrap();
        w.close().unwrap();

        let cfg = disable_dynamic_filters(
            SessionConfig::new()
                .with_information_schema(true)
                .with_option_extension(crate::config::OptdExtensionConfig::default()),
        );
        let session = SessionContext::new_with_config(cfg);
        crate::setup::register_parquet_tables_from_dir(&session, &["items"], dir.path())
            .await
            .unwrap();
        let resolver = TableNameResolver::from_session(&session).await;
        let runner = crate::runner::OptdRunner::new(session);

        for sql in [
            "SELECT id FROM items WHERE label ILIKE 'al%'",
            "SELECT id FROM items WHERE label NOT ILIKE 'al%'",
            "SELECT id FROM items WHERE kind = 10 OR label = 'beta'",
        ] {
            let exec = runner.plan_and_execute_sql(sql).await.unwrap();
            let raw = collect_raw_query_telemetry_with_resolver(
                &exec.physical_plan,
                exec.row_count,
                Some(&resolver),
            );
            assert!(
                !raw.subtrees.is_empty(),
                "expected telemetry subtrees for query: {sql}"
            );
            let telem_sub = raw
                .subtrees
                .iter()
                .find(|s| !s.predicates.is_empty())
                .unwrap_or_else(|| {
                    panic!(
                        "expected predicate subtree for {sql}, got {:?}",
                        raw.subtrees
                    )
                });
            let (telem_sig, _) = crate::lce_benchmark::canonical_resolved_signature(
                &telem_sub.tables,
                &telem_sub.joins,
                &telem_sub.predicates,
            );

            let mut core_sigs = Vec::new();
            use optd_core::Relation;
            if let Some(root) = exec.planned_query.query.root() {
                let mut stack = vec![root];
                let mut visited = HashSet::new();
                while let Some(op) = stack.pop() {
                    if !visited.insert(op) {
                        continue;
                    }
                    let feats =
                        optd_core::lce::LceFeatureExtractor::extract(op, &exec.planned_query.query);
                    if !feats.unsupported
                        && !feats.tables.is_empty()
                        && !feats.predicates.is_empty()
                    {
                        let (sig, _) = crate::lce_benchmark::canonical_resolved_signature(
                            &feats.tables,
                            &feats.joins,
                            &feats.predicates,
                        );
                        core_sigs.push(sig);
                    }
                    for child in op.get(&exec.planned_query.query).inputs() {
                        stack.push(child);
                    }
                }
            }
            assert!(
                core_sigs.contains(&telem_sig),
                "signature mismatch for `{sql}`: telemetry={telem_sig}, core={core_sigs:?}"
            );
        }
    }

    #[tokio::test]
    async fn test_table_name_resolver_uses_registered_names_for_parquet_and_memtable() {
        use datafusion::arrow::array::Int64Array;
        use datafusion::arrow::datatypes::{DataType, Field, Schema};
        use datafusion::arrow::record_batch::RecordBatch;
        use datafusion::datasource::MemTable;
        use datafusion::parquet::arrow::ArrowWriter;
        use datafusion::prelude::{ParquetReadOptions, SessionConfig};

        let dir = tempfile::tempdir().unwrap();
        let schema = Arc::new(Schema::new(vec![Field::new(
            "amount",
            DataType::Int64,
            false,
        )]));
        let write_pq = |path: &Path, vals: Vec<i64>| {
            let batch =
                RecordBatch::try_new(schema.clone(), vec![Arc::new(Int64Array::from(vals))])
                    .unwrap();
            let mut w =
                ArrowWriter::try_new(std::fs::File::create(path).unwrap(), schema.clone(), None)
                    .unwrap();
            w.write(&batch).unwrap();
            w.close().unwrap();
        };

        // 1. Directory table `multi_sales` with part-0.parquet and part-1.parquet.
        let multi_dir = dir.path().join("multi_dir");
        std::fs::create_dir_all(&multi_dir).unwrap();
        write_pq(&multi_dir.join("part-0.parquet"), vec![1, 2, 3]);
        write_pq(&multi_dir.join("part-1.parquet"), vec![4, 5]);

        // 2. Single file table `single_sales` backed by part-0.parquet.
        let single_file = dir.path().join("part-0.parquet");
        write_pq(&single_file, vec![10, 20]);

        let cfg = disable_dynamic_filters(
            SessionConfig::new()
                .with_information_schema(true)
                .with_option_extension(crate::config::OptdExtensionConfig::default()),
        );
        let session = SessionContext::new_with_config(cfg);
        session
            .register_parquet(
                "multi_sales",
                multi_dir.to_str().unwrap(),
                ParquetReadOptions::default(),
            )
            .await
            .unwrap();
        session
            .register_parquet(
                "single_sales",
                single_file.to_str().unwrap(),
                ParquetReadOptions::default(),
            )
            .await
            .unwrap();

        // 3. In-memory table `mem_sales` with its own schema Arc.
        let mem_schema = Arc::new(Schema::new(vec![Field::new(
            "amount",
            DataType::Int64,
            false,
        )]));
        let mem_batch = RecordBatch::try_new(
            mem_schema.clone(),
            vec![Arc::new(Int64Array::from(vec![100, 200, 300]))],
        )
        .unwrap();
        let mem_table = MemTable::try_new(mem_schema, vec![vec![mem_batch]]).unwrap();
        session
            .register_table("mem_sales", Arc::new(mem_table))
            .unwrap();

        let resolver = TableNameResolver::from_session(&session).await;
        let runner = crate::runner::OptdRunner::new(session);

        for (tbl, expected_rows) in [
            ("multi_sales", 5.0),
            ("single_sales", 2.0),
            ("mem_sales", 3.0),
        ] {
            let exec = runner
                .plan_and_execute_sql(&format!("SELECT amount FROM {tbl}"))
                .await
                .unwrap();
            let raw = collect_raw_query_telemetry_with_resolver(
                &exec.physical_plan,
                exec.row_count,
                Some(&resolver),
            );
            assert!(
                raw.subtrees
                    .iter()
                    .any(|s| s.tables == vec![tbl.to_string()]
                        && (s.actual_rows - expected_rows).abs() < 1e-6),
                "expected {tbl} with {expected_rows} rows, got: {:?}",
                raw.subtrees
            );
            assert!(
                raw.subtrees
                    .iter()
                    .all(|s| !s.tables.iter().any(|t| t == "part-0")),
                "must never record file stem `part-0` for {tbl}: {:?}",
                raw.subtrees
            );
        }

        // 4. Without resolver, scan is skipped and unresolved_table_scans() increments.
        let before = unresolved_table_scans();
        let exec = runner
            .plan_and_execute_sql("SELECT amount FROM single_sales")
            .await
            .unwrap();
        let raw_unresolved = collect_raw_query_telemetry(&exec.physical_plan, exec.row_count);
        assert!(raw_unresolved.subtrees.is_empty());
        assert!(unresolved_table_scans() > before);
    }

    #[test]
    fn test_online_trainer_reservoir_history_is_bounded() {
        let _guard = lce_test_lock().blocking_lock();
        let capacity = 10usize;
        let interval = 10usize;
        let mut trainer = OnlineLceTrainer::new(
            LceModelKind::MscnSampleBm,
            vec!["items".to_string()],
            Arc::new(SampleContext::default()),
            HashMap::new(),
            capacity,
            interval,
        );
        trainer.hidden_size = 16;
        trainer.num_layers = 1;

        let mut retrained_count = 0usize;
        for i in 0..(capacity * 3) {
            let raw = RawQueryTelemetry {
                subtrees: vec![SubtreeTelemetry {
                    tables: vec!["items".to_string()],
                    joins: vec![],
                    predicates: vec![Predicate {
                        column: "items.k".to_string(),
                        operator: "=".to_string(),
                        value: PredicateValue::Int(i as i64),
                    }],
                    actual_rows: (i + 1) as f64,
                }],
                plan_has_limit: false,
            };
            let res = trainer
                .ingest_raw_telemetry(&format!("q{i}"), raw, 1, 0.001, 4)
                .unwrap();
            assert!(
                trainer.raw_reservoir.len() <= capacity,
                "reservoir exceeded capacity {capacity}: {}",
                trainer.raw_reservoir.len()
            );
            if res.is_some() {
                retrained_count += 1;
            }
        }
        assert_eq!(trainer.raw_reservoir.len(), capacity);
        assert_eq!(retrained_count, 3);
        optd_core::lce::lce_global_state().set_estimator(None);
        optd_core::lce::set_use_lce(false);
    }

    #[test]
    fn test_online_trainer_preserves_column_digits_in_joins_and_predicates() {
        let _guard = lce_test_lock().blocking_lock();
        let raw = RawQueryTelemetry {
            subtrees: vec![
                SubtreeTelemetry {
                    tables: vec!["t".to_string(), "u".to_string()],
                    joins: vec!["t.k1 = u.k1".to_string()],
                    predicates: vec![Predicate {
                        column: "t.k1".to_string(),
                        operator: "=".to_string(),
                        value: PredicateValue::Int(10),
                    }],
                    actual_rows: 5.0,
                },
                SubtreeTelemetry {
                    tables: vec!["t".to_string(), "u".to_string()],
                    joins: vec!["t.k1 = u.k2".to_string()],
                    predicates: vec![Predicate {
                        column: "u.k2".to_string(),
                        operator: "=".to_string(),
                        value: PredicateValue::Int(20),
                    }],
                    actual_rows: 8.0,
                },
            ],
            plan_has_limit: false,
        };
        let trainer = OnlineLceTrainer::new(
            LceModelKind::MscnSampleBm,
            vec!["t".to_string(), "u".to_string()],
            Arc::new(SampleContext::default()),
            HashMap::new(),
            100,
            10,
        );
        let feat = trainer.build_featurizer_from_telemetry(&[("q1", &raw)]);
        assert!(feat.joins.contains("t.k1,u.k1"), "joins: {:?}", feat.joins);
        assert!(feat.joins.contains("t.k1,u.k2"), "joins: {:?}", feat.joins);
        assert!(feat.column_stats.contains_key("t.k1"));
        assert!(feat.column_stats.contains_key("u.k2"));

        let fd1 = feat.get_features_from_json(
            None,
            &["t".into(), "u".into()],
            &[],
            &["t.k1 = u.k1".into()],
        );
        let fd2 = feat.get_features_from_json(
            None,
            &["t".into(), "u".into()],
            &[],
            &["t.k1 = u.k2".into()],
        );
        assert_eq!(fd1.unseen_joins, 0);
        assert_eq!(fd2.unseen_joins, 0);
        assert_ne!(fd1.join, fd2.join);
    }

    #[tokio::test]
    async fn test_table_name_resolver_handles_shared_memtable_schema_and_non_public_schema() {
        use datafusion::arrow::array::Int64Array;
        use datafusion::arrow::datatypes::{DataType, Field, Schema};
        use datafusion::arrow::record_batch::RecordBatch;
        use datafusion::catalog::MemorySchemaProvider;
        use datafusion::datasource::MemTable;
        use datafusion::prelude::SessionConfig;
        use datafusion_catalog::SchemaProvider;

        let cfg = disable_dynamic_filters(
            SessionConfig::new()
                .with_information_schema(true)
                .with_option_extension(crate::config::OptdExtensionConfig::default()),
        );
        let session = SessionContext::new_with_config(cfg);

        // Two MemTables sharing the exact same Arc<Schema>.
        let shared_schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
        let batch_a = RecordBatch::try_new(
            Arc::clone(&shared_schema),
            vec![Arc::new(Int64Array::from(vec![1, 2]))],
        )
        .unwrap();
        let batch_b = RecordBatch::try_new(
            Arc::clone(&shared_schema),
            vec![Arc::new(Int64Array::from(vec![10, 20, 30]))],
        )
        .unwrap();
        session
            .register_table(
                "mem_a",
                Arc::new(
                    MemTable::try_new(Arc::clone(&shared_schema), vec![vec![batch_a]]).unwrap(),
                ),
            )
            .unwrap();
        session
            .register_table(
                "mem_b",
                Arc::new(
                    MemTable::try_new(Arc::clone(&shared_schema), vec![vec![batch_b]]).unwrap(),
                ),
            )
            .unwrap();

        // Table in a non-`public` schema.
        let analytics = Arc::new(MemorySchemaProvider::new());
        let batch_s = RecordBatch::try_new(
            Arc::clone(&shared_schema),
            vec![Arc::new(Int64Array::from(vec![100, 200, 300, 400]))],
        )
        .unwrap();
        analytics
            .register_table(
                "events".to_string(),
                Arc::new(
                    MemTable::try_new(Arc::clone(&shared_schema), vec![vec![batch_s]]).unwrap(),
                ),
            )
            .unwrap();
        session
            .catalog("datafusion")
            .unwrap()
            .register_schema("analytics", analytics)
            .unwrap();

        let resolver = TableNameResolver::from_session(&session).await;
        let runner = crate::runner::OptdRunner::new(session);
        for (sql, expected_tbl, expected_rows) in [
            ("SELECT id FROM mem_a", "mem_a", 2.0),
            ("SELECT id FROM mem_b", "mem_b", 3.0),
            ("SELECT id FROM analytics.events", "analytics.events", 4.0),
        ] {
            let exec = runner.plan_and_execute_sql(sql).await.unwrap();
            let raw = collect_raw_query_telemetry_with_resolver(
                &exec.physical_plan,
                exec.row_count,
                Some(&resolver),
            );
            assert!(
                raw.subtrees
                    .iter()
                    .any(|s| s.tables == vec![expected_tbl.to_string()]
                        && (s.actual_rows - expected_rows).abs() < 1e-6),
                "expected {expected_tbl} with {expected_rows} rows for `{sql}`, got {:?}",
                raw.subtrees
            );
        }
    }

    #[tokio::test]
    async fn test_nested_loop_join_empty_build_side_suppresses_probe_label() {
        use datafusion::arrow::array::Int64Array;
        use datafusion::arrow::datatypes::{DataType, Field, Schema};
        use datafusion::arrow::record_batch::RecordBatch;
        use datafusion::datasource::MemTable;
        use datafusion::physical_plan::collect;
        use datafusion::prelude::SessionConfig;

        let cfg = disable_dynamic_filters(
            SessionConfig::new()
                .with_information_schema(true)
                .with_option_extension(crate::config::OptdExtensionConfig::default()),
        );
        let session = SessionContext::new_with_config(cfg);

        let ls = Arc::new(Schema::new(vec![Field::new("a", DataType::Int64, false)]));
        let rs = Arc::new(Schema::new(vec![Field::new("b", DataType::Int64, false)]));
        session
            .register_table(
                "lhs_empty",
                Arc::new(
                    MemTable::try_new(ls.clone(), vec![vec![RecordBatch::new_empty(ls)]]).unwrap(),
                ),
            )
            .unwrap();
        session
            .register_table(
                "rhs_nonempty",
                Arc::new(
                    MemTable::try_new(
                        rs.clone(),
                        vec![vec![
                            RecordBatch::try_new(
                                rs,
                                vec![Arc::new(Int64Array::from(vec![1, 2, 3]))],
                            )
                            .unwrap(),
                        ]],
                    )
                    .unwrap(),
                ),
            )
            .unwrap();

        let df = session
            .sql("SELECT lhs_empty.a, rhs_nonempty.b FROM lhs_empty JOIN rhs_nonempty ON lhs_empty.a < rhs_nonempty.b")
            .await
            .unwrap();
        let plan = df.create_physical_plan().await.unwrap();
        let batches = collect(Arc::clone(&plan), session.task_ctx())
            .await
            .unwrap();
        let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(total_rows, 0);

        let resolver = TableNameResolver::from_session(&session).await;
        let raw = collect_raw_query_telemetry_with_resolver(&plan, total_rows, Some(&resolver));
        assert!(
            raw.subtrees
                .iter()
                .all(|s| s.tables != vec!["rhs_nonempty".to_string()]),
            "unread probe side under empty NLJ build side must not be recorded: {:?}",
            raw.subtrees
        );
    }

    fn test_session(physical_planning: bool) -> SessionContext {
        use datafusion::prelude::SessionConfig;
        let cfg = disable_dynamic_filters(
            SessionConfig::new()
                .with_information_schema(true)
                .with_option_extension(crate::config::OptdExtensionConfig {
                    physical_planning,
                    ..Default::default()
                }),
        );
        SessionContext::new_with_config(cfg)
    }

    fn register_mem_table(
        session: &SessionContext,
        name: &str,
        fields: Vec<datafusion::arrow::datatypes::Field>,
        cols: Vec<Arc<dyn Array>>,
    ) {
        use datafusion::arrow::datatypes::Schema;
        use datafusion::arrow::record_batch::RecordBatch;
        use datafusion::datasource::MemTable;
        let schema = Arc::new(Schema::new(fields));
        let batch = RecordBatch::try_new(schema.clone(), cols).unwrap();
        session
            .register_table(
                name,
                Arc::new(MemTable::try_new(schema, vec![vec![batch]]).unwrap()),
            )
            .unwrap();
    }

    fn tiny_sample_context(names: &[&str]) -> Arc<SampleContext> {
        let mut ctx = SampleContext::default();
        let cols = HashMap::from([(
            "id".to_string(),
            vec![Some("1".to_string()), Some("2".to_string())],
        )]);
        let ids = HashMap::from([("id".to_string(), vec![Some(1), Some(2)])]);
        for &name in names {
            ctx.samples.insert(
                name.to_string(),
                TableSample {
                    name: name.to_string(),
                    num_rows: 2,
                    columns: cols.clone(),
                    id_columns: ids.clone(),
                },
            );
        }
        Arc::new(ctx)
    }

    #[tokio::test]
    async fn test_date32_signature_parity_and_sample_selectivity() {
        use datafusion::arrow::array::Date32Array;
        use datafusion::arrow::datatypes::{DataType, Field};

        let session = test_session(true);
        // 1995-03-15 == 9204 days since UNIX epoch.
        let cutoff = optd_core::lce::parse_iso_date_to_days("1995-03-15").unwrap();
        assert_eq!(cutoff, 9204);
        let dates: Vec<i32> = (0..100).map(|i| cutoff - 50 + i).collect();
        register_mem_table(
            &session,
            "orders",
            vec![Field::new("o_orderdate", DataType::Date32, false)],
            vec![Arc::new(Date32Array::from(dates))],
        );

        let meta = populate_sample_context_from_session(&session, &["orders".to_string()], 100)
            .await
            .unwrap();
        let stat = meta.column_stats.get("orders.o_orderdate").unwrap();
        assert!(stat.continuous, "Date32 column stat should be continuous");
        assert!((stat.min_value - (cutoff - 50) as f64).abs() < 1e-6);

        let sql = "SELECT o_orderdate FROM orders WHERE o_orderdate < CAST('1995-03-15' AS DATE)";
        let resolver = TableNameResolver::from_session(&session).await;
        let runner = crate::runner::OptdRunner::new(session);
        let exec = runner.plan_and_execute_sql(sql).await.unwrap();
        let raw = collect_raw_query_telemetry_with_resolver(
            &exec.physical_plan,
            exec.row_count,
            Some(&resolver),
        );
        let sub = raw
            .subtrees
            .iter()
            .find(|s| !s.predicates.is_empty())
            .expect("expected filtered orders subtree");
        let telem_sig = lce::canonical_subplan_signature(&sub.tables, &sub.joins, &sub.predicates);

        let sel = exec.planned_query.query.root().expect("query root");
        let features = optd_core::lce::LceFeatureExtractor::extract(sel, &exec.planned_query.query);
        let (planner_sig, _) = optd_core::lce::canonical_resolved_signature(
            &features.tables,
            &features.joins,
            &features.predicates,
        );
        assert_eq!(planner_sig, telem_sig);

        let selectivity = meta
            .sample_context
            .samples
            .get("orders")
            .unwrap()
            .full_sample_selectivity(&sub.predicates);
        assert!(
            (selectivity - 0.5).abs() < 0.05,
            "expected ~0.50 date selectivity, got {selectivity}"
        );
    }

    #[tokio::test]
    async fn test_null_join_keys_suppress_false_zero_probe_label() {
        use datafusion::arrow::array::Int64Array;
        use datafusion::arrow::datatypes::{DataType, Field};

        let session = test_session(true);
        let dim_a: Vec<i64> = (0..100).collect();
        let dim_id: Vec<Option<i64>> = (0..100)
            .map(|a| if a == 7 { None } else { Some(a) })
            .collect();
        register_mem_table(
            &session,
            "dim",
            vec![
                Field::new("a", DataType::Int64, false),
                Field::new("id", DataType::Int64, true),
            ],
            vec![
                Arc::new(Int64Array::from(dim_a)),
                Arc::new(Int64Array::from(dim_id)),
            ],
        );
        register_mem_table(
            &session,
            "fact",
            vec![
                Field::new("dim_id", DataType::Int64, false),
                Field::new("b", DataType::Int64, false),
            ],
            vec![
                Arc::new(Int64Array::from(
                    (0..10_000).map(|i| i % 100).collect::<Vec<i64>>(),
                )),
                Arc::new(Int64Array::from(
                    (0..10_000).map(|i| i % 10).collect::<Vec<i64>>(),
                )),
            ],
        );

        let sql = "SELECT fact.b FROM dim JOIN fact ON dim.id = fact.dim_id WHERE dim.a = 7 AND fact.b > 4";
        let resolver = TableNameResolver::from_session(&session).await;
        let exec = crate::runner::OptdRunner::new(session)
            .plan_and_execute_sql(sql)
            .await
            .unwrap();
        assert_eq!(exec.row_count, 0);

        let raw = collect_raw_query_telemetry_with_resolver(
            &exec.physical_plan,
            exec.row_count,
            Some(&resolver),
        );
        assert!(
            raw.subtrees
                .iter()
                .all(|s| !(s.tables == vec!["fact".to_string()] && s.actual_rows == 0.0)),
            "probe-side fact scan with b > 4 must NOT be labelled 0 rows when build keys are all NULL: {:?}",
            raw.subtrees
        );
    }

    #[tokio::test]
    async fn test_union_all_and_sort_merge_join_and_lossy_cast_are_unsupported() {
        use datafusion::arrow::array::{Float64Array, Int64Array};
        use datafusion::arrow::datatypes::{DataType, Field};
        use datafusion::arrow::record_batch::RecordBatch;
        use datafusion::physical_plan::collect;

        let session = test_session(true);
        let prices: Vec<f64> = (0..10).map(|i| 3.0 + i as f64 * 0.1).collect();
        register_mem_table(
            &session,
            "items",
            vec![Field::new("price", DataType::Float64, false)],
            vec![Arc::new(Float64Array::from(prices))],
        );
        let k_vals: Arc<dyn Array> = Arc::new(Int64Array::from(vec![1, 2, 3]));
        register_mem_table(
            &session,
            "t_a",
            vec![Field::new("k", DataType::Int64, false)],
            vec![Arc::clone(&k_vals)],
        );
        register_mem_table(
            &session,
            "t_b",
            vec![Field::new("k", DataType::Int64, false)],
            vec![k_vals],
        );

        let resolver = TableNameResolver::from_session(&session).await;

        let plan = session
            .sql("SELECT k FROM t_a UNION ALL SELECT k FROM t_b")
            .await
            .unwrap()
            .create_physical_plan()
            .await
            .unwrap();
        let rows: usize = collect(Arc::clone(&plan), session.task_ctx())
            .await
            .unwrap()
            .iter()
            .map(RecordBatch::num_rows)
            .sum();
        assert_eq!(rows, 6);
        let raw_union = collect_raw_query_telemetry_with_resolver(&plan, rows, Some(&resolver));
        assert!(raw_union.subtrees.iter().all(|s| s.actual_rows < 6.0));

        let plan = session
            .sql("SELECT price FROM items WHERE CAST(price AS INT) = 3")
            .await
            .unwrap()
            .create_physical_plan()
            .await
            .unwrap();
        let rows: usize = collect(Arc::clone(&plan), session.task_ctx())
            .await
            .unwrap()
            .iter()
            .map(RecordBatch::num_rows)
            .sum();
        assert_eq!(rows, 10);
        let raw_cast = collect_raw_query_telemetry_with_resolver(&plan, rows, Some(&resolver));
        assert!(raw_cast.subtrees.iter().all(|s| s.predicates.is_empty()));
    }

    #[tokio::test]
    async fn test_same_table_name_in_different_schemas_stay_distinct() {
        use datafusion::arrow::array::Int64Array;
        use datafusion::arrow::datatypes::{DataType, Field};

        let session = test_session(true);
        session.sql("CREATE SCHEMA s2").await.unwrap();
        register_mem_table(
            &session,
            "public.items",
            vec![Field::new("id", DataType::Int64, false)],
            vec![Arc::new(Int64Array::from(vec![1, 2]))],
        );
        register_mem_table(
            &session,
            "s2.items",
            vec![Field::new("id", DataType::Int64, false)],
            vec![Arc::new(Int64Array::from(vec![1, 2, 3, 4, 5]))],
        );

        let resolver = TableNameResolver::from_session(&session).await;
        let runner = crate::runner::OptdRunner::new(session);

        for (sql, expected_tbl, expected_rows) in [
            ("SELECT id FROM public.items", "items", 2.0),
            ("SELECT id FROM s2.items", "s2.items", 5.0),
        ] {
            let exec = runner.plan_and_execute_sql(sql).await.unwrap();
            let raw = collect_raw_query_telemetry_with_resolver(
                &exec.physical_plan,
                exec.row_count,
                Some(&resolver),
            );
            assert!(raw.subtrees.iter().any(|s| {
                s.tables == vec![expected_tbl.to_string()] && s.actual_rows == expected_rows
            }));
        }
    }

    #[test]
    fn test_online_retraining_seeds_reservoir_and_defaults_fallback_unseen_on() {
        let mut trainer = OnlineLceTrainer::new(
            LceModelKind::MscnSampleBm,
            vec!["big".to_string(), "small".to_string()],
            tiny_sample_context(&["big", "small"]),
            HashMap::new(),
            DEFAULT_RESERVOIR_CAPACITY,
            2,
        );
        assert!(!trainer.continue_from_weights);

        let make_raw = |tbl: &str, actual_rows: f64| RawQueryTelemetry {
            subtrees: vec![SubtreeTelemetry {
                tables: vec![tbl.to_string()],
                joins: vec![],
                predicates: vec![],
                actual_rows,
            }],
            plan_has_limit: false,
        };
        let big_raw = make_raw("big", 1_000_000.0);
        let init_data: Vec<(&str, &RawQueryTelemetry)> =
            (0..10).map(|_| ("q_big", &big_raw)).collect();
        trainer.train_on_telemetry(&init_data, 5, 0.01, 4).unwrap();
        assert_eq!(trainer.raw_reservoir.len(), 10);
        assert!(trainer.estimator.as_ref().unwrap().fallback_unseen);

        let small_raw = make_raw("small", 10.0);
        assert!(
            trainer
                .ingest_raw_telemetry("s1", small_raw.clone(), 5, 0.01, 4)
                .unwrap()
                .is_none()
        );
        assert!(
            trainer
                .ingest_raw_telemetry("s2", small_raw, 5, 0.01, 4)
                .unwrap()
                .is_some()
        );
        assert_eq!(trainer.raw_reservoir.len(), 12);
        assert!(trainer.raw_reservoir.iter().any(|(_, r)| {
            r.subtrees
                .iter()
                .any(|s| s.tables == vec!["big".to_string()])
        }));
    }

    #[test]
    fn test_online_retrain_cadence_ignores_seeded_initial_queries() {
        let mut trainer = OnlineLceTrainer::new(
            LceModelKind::MscnSampleBm,
            vec!["t".to_string()],
            tiny_sample_context(&["t"]),
            HashMap::new(),
            DEFAULT_RESERVOIR_CAPACITY,
            3,
        );
        let raw = RawQueryTelemetry {
            subtrees: vec![SubtreeTelemetry {
                tables: vec!["t".to_string()],
                joins: vec![],
                predicates: vec![],
                actual_rows: 100.0,
            }],
            plan_has_limit: false,
        };
        let init_data: Vec<(&str, &RawQueryTelemetry)> = (0..5).map(|_| ("init", &raw)).collect();
        trainer.train_on_telemetry(&init_data, 2, 0.01, 4).unwrap();
        assert_eq!(trainer.raw_reservoir.len(), 5);

        assert!(
            trainer
                .ingest_raw_telemetry("o1", raw.clone(), 2, 0.01, 4)
                .unwrap()
                .is_none()
        );
        assert!(
            trainer
                .ingest_raw_telemetry("o2", raw.clone(), 2, 0.01, 4)
                .unwrap()
                .is_none()
        );
        assert!(
            trainer
                .ingest_raw_telemetry("o3", raw, 2, 0.01, 4)
                .unwrap()
                .is_some()
        );
        assert_eq!(trainer.raw_reservoir.len(), 8);
    }

    #[tokio::test]
    async fn test_schema_qualified_filter_and_join_end_to_end() {
        use datafusion::arrow::array::Int64Array;
        use datafusion::arrow::datatypes::{DataType, Field};

        // Use logical conversion because `to_df_physical.rs` currently fails to resolve
        // schema-qualified column qualifiers (e.g. `s2.items.id`) in `WHERE` predicates.
        let session = test_session(false);
        session.sql("CREATE SCHEMA s2").await.unwrap();
        register_mem_table(
            &session,
            "s2.items",
            vec![
                Field::new("id", DataType::Int64, false),
                Field::new("cat_id", DataType::Int64, false),
            ],
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3, 4, 5])),
                Arc::new(Int64Array::from(vec![10, 10, 20, 20, 30])),
            ],
        );
        register_mem_table(
            &session,
            "s2.cats",
            vec![Field::new("id", DataType::Int64, false)],
            vec![Arc::new(Int64Array::from(vec![10, 20]))],
        );

        let tables = vec!["s2.items".to_string(), "s2.cats".to_string()];
        let meta = populate_sample_context_from_session(&session, &tables, 100)
            .await
            .unwrap();
        let resolver = TableNameResolver::from_session(&session).await;
        let runner = crate::runner::OptdRunner::new(session);

        let f_exec = runner
            .plan_and_execute_sql("SELECT i.id FROM s2.items i WHERE i.id > 2")
            .await
            .unwrap();
        let f_raw = collect_raw_query_telemetry_with_resolver(
            &f_exec.physical_plan,
            f_exec.row_count,
            Some(&resolver),
        );
        let f_sub = f_raw
            .subtrees
            .iter()
            .find(|s| !s.predicates.is_empty())
            .expect("expected filtered s2.items subtree");
        assert_eq!(f_sub.tables, vec!["s2.items".to_string()]);
        let sel = meta
            .sample_context
            .samples
            .get("s2.items")
            .unwrap()
            .full_sample_selectivity(&f_sub.predicates);
        assert!((sel - 0.6).abs() < 1e-6);

        let f_feats = optd_core::lce::LceFeatureExtractor::extract(
            f_exec.planned_query.query.root().unwrap(),
            &f_exec.planned_query.query,
        );
        let (planner_sig, _) = optd_core::lce::canonical_resolved_signature(
            &f_feats.tables,
            &f_feats.joins,
            &f_feats.predicates,
        );
        assert_eq!(
            planner_sig,
            lce::canonical_subplan_signature(&f_sub.tables, &f_sub.joins, &f_sub.predicates)
        );

        let j_exec = runner
            .plan_and_execute_sql(
                "SELECT i.id FROM s2.items i JOIN s2.cats c ON i.cat_id = c.id WHERE i.id > 2",
            )
            .await
            .unwrap();
        let j_raw = collect_raw_query_telemetry_with_resolver(
            &j_exec.physical_plan,
            j_exec.row_count,
            Some(&resolver),
        );
        let j_sub = j_raw
            .subtrees
            .iter()
            .find(|s| !s.joins.is_empty())
            .expect("expected join subtree on s2.items and s2.cats");
        let probe = lce::estimator::SubplanQuery {
            query_name: None,
            tables: j_sub.tables.clone(),
            predicates: j_sub.predicates.clone(),
            joins: j_sub.joins.clone(),
        };

        for kind in [LceModelKind::MscnSampleBm, LceModelKind::Jgmp] {
            let mut trainer = OnlineLceTrainer::new(
                kind,
                tables.clone(),
                Arc::clone(&meta.sample_context),
                meta.column_stats.clone(),
                DEFAULT_RESERVOIR_CAPACITY,
                10,
            )
            .with_table_row_counts(meta.table_row_counts.clone())
            .with_table_name_resolver(resolver.clone());
            trainer
                .train_on_telemetry(&[("q_filter", &f_raw), ("q_join", &j_raw)], 3, 0.01, 4)
                .unwrap();
            let est = trainer
                .estimator
                .as_ref()
                .unwrap()
                .estimate_one(&probe)
                .unwrap();
            assert!(est.is_finite() && est >= 1.0, "{kind:?}: bad est {est}");
        }
    }

    #[tokio::test]
    async fn test_online_flow_loss_builds_flow_graph_and_trains_mscn_and_jgmp() {
        let _guard = lce_test_lock().lock().await;
        use datafusion::arrow::array::Int64Array;
        use datafusion::arrow::datatypes::{DataType, Field, Schema};
        use datafusion::arrow::record_batch::RecordBatch;
        use datafusion::parquet::arrow::ArrowWriter;
        use datafusion::prelude::SessionConfig;

        let dir = tempfile::tempdir().unwrap();
        let write_table = |name: &str, cols: Vec<Field>, arrs: Vec<Arc<dyn Array>>| {
            let schema = Arc::new(Schema::new(cols));
            let batch = RecordBatch::try_new(schema.clone(), arrs).unwrap();
            let path = dir.path().join(format!("{name}.parquet"));
            let mut w =
                ArrowWriter::try_new(std::fs::File::create(path).unwrap(), schema, None).unwrap();
            w.write(&batch).unwrap();
            w.close().unwrap();
        };

        write_table(
            "dim_a",
            vec![Field::new("id", DataType::Int64, false)],
            vec![Arc::new(Int64Array::from(vec![1, 2, 3, 4]))],
        );
        write_table(
            "bridge",
            vec![
                Field::new("a_id", DataType::Int64, false),
                Field::new("c_id", DataType::Int64, false),
            ],
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 2, 3])),
                Arc::new(Int64Array::from(vec![10, 10, 20, 30])),
            ],
        );
        write_table(
            "dim_c",
            vec![Field::new("id", DataType::Int64, false)],
            vec![Arc::new(Int64Array::from(vec![10, 20, 30]))],
        );

        let cfg = disable_dynamic_filters(
            SessionConfig::new()
                .with_information_schema(true)
                .with_option_extension(crate::config::OptdExtensionConfig::default()),
        );
        let session = SessionContext::new_with_config(cfg);
        let tables = crate::setup::register_parquet_tables_from_dir(
            &session,
            &["dim_a", "bridge", "dim_c"],
            dir.path(),
        )
        .await
        .unwrap();
        let meta = populate_sample_context_from_session(&session, &tables, 100)
            .await
            .unwrap();
        let resolver = TableNameResolver::from_session(&session).await;
        let runner = crate::runner::OptdRunner::new(session);

        optd_core::lce::lce_global_state().set_estimator(None);
        optd_core::lce::set_use_lce(false);
        let exec = runner
            .plan_and_execute_sql(
                "SELECT bridge.a_id FROM dim_a \
                 JOIN bridge ON dim_a.id = bridge.a_id \
                 JOIN dim_c ON bridge.c_id = dim_c.id",
            )
            .await
            .unwrap();
        let raw = collect_raw_query_telemetry_with_resolver(
            &exec.physical_plan,
            exec.row_count,
            Some(&resolver),
        );

        for kind in [LceModelKind::MscnSampleBm, LceModelKind::Jgmp] {
            let mut trainer = OnlineLceTrainer::new(
                kind,
                tables.clone(),
                Arc::clone(&meta.sample_context),
                meta.column_stats.clone(),
                100,
                10,
            )
            .with_table_row_counts(meta.table_row_counts.clone())
            .with_loss_config(LossType::FlowLoss, FlowCostModel::HashJoin, 1.0, 0.1);
            trainer.hidden_size = 16;
            trainer.num_layers = 1;

            let metrics = trainer
                .train_on_telemetry(&[("q3", &raw)], 2, 0.001, 4)
                .expect("FlowLoss online training should succeed");
            assert!(metrics.q50.is_finite());

            let exp = trainer
                .replay_buffer
                .queries
                .first()
                .expect("experience stored in replay buffer");
            let fg = exp
                .flow_graph
                .as_ref()
                .expect("FlowGraph should be attached for 3-table join");
            assert_eq!(exp.flow_samples.len(), fg.nodes.len());

            let est = trainer.estimator.as_ref().expect("estimator installed");
            let pred = est
                .estimate_one(&lce::estimator::SubplanQuery {
                    query_name: None,
                    tables: vec!["dim_a".into(), "bridge".into(), "dim_c".into()],
                    predicates: vec![],
                    joins: vec![
                        "dim_a.id = bridge.a_id".into(),
                        "bridge.c_id = dim_c.id".into(),
                    ],
                })
                .unwrap();
            assert!(pred.is_finite() && pred >= 1.0);
        }

        optd_core::lce::lce_global_state().set_estimator(None);
        optd_core::lce::set_use_lce(false);
    }

    #[test]
    fn test_online_flow_loss_merges_distinct_qnames_by_canonical_signature() {
        let tables = vec!["a".to_string(), "b".to_string(), "c".to_string()];
        let sub = |tbls: &[&str], joins: &[&str], actual_rows: f64| SubtreeTelemetry {
            tables: tbls.iter().map(|s| (*s).to_string()).collect(),
            joins: joins.iter().map(|s| (*s).to_string()).collect(),
            predicates: vec![],
            actual_rows,
        };
        let q1 = RawQueryTelemetry {
            subtrees: vec![
                sub(&["a"], &[], 100.0),
                sub(&["b"], &[], 200.0),
                sub(&["c"], &[], 150.0),
                sub(&["a", "b"], &["a.id = b.a_id"], 250.0),
                sub(&["a", "b", "c"], &["a.id = b.a_id", "b.c_id = c.id"], 400.0),
            ],
            plan_has_limit: false,
        };
        let q2 = RawQueryTelemetry {
            subtrees: vec![
                sub(&["a"], &[], 100.0),
                sub(&["b"], &[], 200.0),
                sub(&["c"], &[], 150.0),
                sub(&["b", "c"], &["b.c_id = c.id"], 180.0),
                sub(&["a", "b", "c"], &["a.id = b.a_id", "b.c_id = c.id"], 400.0),
            ],
            plan_has_limit: false,
        };

        let mut trainer = OnlineLceTrainer::new(
            LceModelKind::MscnSampleBm,
            tables,
            tiny_sample_context(&["a", "b", "c"]),
            HashMap::new(),
            DEFAULT_RESERVOIR_CAPACITY,
            10,
        )
        .with_loss_config(LossType::FlowLoss, FlowCostModel::HashJoin, 1.0, 0.1);
        trainer.hidden_size = 16;
        trainer.num_layers = 1;

        trainer
            .train_on_telemetry(&[("cli_q1", &q1), ("cli_q2", &q2)], 1, 0.001, 4)
            .expect("merged FlowLoss training should succeed");
        assert_eq!(trainer.replay_buffer.queries.len(), 1);
        let fg = trainer.replay_buffer.queries[0]
            .flow_graph
            .as_ref()
            .expect("merged FlowGraph attached");
        assert!(
            fg.nodes
                .contains(&SubplanKey::new(vec!["a".into(), "b".into()]))
        );
        assert!(
            fg.nodes
                .contains(&SubplanKey::new(vec!["b".into(), "c".into()]))
        );
    }
}
