# Learned Cardinality Estimation (LCE)

## Summary

The learned cardinality estimation (LCE) subsystem provides neural cardinality estimators
(**MSCN** with sample bitmaps and **JGMP**) as an optional alternative to
[`CardinalityEstimationV1`](cardinality_estimation_v1.md). It is implemented in pure Rust
using `candle-core` / `candle-nn` (no Python runtime or external database required for local
training or inference).

- `optd-core`: feature `lce` is **optional** (off by default, keeping standalone core builds
  lightweight and Miri-compatible).
- `optd-datafusion`: feature `lce` is **optional** (off by default). Enable it with
  `--features lce` (which also enables `optd-core/lce`). Disable at runtime with
  `set_use_lce(false)` / `OPTD_USE_LCE=0`.

## Crate and Module Layout

- `lce/`: Standalone workspace crate implementing featurization, neural models, losses,
  checkpoint serialization, replay buffer, and startup path configuration:
  - `lce/src/model.rs`: SetConv / MSCN architecture (`MscnModel`, `AnyModel`, `ModelConfig`)
    with Robust-MSCN query feature masking (`query_mask_p`).
  - `lce/src/featurizer.rs`: MSCN table/predicate/join featurizer, operator normalization
    (`normalize_cmp_op`), directional continuous range encoding, target normalization, and
    pure constructor `Featurizer::new_with_sample_context`.
  - `lce/src/jgmp_model.rs`: Join Graph Message Passing GNN (`JgmpModel`,
    `MultiHeadAttentionConv`) with batched per-table sample projection
    (`project_table_samples`).
  - `lce/src/jgmp_featurizer.rs`: Join-graph builder (`JgmpFeaturizer::new_empty` for pure
    schema-driven construction), Farahat greedy unsupervised sample feature selection
    (`fit_feature_selected_samples`), exact base-table row counts (`table_row_counts`), and
    dynamic PK/FK constraint registration.
  - `lce/src/jgmp_training.rs`: JGMP MSE / FlowLoss training and self-supervised
    monotonicity relaxation (`relax_graph_for_monotonicity`, `compute_relation_loss`).
  - `lce/src/flow_loss.rs`: Plan-cost-aware FlowLoss surrogate and gradient evaluation.
  - `lce/src/estimator/`: Public `CardinalityEstimator` API (`train`, `load`, `save`,
    `estimate`, `estimate_one`, `estimate_batch`, `fine_tune_from_replay`), `BitmapType`,
    canonical subplan caching (`canonical_cache_key`), and cold-start schema constructors.
  - `lce/src/interface.rs`: `LearnedEstimator` trait implemented by `CardinalityEstimator`.
  - `lce/src/sample_evaluator.rs`: In-memory table sample representation (`SampleContext`,
    `TableSample`) supporting headered CSV samples for arbitrary schemas alongside built-in
    headerless JOB/TPC-H schemas.
  - `lce/src/replay_buffer.rs`: Algorithm R reservoir replay buffer (`ReservoirReplayBuffer`).
  - `lce/src/paths.rs`: Startup-configurable relative filesystem paths (`LcePaths`).
- `optd/core/src/lce.rs` (gated by Cargo feature `lce`):
  - `LceCardinalityEstimation` (`CachedAnalysis` and `DisplayableOperatorAnalysis`),
    `LceFeatureExtractor`, `LceFeatures`, `LceGlobalState`, `lce_global_state()`, `LceStats`,
    and `extract_catalog_key_constraints` (supporting bare, `schema.table`, and
    `catalog.schema.table` names).
  - Context-local estimator attachment on `AnalysisContext::with_lce_estimator` and
    `PlannedQuery::with_lce_estimator`, plus a lock-friendly `RwLock<Option<Arc<CardinalityEstimator>>>`
    global fallback.
  - Wired into `optd/core/src/cost.rs` (`cardinality_profile`),
    `optd/core/src/physical/plan_cost.rs` (`estimate_profile`), and
    `QueryContext::optimizer_visualizer_pass`.
- `optd/connectors/datafusion/src/telemetry.rs` (gated by Cargo feature `lce`):
  - Local DataFusion 56 physical-plan telemetry extraction (`collect_raw_query_telemetry`),
    Algorithm R streaming reservoir sampling (`populate_sample_context_from_session` via
    `session.table(...)`), and `OnlineLceTrainer`.
  - Schema-safe alias registration (`register_standard_aliases_for_tables`), registering
    active schema tables first and adding benchmark shorthand aliases only when their target
    table exists in the active schema.
- `optd/connectors/datafusion/src/lce_benchmark.rs` (gated by Cargo feature `lce`):
  - Tested benchmark harness library (`LceBenchmarkConfig`, `run_lce_benchmark`,
    `print_summary`, `write_report` writing `<output_dir>/report.json`), sharing
    `setup::register_parquet_tables_from_dir`.
- `optd/connectors/datafusion/src/bin/lce-benchmark.rs`: Thin CLI wrapper over
  `optd_datafusion::lce_benchmark` comparing `v1_default`, `v1_sketches`, `mscn_sample_bm`,
  and `jgmp` using grouped/interleaved K-fold cross-validation or offline QueryRep training
  (with optional `--output <DIR>` JSON export), plus `--train-and-save <PATH>` to train on a
  full dataset and persist self-describing checkpoints reloadable via
  `CardinalityEstimator::load_checkpoint` or `OPTD_LCE_MODEL_PATH`.
- `optd/connectors/datafusion/src/bin/optd-cli.rs` and
  `optd/connectors/datafusion/src/cardinality_regression.rs`: Use `LceCardinalityEstimation`
  in `explain_steps` and cardinality-regression measurements when feature `lce` is compiled
  and active.

## Model Architectures

### MSCN (`mscn_sample_bm`)

Multi-Set Convolutional Network with three pooled set branches (`table`, `predicate`, `join`)
followed by a final MLP:

- **Table features:** One-hot table identity concatenated with a 16-bit strided in-memory
  sample bitmap evaluated against the table's local predicates.
- **Predicate features:** Canonical comparison operator one-hot (`normalize_cmp_op` maps
  `=`, `<`, `<=`, `>`, `>=`, `!=`, `<>`, `~~`, etc. to `eq`, `lt`, `lte`, `gt`, `gte`,
  `neq`, `like`, ...), column one-hot, and value encoding:
  - Continuous columns encode directional range intervals (`>`, `>=` -> `[v, max]`;
    `<`, `<=` -> `[min, v]`; `=` -> `[v, v]`) normalized against column min/max bounds.
  - Discrete and `LIKE` predicates use deterministic hashed buckets.
  - Identifier classification uses token-aware matching (`utils::is_id_like_column`: exact
    `id` or suffixes `_id` / `key`) so numeric columns such as `width`, `paid`, `bid`, or
    `valid` remain continuous.
- **Join features:** Canonicalized equijoin one-hot vectors (or optional join bitmaps).
- **Regularization & stability:** Robust-MSCN feature masking (`query_mask_p`, default `0.20`
  in `OnlineLceTrainer`), per-epoch stochastic shuffling, and finite/clamped target
  normalization (`YNormalization::Log`).

### JGMP (`jgmp`)

Join Graph Message Passing GNN operating directly on explicit query join graphs:

- **Graph nodes:** One node per table instance, carrying:
  - `table_id`,
  - a 16-bit sample bitmap (with optional Farahat greedy feature selection over observed
    training predicates via `fit_feature_selected_samples`), projected through per-table
    linear layers batched by `table_id` (`project_table_samples`),
  - single-table `log_cardinality` computed from `table_rows(table)` multiplied by full
    sample selectivity (built-in TPC-H fallback counts match the pinned SF 0.1 fixture).
- **Graph edges:** Bidirectional directed edges (`direction = 1.0` for `FK -> PK`, `0.0` for
  `PK -> FK`). `FK-FK` equijoins sharing a target primary key are canonicalized through an
  existing or virtual PK node (`__virtual_<pk_table>`).
- **Schema-general PK/FK metadata:** `JgmpFeaturizer` stores JSON-serializable
  `primary_keys` and `foreign_keys` (`register_primary_key`, `register_foreign_key`),
  taking precedence over built-in JOB/TPC-H fallbacks. Callers can feed `optd-core` catalog
  `TableConstraints` directly via `extract_catalog_key_constraints` or
  `OnlineLceTrainer::with_catalog_constraints`.
- **Disconnected components:** `JgmpGraph::connected_components` splits Cartesian products
  into connected components and multiplies their predicted cardinalities.
- **Self-supervised monotonicity:** During training, `relax_graph_for_monotonicity` relaxes
  local predicates (restoring unfiltered bitmaps and `featurizer.table_rows(tbl).ln()`) or
  drops a leaf PK node and penalizes `relu(pred_lesser - pred_greater)^2` weighted by
  `selfsupervised_factor` (default `1.0`).

## Optimizer Integration (`optd-core`)

`LceCardinalityEstimation` implements `CachedAnalysis` over `OperatorAnalysisState<Arc<CardinalityProfile>>`:

1. **Activation gate:** `cost::cardinality_profile`, `plan_cost::estimate_profile`, and
   `cardinality_regression` check `is_lce_active_for(analyses)` (relaxed atomics plus the
   optional context-local estimator slot). When disabled and no estimator is attached, costing
   goes directly to `CardinalityEstimationV1` with zero lock overhead.
2. **Estimator resolution:** `LceCardinalityEstimation::compute` checks
   `analyses.lce_estimator()` first (carried across `OptimizerContext::into_planned_query`
   and `PlannedQuery::analyze()`), then falls back to `lce_global_state().estimator()`, which
   clones an `Arc<CardinalityEstimator>` under a read lock so inference executes unlocked.
3. **SPJ inner-join scope & passthrough:** `Aggregation`, `Limit`, `ConstScan`,
   `TableFunction`, non-inner `Join` (`LeftOuter`, `RightOuter`, `FullOuter`, `LeftSemi`,
   `LeftAnti`, `Single`, `LeftMark`), and any wrapper operator above them
   (`Output`, `Sort`, `Projection`, `Rename`, `Gather`, `GatherMerge`, outer joins) set
   `LceFeatures::unsupported = true` and fall through to `CardinalityEstimationV1` (counted
   under `LceStats::passthroughs`).
4. **Feature extraction (`LceFeatureExtractor`):**
   - Walks the operator subtree bottom-up with a lightweight borrowed `AliasResolution<'a>`
     (`Vec<Cow<'a, str>>`, `Vec<(&'a str, u16)>`, `Vec<(Operator, u16)>`).
   - Resolves arbitrary SQL `Rename` aliases directly to base table names and assigns
     underscore-numbered instances (`<table>_2`, `<table>_3`, ...) on self-joins (including
     predicates pushed below `Rename`, unaliased self-joins, and derived-table renames over
     joins).
5. **Canonical prediction cache:** `CardinalityEstimator::estimate` caches predictions by
   `canonical_cache_key(&SubplanQuery)` using borrowed `&str` / `Cow<'_, str>` sorting and a
   single pre-sized key buffer. Caches are invalidated whenever weights, `SampleContext`,
   PK/FK constraints, `table_row_counts`, or experience settings change.
6. **Lightweight output profiles:** When the learned estimator returns a prediction
   (`LceStats::hits`), `LceCardinalityEstimation` returns
   `CardinalityProfile::unknown_for_columns(pred_rows.max(1.0), output_columns)` instead of
   recomputing `CardinalityEstimationV1` column profiles. On error or unseen-feature
   fallback, it increments `LceStats::fallbacks` and falls back to `CardinalityEstimationV1`.

## Training, Loss Functions, and Online Loop

### Loss Functions

Both MSCN (`YNormalization::Log`) and JGMP (`target = actual.max(1.0).ln()`) train in
log-cardinality space with AdamW:

- **Log-MSE (`LossType::Mse`, default):** Minimizes $(\ln \hat{y} - \ln y)^2 = (\ln \text{Q-error})^2$
  via `compute_mse_loss` / `compute_mse_loss_weighted`. Smooth gradients avoid the exponential
  gradient explosion of raw Q-error while strongly penalizing large multiplicative misses.
- **JGMP monotonicity loss:** Adds `OPTD_JGMP_SELFSUPERVISED_FACTOR * loss_relation`
  (default `1.0`).
- **Plan-cost FlowLoss (`LossType::FlowLoss`):** Optional surrogate gradient loss
  (`OPTD_LOSS_TYPE=flow`, `OPTD_FLOW_COST_MODEL=hashjoin|c`, `OPTD_FLOW_WEIGHT`,
  `OPTD_FLOW_MSE_WEIGHT`) supported for QueryRep training and replay queries carrying a
  `FlowGraph`.

### Local DataFusion Online Loop (`telemetry.rs`)

1. **Unbiased reservoir sampling (`populate_sample_context_from_session`):** Streams each
   registered DataFusion table via `session.table(name)` using deterministic Algorithm R
   reservoir sampling (default 1,000 rows), computing exact `table_row_counts`, global
   numeric `column_stats` (`min_value`, `max_value`, `continuous`, distinct count, including
   `Date32` stored as integer day numbers), and `SampleContext` bitmaps. Tables in the default
   catalog/schema stay bare (`orders`); non-default schemas/catalogs use qualified names
   (`s2.items`, `cat.s2.items`) consistently across `TableNameResolver`, `SampleContext`,
   featurizers, and `LceFeatureExtractor` (splitting column qualifiers with `rsplit_once('.')`).
2. **Physical plan telemetry (`collect_raw_query_telemetry`):** Traverses executed DataFusion
   56 physical plans (`DataSourceExec`, `FilterExec`, `HashJoinExec`, `NestedLoopJoinExec`,
   `CrossJoinExec`, `ProjectionExec`), disambiguating self-join children with `<table>_{k}`
   to match `LceFeatureExtractor`, and emitting `(tables, joins, predicates, actual_rows)` for
   SPJ inner-join subtrees while excluding non-inner joins, limit/`fetch` ancestors (subtrees
   under a limit/`fetch` are discarded because their row counts are truncated), join probe sides
   that may not have been fully read (empty build side or missing/`0` probe rows, e.g. all-NULL
   build keys), `HashJoinExec` in `PartitionMode::Partitioned`, lossy/narrowing casts (only
   widening casts and `CAST('YYYY-MM-DD' AS DATE)` -> `Date32` day numbers are stripped), and
   `AggregateExec` / any unrecognized physical operators (default-deny, covering
   `SortMergeJoinExec`, `UnionExec`, and future operators). Valid child subtrees underneath
   `AggregateExec` and non-inner joins are still collected.
3. **Training (`OnlineLceTrainer`):** Maintains a bounded Algorithm R reservoir
   (`raw_reservoir`, capped at `DEFAULT_RESERVOIR_CAPACITY = 1_000` by default), builds a
   cold-start MSCN (`sample_bitmap = true`, `feat_onlyseen_preds = false`,
   `sample_bitmap_num = 16`, `query_mask_p = 0.20`) or JGMP (`jgmp_bitmap_size = 16`, exact
   `table_row_counts`, catalog PK/FK constraints, `UNKNOWN_ID` dropout `p = 0.05`) model from
   `ReservoirReplayBuffer` using pure in-memory featurizer construction, seeds initial training
   telemetry into `raw_reservoir` (tracking online retrain cadence independently via
   `online_queries_ingested`), runs periodic retraining on the bounded reservoir snapshot, and
   installs the trained estimator in `optd_core::lce::lce_global_state()`. Continuing from an
   existing model's weights is opt-in (`with_continue_from_weights(true)`). Loss selection and
   FlowLoss weights are configured via `OnlineLceTrainer::with_loss_config` (or the `OPTD_LOSS_TYPE`
   / `OPTD_FLOW_*` environment variables). By default,
   `OnlineLceTrainer` preserves `fallback_unseen = true` outside `lce-benchmark` (which opts
   out explicitly via `with_fallback_unseen(Some(false))`). JGMP tracks actually trained tables
   and joins (`trained_tables` / `trained_joins`) rather than merely registered vocabulary.
   During benchmark planning, `EstimateRecorder` records only raw `(Operator, f64)` pairs and
   materializes canonical signatures via `materialize_recorded_estimates` after planning timers
   stop.

### Offline QueryRep Training

`CardinalityEstimator::train(EstimatorConfig)` trains MSCN or JGMP directly from directories
of QueryRep `.json` files (e.g., `queries_json/joblight_train`). When `train_dir == val_dir`
and `random_split == true`, Pass 1 scans the directory once and splits samples 80/20 with
zero leakage from external evaluation sets. `EstimatorConfig::extra_tables` allows
pre-registering catalog table names (schema-only) so MSCN's shared sample-bitmap branch can
featurize tables absent from the training JSONs.

Training banners and sample-loading messages are silent unless `log_every > 0` or
`OPTD_LCE_VERBOSE` is set.

### Training and Saving a Full-Dataset Model

Use `optd_datafusion::lce_benchmark::train_and_save_job_model` (or
`train_and_save_dataset_models` / `lce-benchmark --train-and-save <PATH>`) to train on 100%
of the available queries (skipping CV) and save self-describing JSON checkpoints containing
`featurizer_cfg`, `fallback_unseen`, `check_experience`, and the embedded `SampleContext`:

```sh
cargo run --release -p optd-datafusion --features lce --bin lce-benchmark -- \
  --dataset job \
  --epochs 100 \
  --batch-size 32 \
  --lr 0.0005 \
  --strategies mscn_sample_bm,jgmp \
  --train-and-save target/lce-models/job
```

Checkpoints use format version `2` (which reserves ID `0` as `UNKNOWN_ID` in JGMP); older
checkpoints are rejected with a clear version-mismatch error and must be retrained.

Reload saved checkpoints via `CardinalityEstimator::load_checkpoint(path)` or by pointing
`OPTD_LCE_MODEL_PATH` at the saved `.json` file (`BitmapType::None` preserves the saved
`featurizer_cfg` and embedded `SampleContext` without probing CSV directories on disk).

## Interactive Mode (`optd-cli`)

`optd-cli` supports both inference from a saved MSCN/JGMP checkpoint and online learning
directly in the interactive SQL REPL (as well as `-c` and `-f`).

### Inference with a Pre-Trained Checkpoint

Pass `--lce-model <PATH>` (or set `OPTD_LCE_MODEL_PATH=<PATH>`):

```sh
cargo run --release -p optd-datafusion --features lce --bin optd-cli -- \
  --job \
  --lce-model target/lce-models/job/mscn_sample_bm_job.json
```

Equivalent using the environment variable:

```sh
OPTD_LCE_MODEL_PATH=target/lce-models/job/jgmp_job.json \
  cargo run --release -p optd-datafusion --features lce --bin optd-cli -- --job
```

`is_lce_active()` / `is_lce_active_for()` lazily load `OPTD_LCE_MODEL_PATH` once via
`CardinalityEstimator::load_checkpoint` (reporting errors to `stderr` if the file is missing
or invalid). When active, `optd-cli`'s step-by-step `explain_steps` output automatically
displays `LceCardinalityEstimation` `estimated_rows`. Set `OPTD_USE_LCE=0` to disable LCE and
compare against `CardinalityEstimationV1`.

### Online Learning in Interactive Mode

Start `optd-cli` with `--lce-online` to reservoir-sample all registered tables in
`datafusion.public` on startup, collect physical execution telemetry after each query, and
periodically retrain and install the updated model:

```sh
cargo run --release -p optd-datafusion --features lce --bin optd-cli -- \
  --job \
  --lce-online \
  --lce-online-model mscn \
  --lce-retrain-interval 5 \
  --lce-epochs 50 \
  --lce-save-model target/lce-models/interactive_job.json
```

Flags (available when feature `lce` is enabled):

- `--lce-online`: Enable telemetry ingestion and periodic retraining.
- `--lce-online-model <mscn|jgmp>`: Choose the model family (default: `mscn`).
- `--lce-retrain-interval <N>`: Retrain every `N` executed queries (default: `5`).
- `--lce-epochs <N>`: Epochs per retrain cycle (default: `50`).
- `--lce-reservoir-capacity <N>`: Maximum queries retained in the online replay reservoir
  (default: `1000`).
- `--lce-continue-from-model`: Opt in to continuing fine-tuning from loaded `--lce-model`
  weights during `--lce-online` retraining (default: `false`; without this flag, the first
  retrain builds a fresh model from the online reservoir).
- `--lce-save-model <PATH>`: Persist the latest checkpoint after each retrain cycle and on
  exit.

## Startup Configuration and Environment Variables

Startup paths are centralized in `lce/src/paths.rs` (`LcePaths`, `lce_paths()`,
`set_lce_paths(...)`). All defaults are relative paths.

| Environment Variable | Default (Relative) | Purpose |
|---|---|---|
| `OPTD_LCE_SAMPLE_DIRS` | `data/tpch`, `data/imdb_uniform_1k`, `data/imdb` (+ `../`, `../../`) | Path-list (`:` on Unix) of table CSV sample dirs |
| `OPTD_LCE_JOIN_SAMPLE_DIRS` | `data/imdb_correlated` (+ `../`, `../../`) | Path-list of correlated join CSV sample dirs |
| `OPTD_LCE_TRAIN_DIR` | `queries_json/joblight_train` (+ `../`, `../../`) | Default `EstimatorConfig::train_dir` |
| `OPTD_LCE_VAL_DIR` | `queries_json/job` (+ `../`, `../../`) | Default `EstimatorConfig::val_dir` |
| `OPTD_LCE_MODEL_PATH` | *(unset)* | Optional checkpoint loaded on `LceGlobalState::new()` |
| `OPTD_USE_LCE` | `true` | Enable/disable LCE at runtime (`0`/`false` disables) |
| `OPTD_LCE_BENCHMARK_DATA_DIR` | `optd/connectors/datafusion/data/job` (JOB) / `optd/connectors/datafusion/data/tpch/sf-0.1` (TPC-H) | Default Parquet dir for `lce-benchmark` |
| `OPTD_LCE_BENCHMARK_QUERIES` | `optd/connectors/datafusion/tests/slt/{job,tpch}/results` | Default query dir for `lce-benchmark` |
| `OPTD_LOSS_TYPE` | `mse` | `mse` or `flow` (`FlowLoss`) |
| `OPTD_FLOW_COST_MODEL` | `hashjoin` | FlowLoss edge cost model (`hashjoin` or `c`) |
| `OPTD_FLOW_WEIGHT` | `1.0` | Weight on the FlowLoss term |
| `OPTD_FLOW_MSE_WEIGHT` | `0.0` | Auxiliary MSE anchor weight during FlowLoss training |
| `OPTD_FLOW_BATCH_SIZE` | `8` | Number of queries per FlowLoss gradient update |
| `OPTD_JGMP_SELFSUPERVISED_FACTOR` | `1.0` | JGMP monotonicity loss weight |
| `OPTD_LCE_DEVICE` | CUDA if available, else CPU | `cpu` or `cuda` |
| `OPTD_LCE_CACHE` | `true` | Enable/disable `CardinalityEstimator` subplan cache |
| `OPTD_LCE_VERBOSE` | *(unset)* | Emit LCE sample-loading, training, and inference diagnostics |

Use `just setup job` / `just setup tpch` to populate the standard fixture directories under
`optd/connectors/datafusion/data/`.

## Benchmarking and Measured JOB Results

### Commands

5-fold grouped cross-validation on all 113 JOB queries (default CV setup):

```sh
cargo run --release -p optd-datafusion --features lce --bin lce-benchmark -- \
  --dataset job \
  --folds 5 \
  --split grouped \
  --epochs 100 \
  --batch-size 32 \
  --lr 0.0005 \
  --memory-limit-mb 2048 \
  --timeout-secs 60 \
  --repeat 3 \
  --strategies v1_default,v1_light,mscn_sample_bm,jgmp
```

Offline transfer evaluation (train on `joblight_train`, evaluate on all 113 JOB queries,
unseen fallback disabled):

```sh
cargo run --release -p optd-datafusion --features lce --bin lce-benchmark -- \
  --dataset job \
  --train-json-dir queries_json/joblight_train \
  --train-samples 30000 \
  --val-samples 5000 \
  --epochs 50 \
  --batch-size 256 \
  --lr 0.001 \
  --memory-limit-mb 2048 \
  --timeout-secs 60 \
  --repeat 1 \
  --strategies v1_default,v1_light,mscn_sample_bm,jgmp
```

### Summary of JOB Results (113 Queries, 2 GB Memory Pool, 60s Timeout, 1 Repeat)

All strategies below were run after commit `59d6f81` (preserved column digits, pre-training
constraints/samples/row counts for offline training, self-join-preserving
`canonical_resolved_signature`, and recursive `CardinalityEstimationV1` estimate recording)
with dynamic filters disabled for reference label collection, catalog-declared JOB PK/FK
constraints, reserved `UNKNOWN_ID = 0` (checkpoint version `2`), and Q-errors computed
strictly from optimizer-recorded estimates on the shared reference subset of
**1,725 / 1,769 (97.5%)** complete subplans.

#### 5-Fold Grouped CV (`target/lce-benchmark/job-cv/report.json`)

| Strategy | OK/F/T | Train | Opt | Exec | E2E | Common-OK Exec *(107)* | Q50 | Q90 | Q95 | Qmax | Coverage | Hit% | Unseen `(t, j, p)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v1_default` | 107/4/2 | 0.00s | 95.73s | 15.10s | 110.83s | 15.10s | 3.83 | 3,597 | 30,573 | 2.03M | 1,725/1,769 | n/a | `(0, 0, 0)` |
| `v1_light` | 109/4/0 | 0.00s | 79.28s | 15.68s | 94.96s | **14.81s** | 3.75 | 3,946 | 28,715 | 1.13M | 1,725/1,769 | 96.3% | `(0, 0, 0)` |
| `mscn_sample_bm` | **113/0/0** | 104.34s | **68.83s** | 16.30s | **85.13s** | 14.92s | **1.37** | 54.65 | 254.39 | 294.5K | 1,725/1,769 | 100.0% | `(0, 833, 0)` |
| `jgmp` | **113/0/0** | 241.01s | 89.73s | 16.68s | 106.41s | 15.38s | **1.37** | **19.93** | **47.93** | **39.9K** | 1,725/1,769 | 100.0% | `(0, 833, 0)` |

#### Offline Transfer: `joblight_train` (50 ep) -> JOB (`target/lce-benchmark/job-offline/report.json`)

| Strategy | OK/F/T | Train | Opt | Exec | E2E | Common-OK Exec *(109)* | Q50 | Q90 | Q95 | Qmax | Coverage | Hit% | Unseen `(t, j, p)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v1_default` | 109/4/0 | 0.00s | 211.72s | 17.55s | 229.27s | 17.55s | 3.83 | **3,597** | 30,573 | 2.03M | 1,725/1,769 | n/a | `(0, 0, 0)` |
| `v1_light` | 109/4/0 | 0.00s | 80.91s | **16.11s** | 97.03s | **16.11s** | 3.75 | 3,946 | **28,715** | **1.13M** | 1,725/1,769 | 96.3% | `(0, 0, 0)` |
| `mscn_sample_bm` | 112/1/0 | 24.55s | **73.91s** | 18.69s | **92.60s** | 18.11s | 21.07 | 85,831 | 356,398 | 2.74M | 1,725/1,769 | 100.0% | `(0, 840,450, 428,113)` |
| `jgmp` | **113/0/0** | 273.80s | 88.39s | 18.82s | 107.20s | 18.18s | **2.15** | 56,429 | 223,595 | 3.04M | 1,725/1,769 | 100.0% | `(0, 844,339, 0)` |

Observations:

- **Planning time vs. execution time (`v1_light` control):** Almost all of the end-to-end
  speedup over `v1_default` comes from the lightweight `unknown_for_columns` profiles and
  cross-query canonical cache: `v1_light` cuts optimization time from `211.72s` to `80.91s`
  in the offline run (and `95.73s` to `79.28s` in CV, where `v1_default` timed out on `29b`
  and `29c`) while producing the fastest Common-OK execution time (`14.81s` in CV, `16.11s`
  in offline transfer). Both learned models execute more slowly than `v1_light` on the
  Common-OK queries (`14.92s` / `15.38s` in CV; `18.11s` / `18.18s` offline).
- **Plan robustness:** Both `v1_default` and `v1_light` OOM on the same 4 queries (`16b`,
  `16c`, `16d`, `17e`) under the 2 GB pool (and still OOM on those 4 queries under Phase 1's
  4 GB pool). In 5-fold CV, both `mscn_sample_bm` and `jgmp` complete all **113/113** queries
  with zero OOMs and zero timeouts. In offline transfer, `jgmp` completes all **113/113**
  queries and `mscn_sample_bm` completes `112/113` (`16d` OOM).
- **Accuracy (shared 1,725-subplan subset):** In 5-fold grouped CV, both `mscn_sample_bm`
  and `jgmp` tie at `Q50 = 1.37`, while `jgmp` dominates the tail (`Q90 = 19.93`,
  `Q95 = 47.93`, `Qmax = 39.9K`—180×, 638×, and 51× lower than `v1_default`). Notice that
  `100.0%` hit rate reflects `fallback_unseen = false` during evaluation; unseen joins drop
  sharply in CV to `833` of `1,729,055` lookups (`0.05%`, with `0` unseen predicates), vs.
  `~49%` of lookups in offline transfer (`840,450` / `844,339`), where `mscn_sample_bm` also
  sees `428,113` unseen predicate features.
- **Out-of-distribution transfer (`joblight_train -> JOB`):** Fixing QueryRep `[lo, hi]`
  range evaluation in `lce/src/sample_evaluator.rs` cut `joblight_train` validation Q-errors
  dramatically (`mscn_sample_bm` `qmean: 41.89 -> 6.50`, `q95: 20.09 -> 7.40`; `jgmp`
  `val_loss: 3.87 -> 0.65`, `q95: 99.45 -> 4.72`, `qmax: 315.9K -> 3.5K`), improved offline
  `jgmp` `Q50` to **`2.15`** (beating `v1_default` `3.83` and `v1_light` `3.75`) with
  `Qmax = 3.04M` (down from `94.6B`), and improved offline `mscn_sample_bm` across every
  percentile (`Q50 = 21.07`, `Q90 = 85,831`, `Q95 = 356,398`, `Qmax = 2.74M`). Because
  `joblight_train` covers only 6 of JOB's 21 tables (the remaining 15 are pre-registered in
  `extra_tables`, so `unseen_tables = 0`), ~49% of JOB join lookups still hit `UNKNOWN_ID`
  and untrained table projections, keeping out-of-distribution `Q90`/`Q95` worse than V1.
- **Single-repeat note:** These updated tables reflect `--repeat 1` from before Q-error
  signature materialization was moved outside `opt_time` (not the 3-repeat medians), so
  individual strategy timings (especially `v1_default`) and timeouts (`29b`, `29c` in CV)
  carry both single-run variance and live recording overhead. A `--repeat 3` rerun comparing
  planning time over the `common_ok` subset is pending.

## Verification

```sh
cargo fmt --all --check
cargo check -p optd-core --no-default-features --locked
cargo check -p optd-core --no-default-features --features serde --locked
cargo check -p optd-core --no-default-features --features lce --locked
cargo check -p optd-core --all-features --locked
cargo check -p optd-datafusion --no-default-features --all-targets --locked
cargo test -p lce --locked
cargo test -p optd-core --all-features --locked
cargo test -p optd-core --no-default-features --locked
cargo test -p optd-datafusion --features lce --lib lce_benchmark --locked
cargo test -p optd-datafusion --features lce --lib telemetry --locked
cargo test -p optd-datafusion --features lce --lib cardinality_regression --locked
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --all-features --no-deps --locked
cargo clippy --workspace --all-targets --locked -- -D warnings
```

## Known Limitations

- **Single-column PK/FK constraints only:** `extract_catalog_key_constraints` skips composite
  unique/foreign keys because `JgmpFeaturizer` keys relationships by single `(table, column)`
  pairs.
- **Unknown column profiles on inner-join LCE hits:** Inner-join SPJ subplans emit
  `CardinalityProfile::unknown_for_columns` to keep join-enumeration overhead low. Downstream
  operators outside SPJ scope (`Aggregation`, `Limit`, and non-inner joins) lazily reconstruct
  and rescale V1 column profiles via `resolve_child_profile_for_downstream` to match the
  LCE-estimated child row count.
- **Online `FlowLoss`:** Implemented via `build_query_experience_from_raw_telemetry_with_flow`
  and canonical root-signature merging across repeated executions. Single-execution online plans
  contain only one join path (where the normalized FlowLoss gradient is zero) and therefore rely
  on `OPTD_FLOW_MSE_WEIGHT` until alternative join orders for the same query signature are
  observed and merged.
- **CLI PK/FK constraints:** `optd-cli` currently wires primary/foreign keys only for `--job`
  and `--tpch`, and `OptdRunner::configured_key_constraints()` returns `None` for persistent
  catalogs. Other schemas without explicit `OptdRunner::with_table_constraints(...)` receive
  neutral JGMP join edges.
- **Unsupported physical operators in telemetry:** Unrecognized operators (e.g.,
  `SortMergeJoinExec`, `UnionExec`) and `HashJoinExec` in `PartitionMode::Partitioned` are
  marked unsupported by default to prevent wrong labels; optd's default physical plans use
  `PartitionMode::CollectLeft`.
