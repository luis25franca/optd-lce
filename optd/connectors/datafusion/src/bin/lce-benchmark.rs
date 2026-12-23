//! CLI wrapper for the local learned cardinality estimation benchmark harness.

use std::error::Error;
use std::path::PathBuf;
use std::time::Duration;

use clap::{Parser, ValueEnum};
use optd_datafusion::lce_benchmark::{
    BenchmarkDataset, LceBenchmarkConfig, SplitMode, parse_strategies, print_summary,
    run_lce_benchmark, train_and_save_dataset_models, write_report,
};

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliDataset {
    Job,
    Tpch,
}

impl From<CliDataset> for BenchmarkDataset {
    fn from(value: CliDataset) -> Self {
        match value {
            CliDataset::Job => Self::Job,
            CliDataset::Tpch => Self::Tpch,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliSplitMode {
    Grouped,
    Interleaved,
}

impl From<CliSplitMode> for SplitMode {
    fn from(value: CliSplitMode) -> Self {
        match value {
            CliSplitMode::Grouped => Self::Grouped,
            CliSplitMode::Interleaved => Self::Interleaved,
        }
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "lce-benchmark",
    about = "Benchmark V1 cardinality estimation vs learned MSCN & JGMP locally"
)]
struct Args {
    /// Benchmark suite to run.
    #[arg(long, value_enum, default_value = "job")]
    dataset: CliDataset,

    /// Optional override for directory containing local Parquet files for the dataset tables.
    /// Defaults to `OPTD_LCE_BENCHMARK_DATA_DIR` or a dataset-specific relative path.
    #[arg(long)]
    data_dir: Option<PathBuf>,

    /// Optional override for query file or directory (.sql or .slt files).
    /// Defaults to `OPTD_LCE_BENCHMARK_QUERIES` or the dataset's SLT results directory.
    #[arg(long)]
    queries: Option<PathBuf>,

    /// Number of CV folds.
    #[arg(long, default_value_t = 5)]
    folds: usize,

    /// Fold split strategy (`grouped` by template prefix prevents JOB template leakage).
    #[arg(long, value_enum, default_value = "grouped")]
    split: CliSplitMode,

    /// Training epochs per fold (or offline run) for learned models.
    #[arg(long, default_value_t = 100)]
    epochs: usize,

    /// Optional limit on number of queries to evaluate.
    #[arg(long)]
    limit: Option<usize>,

    /// Per-query execution timeout in seconds.
    #[arg(long, default_value_t = 60)]
    timeout_secs: u64,

    /// DataFusion GreedyMemoryPool limit in MB per session (prevents OOM SIGKILL).
    #[arg(long, default_value_t = 2048)]
    memory_limit_mb: usize,

    /// Number of reservoir-sampled rows per table for bitmap/stat extraction.
    #[arg(long, default_value_t = 1000)]
    sample_rows: usize,

    /// Run an additional progressive online pass updating the model during execution.
    #[arg(long, default_value_t = false)]
    online: bool,

    /// Learning rate for AdamW.
    #[arg(long, default_value_t = 0.0005)]
    lr: f64,

    /// Mini-batch size for training.
    #[arg(long, default_value_t = 32)]
    batch_size: usize,

    /// Comma-separated list of strategies to evaluate (`v1_default,v1_light,v1_sketches,mscn_sample_bm,jgmp`).
    #[arg(
        long,
        default_value = "v1_default,v1_light,v1_sketches,mscn_sample_bm,jgmp"
    )]
    strategies: String,

    /// Number of repeated runs with rotated strategy order (reports median and min-max spread).
    #[arg(long, default_value_t = 1)]
    repeat: usize,

    /// Optional directory of QueryRep `.json` files (e.g. `queries_json/joblight_train`)
    /// to train models offline once and evaluate on all benchmark queries.
    #[arg(long)]
    train_json_dir: Option<PathBuf>,

    /// Maximum training subplan samples extracted when `--train-json-dir` is set.
    #[arg(long, default_value_t = 30_000)]
    train_samples: usize,

    /// Maximum validation subplan samples extracted when `--train-json-dir` is set.
    #[arg(long, default_value_t = 5_000)]
    val_samples: usize,

    /// Optional directory where a structured `report.json` should be written.
    #[arg(long)]
    output: Option<PathBuf>,

    /// Train selected learned models on the full dataset (skipping CV) and save checkpoints
    /// to this directory (or `.json` file path when training a single model).
    #[arg(long)]
    train_and_save: Option<PathBuf>,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let args = Args::parse();
    let dataset: BenchmarkDataset = args.dataset.into();
    let strategies = parse_strategies(&args.strategies)?;

    let data_dir = args
        .data_dir
        .or_else(|| {
            std::env::var_os("OPTD_LCE_BENCHMARK_DATA_DIR")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
        })
        .unwrap_or_else(|| lce::paths::resolve_relative_path(dataset.default_data_candidates()));

    let query_path = args
        .queries
        .or_else(|| {
            std::env::var_os("OPTD_LCE_BENCHMARK_QUERIES")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
        })
        .unwrap_or_else(|| dataset.default_queries_path());

    let cfg = LceBenchmarkConfig {
        dataset,
        data_dir,
        query_path,
        folds: args.folds,
        split: args.split.into(),
        epochs: args.epochs,
        limit: args.limit,
        timeout: Duration::from_secs(args.timeout_secs),
        memory_limit_mb: args.memory_limit_mb,
        sample_rows: args.sample_rows,
        online: args.online,
        lr: args.lr,
        batch_size: args.batch_size,
        strategies,
        train_json_dir: args.train_json_dir,
        train_samples: args.train_samples,
        val_samples: args.val_samples,
        repeat: args.repeat.max(1),
    };

    if let Some(ref save_path) = args.train_and_save {
        let artifacts = train_and_save_dataset_models(&cfg, save_path).await?;
        for artifact in artifacts {
            println!(
                "saved {} ({}) -> {} (queries={}, train={:.2}s, q50={:.2}, q95={:.2}, qmax={:.2})",
                artifact.strategy,
                artifact.dataset,
                artifact.path.display(),
                artifact.train_queries,
                artifact.train_secs,
                artifact.train_q50,
                artifact.train_q95,
                artifact.train_qmax
            );
        }
        return Ok(());
    }

    let result = run_lce_benchmark(&cfg).await?;
    print_summary(&result);
    if let Some(output_dir) = &args.output {
        let report_path = write_report(&result.report, output_dir)?;
        eprintln!("wrote {}", report_path.display());
    }
    Ok(())
}
