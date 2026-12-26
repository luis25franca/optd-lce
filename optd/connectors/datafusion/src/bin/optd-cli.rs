use std::{error::Error, fs, path::PathBuf, sync::Arc};

use clap::Parser;
#[cfg(feature = "lce")]
use clap::ValueEnum;
use datafusion::arrow::array::{ArrayRef, Float64Array, Int64Array, StringArray};
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::arrow::util::pretty::pretty_format_batches;
use datafusion::prelude::{SessionConfig, SessionContext};
use optd_core::{CardinalityEstimationV1, FreeColumns, QueryFormatConfig};
use optd_datafusion::config::OptdExtensionConfig;
use optd_datafusion::explain_udfs::ExplainStep;
use optd_datafusion::persistent_catalog::{idempotent_import_guard, install_persistent_catalog};
use optd_datafusion::query_history::{CapturePolicy, QueryHistoryOptions};
use optd_datafusion::runner::{OptdRunner, RunnerOutput};
use optd_datafusion::setup::{
    register_job_tables, register_tpch_tables, session_context_with_information_schema,
};
use rustyline::DefaultEditor;
use rustyline::error::ReadlineError;
use sea_orm::{
    SqlxSqliteConnector,
    sqlx::sqlite::{SqliteConnectOptions, SqlitePoolOptions},
};

#[derive(Debug, Parser)]
#[command(
    name = "optd-cli",
    about = "Run SQL through the optd DataFusion bridge"
)]
struct Args {
    /// Execute SQL and exit. May be passed more than once.
    #[arg(short = 'c', long = "command")]
    commands: Vec<String>,

    /// Execute SQL from a file and exit. May be passed more than once.
    #[arg(short = 'f', long = "file")]
    files: Vec<PathBuf>,

    /// Register local TPC-H parquet tables before executing SQL.
    #[arg(long)]
    tpch: bool,

    /// Register local JOB parquet tables before executing SQL.
    #[arg(long)]
    job: bool,

    /// Execute optd-optimized IR through the logical DataFusion conversion path.
    #[arg(long)]
    logical: bool,

    /// Print the direct optd -> DataFusion physical plan instead of executing SQL.
    #[arg(long)]
    direct_physical_plan: bool,

    /// Print the DataFusion physical plan after optd -> DataFusion logical conversion.
    #[arg(long)]
    logical_physical_plan: bool,

    /// Persist catalog metadata and statistics in this SQLite database.
    #[arg(long, value_name = "PATH")]
    catalog_db: Option<PathBuf>,

    /// Persist optimization request history. Templates can contain sensitive identifiers/literals.
    #[arg(long, requires = "catalog_db")]
    query_history: bool,

    /// Also store raw SQL, extracted values and planning error details in query history.
    #[arg(long, requires = "query_history")]
    capture_query_input: bool,

    /// Suppress optimizer-step logging before each statement.
    #[arg(long)]
    no_log_explain_steps: bool,

    /// Override DataFusion target partitions before registering benchmark tables.
    #[arg(long)]
    target_partitions: Option<usize>,

    /// Load a saved MSCN/JGMP checkpoint for learned cardinality estimation.
    #[cfg(feature = "lce")]
    #[arg(long, value_name = "PATH")]
    lce_model: Option<PathBuf>,

    /// Enable online LCE telemetry collection and periodic retraining as queries run.
    #[cfg(feature = "lce")]
    #[arg(long, default_value_t = false)]
    lce_online: bool,

    /// Model architecture to use when `--lce-online` is enabled.
    #[cfg(feature = "lce")]
    #[arg(long, value_enum, default_value = "mscn")]
    lce_online_model: LceOnlineModel,

    /// Retrain interval (number of executed queries) when `--lce-online` is enabled.
    #[cfg(feature = "lce")]
    #[arg(long, default_value_t = 5)]
    lce_retrain_interval: usize,

    /// Training epochs per retrain cycle when `--lce-online` is enabled.
    #[cfg(feature = "lce")]
    #[arg(long, default_value_t = 50)]
    lce_epochs: usize,

    /// Maximum number of queries retained in the online replay reservoir.
    #[cfg(feature = "lce")]
    #[arg(long, default_value_t = optd_datafusion::telemetry::DEFAULT_RESERVOIR_CAPACITY)]
    lce_reservoir_capacity: usize,

    /// Continue fine-tuning from the loaded `--lce-model` weights when `--lce-online` is enabled.
    #[cfg(feature = "lce")]
    #[arg(long, default_value_t = false, requires = "lce_online")]
    lce_continue_from_model: bool,

    /// Save the online-trained LCE checkpoint to this path after retraining and on exit.
    #[cfg(feature = "lce")]
    #[arg(long, value_name = "PATH", requires = "lce_online")]
    lce_save_model: Option<PathBuf>,
}

#[cfg(feature = "lce")]
#[derive(Debug, Clone, Copy, ValueEnum)]
enum LceOnlineModel {
    Mscn,
    Jgmp,
}

#[cfg(feature = "lce")]
struct InteractiveOnlineLce {
    kind: optd_datafusion::telemetry::LceModelKind,
    retrain_interval: usize,
    reservoir_capacity: usize,
    continue_from_model: bool,
    initial_estimator: Option<Arc<lce::estimator::CardinalityEstimator>>,
    trainer: Option<optd_datafusion::telemetry::OnlineLceTrainer>,
    known_tables: Vec<String>,
    epochs: usize,
    lr: f64,
    batch_size: usize,
    save_path: Option<PathBuf>,
    query_counter: usize,
}

#[cfg(feature = "lce")]
impl InteractiveOnlineLce {
    fn new(
        kind: optd_datafusion::telemetry::LceModelKind,
        retrain_interval: usize,
        reservoir_capacity: usize,
        continue_from_model: bool,
        initial_estimator: Option<Arc<lce::estimator::CardinalityEstimator>>,
        epochs: usize,
        save_path: Option<PathBuf>,
    ) -> Self {
        Self {
            kind,
            retrain_interval: retrain_interval.max(1),
            reservoir_capacity: reservoir_capacity.max(1),
            continue_from_model,
            initial_estimator,
            trainer: None,
            known_tables: Vec::new(),
            epochs: epochs.max(1),
            lr: 0.0005,
            batch_size: 32,
            save_path,
            query_counter: 0,
        }
    }

    async fn ensure_initialized(
        &mut self,
        session: &SessionContext,
        runner: &OptdRunner,
    ) -> Result<(), Box<dyn Error>> {
        let mut tables: Vec<String> = Vec::new();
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
                if let Some(schema) = catalog.schema(&schema_name) {
                    for table_name in schema.table_names() {
                        tables.push(optd_datafusion::telemetry::canonical_table_name(
                            &default_catalog,
                            &default_schema,
                            &cat_name,
                            &schema_name,
                            &table_name,
                        ));
                    }
                }
            }
        }
        tables.sort();
        tables.dedup();
        if tables.is_empty() || (self.trainer.is_some() && tables == self.known_tables) {
            return Ok(());
        }

        let meta = optd_datafusion::telemetry::populate_sample_context_from_session(
            session, &tables, 1000,
        )
        .await
        .map_err(|e| format!("failed to sample tables for --lce-online: {e}"))?;
        let resolver = optd_datafusion::telemetry::TableNameResolver::from_session(session).await;
        let mut trainer = optd_datafusion::telemetry::OnlineLceTrainer::new(
            self.kind,
            tables.clone(),
            meta.sample_context,
            meta.column_stats,
            self.reservoir_capacity,
            self.retrain_interval,
        )
        .with_table_row_counts(meta.table_row_counts)
        .with_table_name_resolver(resolver);
        if self.continue_from_model {
            trainer = trainer.with_continue_from_weights(true);
            if let Some(ref est) = self.initial_estimator {
                trainer = trainer.with_estimator(Arc::clone(est));
            }
        }
        if let Some(constraints) = runner.configured_key_constraints()
            && !constraints.is_empty()
        {
            let (pks, fks) = optd_datafusion::setup::key_constraint_pairs(constraints);
            trainer = trainer.with_constraints(pks, fks);
        }
        if let Some(prev) = self.trainer.take() {
            trainer.raw_reservoir = prev.raw_reservoir;
            trainer.estimator = prev.estimator;
        }
        eprintln!(
            "[lce-online] initialized ({:?}) on {} table(s), retrain every {} queries, epochs={}",
            self.kind,
            tables.len(),
            self.retrain_interval,
            self.epochs
        );
        self.known_tables = tables;
        self.trainer = Some(trainer);
        Ok(())
    }

    async fn ingest(
        &mut self,
        session: &SessionContext,
        runner: &OptdRunner,
        plan: &Arc<dyn datafusion::physical_plan::ExecutionPlan>,
        row_count: usize,
    ) {
        if let Err(err) = self.ensure_initialized(session, runner).await {
            eprintln!("[lce-online] initialization failed: {err}");
            return;
        }
        let Some(trainer) = self.trainer.as_mut() else {
            return;
        };
        self.query_counter += 1;
        let qname = format!("cli_q{}", self.query_counter);
        match trainer.ingest_plan_and_maybe_retrain(
            plan,
            &qname,
            row_count,
            self.epochs,
            self.lr,
            self.batch_size,
        ) {
            Ok(Some(metrics)) => {
                eprintln!(
                    "[lce-online] retrained after {} queries (q50={:.2}, q95={:.2})",
                    self.query_counter, metrics.q50, metrics.q95
                );
                if let Some(ref path) = self.save_path {
                    self.save_to(path);
                }
            }
            Ok(None) => {}
            Err(err) => {
                eprintln!("[lce-online] retrain failed: {err}");
            }
        }
    }

    fn save_if_configured(&self) {
        if let Some(ref path) = self.save_path
            && let Some(ref trainer) = self.trainer
            && trainer.estimator.is_some()
        {
            self.save_to(path);
        }
    }

    fn save_to(&self, path: &PathBuf) {
        let Some(ref trainer) = self.trainer else {
            return;
        };
        match trainer.save_estimator(path) {
            Ok(()) => eprintln!("[lce-online] saved checkpoint to {}", path.display()),
            Err(err) => eprintln!(
                "[lce-online] failed to save checkpoint to {}: {err}",
                path.display()
            ),
        }
    }
}

#[cfg(not(feature = "lce"))]
struct InteractiveOnlineLce;

fn build_session_config(args: &Args) -> Option<SessionConfig> {
    #[cfg(feature = "lce")]
    let lce_online = args.lce_online;
    #[cfg(not(feature = "lce"))]
    let lce_online = false;

    if !(args.logical
        || args.no_log_explain_steps
        || args.target_partitions.is_some()
        || lce_online)
    {
        return None;
    }

    let mut optd_config = OptdExtensionConfig::default();
    optd_config.physical_planning = !args.logical;
    optd_config.log_explain_steps = !args.no_log_explain_steps;
    let mut config = SessionConfig::new()
        .with_information_schema(true)
        .with_option_extension(optd_config);
    #[cfg(feature = "lce")]
    if args.lce_online {
        config = optd_datafusion::telemetry::disable_dynamic_filters(config);
    }
    if let Some(target_partitions) = args.target_partitions {
        config = config.with_target_partitions(target_partitions);
    }
    Some(config)
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let args = Args::parse();

    let session = match build_session_config(&args) {
        Some(config) => SessionContext::new_with_config(config),
        None => session_context_with_information_schema(),
    };
    let catalog_db = if let Some(path) = args.catalog_db.as_ref() {
        let options = SqliteConnectOptions::new()
            .filename(std::path::absolute(path)?)
            .create_if_missing(true);
        let pool = SqlitePoolOptions::new()
            .max_connections(1)
            .connect_with(options)
            .await?;
        let db = SqlxSqliteConnector::from_sqlx_sqlite_pool(pool);
        install_persistent_catalog(&session, "datafusion", db.clone()).await?;
        Some(db)
    } else {
        None
    };
    let import_guard = if catalog_db.is_some() && (args.tpch || args.job) {
        Some(idempotent_import_guard(&session, "datafusion")?)
    } else {
        None
    };
    if args.tpch {
        register_tpch_tables(&session).await?;
    }
    if args.job {
        register_job_tables(&session).await?;
    }
    drop(import_guard);

    let runner = match catalog_db.as_ref() {
        Some(db) => {
            OptdRunner::new_with_persistent_catalog(session.clone(), "datafusion", db.clone())
        }
        None => {
            #[cfg(feature = "lce")]
            {
                let mut r = OptdRunner::new(session.clone());
                if args.job {
                    r = r.with_table_constraints(optd_datafusion::setup::job_key_constraints());
                } else if args.tpch {
                    r = r.with_table_constraints(optd_datafusion::setup::tpch_key_constraints());
                }
                r
            }
            #[cfg(not(feature = "lce"))]
            {
                OptdRunner::new(session.clone())
            }
        }
    };
    #[cfg(feature = "lce")]
    let mut online_lce = {
        if let Some(ref model_path) = args.lce_model {
            let est = Arc::new(lce::estimator::CardinalityEstimator::load_checkpoint(
                model_path,
            )?);
            optd_core::lce::lce_global_state().set_shared_estimator(Some(Arc::clone(&est)));
            optd_core::lce::set_use_lce(true);
            eprintln!("[lce] loaded checkpoint from {}", model_path.display());
            if args.lce_online && !args.lce_continue_from_model {
                eprintln!(
                    "[lce-online] note: --lce-continue-from-model is not set; retraining will build a fresh model from online telemetry"
                );
            }
        } else if optd_core::is_lce_active() {
            eprintln!("[lce] loaded startup checkpoint from OPTD_LCE_MODEL_PATH");
        }

        if args.lce_online {
            let kind = match args.lce_online_model {
                LceOnlineModel::Mscn => optd_datafusion::telemetry::LceModelKind::MscnSampleBm,
                LceOnlineModel::Jgmp => optd_datafusion::telemetry::LceModelKind::Jgmp,
            };
            let initial_est = if args.lce_continue_from_model {
                optd_core::lce::lce_global_state().estimator()
            } else {
                None
            };
            let mut online = InteractiveOnlineLce::new(
                kind,
                args.lce_retrain_interval,
                args.lce_reservoir_capacity,
                args.lce_continue_from_model,
                initial_est,
                args.lce_epochs,
                args.lce_save_model.clone(),
            );
            online.ensure_initialized(&session, &runner).await?;
            Some(online)
        } else {
            None
        }
    };
    #[cfg(not(feature = "lce"))]
    let mut online_lce: Option<InteractiveOnlineLce> = None;
    let runner = if args.query_history {
        runner.with_query_history(QueryHistoryOptions {
            capture: if args.capture_query_input {
                CapturePolicy::Full
            } else {
                CapturePolicy::TemplateOnly
            },
            ..Default::default()
        })?
    } else {
        runner
    };

    if args.commands.is_empty() && args.files.is_empty() {
        repl(&session, &runner, &mut online_lce).await?;
    }

    for sql in args.commands {
        if args.logical_physical_plan {
            print_logical_physical_plan(&runner, &sql).await?;
        } else if args.direct_physical_plan {
            print_direct_physical_plan(&runner, &sql).await?;
        } else {
            execute_script(&session, &runner, &sql, &mut online_lce).await?;
        }
    }

    for path in args.files {
        let sql = fs::read_to_string(&path)?;
        if args.logical_physical_plan {
            print_logical_physical_plan(&runner, &sql).await?;
        } else if args.direct_physical_plan {
            print_direct_physical_plan(&runner, &sql).await?;
        } else {
            execute_script(&session, &runner, &sql, &mut online_lce).await?;
        }
    }

    #[cfg(feature = "lce")]
    if let Some(ref online) = online_lce {
        online.save_if_configured();
    }

    drop(runner);
    if let Some(db) = catalog_db {
        db.close().await?;
    }
    Ok(())
}

async fn repl(
    session: &SessionContext,
    runner: &OptdRunner,
    online_lce: &mut Option<InteractiveOnlineLce>,
) -> Result<(), Box<dyn Error>> {
    let mut editor = DefaultEditor::new()?;
    let mut buffer = String::new();

    loop {
        let prompt = if buffer.trim().is_empty() {
            "optd> "
        } else {
            "   -> "
        };

        match editor.readline(prompt) {
            Ok(line) => {
                let trimmed = line.trim();
                if buffer.trim().is_empty()
                    && matches!(
                        trimmed.to_ascii_lowercase().as_str(),
                        "\\q" | "quit" | "exit"
                    )
                {
                    break;
                }

                if !trimmed.is_empty() {
                    let _ = editor.add_history_entry(line.as_str());
                }

                buffer.push_str(&line);
                buffer.push('\n');

                let (statements, trailing) = split_complete_statements(&buffer);
                for statement in statements {
                    if let Err(err) =
                        execute_statement(session, runner, &statement, online_lce).await
                    {
                        eprintln!("{err}");
                    }
                }
                buffer = trailing;
            }
            Err(ReadlineError::Interrupted) => {
                buffer.clear();
                eprintln!("^C");
            }
            Err(ReadlineError::Eof) => break,
            Err(err) => return Err(Box::new(err)),
        }
    }

    Ok(())
}

async fn execute_script(
    session: &SessionContext,
    runner: &OptdRunner,
    sql: &str,
    online_lce: &mut Option<InteractiveOnlineLce>,
) -> Result<(), Box<dyn Error>> {
    for statement in split_statements(sql) {
        execute_statement(session, runner, &statement, online_lce).await?;
    }
    Ok(())
}

async fn print_direct_physical_plan(runner: &OptdRunner, sql: &str) -> Result<(), Box<dyn Error>> {
    for statement in split_statements(sql) {
        println!("{}", runner.explain_direct_physical_plan(&statement).await?);
    }
    Ok(())
}

async fn print_logical_physical_plan(runner: &OptdRunner, sql: &str) -> Result<(), Box<dyn Error>> {
    for statement in split_statements(sql) {
        println!(
            "{}",
            runner.explain_logical_physical_plan(&statement).await?
        );
    }
    Ok(())
}

async fn execute_statement(
    session: &SessionContext,
    runner: &OptdRunner,
    statement: &str,
    online_lce: &mut Option<InteractiveOnlineLce>,
) -> Result<(), Box<dyn Error>> {
    if runner.log_explain_steps_enabled()
        && let Err(err) = log_explain_steps(runner, statement)
    {
        eprintln!("{err}");
    }

    let execution = runner.execute_sql_with_history(statement).await;
    if let Some(history) = &execution.history {
        eprintln!("optd query instance: {}", history.instance_id);
        if !history.issues.is_empty() {
            eprintln!("optd query history incomplete: {:?}", history.issues);
        }
    }
    match execution.result? {
        RunnerOutput::StatementComplete => println!("OK"),
        RunnerOutput::Rows { schema, batches } => {
            #[cfg(feature = "lce")]
            if let Some(online) = online_lce.as_mut()
                && let Some(plan) = runner.last_physical_plan()
            {
                let row_count: usize = batches.iter().map(RecordBatch::num_rows).sum();
                online.ingest(session, runner, &plan, row_count).await;
            }
            #[cfg(not(feature = "lce"))]
            let _ = (session, online_lce);
            let batches = if batches.is_empty() {
                vec![RecordBatch::new_empty(schema)]
            } else {
                batches
            };
            println!("{}", pretty_format_batches(&batches)?);
        }
    }
    Ok(())
}

fn log_explain_steps(runner: &OptdRunner, statement: &str) -> Result<(), Box<dyn Error>> {
    #[cfg(feature = "lce")]
    let config = if optd_core::is_lce_active() {
        QueryFormatConfig::new()
            .with_analysis::<optd_core::LceCardinalityEstimation>()
            .with_analysis::<FreeColumns>()
    } else {
        QueryFormatConfig::new()
            .with_analysis::<CardinalityEstimationV1>()
            .with_analysis::<FreeColumns>()
    };
    #[cfg(not(feature = "lce"))]
    let config = QueryFormatConfig::new()
        .with_analysis::<CardinalityEstimationV1>()
        .with_analysis::<FreeColumns>();
    let steps = runner.explain_steps_box_with_config(statement, config)?;
    for step in &steps {
        println!("-- explain_steps step={} pass={}", step.step, step.pass);
        println!("{}", step.plan);
    }
    log_explain_step_metrics(&steps)?;
    Ok(())
}

fn log_explain_step_metrics(steps: &[ExplainStep]) -> Result<(), Box<dyn Error>> {
    if steps.is_empty() {
        return Ok(());
    }
    let schema = Arc::new(Schema::new(vec![
        Field::new("step", DataType::Int64, false),
        Field::new("iteration", DataType::Int64, true),
        Field::new("pass_index", DataType::Int64, true),
        Field::new("pass", DataType::Utf8, false),
        Field::new("result", DataType::Utf8, false),
        Field::new("duration_ms", DataType::Float64, true),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(
                steps.iter().map(|step| step.step).collect::<Vec<_>>(),
            )) as ArrayRef,
            Arc::new(Int64Array::from(
                steps.iter().map(|step| step.iteration).collect::<Vec<_>>(),
            )) as ArrayRef,
            Arc::new(Int64Array::from(
                steps.iter().map(|step| step.pass_index).collect::<Vec<_>>(),
            )) as ArrayRef,
            Arc::new(StringArray::from(
                steps
                    .iter()
                    .map(|step| step.pass.as_str())
                    .collect::<Vec<_>>(),
            )) as ArrayRef,
            Arc::new(StringArray::from(
                steps
                    .iter()
                    .map(|step| step.result.as_str())
                    .collect::<Vec<_>>(),
            )) as ArrayRef,
            Arc::new(Float64Array::from(
                steps
                    .iter()
                    .map(|step| step.duration_ms)
                    .collect::<Vec<_>>(),
            )) as ArrayRef,
        ],
    )?;

    println!("-- explain_steps metrics");
    println!("{}", pretty_format_batches(&[batch])?);
    println!("-- explain_steps end\n");
    Ok(())
}

fn split_statements(sql: &str) -> Vec<String> {
    let (mut statements, trailing) = split_complete_statements(sql);
    let trailing = trailing.trim();
    if !trailing.is_empty() {
        statements.push(trailing.to_string());
    }
    statements
}

fn split_complete_statements(sql: &str) -> (Vec<String>, String) {
    let mut statements = Vec::new();
    let mut current = String::new();
    let mut in_single_quote = false;
    let mut in_double_quote = false;
    let mut in_line_comment = false;
    let mut block_comment_depth = 0usize;
    let mut chars = sql.chars().peekable();

    while let Some(ch) = chars.next() {
        current.push(ch);
        if in_line_comment {
            if ch == '\n' {
                in_line_comment = false;
            }
            continue;
        }
        if block_comment_depth > 0 {
            if ch == '/' && chars.peek() == Some(&'*') {
                current.push(chars.next().unwrap());
                block_comment_depth += 1;
            } else if ch == '*' && chars.peek() == Some(&'/') {
                current.push(chars.next().unwrap());
                block_comment_depth -= 1;
            }
            continue;
        }
        if in_single_quote {
            if ch == '\'' {
                if chars.peek() == Some(&'\'') {
                    current.push(chars.next().unwrap());
                } else {
                    in_single_quote = false;
                }
            }
            continue;
        }
        if in_double_quote {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    current.push(chars.next().unwrap());
                } else {
                    in_double_quote = false;
                }
            }
            continue;
        }
        match ch {
            '-' if chars.peek() == Some(&'-') => {
                current.push(chars.next().unwrap());
                in_line_comment = true;
            }
            '/' if chars.peek() == Some(&'*') => {
                current.push(chars.next().unwrap());
                block_comment_depth = 1;
            }
            '\'' => in_single_quote = true,
            '"' => in_double_quote = true,
            ';' => {
                let statement = current.trim().trim_end_matches(';').trim();
                if !statement.is_empty() {
                    statements.push(statement.to_string());
                }
                current.clear();
            }
            _ => {}
        }
    }

    (statements, current)
}

#[cfg(test)]
mod tests {
    use super::{split_complete_statements, split_statements};

    #[test]
    fn splits_semicolon_terminated_statements() {
        assert_eq!(
            split_statements("SELECT 1; SELECT 2;"),
            vec!["SELECT 1", "SELECT 2"]
        );
    }

    #[test]
    fn preserves_semicolons_inside_single_quoted_strings() {
        assert_eq!(
            split_statements("SELECT ';'; SELECT 'x'';y';"),
            vec!["SELECT ';'", "SELECT 'x'';y'"]
        );
    }

    #[test]
    fn handles_comments_and_double_quoted_identifiers() {
        let sql = "-- don't; split here\nSELECT \"col;name\" /* a; 'b' /* nested; */ */ FROM t; SELECT 2;";
        assert_eq!(
            split_statements(sql),
            vec![
                "-- don't; split here\nSELECT \"col;name\" /* a; 'b' /* nested; */ */ FROM t",
                "SELECT 2",
            ]
        );
    }

    #[test]
    fn returns_incomplete_trailing_statement_for_repl() {
        let (statements, trailing) = split_complete_statements("SELECT 1; SELECT 2");
        assert_eq!(statements, vec!["SELECT 1"]);
        assert_eq!(trailing.trim(), "SELECT 2");
    }

    #[cfg(feature = "lce")]
    #[test]
    fn lce_online_alone_disables_dynamic_filters() {
        use super::{Args, build_session_config};
        use clap::Parser;

        let args = Args::parse_from(["optd-cli", "--job", "--lce-online"]);
        let cfg =
            build_session_config(&args).expect("--lce-online must build a custom session config");
        assert!(
            !optd_datafusion::telemetry::has_dynamic_filters_enabled(&cfg),
            "dynamic filters must be disabled when --lce-online is set"
        );
    }

    #[cfg(feature = "lce")]
    #[tokio::test]
    async fn lce_online_initializes_lazily_after_create_table() {
        use super::{Args, InteractiveOnlineLce, build_session_config};
        use clap::Parser;
        use datafusion::prelude::SessionContext;
        use optd_datafusion::runner::OptdRunner;
        use optd_datafusion::telemetry::LceModelKind;

        let args = Args::parse_from(["optd-cli", "--lce-online"]);
        let cfg = build_session_config(&args).unwrap();
        let session = SessionContext::new_with_config(cfg);
        let runner = OptdRunner::new(session.clone());
        let mut online = InteractiveOnlineLce::new(LceModelKind::MscnSampleBm, 1, 1, None);

        // No tables yet -> stays uninitialized without failing.
        online.ensure_initialized(&session, &runner).await.unwrap();
        assert!(online.trainer.is_none());

        // Create a table interactively -> next initialization picks it up.
        session
            .sql("CREATE TABLE items (id INT, val INT) AS VALUES (1, 10), (2, 20)")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        online.ensure_initialized(&session, &runner).await.unwrap();
        assert!(online.trainer.is_some());
        assert!(online.known_tables.contains(&"items".to_string()));
    }
}
