//! Session setup for local benchmark Parquet data.
//!
//! Download the pinned data with:
//!
//! ```text
//! ./scripts/setup_test_data.sh
//! ```

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use datafusion::error::{DataFusionError, Result as DFResult};
use datafusion::prelude::{ParquetReadOptions, SessionConfig, SessionContext};
use optd_core::{BoundedVec, ForeignKey, TableConstraints, TableRef, UniqueKey};

use crate::config::OptdExtensionConfig;

pub const TPCH_DATA_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/data/tpch/sf-0.1");
pub const JOB_DATA_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/data/job");
pub const TPCH_TABLES: &[&str] = &[
    "lineitem", "orders", "customer", "part", "partsupp", "supplier", "nation", "region",
];
pub const JOB_TABLES: &[&str] = &[
    "aka_name",
    "aka_title",
    "cast_info",
    "char_name",
    "comp_cast_type",
    "company_name",
    "company_type",
    "complete_cast",
    "info_type",
    "keyword",
    "kind_type",
    "link_type",
    "movie_companies",
    "movie_info",
    "movie_info_idx",
    "movie_keyword",
    "movie_link",
    "name",
    "person_info",
    "role_type",
    "title",
];

/// Creates a `SessionContext` with all TPC-H tables registered from local Parquet files.
pub async fn setup_tpch_session() -> DFResult<SessionContext> {
    let ctx = session_context_with_information_schema();
    register_tpch_tables(&ctx).await?;
    Ok(ctx)
}

/// Registers all TPC-H tables from local Parquet files.
pub async fn register_tpch_tables(ctx: &SessionContext) -> DFResult<()> {
    register_parquet_tables(
        ctx,
        TPCH_TABLES,
        TPCH_DATA_DIR,
        "TPC-H",
        "./scripts/setup_test_data.sh tpch",
    )
    .await
}

/// Creates a `SessionContext` with all JOB tables registered from local Parquet files.
pub async fn setup_job_session() -> DFResult<SessionContext> {
    let ctx = session_context_with_information_schema();
    register_job_tables(&ctx).await?;
    Ok(ctx)
}

/// Registers all JOB tables from local Parquet files.
pub async fn register_job_tables(ctx: &SessionContext) -> DFResult<()> {
    register_parquet_tables(
        ctx,
        JOB_TABLES,
        JOB_DATA_DIR,
        "JOB",
        "./scripts/setup_test_data.sh job",
    )
    .await
}

/// Registers the listed tables from Parquet files (`<table>.parquet`) in `data_dir`.
pub async fn register_parquet_tables_from_dir(
    ctx: &SessionContext,
    tables: &[&str],
    data_dir: &Path,
) -> DFResult<Vec<String>> {
    let mut registered = Vec::with_capacity(tables.len());
    for &table in tables {
        let path = data_dir.join(format!("{table}.parquet"));
        if !path.exists() {
            return Err(DataFusionError::External(Box::new(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("missing parquet file: {}", path.display()),
            ))));
        }

        ctx.register_parquet(
            table,
            path.to_string_lossy().as_ref(),
            ParquetReadOptions::default(),
        )
        .await?;
        registered.push(table.to_string());
    }

    Ok(registered)
}

async fn register_parquet_tables(
    ctx: &SessionContext,
    tables: &[&str],
    data_dir: &str,
    dataset_name: &str,
    setup_command: &str,
) -> DFResult<()> {
    for table in tables {
        let path = parquet_path(data_dir, table);
        if !path.exists() {
            return Err(DataFusionError::External(Box::new(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!(
                    "missing {dataset_name} parquet data at {}. Run {setup_command} from the repository root.",
                    path.display(),
                ),
            ))));
        }

        ctx.register_parquet(
            *table,
            path.to_str().unwrap(),
            ParquetReadOptions::default(),
        )
        .await?;
    }

    Ok(())
}

/// Creates a `SessionContext` configured for interactive CLI use.
pub fn session_context_with_information_schema() -> SessionContext {
    let config = SessionConfig::new()
        .with_information_schema(true)
        .with_option_extension(OptdExtensionConfig::default());
    SessionContext::new_with_config(config)
}

pub fn parquet_path(data_dir: &str, table: &str) -> PathBuf {
    PathBuf::from(data_dir).join(format!("{table}.parquet"))
}

fn build_key_constraints(
    pks: &[(&str, &str)],
    fks: &[(&str, &str, &str, &str)],
) -> HashMap<TableRef, TableConstraints> {
    let mut pk_map: HashMap<&str, Vec<UniqueKey>> = HashMap::new();
    for &(tbl, col) in pks {
        pk_map
            .entry(tbl)
            .or_default()
            .push(UniqueKey::try_new(vec![col.to_string()]).expect("valid unique key"));
    }
    let mut fk_map: HashMap<&str, Vec<ForeignKey>> = HashMap::new();
    for &(fk_tbl, fk_col, pk_tbl, pk_col) in fks {
        fk_map.entry(fk_tbl).or_default().push(
            ForeignKey::try_new(
                vec![fk_col.to_string()],
                TableRef::bare(pk_tbl),
                vec![pk_col.to_string()],
            )
            .expect("valid foreign key"),
        );
    }

    let tables: Vec<&str> = pk_map.keys().chain(fk_map.keys()).copied().collect();
    let mut out = HashMap::new();
    for tbl in tables {
        if out.contains_key(&TableRef::bare(tbl)) {
            continue;
        }
        let uks = pk_map.remove(tbl).unwrap_or_default();
        let fks = fk_map.remove(tbl).unwrap_or_default();
        out.insert(
            TableRef::bare(tbl),
            TableConstraints {
                unique_keys: BoundedVec::try_new(uks).expect("bounded unique keys"),
                foreign_keys: BoundedVec::try_new(fks).expect("bounded foreign keys"),
            },
        );
    }
    out
}

/// Returns single-column primary-key and foreign-key constraints for all 21 IMDb JOB tables.
pub fn job_key_constraints() -> HashMap<TableRef, TableConstraints> {
    let pks: Vec<(&str, &str)> = JOB_TABLES.iter().map(|&t| (t, "id")).collect();
    let fks: &[(&str, &str, &str, &str)] = &[
        ("aka_name", "person_id", "name", "id"),
        ("aka_title", "movie_id", "title", "id"),
        ("aka_title", "episode_of_id", "title", "id"),
        ("aka_title", "kind_id", "kind_type", "id"),
        ("cast_info", "person_id", "name", "id"),
        ("cast_info", "movie_id", "title", "id"),
        ("cast_info", "person_role_id", "char_name", "id"),
        ("cast_info", "role_id", "role_type", "id"),
        ("complete_cast", "movie_id", "title", "id"),
        ("complete_cast", "subject_id", "comp_cast_type", "id"),
        ("complete_cast", "status_id", "comp_cast_type", "id"),
        ("movie_companies", "movie_id", "title", "id"),
        ("movie_companies", "company_id", "company_name", "id"),
        ("movie_companies", "company_type_id", "company_type", "id"),
        ("movie_info", "movie_id", "title", "id"),
        ("movie_info", "info_type_id", "info_type", "id"),
        ("movie_info_idx", "movie_id", "title", "id"),
        ("movie_info_idx", "info_type_id", "info_type", "id"),
        ("movie_keyword", "movie_id", "title", "id"),
        ("movie_keyword", "keyword_id", "keyword", "id"),
        ("movie_link", "movie_id", "title", "id"),
        ("movie_link", "linked_movie_id", "title", "id"),
        ("movie_link", "link_type_id", "link_type", "id"),
        ("person_info", "person_id", "name", "id"),
        ("person_info", "info_type_id", "info_type", "id"),
        ("title", "episode_of_id", "title", "id"),
        ("title", "kind_id", "kind_type", "id"),
    ];
    build_key_constraints(&pks, fks)
}

/// Returns single-column primary-key and foreign-key constraints for the TPC-H schema.
pub fn tpch_key_constraints() -> HashMap<TableRef, TableConstraints> {
    let pks: &[(&str, &str)] = &[
        ("region", "r_regionkey"),
        ("nation", "n_nationkey"),
        ("part", "p_partkey"),
        ("supplier", "s_suppkey"),
        ("customer", "c_custkey"),
        ("orders", "o_orderkey"),
    ];
    let fks: &[(&str, &str, &str, &str)] = &[
        ("nation", "n_regionkey", "region", "r_regionkey"),
        ("customer", "c_nationkey", "nation", "n_nationkey"),
        ("supplier", "s_nationkey", "nation", "n_nationkey"),
        ("orders", "o_custkey", "customer", "c_custkey"),
        ("partsupp", "ps_partkey", "part", "p_partkey"),
        ("partsupp", "ps_suppkey", "supplier", "s_suppkey"),
        ("lineitem", "l_orderkey", "orders", "o_orderkey"),
        ("lineitem", "l_partkey", "part", "p_partkey"),
        ("lineitem", "l_suppkey", "supplier", "s_suppkey"),
    ];
    build_key_constraints(pks, fks)
}

/// Single-column primary-key pairs `(table, column)`.
pub type PrimaryKeyPairs = Vec<(String, String)>;

/// Single-column foreign-key pairs `(fk_table, fk_col, pk_table, pk_col)`.
pub type ForeignKeyPairs = Vec<(String, String, String, String)>;

/// Converts a `TableConstraints` map into single-column `(primary_keys, foreign_keys)`
/// tuples suitable for `OnlineLceTrainer::with_constraints` or `CardinalityEstimator::set_jgmp_constraints`.
pub fn key_constraint_pairs(
    constraints: &HashMap<TableRef, TableConstraints>,
) -> (PrimaryKeyPairs, ForeignKeyPairs) {
    let mut pks = Vec::new();
    let mut fks = Vec::new();
    for (tbl_ref, tc) in constraints {
        let tbl = tbl_ref.table().to_ascii_lowercase();
        for uk in tc.unique_keys.iter() {
            if uk.columns().len() == 1 {
                pks.push((tbl.clone(), uk.columns()[0].to_ascii_lowercase()));
            }
        }
        for fk in tc.foreign_keys.iter() {
            if fk.columns().len() == 1 && fk.referenced_columns().len() == 1 {
                fks.push((
                    tbl.clone(),
                    fk.columns()[0].to_ascii_lowercase(),
                    fk.referenced_table.table().to_ascii_lowercase(),
                    fk.referenced_columns()[0].to_ascii_lowercase(),
                ));
            }
        }
    }
    pks.sort();
    pks.dedup();
    fks.sort();
    fks.dedup();
    (pks, fks)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::OptdExtensionConfig;

    #[test]
    fn job_and_tpch_key_constraints_cover_expected_keys() {
        let job = job_key_constraints();
        assert_eq!(job.len(), JOB_TABLES.len());
        let (job_pks, job_fks) = key_constraint_pairs(&job);
        assert!(job_pks.contains(&("title".into(), "id".into())));
        assert!(job_fks.contains(&(
            "cast_info".into(),
            "movie_id".into(),
            "title".into(),
            "id".into()
        )));

        let tpch = tpch_key_constraints();
        let (tpch_pks, tpch_fks) = key_constraint_pairs(&tpch);
        assert!(tpch_pks.contains(&("orders".into(), "o_orderkey".into())));
        assert!(tpch_fks.contains(&(
            "lineitem".into(),
            "l_orderkey".into(),
            "orders".into(),
            "o_orderkey".into()
        )));
    }

    #[test]
    fn session_context_registers_optd_extension_defaults() {
        let ctx = session_context_with_information_schema();
        let config = ctx.copied_config();
        let optd = config
            .options()
            .extensions
            .get::<OptdExtensionConfig>()
            .unwrap();
        assert!(optd.optd_enabled);
        assert!(optd.log_explain_steps);
        assert!(optd.physical_planning);
    }

    #[tokio::test]
    async fn lineitem_count_at_sf01() {
        let ctx = setup_tpch_session().await.unwrap();
        let df = ctx.sql("SELECT COUNT(*) FROM lineitem").await.unwrap();
        let batches = df.collect().await.unwrap();
        let count = batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<datafusion::arrow::array::Int64Array>()
            .unwrap()
            .value(0);
        assert_eq!(count, 600572);
    }

    #[tokio::test]
    async fn to_logical_plan_round_trip_nation() {
        use crate::from_df_logical::from_logical_plan;
        use crate::to_df_logical::to_logical_plan;
        use optd_core::{PlannedQuery, QueryContext};

        let session = setup_tpch_session().await.unwrap();
        let plan = session
            .state()
            .create_logical_plan("SELECT COUNT(*) FROM nation")
            .await
            .unwrap();

        let mut ctx = QueryContext::new();
        let root = from_logical_plan(&plan, &mut ctx).unwrap();
        ctx.set_root(root);
        let catalog =
            crate::runtime_statistics::RuntimeStatisticsCatalogBuilder::new(session.clone())
                .build_for_plan(&plan)
                .await
                .unwrap();
        let planned = PlannedQuery::new(ctx, catalog);
        let df_plan = to_logical_plan(&planned, &session).await.unwrap();
        let df = session.execute_logical_plan(df_plan).await.unwrap();
        let batches = df.collect().await.unwrap();
        let count = batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<datafusion::arrow::array::Int64Array>()
            .unwrap()
            .value(0);
        assert_eq!(count, 25);
    }

    #[tokio::test]
    async fn print_q13_ir() {
        use crate::from_df_logical::from_logical_plan;
        use optd_core::QueryContext;

        let session = setup_tpch_session().await.unwrap();
        let sql = "select c_count, count(*) as custdist from ( select c_custkey, count(o_orderkey) from customer left outer join orders on c_custkey = o_custkey and o_comment not like '%special%requests%' group by c_custkey ) as c_orders (c_custkey, c_count) group by c_count order by custdist desc, c_count desc";

        let plan = session.state().create_logical_plan(sql).await.unwrap();
        println!("=== DataFusion plan ===\n{}", plan.display_indent());

        let mut ctx = QueryContext::new();
        let root = from_logical_plan(&plan, &mut ctx).unwrap();
        ctx.set_root(root);
        let catalog =
            crate::runtime_statistics::RuntimeStatisticsCatalogBuilder::new(session.clone())
                .build_for_plan(&plan)
                .await
                .unwrap();
        println!(
            "=== optd IR ===\n{}",
            ctx.pretty_with_config(
                optd_core::QueryFormatConfig::new().with_analysis::<optd_core::AvailableColumns>(),
                optd_core::AnalysisContext::new(catalog),
            )
        );
    }
}
