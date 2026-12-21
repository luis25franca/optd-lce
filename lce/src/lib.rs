//! # lce — Learned Cardinality Estimation
//!
//! Embed SetConv/MSCN, SetConvFlow, or JGMP cardinality estimators directly
//! in a Rust query optimizer.
//! Neural network training and inference use `candle-core` / `candle-nn` (with
//! optional CUDA support).
//! The public `estimate` / `estimate_one` API accepts and returns plain Rust
//! types without exposing tensor internals to callers.
//!
//! ## Quick start
//!
//! ```rust,no_run
//! use lce::estimator::{BitmapType, CardinalityEstimator, EstimatorConfig, SubplanQuery};
//! use lce::featurizer::{Predicate, PredicateValue};
//!
//! // Train (or load a saved checkpoint)
//! let mut est = CardinalityEstimator::load("model.json", BitmapType::None)?;
//!
//! // Estimate cardinality for one subplan
//! let card = est.estimate_one(&SubplanQuery {
//!     query_name: None,
//!     tables:     vec!["t".into(), "ci".into()],
//!     predicates: vec![Predicate {
//!         column:   "t.production_year".into(),
//!         operator: "lt".into(),
//!         value:    PredicateValue::List(vec![
//!             PredicateValue::Int(2000),
//!             PredicateValue::Int(2010),
//!         ]),
//!     }],
//!     joins: vec!["t.id = ci.movie_id".into()],
//! })?;
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

pub mod constants;
pub mod estimator;
pub mod featurizer;
pub mod flow_loss;
pub mod interface;
pub mod jgmp_featurizer;
pub mod jgmp_model;
pub mod jgmp_training;
pub mod model;
pub mod paths;
pub mod qrep;

pub use paths::{LcePaths, lce_paths, set_lce_paths};
pub mod replay_buffer;
pub mod sample_evaluator;
pub mod training;
pub mod utils;

// Crate-root re-exports — callers can simply `use lce::*`
pub use candle_core::Device;
pub use estimator::{
    BitmapType, CardinalityEstimator, EstimatorConfig, EvalMetrics, LossType, SubplanQuery,
};
pub use featurizer::{Predicate, PredicateValue};
pub use flow_loss::{FlowCostModel, FlowGraph};
pub use jgmp_featurizer::{JgmpBatch, JgmpFeaturizer, JgmpGraph};
pub use jgmp_model::{JgmpModel, JgmpModelConfig};
pub use model::{ModelConfig, ModelType, MscnModel, SetConv, XBatch};
pub use replay_buffer::{QueryExperience, ReservoirReplayBuffer};

use std::sync::OnceLock;

/// Returns whether verbose LCE diagnostics are enabled via `OPTD_LCE_VERBOSE`.
pub(crate) fn is_lce_verbose() -> bool {
    static VERBOSE: OnceLock<bool> = OnceLock::new();
    *VERBOSE.get_or_init(|| std::env::var("OPTD_LCE_VERBOSE").is_ok())
}

// ---------------------------------------------------------------------------
// Canonical Subplan Signatures & Benchmark Table Aliases
// ---------------------------------------------------------------------------

/// Generate a deterministic canonical signature for a subplan.
pub fn canonical_subplan_signature(
    tables: &[String],
    joins: &[String],
    predicates: &[featurizer::Predicate],
) -> String {
    let mut sorted_tables = tables.to_vec();
    sorted_tables.sort();
    sorted_tables.dedup();

    let mut sorted_joins = joins.to_vec();
    sorted_joins.sort();
    sorted_joins.dedup();

    let mut sorted_preds: Vec<String> = predicates
        .iter()
        .map(|p| {
            let mut vals = p.value.flatten();
            vals.sort();
            format!(
                "{}:{}:{}",
                p.column.to_lowercase(),
                p.operator.to_lowercase(),
                vals.join(",")
            )
        })
        .collect();
    sorted_preds.sort();
    sorted_preds.dedup();

    format!("{:?}|{:?}|{:?}", sorted_tables, sorted_joins, sorted_preds)
}

/// Standard IMDB / JOB and TPC-H table alias pairs (`(alias, canonical_table)`).
pub const STANDARD_BENCHMARK_ALIASES: &[(&str, &str)] = &[
    // JOB / IMDB
    ("t", "title"),
    ("t1", "title"),
    ("t2", "title"),
    ("title", "title"),
    ("ci", "cast_info"),
    ("cast_info", "cast_info"),
    ("mc", "movie_companies"),
    ("mc1", "movie_companies"),
    ("mc2", "movie_companies"),
    ("movie_companies", "movie_companies"),
    ("mi", "movie_info"),
    ("movie_info", "movie_info"),
    ("mi_idx", "movie_info_idx"),
    ("movie_info_idx", "movie_info_idx"),
    ("mk", "movie_keyword"),
    ("movie_keyword", "movie_keyword"),
    ("k", "keyword"),
    ("keyword", "keyword"),
    ("n", "name"),
    ("n1", "name"),
    ("n2", "name"),
    ("name", "name"),
    ("cn", "company_name"),
    ("cn1", "company_name"),
    ("cn2", "company_name"),
    ("company_name", "company_name"),
    ("ct", "company_type"),
    ("company_type", "company_type"),
    ("it", "info_type"),
    ("it1", "info_type"),
    ("it2", "info_type"),
    ("it3", "info_type"),
    ("info_type", "info_type"),
    ("kt", "kind_type"),
    ("kind_type", "kind_type"),
    ("an", "aka_name"),
    ("aka_name", "aka_name"),
    ("at", "aka_title"),
    ("aka_title", "aka_title"),
    ("chn", "char_name"),
    ("char_name", "char_name"),
    ("cc", "complete_cast"),
    ("complete_cast", "complete_cast"),
    ("cct1", "comp_cast_type"),
    ("cct2", "comp_cast_type"),
    ("comp_cast_type", "comp_cast_type"),
    ("ml", "movie_link"),
    ("movie_link", "movie_link"),
    ("lt", "link_type"),
    ("link_type", "link_type"),
    ("pi", "person_info"),
    ("person_info", "person_info"),
    ("rt", "role_type"),
    ("role_type", "role_type"),
    // TPC-H
    ("c", "customer"),
    ("customer", "customer"),
    ("l", "lineitem"),
    ("lineitem", "lineitem"),
    ("o", "orders"),
    ("orders", "orders"),
    ("p", "part"),
    ("part", "part"),
    ("ps", "partsupp"),
    ("partsupp", "partsupp"),
    ("r", "region"),
    ("region", "region"),
    ("s", "supplier"),
    ("supplier", "supplier"),
    ("nation", "nation"),
];

fn match_canonical_alias(alias: &str) -> Option<&'static str> {
    STANDARD_BENCHMARK_ALIASES
        .iter()
        .find(|&&(a, _)| a.eq_ignore_ascii_case(alias))
        .map(|&(_, table)| table)
}

/// Map standard IMDB / JOB and TPC-H table aliases to their canonical table name.
pub fn resolve_table_alias(alias: &str) -> &str {
    if let Some(canonical) = match_canonical_alias(alias) {
        return canonical;
    }

    let stripped = alias.trim_end_matches(|c: char| c.is_ascii_digit());
    if stripped.len() < alias.len()
        && !stripped.is_empty()
        && let Some(canonical) = match_canonical_alias(stripped)
    {
        return canonical;
    }

    if let Some((prefix, suffix)) = alias.rsplit_once('_')
        && !prefix.is_empty()
        && !suffix.is_empty()
        && suffix.bytes().all(|b| b.is_ascii_digit())
    {
        prefix
    } else {
        alias
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::featurizer::{Predicate, PredicateValue};

    #[test]
    fn test_resolve_table_alias_numbered_full_table() {
        assert_eq!(resolve_table_alias("title2"), "title");
        assert_eq!(resolve_table_alias("company_name2"), "company_name");
        assert_eq!(resolve_table_alias("movie_companies3"), "movie_companies");
        assert_eq!(resolve_table_alias("t1"), "title");
        assert_eq!(resolve_table_alias("mi_idx"), "movie_info_idx");
        assert_eq!(resolve_table_alias("custom_2"), "custom");
    }

    #[test]
    fn test_canonical_subplan_signature_invariance() {
        let p1 = Predicate {
            column: "title.production_year".to_string(),
            operator: ">".to_string(),
            value: PredicateValue::Int(2000),
        };
        let p2 = Predicate {
            column: "cast_info.role_id".to_string(),
            operator: "=".to_string(),
            value: PredicateValue::Int(1),
        };

        let sig1 = canonical_subplan_signature(
            &["title".to_string(), "cast_info".to_string()],
            &["ci.movie_id = t.id".to_string()],
            &[p1.clone(), p2.clone()],
        );
        let sig2 = canonical_subplan_signature(
            &["cast_info".to_string(), "title".to_string()],
            &["ci.movie_id = t.id".to_string()],
            &[p2.clone(), p1.clone()],
        );

        assert_eq!(sig1, sig2, "Signatures must match regardless of ordering");
    }

    #[test]
    fn test_experience_unseen_tracking() {
        let cfg = featurizer::FeaturizerConfig {
            sample_bitmap: false,
            join_bitmap: false,
            ..Default::default()
        };
        let mut featurizer = featurizer::Featurizer::new(cfg);

        // Schema knows title and cast_info
        featurizer
            .aliases
            .insert("t".to_string(), "title".to_string());
        featurizer
            .aliases
            .insert("ci".to_string(), "cast_info".to_string());
        featurizer.tables.insert("title".to_string());
        featurizer.tables.insert("cast_info".to_string());
        featurizer
            .joins
            .insert("cast_info.movie_id,title.id".to_string());
        featurizer.init_feature_mapping();

        // Enable experience tracking with empty history (cold start)
        featurizer.check_experience = true;
        assert!(featurizer.seen_tabs.is_empty());
        assert!(featurizer.seen_joins.is_empty());

        // Step 1: title is in schema but NOT experienced -> must flag has_unseen = true
        let fd1 = featurizer.get_features_from_json(None, &["title".to_string()], &[], &[]);
        assert!(
            fd1.has_unseen,
            "title must be marked unseen before experience is recorded"
        );

        // Step 2: Record title as experienced
        let added = featurizer.record_experienced_features(&["title".to_string()], &[]);
        assert!(
            added,
            "record_experienced_features should return true when new features are added"
        );

        // Step 3: Now title is experienced -> has_unseen = false
        let fd2 = featurizer.get_features_from_json(None, &["title".to_string()], &[], &[]);
        assert!(
            !fd2.has_unseen,
            "title must be seen after recording experience"
        );

        // Step 4: cast_info is still experience-unseen
        let fd3 = featurizer.get_features_from_json(None, &["cast_info".to_string()], &[], &[]);
        assert!(
            fd3.has_unseen,
            "cast_info must be marked unseen before experience is recorded"
        );

        // Step 5: Join between title and cast_info is unseen because neither join nor cast_info is experienced
        let fd4 = featurizer.get_features_from_json(
            None,
            &["title".to_string(), "cast_info".to_string()],
            &[],
            &["ci.movie_id = t.id".to_string()],
        );
        assert!(fd4.has_unseen, "unexperienced join must be marked unseen");

        // Step 6: Record cast_info and join
        featurizer.record_experienced_features(
            &["cast_info".to_string()],
            &["ci.movie_id = t.id".to_string()],
        );

        // Step 7: Now both tables and join are experienced -> has_unseen = false
        let fd5 = featurizer.get_features_from_json(
            None,
            &["title".to_string(), "cast_info".to_string()],
            &[],
            &["ci.movie_id = t.id".to_string()],
        );
        assert!(
            !fd5.has_unseen,
            "experienced tables and joins must not be marked unseen"
        );
    }

    #[test]
    fn test_record_experienced_subplan_resolves_table_name_predicates() {
        use crate::featurizer::{
            ColumnStat, Featurizer, FeaturizerConfig, Predicate, PredicateValue,
        };

        let cfg = FeaturizerConfig {
            sample_bitmap: false,
            join_bitmap: false,
            ..Default::default()
        };
        let mut featurizer = Featurizer::new(cfg);

        featurizer
            .aliases
            .insert("t".to_string(), "title".to_string());
        featurizer
            .aliases
            .insert("mi".to_string(), "movie_info".to_string());
        featurizer.tables.insert("title".to_string());
        featurizer.tables.insert("movie_info".to_string());
        featurizer.column_stats.insert(
            "t.production_year".to_string(),
            ColumnStat {
                min_value: 1880.0,
                max_value: 2020.0,
                continuous: true,
                num_values: 140,
            },
        );
        featurizer.column_stats.insert(
            "mi.info".to_string(),
            ColumnStat {
                min_value: 0.0,
                max_value: 0.0,
                continuous: false,
                num_values: 500,
            },
        );
        featurizer.init_feature_mapping();
        featurizer.check_experience = true;

        let preds = vec![
            Predicate {
                column: "title.production_year".to_string(),
                operator: "=".to_string(),
                value: PredicateValue::Str("1998".to_string()),
            },
            Predicate {
                column: "movie_info.info".to_string(),
                operator: "like".to_string(),
                value: PredicateValue::Str("%Sweden%".to_string()),
            },
        ];
        let tables = vec!["title".to_string(), "movie_info".to_string()];

        // Before recording experience: unseen and predicate features are zeroed
        let fd_before = featurizer.get_features_from_json(None, &tables, &preds, &[]);
        assert!(fd_before.has_unseen);
        assert!(
            fd_before.pred.iter().flatten().all(|&v| v == 0.0),
            "predicate features should be empty before experience is recorded"
        );

        // Record experienced subplan using full table-qualified column names
        let added = featurizer.record_experienced_subplan(&tables, &[], &preds);
        assert!(added);

        // After recording experience: seen with both table-qualified and alias-qualified names
        let fd_after_table = featurizer.get_features_from_json(None, &tables, &preds, &[]);
        assert!(
            !fd_after_table.has_unseen,
            "recorded table-qualified predicates must be marked seen"
        );
        assert!(
            fd_after_table.pred.iter().flatten().any(|&v| v != 0.0),
            "predicate features must be non-zero after experience is recorded"
        );

        let alias_preds = vec![
            Predicate {
                column: "t.production_year".to_string(),
                operator: "=".to_string(),
                value: PredicateValue::Str("1998".to_string()),
            },
            Predicate {
                column: "mi.info".to_string(),
                operator: "like".to_string(),
                value: PredicateValue::Str("%Sweden%".to_string()),
            },
        ];
        let fd_after_alias = featurizer.get_features_from_json(None, &tables, &alias_preds, &[]);
        assert!(
            !fd_after_alias.has_unseen,
            "alias-qualified predicates must share seen state with table-qualified predicates"
        );
    }
}
