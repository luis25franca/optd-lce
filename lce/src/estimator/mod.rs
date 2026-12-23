//! Public API for MSCN and JGMP cardinality estimation.
//!
//! Neural network training and inference use `candle-core` / `candle-nn` with
//! optional CUDA support.
//! The `estimate` / `estimate_one` methods accept and return plain Rust types so
//! callers never need to depend on tensor types directly.
//!
//! # Usage
//!
//! ```rust,no_run
//! use lce::estimator::{BitmapType, CardinalityEstimator, EstimatorConfig, SubplanQuery};
//! use lce::featurizer::{Predicate, PredicateValue};
//!
//! // Train
//! let cfg = EstimatorConfig {
//!     train_dir: "queries_json/train".into(),
//!     val_dir:   "queries_json/val".into(),
//!     ..EstimatorConfig::default()
//! };
//! let mut est = CardinalityEstimator::train(cfg)?;
//! est.save("model.json")?;
//!
//! // Load later
//! let mut est = CardinalityEstimator::load("model.json", BitmapType::None)?;
//!
//! // Estimate
//! let q = SubplanQuery {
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
//! };
//! let card: f64 = est.estimate_one(&q)?;
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

mod config;
mod load;
pub(crate) mod metrics;
mod predict;
mod train;

use std::collections::HashMap;

use candle_core::Device;

use crate::featurizer::Featurizer;
use crate::flow_loss::FlowCostModel;
use crate::interface::LearnedEstimator;
use crate::jgmp_featurizer::JgmpFeaturizer;
use crate::model::{AnyModel, ModelConfig};

pub use config::{
    BitmapType, CHECKPOINT_FORMAT_VERSION, EstimatorConfig, EstimatorPredicate, EstimatorValue,
    EvalMetrics, LossType, SubplanQuery, canonical_cache_key, canonical_join, canonical_predicate,
    default_device, default_flow_batch_size, default_flow_cost_model, default_flow_mse_weight,
    default_flow_weight, default_loss_type,
};
pub use train::{compute_mse_loss, compute_mse_loss_weighted};

/// Counts of unseen table, join, and predicate features encountered during inference.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct UnseenStats {
    pub tables: u64,
    pub joins: u64,
    pub predicates: u64,
}

static UNSEEN_TABLES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static UNSEEN_JOINS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static UNSEEN_PREDICATES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(super) fn record_unseen_stats(tables: u64, joins: u64, predicates: u64) {
    use std::sync::atomic::Ordering;
    if tables > 0 {
        UNSEEN_TABLES.fetch_add(tables, Ordering::Relaxed);
    }
    if joins > 0 {
        UNSEEN_JOINS.fetch_add(joins, Ordering::Relaxed);
    }
    if predicates > 0 {
        UNSEEN_PREDICATES.fetch_add(predicates, Ordering::Relaxed);
    }
}

/// Returns cumulative unseen-feature counts observed across inference calls.
pub fn unseen_stats() -> UnseenStats {
    use std::sync::atomic::Ordering;
    UnseenStats {
        tables: UNSEEN_TABLES.load(Ordering::Relaxed),
        joins: UNSEEN_JOINS.load(Ordering::Relaxed),
        predicates: UNSEEN_PREDICATES.load(Ordering::Relaxed),
    }
}

/// Resets cumulative unseen-feature counters to zero.
pub fn reset_unseen_stats() {
    use std::sync::atomic::Ordering;
    UNSEEN_TABLES.store(0, Ordering::Relaxed);
    UNSEEN_JOINS.store(0, Ordering::Relaxed);
    UNSEEN_PREDICATES.store(0, Ordering::Relaxed);
}

/// A trained MSCN or JGMP cardinality estimator.
/// Integrate into a query optimizer by calling [`estimate`](CardinalityEstimator::estimate)
/// or [`estimate_one`](CardinalityEstimator::estimate_one).
pub struct CardinalityEstimator {
    model: AnyModel,
    featurizer: Featurizer,
    pub jgmp_featurizer: Option<JgmpFeaturizer>,
    model_cfg: ModelConfig,
    pub loss_type: LossType,
    pub flow_cost_model: FlowCostModel,
    pub normalize_flow_loss: bool,
    pub flow_weight: f64,
    pub flow_mse_weight: f64,
    pub flow_batch_size: usize,
    pub selfsupervised_factor: f64,
    trained_at: f64,
    cache: std::sync::RwLock<HashMap<String, f64>>,
    pub enable_cache: bool,
    pub fallback_unseen: bool,
    pub(super) unseen_tables: std::sync::atomic::AtomicU64,
    pub(super) unseen_joins: std::sync::atomic::AtomicU64,
    pub(super) unseen_predicates: std::sync::atomic::AtomicU64,
}

impl CardinalityEstimator {
    /// Returns a cloned copy of this estimator (with copied neural network weights and
    /// featurizer state) suitable for continued online fine-tuning without mutating
    /// weights held by concurrent readers.
    pub fn clone_for_retrain(
        &self,
        dev: candle_core::Device,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let weights = self.model.collect_weights();
        let mut model = AnyModel::new(self.model_cfg.clone(), dev);
        model.load_state_dict(&weights)?;
        let mut cloned = Self::from_parts(
            model,
            self.featurizer.clone(),
            self.jgmp_featurizer.clone(),
            self.model_cfg.clone(),
            self.loss_type,
            self.flow_cost_model,
            self.normalize_flow_loss,
            self.flow_weight,
            self.flow_mse_weight,
            self.flow_batch_size,
            self.trained_at,
        );
        cloned.selfsupervised_factor = self.selfsupervised_factor;
        cloned.enable_cache = self.enable_cache;
        cloned.fallback_unseen = self.fallback_unseen;
        Ok(cloned)
    }

    /// Returns unseen-feature counts observed by this estimator instance.
    pub fn unseen_stats(&self) -> UnseenStats {
        use std::sync::atomic::Ordering;
        UnseenStats {
            tables: self.unseen_tables.load(Ordering::Relaxed),
            joins: self.unseen_joins.load(Ordering::Relaxed),
            predicates: self.unseen_predicates.load(Ordering::Relaxed),
        }
    }

    /// Resets this estimator instance's unseen-feature counters to zero.
    pub fn reset_unseen_stats(&self) {
        use std::sync::atomic::Ordering;
        self.unseen_tables.store(0, Ordering::Relaxed);
        self.unseen_joins.store(0, Ordering::Relaxed);
        self.unseen_predicates.store(0, Ordering::Relaxed);
    }

    pub(super) fn record_unseen_stats(&self, tables: u64, joins: u64, predicates: u64) {
        use std::sync::atomic::Ordering;
        if tables > 0 {
            self.unseen_tables.fetch_add(tables, Ordering::Relaxed);
        }
        if joins > 0 {
            self.unseen_joins.fetch_add(joins, Ordering::Relaxed);
        }
        if predicates > 0 {
            self.unseen_predicates
                .fetch_add(predicates, Ordering::Relaxed);
        }
        record_unseen_stats(tables, joins, predicates);
    }
}

impl LearnedEstimator for CardinalityEstimator {
    fn estimate_one(&self, query: &SubplanQuery) -> Result<f64, Box<dyn std::error::Error>> {
        CardinalityEstimator::estimate_one(self, query)
    }

    fn estimate_batch(
        &self,
        queries: &[SubplanQuery],
    ) -> Result<Vec<f64>, Box<dyn std::error::Error>> {
        CardinalityEstimator::estimate_batch(self, queries)
    }

    fn fine_tune_from_replay(
        &mut self,
        replay_buffer: &crate::replay_buffer::ReservoirReplayBuffer,
        epochs: usize,
        lr: f64,
        batch_size: usize,
        dev: Device,
    ) -> Result<EvalMetrics, Box<dyn std::error::Error>> {
        CardinalityEstimator::fine_tune_from_replay(
            self,
            replay_buffer,
            epochs,
            lr,
            batch_size,
            dev,
        )
    }

    fn featurizer(&self) -> &Featurizer {
        &self.featurizer
    }

    fn record_experienced_features(&mut self, tables: &[String], joins: &[String]) -> bool {
        CardinalityEstimator::record_experienced_features(self, tables, joins)
    }

    fn clear_cache(&self) {
        CardinalityEstimator::clear_cache(self);
    }
}

#[cfg(test)]
mod tests {
    use super::predict::decode_one_hot_names;
    use super::*;
    use crate::featurizer::{Predicate, PredicateValue};

    #[test]
    fn test_canonical_cache_key_invariance() {
        let q1 = SubplanQuery {
            query_name: Some("query1".into()),
            tables: vec!["t".into(), "ci".into()],
            joins: vec!["t.id = ci.movie_id".into()],
            predicates: vec![
                Predicate {
                    column: "t.production_year".into(),
                    operator: "gt".into(),
                    value: PredicateValue::Int(2000),
                },
                Predicate {
                    column: "ci.role_id".into(),
                    operator: "eq".into(),
                    value: PredicateValue::Int(1),
                },
            ],
        };

        let q2 = SubplanQuery {
            query_name: Some("query2_different_name".into()),
            tables: vec!["ci".into(), "t".into()],
            joins: vec!["ci.movie_id = t.id".into()],
            predicates: vec![
                Predicate {
                    column: "ci.role_id".into(),
                    operator: "eq".into(),
                    value: PredicateValue::Int(1),
                },
                Predicate {
                    column: "t.production_year".into(),
                    operator: "gt".into(),
                    value: PredicateValue::Int(2000),
                },
            ],
        };

        assert_eq!(canonical_cache_key(&q1), canonical_cache_key(&q2));
    }

    #[test]
    fn test_decode_one_hot_names_respects_mask() {
        let vocab = vec!["ci".to_string(), "mk".to_string(), "t".to_string()];
        // 3 slots x 3 dims; slot 0 = "t", slot 1 = unmasked noise, slot 2 = "ci"
        let data = vec![0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0];
        let mask = vec![1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        assert_eq!(
            decode_one_hot_names(&data, &mask, 3, 3, &vocab),
            vec!["t".to_string(), "ci".to_string()]
        );
    }
}
