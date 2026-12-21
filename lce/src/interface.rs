use crate::estimator::{EvalMetrics, SubplanQuery};
use crate::replay_buffer::ReservoirReplayBuffer;
use candle_core::Device;
use std::error::Error;

/// The standard interface trait for a learned cardinality estimator.
pub trait LearnedEstimator: Send {
    /// Estimate cardinality for a single subplan query
    fn estimate_one(&self, query: &SubplanQuery) -> Result<f64, Box<dyn Error>>;

    /// Estimate cardinality for a batch of subplan queries
    fn estimate_batch(&self, queries: &[SubplanQuery]) -> Result<Vec<f64>, Box<dyn Error>>;

    /// Fine-tune model weights on experiences stored in a ReservoirReplayBuffer
    fn fine_tune_from_replay(
        &mut self,
        _replay_buffer: &ReservoirReplayBuffer,
        _epochs: usize,
        _lr: f64,
        _batch_size: usize,
        _dev: Device,
    ) -> Result<EvalMetrics, Box<dyn Error>> {
        Ok(EvalMetrics::default())
    }

    /// Access the underlying featurizer
    fn featurizer(&self) -> &crate::featurizer::Featurizer;

    /// Record newly observed executed tables and joins to track experience for cold-start fallback.
    fn record_experienced_features(&mut self, _tables: &[String], _joins: &[String]) -> bool {
        false
    }

    /// Clear any cached sub-plan estimates.
    fn clear_cache(&self) {}
}
