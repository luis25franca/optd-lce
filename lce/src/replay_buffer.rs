//! replay_buffer.rs — Experience Replay Buffer using Reservoir Sampling.
//!
//! Provides a query-level reservoir replay buffer designed for progressive learning
//! and online adaptation in cardinality estimation / cost modeling.
//!
//! ## Key Invariants:
//! 1. **Phase 1 (Initial Accumulation, queries <= capacity)**:
//!    The buffer retains all queries up to `capacity` (default: 100,000).
//! 2. **Phase 2 (Reservoir Sampling, queries > capacity)**:
//!    Algorithm R uniformly samples incoming queries with probability `capacity / total_queries_seen`,
//!    keeping a uniform random sample of the entire stream history.
//! 3. **Periodic Retraining (every X queries)**:
//!    `add_query` returns `true` whenever `total_queries_seen % retrain_interval == 0`.

use rand::Rng;
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::Path;

use crate::training::Sample;

// ---------------------------------------------------------------------------
// QueryExperience
// ---------------------------------------------------------------------------

/// Experience representing a single executed query, containing all its subplan samples.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueryExperience {
    /// Unique query identifier or template name.
    pub query_id: String,
    /// Optional human-readable query name (e.g. "1a", "joblight_train_001").
    pub query_name: Option<String>,
    /// All subplan samples extracted from this query's execution.
    pub samples: Vec<Sample>,
    /// Logical timestamp or sequence number.
    pub timestamp: u64,
    /// Tables observed in this query's execution.
    #[serde(default)]
    pub tables: Vec<String>,
    /// Joins observed in this query's execution.
    #[serde(default)]
    pub joins: Vec<String>,
    /// Optional subplan subset DAG for FlowLoss training.
    #[serde(skip)]
    pub flow_graph: Option<crate::flow_loss::FlowGraph>,
    /// Subplan samples ordered to match `flow_graph.nodes`.
    #[serde(skip)]
    pub flow_samples: Vec<Sample>,
}

impl QueryExperience {
    pub fn new(
        query_id: String,
        query_name: Option<String>,
        samples: Vec<Sample>,
        timestamp: u64,
    ) -> Self {
        Self {
            query_id,
            query_name,
            samples,
            timestamp,
            tables: Vec::new(),
            joins: Vec::new(),
            flow_graph: None,
            flow_samples: Vec::new(),
        }
    }

    pub fn with_tables_and_joins(mut self, tables: Vec<String>, joins: Vec<String>) -> Self {
        self.tables = tables;
        self.joins = joins;
        self
    }

    pub fn with_flow_data(
        mut self,
        graph: crate::flow_loss::FlowGraph,
        samples: Vec<Sample>,
    ) -> Self {
        self.flow_graph = Some(graph);
        self.flow_samples = samples;
        self
    }

    /// Number of subplan samples in this query.
    pub fn sample_count(&self) -> usize {
        self.samples.len()
    }
}

// ---------------------------------------------------------------------------
// ReservoirReplayBuffer
// ---------------------------------------------------------------------------

/// A fixed-capacity experience replay buffer operating at query-level granularity
/// using Algorithm R (Reservoir Sampling).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReservoirReplayBuffer {
    /// Maximum number of queries retained in the buffer (default: 100,000).
    pub capacity: usize,
    /// Retrain interval X (triggers every X queries).
    pub retrain_interval: usize,
    /// Total number of queries seen across the entire lifetime of the buffer.
    pub total_queries_seen: usize,
    /// Stored query experiences.
    pub queries: Vec<QueryExperience>,
}

impl ReservoirReplayBuffer {
    /// Default capacity recommended for production (100,000 queries).
    pub const DEFAULT_CAPACITY: usize = 100_000;

    /// Create a new reservoir replay buffer with custom capacity and retrain interval X.
    pub fn new(capacity: usize, retrain_interval: usize) -> Self {
        assert!(capacity > 0, "Capacity must be positive");
        assert!(retrain_interval > 0, "Retrain interval must be positive");
        Self {
            capacity,
            retrain_interval,
            total_queries_seen: 0,
            queries: Vec::with_capacity(capacity.min(10_000)),
        }
    }

    /// Create a new reservoir replay buffer with default capacity (100,000) and retrain interval X.
    pub fn with_default_capacity(retrain_interval: usize) -> Self {
        Self::new(Self::DEFAULT_CAPACITY, retrain_interval)
    }

    /// Add a query experience to the buffer using Reservoir Sampling.
    ///
    /// Returns `true` if this addition triggers a retraining step (`total_queries_seen % retrain_interval == 0`).
    pub fn add_query(&mut self, query: QueryExperience) -> bool {
        self.add_query_with_rng(query, &mut rand::thread_rng())
    }

    /// Add a query experience with an explicit random number generator (useful for deterministic tests).
    pub fn add_query_with_rng<R: Rng>(&mut self, query: QueryExperience, rng: &mut R) -> bool {
        self.total_queries_seen += 1;

        if self.queries.len() < self.capacity {
            // Phase 1: Growth phase below capacity (retain all)
            self.queries.push(query);
        } else {
            // Phase 2: Reservoir Sampling (Algorithm R)
            // Replace a random slot with probability capacity / total_queries_seen
            let j = rng.gen_range(0..self.total_queries_seen);
            if j < self.capacity {
                self.queries[j] = query;
            }
        }

        self.should_retrain()
    }

    /// Add multiple query experiences in sequence, returning all query count steps where retrain was triggered.
    pub fn add_queries<I>(&mut self, queries: I) -> Vec<usize>
    where
        I: IntoIterator<Item = QueryExperience>,
    {
        let mut retrain_steps = Vec::new();
        for query in queries {
            if self.add_query(query) {
                retrain_steps.push(self.total_queries_seen);
            }
        }
        retrain_steps
    }

    /// Check whether the current query count triggers a retraining interval.
    pub fn should_retrain(&self) -> bool {
        self.total_queries_seen > 0
            && self
                .total_queries_seen
                .is_multiple_of(self.retrain_interval)
    }

    /// Number of queries currently stored in the buffer.
    pub fn len(&self) -> usize {
        self.queries.len()
    }

    /// Returns true if no queries are currently stored.
    pub fn is_empty(&self) -> bool {
        self.queries.is_empty()
    }

    /// Total number of subplan samples across all currently retained queries.
    pub fn total_sample_count(&self) -> usize {
        self.queries.iter().map(|q| q.sample_count()).sum()
    }

    /// Returns references to all subplan samples across all currently retained queries.
    pub fn all_samples(&self) -> Vec<&Sample> {
        self.queries.iter().flat_map(|q| &q.samples).collect()
    }

    /// Sample a random batch of subplan samples uniformly from the replay buffer.
    pub fn sample_batch<'a, R: Rng>(&'a self, batch_size: usize, rng: &mut R) -> Vec<&'a Sample> {
        let all = self.all_samples();
        if all.is_empty() || batch_size == 0 {
            return Vec::new();
        }

        (0..batch_size)
            .map(|_| {
                let idx = rng.gen_range(0..all.len());
                all[idx]
            })
            .collect()
    }

    /// Clear all queries and reset total counter.
    pub fn clear(&mut self) {
        self.queries.clear();
        self.total_queries_seen = 0;
    }

    /// Save buffer state to a JSON file.
    pub fn save_to_file(&self, path: &Path) -> std::io::Result<()> {
        let file = File::create(path)?;
        let writer = BufWriter::new(file);
        serde_json::to_writer(writer, self).map_err(std::io::Error::other)
    }

    /// Load buffer state from a JSON file.
    pub fn load_from_file(path: &Path) -> std::io::Result<Self> {
        let file = File::open(path)?;
        let reader = BufReader::new(file);
        serde_json::from_reader(reader).map_err(std::io::Error::other)
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::mock::StepRng;

    fn make_dummy_sample(target: f32) -> Sample {
        Sample::new(
            vec![1.0, 0.0],
            vec![1.0, 0.0],
            vec![0.5],
            vec![1.0],
            vec![0.0],
            vec![0.0],
            target,
            false,
        )
    }

    fn make_dummy_query(id: usize, num_samples: usize) -> QueryExperience {
        let samples = (0..num_samples)
            .map(|i| make_dummy_sample(i as f32))
            .collect();
        QueryExperience::new(
            format!("query_{}", id),
            Some(format!("q_{}", id)),
            samples,
            id as u64,
        )
    }

    #[test]
    fn test_initial_growth_below_capacity() {
        let capacity = 5;
        let retrain_x = 2;
        let mut buffer = ReservoirReplayBuffer::new(capacity, retrain_x);

        for i in 1..=5 {
            let triggered = buffer.add_query(make_dummy_query(i, 2));
            assert_eq!(buffer.len(), i);
            assert_eq!(buffer.total_queries_seen, i);
            assert_eq!(triggered, i % retrain_x == 0);
        }

        assert_eq!(buffer.len(), 5);
        assert_eq!(buffer.total_sample_count(), 10);
    }

    #[test]
    fn test_reservoir_sampling_above_capacity() {
        let capacity = 10;
        let retrain_x = 5;
        let mut buffer = ReservoirReplayBuffer::new(capacity, retrain_x);

        for i in 1..=100 {
            buffer.add_query(make_dummy_query(i, 1));
            assert!(buffer.len() <= capacity);
            assert_eq!(buffer.total_queries_seen, i);
        }

        assert_eq!(buffer.len(), capacity);
        assert_eq!(buffer.total_queries_seen, 100);
    }

    #[test]
    fn test_retrain_trigger_cadence() {
        let mut buffer = ReservoirReplayBuffer::new(100, 10);
        let mut trigger_count = 0;

        for i in 1..=35 {
            if buffer.add_query(make_dummy_query(i, 1)) {
                trigger_count += 1;
                assert_eq!(i % 10, 0);
            }
        }

        assert_eq!(trigger_count, 3); // triggered at 10, 20, 30
    }

    #[test]
    fn test_sample_batch() {
        let mut buffer = ReservoirReplayBuffer::new(10, 5);
        buffer.add_query(make_dummy_query(1, 3));
        buffer.add_query(make_dummy_query(2, 2));

        assert_eq!(buffer.total_sample_count(), 5);
        let mut rng = StepRng::new(0, 1);
        let batch = buffer.sample_batch(4, &mut rng);
        assert_eq!(batch.len(), 4);
    }

    #[test]
    fn test_serialization_roundtrip() {
        let tmp_path = std::env::temp_dir().join("test_reservoir_replay.json");
        let mut buffer = ReservoirReplayBuffer::new(10, 2);
        buffer.add_query(make_dummy_query(1, 2));
        buffer.add_query(make_dummy_query(2, 3));

        buffer
            .save_to_file(&tmp_path)
            .expect("Failed to save buffer");
        let loaded =
            ReservoirReplayBuffer::load_from_file(&tmp_path).expect("Failed to load buffer");

        assert_eq!(loaded.capacity, buffer.capacity);
        assert_eq!(loaded.retrain_interval, buffer.retrain_interval);
        assert_eq!(loaded.total_queries_seen, buffer.total_queries_seen);
        assert_eq!(loaded.len(), buffer.len());
        assert_eq!(loaded.total_sample_count(), buffer.total_sample_count());

        let _ = std::fs::remove_file(tmp_path);
    }
}
