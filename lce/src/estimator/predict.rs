use std::sync::OnceLock;

use candle_core::Device;

use crate::is_lce_verbose;

pub(super) fn fallback_unseen_enabled() -> bool {
    static FALLBACK_UNSEEN: OnceLock<bool> = OnceLock::new();
    *FALLBACK_UNSEEN.get_or_init(|| {
        std::env::var("OPTD_FALLBACK_UNSEEN")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true)
    })
}

use crate::featurizer::Featurizer;
use crate::flow_loss::FlowCostModel;
use crate::jgmp_featurizer::JgmpFeaturizer;
use crate::model::{AnyModel, ModelConfig, ModelType};

use super::CardinalityEstimator;
use super::config::{EvalMetrics, LossType, SubplanQuery, canonical_cache_key};
use super::metrics::{collate_to_buf, eval_metrics};

/// Pre-sorted vocabulary used to reverse-decode one-hot feature tensors back into table and join names.
pub(super) struct SampleVocab {
    pub tables: Vec<String>,
    pub joins: Vec<String>,
}

impl SampleVocab {
    pub fn from_featurizer(featurizer: &Featurizer) -> Self {
        let mut tables: Vec<String> = featurizer.tables.iter().cloned().collect();
        tables.sort();
        let mut joins: Vec<String> = featurizer.joins.iter().cloned().collect();
        joins.sort();
        Self { tables, joins }
    }

    pub fn decode_tables_and_joins(
        &self,
        sample: &crate::training::Sample,
        featurizer: &Featurizer,
    ) -> (Vec<String>, Vec<String>) {
        let tables = if !sample.tables.is_empty() {
            sample.tables.clone()
        } else {
            decode_one_hot_names(
                &sample.t,
                &sample.tm,
                featurizer.max_tables,
                featurizer.table_features_len,
                &self.tables,
            )
        };
        let joins = if !sample.joins.is_empty() {
            sample.joins.clone()
        } else {
            decode_one_hot_names(
                &sample.j,
                &sample.jm,
                featurizer.max_joins,
                featurizer.join_features_len,
                &self.joins,
            )
        };
        (tables, joins)
    }
}

/// Decode masked one-hot rows (`max_slots x dim`) using a sorted vocabulary list.
pub(super) fn decode_one_hot_names(
    data: &[f32],
    mask: &[f32],
    max_slots: usize,
    dim: usize,
    vocab: &[String],
) -> Vec<String> {
    let mut decoded = Vec::new();
    if dim == 0 {
        return decoded;
    }
    for k in 0..max_slots {
        let off = k * dim;
        if off < data.len() && mask.get(off).copied().unwrap_or(0.0) > 0.0 {
            let slice = &data[off..off + dim.min(data.len() - off)];
            if let Some(idx) = slice.iter().position(|&v| v > 0.5)
                && let Some(name) = vocab.get(idx)
            {
                decoded.push(name.clone());
            }
        }
    }
    decoded
}

impl CardinalityEstimator {
    /// Return the total number of parameters in the active model.
    pub fn param_count(&self) -> usize {
        self.model.param_count()
    }

    /// Record newly observed executed tables and joins to track experience for cold-start fallback.
    pub fn record_experienced_features(&mut self, tables: &[String], joins: &[String]) -> bool {
        let newly_added = self.featurizer.record_experienced_features(tables, joins);
        if newly_added {
            self.clear_cache();
        }
        newly_added
    }

    /// Explicitly enable or disable experience tracking.
    pub fn set_check_experience(&mut self, check: bool) {
        self.featurizer.check_experience = check;
        self.clear_cache();
    }

    /// Explicitly enable or disable returning an error when unseen features are detected.
    pub fn set_fallback_unseen(&mut self, enable: bool) {
        self.fallback_unseen = enable;
        self.clear_cache();
    }

    fn estimate_uncached(
        &self,
        queries: &[SubplanQuery],
    ) -> Result<Vec<f64>, Box<dyn std::error::Error>> {
        if queries.is_empty() {
            return Ok(vec![]);
        }

        if let Some(ref jgmp_feat) = self.jgmp_featurizer {
            let start_total = std::time::Instant::now();
            let start_feat = std::time::Instant::now();
            let mut comp_graphs: Vec<crate::jgmp_featurizer::JgmpGraph> =
                Vec::with_capacity(queries.len());
            let mut comp_ranges: Vec<(usize, usize)> = Vec::with_capacity(queries.len());
            let split_components = matches!(self.model_cfg.model_type, ModelType::Jgmp);
            let mut unseen_tables = 0u64;
            let mut unseen_joins = 0u64;
            for q in queries {
                let (ut, uj) = jgmp_feat.count_unseen(&q.tables, &q.joins);
                unseen_tables += ut;
                unseen_joins += uj;
            }
            super::record_unseen_stats(unseen_tables, unseen_joins, 0);
            if self.fallback_unseen && (unseen_tables > 0 || unseen_joins > 0) {
                return Err(format!(
                    "Unseen features detected in JGMP query sub-plan (tables={unseen_tables}, joins={unseen_joins})"
                )
                .into());
            }

            for q in queries {
                let g = jgmp_feat.featurize_subplan(&q.tables, &q.predicates, &q.joins, 0.0);
                let start_idx = comp_graphs.len();
                if split_components {
                    comp_graphs.extend(g.into_connected_components());
                } else {
                    comp_graphs.push(g);
                }
                comp_ranges.push((start_idx, comp_graphs.len()));
            }
            let feat_elapsed = start_feat.elapsed();

            let start_infer = std::time::Instant::now();
            let graph_refs: Vec<&crate::jgmp_featurizer::JgmpGraph> = comp_graphs.iter().collect();
            let num_joins = self
                .model_cfg
                .jgmp_cfg
                .as_ref()
                .map(|c| c.num_joins)
                .unwrap_or_else(|| jgmp_feat.num_joins());
            let batch = crate::jgmp_featurizer::JgmpBatch::from_graphs(
                &graph_refs,
                num_joins,
                self.model.device(),
            )?;
            let raw: Vec<f32> = self
                .model
                .forward_jgmp(&batch)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let infer_elapsed = start_infer.elapsed();
            let total_elapsed = start_total.elapsed();

            if is_lce_verbose() {
                let model_name = match self.model_cfg.model_type {
                    ModelType::Jgmp => "JGMP",
                    _ => "Graph",
                };
                println!(
                    "[Native {}] Batch size {}: Featurization = {:.3}ms | Inference = {:.3}ms | Total = {:.3}ms",
                    model_name,
                    queries.len(),
                    feat_elapsed.as_secs_f64() * 1000.0,
                    infer_elapsed.as_secs_f64() * 1000.0,
                    total_elapsed.as_secs_f64() * 1000.0,
                );
            }

            return Ok(comp_ranges
                .into_iter()
                .map(|(start, end)| {
                    raw[start..end]
                        .iter()
                        .map(|&v| {
                            let log_c = if v.is_finite() {
                                (v as f64).clamp(0.0, 30.0)
                            } else {
                                0.0
                            };
                            log_c.exp().max(1.0)
                        })
                        .product::<f64>()
                        .max(1.0)
                })
                .collect());
        }

        let start_total = std::time::Instant::now();
        let start_feat = std::time::Instant::now();
        let feat_dicts: Vec<_> = queries
            .iter()
            .map(|q| {
                self.featurizer.get_features_from_json(
                    q.query_name.as_deref(),
                    &q.tables,
                    &q.predicates,
                    &q.joins,
                )
            })
            .collect();
        let feat_elapsed = start_feat.elapsed();

        let mut unseen_tables = 0u64;
        let mut unseen_joins = 0u64;
        let mut unseen_preds = 0u64;
        for fd in &feat_dicts {
            unseen_tables += fd.unseen_tables;
            unseen_joins += fd.unseen_joins;
            unseen_preds += fd.unseen_predicates;
        }
        super::record_unseen_stats(unseen_tables, unseen_joins, unseen_preds);

        let fallback_unseen = self.fallback_unseen;

        if fallback_unseen && feat_dicts.iter().any(|fd| fd.has_unseen) {
            return Err("Unseen features detected in query sub-plan".into());
        }

        let start_infer = std::time::Instant::now();

        let (buf, max_t, t_dim, max_p, p_dim, max_j, j_dim) = collate_to_buf(&feat_dicts);
        let raw: Vec<f32> = self.model.forward_slice(
            queries.len(),
            &buf.table,
            max_t,
            t_dim,
            &buf.tmask,
            &buf.pred,
            max_p,
            p_dim,
            &buf.pmask,
            &buf.join,
            max_j,
            j_dim,
            &buf.jmask,
        );

        let infer_elapsed = start_infer.elapsed();
        let total_elapsed = start_total.elapsed();
        let overhead_elapsed = total_elapsed.saturating_sub(feat_elapsed + infer_elapsed);

        if is_lce_verbose() {
            println!(
                "[Native MSCN] Batch size {}: Featurization = {:.3}ms | Inference = {:.3}ms | Overhead = {:.3}ms | Total = {:.3}ms",
                queries.len(),
                feat_elapsed.as_secs_f64() * 1000.0,
                infer_elapsed.as_secs_f64() * 1000.0,
                overhead_elapsed.as_secs_f64() * 1000.0,
                total_elapsed.as_secs_f64() * 1000.0,
            );
        }

        Ok(raw
            .iter()
            .map(|&v| self.featurizer.unnormalize(v as f64, None).max(1.0))
            .collect())
    }

    /// Estimate cardinality for a batch of subplans with canonical caching.
    pub fn estimate(
        &self,
        queries: &[SubplanQuery],
    ) -> Result<Vec<f64>, Box<dyn std::error::Error>> {
        if queries.is_empty() {
            return Ok(vec![]);
        }

        if !self.enable_cache {
            return self.estimate_uncached(queries);
        }

        if queries.len() == 1 {
            let key = canonical_cache_key(&queries[0]);
            if let Ok(guard) = self.cache.read()
                && let Some(&val) = guard.get(&key)
            {
                return Ok(vec![val]);
            }
            let res = self.estimate_uncached(queries)?[0];
            if let Ok(mut guard) = self.cache.write() {
                guard.insert(key, res);
            }
            return Ok(vec![res]);
        }

        let keys: Vec<String> = queries.iter().map(canonical_cache_key).collect();
        let mut results: Vec<Option<f64>> = vec![None; queries.len()];
        let mut missing_indices = Vec::new();

        if let Ok(guard) = self.cache.read() {
            for (i, key) in keys.iter().enumerate() {
                if let Some(&val) = guard.get(key) {
                    results[i] = Some(val);
                } else {
                    missing_indices.push(i);
                }
            }
        } else {
            missing_indices = (0..queries.len()).collect();
        }

        if missing_indices.is_empty() {
            return Ok(results.into_iter().map(|v| v.unwrap()).collect());
        }

        let missing_queries: Vec<SubplanQuery> = missing_indices
            .iter()
            .map(|&i| queries[i].clone())
            .collect();
        let missing_estimates = self.estimate_uncached(&missing_queries)?;

        if let Ok(mut guard) = self.cache.write() {
            for (&idx, est) in missing_indices.iter().zip(missing_estimates.iter()) {
                guard.insert(keys[idx].clone(), *est);
                results[idx] = Some(*est);
            }
        } else {
            for (&idx, est) in missing_indices.iter().zip(missing_estimates.iter()) {
                results[idx] = Some(*est);
            }
        }

        Ok(results.into_iter().map(|v| v.unwrap()).collect())
    }

    pub fn estimate_batch(
        &self,
        queries: &[SubplanQuery],
    ) -> Result<Vec<f64>, Box<dyn std::error::Error>> {
        if queries.is_empty() {
            return Ok(vec![]);
        }

        if self.jgmp_featurizer.is_some() {
            return self.estimate(queries);
        }

        let warmed_up_sizes = [4096, 1024, 512, 128, 16, 1];
        let mut target_size = queries.len();

        for &size in warmed_up_sizes.iter().rev() {
            if queries.len() <= size {
                target_size = size;
                break;
            }
        }

        let mut padded_queries = queries.to_vec();
        if target_size > queries.len() {
            let padding_query = queries[0].clone();
            padded_queries.resize(target_size, padding_query);
        }

        let mut results = self.estimate(&padded_queries)?;
        results.truncate(queries.len());
        Ok(results)
    }

    /// Estimate cardinality for a single subplan.
    pub fn estimate_one(&self, query: &SubplanQuery) -> Result<f64, Box<dyn std::error::Error>> {
        Ok(self.estimate(std::slice::from_ref(query))?[0])
    }

    pub fn trained_at(&self) -> f64 {
        self.trained_at
    }
    pub fn featurizer(&self) -> &Featurizer {
        &self.featurizer
    }
    pub fn model_config(&self) -> &ModelConfig {
        &self.model_cfg
    }
    pub fn jgmp_featurizer(&self) -> Option<&JgmpFeaturizer> {
        self.jgmp_featurizer.as_ref()
    }

    /// Set Robust-MSCN query feature masking probability (`query_mask_p`).
    pub fn set_query_mask_p(&mut self, p: f64) {
        self.model_cfg.query_mask_p = p.clamp(0.0, 0.99);
    }

    /// Install exact base-table row counts on the JGMP featurizer and invalidate caches.
    pub fn set_jgmp_table_row_counts(&mut self, counts: std::collections::HashMap<String, f64>) {
        if let Some(ref mut jgmp) = self.jgmp_featurizer {
            jgmp.table_row_counts = counts;
            jgmp.clear_node_cache();
        }
        self.clear_cache();
    }

    /// Register dynamic primary-key and foreign-key constraints on the JGMP featurizer,
    /// re-expanding known joins for FK-FK canonicalization and invalidating caches.
    pub fn set_jgmp_constraints(
        &mut self,
        primary_keys: &[(String, String)],
        foreign_keys: &[(String, String, String, String)],
    ) {
        if let Some(ref mut jgmp) = self.jgmp_featurizer {
            for (table, col) in primary_keys {
                jgmp.register_primary_key(table, col);
            }
            for (fk_table, fk_col, pk_table, pk_col) in foreign_keys {
                jgmp.register_foreign_key(fk_table, fk_col, pk_table, pk_col);
            }
            let existing_joins: Vec<String> = jgmp.id_to_join.iter().skip(1).cloned().collect();
            for j in &existing_joins {
                jgmp.register_join_with_fk_expansion(j);
            }
            jgmp.clear_node_cache();
        }
        self.clear_cache();
    }

    /// Set the in-memory sample context (used for dynamic sample bitmap calculation).
    pub fn set_sample_context(
        &mut self,
        ctx: std::sync::Arc<crate::sample_evaluator::SampleContext>,
    ) {
        self.featurizer.sample_context = Some(ctx.clone());
        if let Some(ref mut jgmp) = self.jgmp_featurizer {
            jgmp.sample_ctx = Some(ctx);
            jgmp.clear_node_cache();
        }
        self.clear_cache();
    }

    /// Attach or clear an optional live PostgreSQL single-table estimator for JGMP/Hybrid node
    /// `log_cardinality` features (`use_pg_estimates` is false unless explicitly enabled).
    pub fn set_jgmp_pg_estimator(
        &mut self,
        estimator: Option<crate::jgmp_featurizer::PgSingleTableEstimator>,
    ) {
        if let Some(ref mut jgmp) = self.jgmp_featurizer {
            jgmp.use_pg_estimates = estimator.is_some();
            jgmp.pg_single_table_estimator = estimator;
            jgmp.clear_node_cache();
        }
        self.clear_cache();
    }

    /// Get the in-memory sample context if available (checking both MSCN and JGMP featurizers).
    pub fn sample_context(&self) -> Option<std::sync::Arc<crate::sample_evaluator::SampleContext>> {
        self.featurizer.sample_context.clone().or_else(|| {
            self.jgmp_featurizer
                .as_ref()
                .and_then(|jgmp| jgmp.sample_ctx.clone())
        })
    }

    /// Clear all cached sub-plan estimates.
    pub fn clear_cache(&self) {
        if let Ok(mut guard) = self.cache.write() {
            guard.clear();
        }
    }

    /// Enable or disable sub-plan estimate caching.
    pub fn set_enable_cache(&mut self, enable: bool) {
        self.enable_cache = enable;
    }

    /// Return whether caching is enabled.
    pub fn is_cache_enabled(&self) -> bool {
        self.enable_cache
    }

    /// Return the number of cached sub-plan estimates.
    pub fn cache_size(&self) -> usize {
        self.cache.read().map(|g| g.len()).unwrap_or(0)
    }

    /// Configure loss settings (used by online replay retraining).
    pub fn set_loss_config(
        &mut self,
        loss_type: LossType,
        flow_cost_model: FlowCostModel,
        normalize_flow_loss: bool,
        flow_batch_size: usize,
    ) {
        self.loss_type = loss_type;
        self.flow_cost_model = flow_cost_model;
        self.normalize_flow_loss = normalize_flow_loss;
        self.flow_batch_size = flow_batch_size.max(1);

        let want_setconv_flow =
            loss_type == LossType::FlowLoss && self.model_cfg.model_type == ModelType::Mscn;
        if self.trained_at == 0.0 && self.model_cfg.use_setconv_flow != want_setconv_flow {
            self.model_cfg.use_setconv_flow = want_setconv_flow;
            let dev = self.model.device().clone();
            self.model = AnyModel::new(self.model_cfg.clone(), dev);
            self.clear_cache();
        }
    }

    /// Set relative weights for combined FlowLoss + auxiliary MSE cardinality anchor.
    pub fn set_flow_loss_weights(&mut self, flow_weight: f64, flow_mse_weight: f64) {
        self.flow_weight = flow_weight.max(0.0);
        self.flow_mse_weight = flow_mse_weight.max(0.0);
    }

    pub(super) fn active_pred_dim(&self) -> usize {
        self.featurizer.max_pred_len
    }

    /// Evaluate the model on a given slice of samples and return Q-error metrics.
    pub fn evaluate_samples(
        &self,
        samples: &[crate::training::Sample],
        batch_size: usize,
        dev: Device,
    ) -> EvalMetrics {
        let t_dim = self.featurizer.table_features_len;
        let p_dim = self.active_pred_dim();
        let j_dim = self.featurizer.join_features_len;
        let max_t = self.featurizer.max_tables;
        let max_p = self.featurizer.max_preds;
        let max_j = self.featurizer.max_joins;

        eval_metrics(
            &self.model,
            samples,
            &self.featurizer,
            max_t,
            t_dim,
            max_p,
            p_dim,
            max_j,
            j_dim,
            batch_size,
            &dev,
        )
    }

    /// Predict the cardinality for a single `Sample` and return `(predicted, actual)`.
    pub fn predict_sample(&self, sample: &crate::training::Sample, _dev: Device) -> (f64, f64) {
        let t_dim = self.featurizer.table_features_len;
        let p_dim = self.active_pred_dim();
        let j_dim = self.featurizer.join_features_len;
        let max_t = self.featurizer.max_tables;
        let max_p = self.featurizer.max_preds;
        let max_j = self.featurizer.max_joins;

        let actual = self.featurizer.unnormalize(sample.y as f64, None).max(1.0);

        if let Some(ref jf) = self.jgmp_featurizer {
            let vocab = SampleVocab::from_featurizer(&self.featurizer);
            let (tables, joins) = vocab.decode_tables_and_joins(sample, &self.featurizer);

            let graph = jf.featurize_subplan(&tables, &sample.predicates, &joins, 0.0);
            let components = if matches!(self.model_cfg.model_type, ModelType::Jgmp) {
                graph.into_connected_components()
            } else {
                vec![graph]
            };
            let comp_refs: Vec<&crate::jgmp_featurizer::JgmpGraph> = components.iter().collect();
            let num_joins = self
                .model_cfg
                .jgmp_cfg
                .as_ref()
                .map(|c| c.num_joins)
                .unwrap_or_else(|| jf.num_joins());

            if let Ok(batch) = crate::jgmp_featurizer::JgmpBatch::from_graphs(
                &comp_refs,
                num_joins,
                self.model.device(),
            ) && let Ok(raw_tensor) = self.model.forward_jgmp(&batch)
                && let Ok(raw_vec) = raw_tensor.flatten_all().and_then(|t| t.to_vec1::<f32>())
                && !raw_vec.is_empty()
            {
                let pred = raw_vec
                    .iter()
                    .map(|&v| {
                        let fv = v as f64;
                        if fv.is_finite() {
                            fv.clamp(0.0, 30.0).exp().max(1.0)
                        } else {
                            1.0
                        }
                    })
                    .product::<f64>()
                    .max(1.0);
                return (pred, actual);
            }
        }

        let preds = self.model.forward_slice(
            1, &sample.t, max_t, t_dim, &sample.tm, &sample.p, max_p, p_dim, &sample.pm, &sample.j,
            max_j, j_dim, &sample.jm,
        );
        let pred = if let Some(&pr) = preds.first() {
            self.featurizer.unnormalize(pr as f64, None).max(1.0)
        } else {
            actual
        };

        (pred, actual)
    }

    /// Re-featurize a stored `Sample` using the given `Featurizer` state (preserving target `y`,
    /// weight, and raw query metadata).
    pub fn refresh_sample_with_featurizer(
        featurizer: &crate::featurizer::Featurizer,
        sample: &crate::training::Sample,
    ) -> crate::training::Sample {
        if sample.tables.is_empty() {
            return sample.clone();
        }
        let fd = featurizer.get_features_from_json(
            None,
            &sample.tables,
            &sample.predicates,
            &sample.joins,
        );
        let p_dim = featurizer.max_pred_len;
        let (max_t, t_dim) = (featurizer.max_tables, featurizer.table_features_len);
        let max_p = featurizer.max_preds;
        let (max_j, j_dim) = (featurizer.max_joins, featurizer.join_features_len);

        crate::training::Sample::from_feature_dict(
            &fd, sample.y, max_t, t_dim, max_p, p_dim, max_j, j_dim,
        )
        .with_weight_and_heuristic(sample.weight, sample.is_heuristic)
        .with_query_features(
            sample.tables.clone(),
            sample.joins.clone(),
            sample.predicates.clone(),
        )
    }

    /// Re-featurize a stored `Sample` using the current `Featurizer` state.
    pub fn refresh_sample(&self, sample: &crate::training::Sample) -> crate::training::Sample {
        Self::refresh_sample_with_featurizer(&self.featurizer, sample)
    }
}
