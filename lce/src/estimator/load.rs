use std::collections::HashMap;
use std::path::Path;

use crate::featurizer::{Featurizer, FeaturizerConfig};
use crate::flow_loss::FlowCostModel;
use crate::jgmp_featurizer::JgmpFeaturizer;
use crate::model::{AnyModel, ModelConfig, ModelType};

use super::CardinalityEstimator;
use super::config::{
    BitmapType, CHECKPOINT_FORMAT_VERSION, Checkpoint, EstimatorConfig, LossType, SubplanQuery,
    default_device, default_enable_cache, default_flow_mse_weight, default_flow_weight,
    default_loss_type, default_selfsupervised_factor,
};

fn configure_featurizer_bitmaps(feat_cfg: &mut FeaturizerConfig, bitmap_type: BitmapType) {
    match bitmap_type {
        BitmapType::Sample => {
            feat_cfg.sample_bitmap = true;
            feat_cfg.join_bitmap = false;
        }
        BitmapType::Join => {
            feat_cfg.sample_bitmap = false;
            feat_cfg.join_bitmap = true;
        }
        BitmapType::None => {
            feat_cfg.sample_bitmap = false;
            feat_cfg.join_bitmap = false;
        }
    }
}

fn load_cold_start_graph_state(
    path: &Path,
    bitmap_size: usize,
) -> Result<(JgmpFeaturizer, Featurizer, ModelConfig), Box<dyn std::error::Error>> {
    if path.exists() {
        let content = std::fs::read_to_string(path)?;
        let ckpt: Checkpoint = serde_json::from_str(&content)?;
        if ckpt.format_version != CHECKPOINT_FORMAT_VERSION {
            return Err(format!(
                "unsupported checkpoint format version {} (expected {CHECKPOINT_FORMAT_VERSION}); please retrain the checkpoint",
                ckpt.format_version
            )
            .into());
        }
        let mut jf = ckpt
            .jgmp_featurizer
            .unwrap_or_else(|| JgmpFeaturizer::new(bitmap_size));
        jf.bitmap_size = bitmap_size;
        for (alias, table) in &ckpt.featurizer.aliases {
            jf.register_alias(alias, table);
        }
        for table in &ckpt.featurizer.tables {
            jf.register_table(table);
        }
        for j in &ckpt.featurizer.seen_joins {
            jf.get_or_register_join(j);
        }
        jf.reload_samples();
        let mut df = Featurizer::from_state(ckpt.featurizer, FeaturizerConfig::default());
        df.init_feature_mapping();
        df.seen_tabs.clear();
        df.seen_joins.clear();
        df.seen_preds.clear();
        df.seen_like_preds.clear();
        df.check_experience = true;
        Ok((jf, df, ckpt.model_cfg))
    } else {
        let mut jf = JgmpFeaturizer::new(bitmap_size);
        jf.reload_samples();
        let mut df = Featurizer::new(FeaturizerConfig::default());
        df.init_feature_mapping();
        Ok((jf, df, ModelConfig::default()))
    }
}

impl CardinalityEstimator {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn from_parts(
        model: AnyModel,
        featurizer: Featurizer,
        jgmp_featurizer: Option<JgmpFeaturizer>,
        model_cfg: ModelConfig,
        loss_type: LossType,
        flow_cost_model: FlowCostModel,
        normalize_flow_loss: bool,
        flow_weight: f64,
        flow_mse_weight: f64,
        flow_batch_size: usize,
        trained_at: f64,
    ) -> Self {
        Self {
            model,
            featurizer,
            jgmp_featurizer,
            model_cfg,
            loss_type,
            flow_cost_model,
            normalize_flow_loss,
            flow_weight,
            flow_mse_weight,
            flow_batch_size,
            selfsupervised_factor: default_selfsupervised_factor(),
            trained_at,
            cache: std::sync::RwLock::new(HashMap::new()),
            enable_cache: default_enable_cache(),
            fallback_unseen: super::predict::fallback_unseen_enabled(),
            unseen_tables: std::sync::atomic::AtomicU64::new(0),
            unseen_joins: std::sync::atomic::AtomicU64::new(0),
            unseen_predicates: std::sync::atomic::AtomicU64::new(0),
        }
    }

    pub(super) fn from_default_parts(
        model: AnyModel,
        featurizer: Featurizer,
        jgmp_featurizer: Option<JgmpFeaturizer>,
        model_cfg: ModelConfig,
        trained_at: f64,
    ) -> Self {
        Self::from_parts(
            model,
            featurizer,
            jgmp_featurizer,
            model_cfg,
            LossType::Mse,
            FlowCostModel::HashJoin,
            true,
            default_flow_weight(),
            default_flow_mse_weight(),
            1,
            trained_at,
        )
    }

    /// Persist the estimator to a JSON checkpoint file.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), Box<dyn std::error::Error>> {
        let weights = self.model.collect_weights();
        let ckpt = Checkpoint {
            format_version: CHECKPOINT_FORMAT_VERSION,
            model_cfg: self.model_cfg.clone(),
            featurizer: self.featurizer.to_state(),
            featurizer_cfg: Some(self.featurizer.cfg.clone()),
            fallback_unseen: Some(self.fallback_unseen),
            check_experience: Some(self.featurizer.check_experience),
            jgmp_featurizer: self.jgmp_featurizer.clone(),
            sample_context: self.sample_context().map(|arc| (*arc).clone()),
            weights,
            trained_at: self.trained_at,
        };
        if let Some(parent) = path.as_ref().parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let json = serde_json::to_string_pretty(&ckpt)?;
        std::fs::write(path, json)?;
        Ok(())
    }

    /// Load a self-describing JSON checkpoint, preserving its saved featurizer config,
    /// experience/fallback settings, and embedded `SampleContext`.
    pub fn load_checkpoint(path: impl AsRef<Path>) -> Result<Self, Box<dyn std::error::Error>> {
        Self::load(path, BitmapType::None)
    }

    /// Load a previously saved estimator from a JSON checkpoint file.
    pub fn load(
        path: impl AsRef<Path>,
        bitmap_type: BitmapType,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let content = std::fs::read_to_string(path)?;
        let ckpt: Checkpoint = serde_json::from_str(&content)?;
        if ckpt.format_version != CHECKPOINT_FORMAT_VERSION {
            return Err(format!(
                "unsupported checkpoint format version {} (expected {CHECKPOINT_FORMAT_VERSION}); please retrain the checkpoint",
                ckpt.format_version
            )
            .into());
        }
        let mut feat_cfg = if let Some(saved_cfg) = ckpt.featurizer_cfg {
            let mut cfg = saved_cfg;
            if bitmap_type != BitmapType::None {
                configure_featurizer_bitmaps(&mut cfg, bitmap_type);
            }
            cfg
        } else {
            let mut cfg = FeaturizerConfig::default();
            configure_featurizer_bitmaps(&mut cfg, bitmap_type);
            cfg
        };
        let _ = &mut feat_cfg;

        let embedded_ctx = ckpt.sample_context.map(std::sync::Arc::new);
        let mut featurizer = if let Some(ref arc_ctx) = embedded_ctx {
            Featurizer::from_state_with_sample_context(
                ckpt.featurizer,
                feat_cfg,
                Some(std::sync::Arc::clone(arc_ctx)),
            )
        } else {
            Featurizer::from_state(ckpt.featurizer, feat_cfg)
        };
        featurizer.init_feature_mapping();

        let device = default_device();
        let mut model = AnyModel::new(ckpt.model_cfg.clone(), device);
        model.load_state_dict(&ckpt.weights)?;

        let mut jgmp_featurizer = ckpt.jgmp_featurizer;
        if let Some(ref mut jgmp_feat) = jgmp_featurizer {
            if let Some(ref arc_ctx) = embedded_ctx {
                jgmp_feat.sample_ctx = Some(std::sync::Arc::clone(arc_ctx));
            } else {
                jgmp_feat.reload_samples();
            }
        }

        let mut estimator = Self::from_default_parts(
            model,
            featurizer,
            jgmp_featurizer,
            ckpt.model_cfg,
            ckpt.trained_at,
        );
        if let Some(arc_ctx) = embedded_ctx {
            estimator.set_sample_context(arc_ctx);
        }
        if let Some(ce) = ckpt.check_experience {
            estimator.set_check_experience(ce);
        }
        if let Some(fb) = ckpt.fallback_unseen {
            estimator.set_fallback_unseen(fb);
        }

        // Warm up Candle CUDA kernels on GPU runs using a table present in the loaded model.
        if default_device().is_cuda()
            && let Some(warmup_table) =
                estimator
                    .featurizer
                    .tables
                    .iter()
                    .next()
                    .cloned()
                    .or_else(|| {
                        estimator
                            .jgmp_featurizer
                            .as_ref()
                            .and_then(|jf| jf.id_to_table.get(1).cloned())
                    })
        {
            let dummy_query = SubplanQuery {
                query_name: None,
                tables: vec![warmup_table],
                predicates: vec![],
                joins: vec![],
            };
            let _ = estimator.estimate_batch(&vec![dummy_query.clone(); 16]);
            let _ = estimator.estimate_one(&dummy_query);
            estimator.clear_cache();
        }

        Ok(estimator)
    }

    /// Load featurizer structure from checkpoint and instantiate a fresh neural network
    /// with random weights (cold start / zero prior training data).
    pub fn load_cold_start(
        path: impl AsRef<Path>,
        bitmap_type: BitmapType,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        Self::load_cold_start_custom(path, bitmap_type, None, None)
    }

    /// Load featurizer structure from a checkpoint with custom architecture overrides
    /// initialized to fresh random weights (cold start).
    pub fn load_cold_start_custom(
        path: impl AsRef<Path>,
        bitmap_type: BitmapType,
        hid_units: Option<i64>,
        num_hidden_layers: Option<i64>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let content = std::fs::read_to_string(path)?;
        let ckpt: Checkpoint = serde_json::from_str(&content)?;
        let mut feat_cfg = FeaturizerConfig::default();
        configure_featurizer_bitmaps(&mut feat_cfg, bitmap_type);

        let mut featurizer = Featurizer::from_state(ckpt.featurizer, feat_cfg);
        featurizer.init_feature_mapping();
        featurizer.seen_tabs.clear();
        featurizer.seen_joins.clear();
        featurizer.seen_preds.clear();
        featurizer.seen_like_preds.clear();
        featurizer.check_experience = true;

        let loss_type = default_loss_type();

        let mut model_cfg = ckpt.model_cfg;
        model_cfg.sample_feats = featurizer.table_features_len as i64;
        model_cfg.predicate_feats = featurizer.max_pred_len as i64;
        model_cfg.join_feats = featurizer.join_features_len as i64;
        model_cfg.max_tables = featurizer.max_tables;
        model_cfg.max_preds = featurizer.max_preds;
        model_cfg.max_joins = featurizer.max_joins;

        if let Some(h) = hid_units {
            model_cfg.hid_units = h;
            model_cfg.other_hid_units = Some(h);
        }
        if let Some(l) = num_hidden_layers {
            model_cfg.num_hidden_layers = l;
        }
        model_cfg.use_setconv_flow = loss_type == LossType::FlowLoss;

        let model = AnyModel::new(model_cfg.clone(), default_device());
        Ok(Self::from_parts(
            model,
            featurizer,
            None,
            model_cfg,
            loss_type,
            FlowCostModel::HashJoin,
            true,
            default_flow_weight(),
            default_flow_mse_weight(),
            1,
            0.0,
        ))
    }

    /// Load featurizer from checkpoint and instantiate a Tiny-MSCN.
    pub fn load_cold_start_tiny(
        path: impl AsRef<Path>,
        bitmap_type: BitmapType,
        hid_units: i64,
        num_layers: i64,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        Self::load_cold_start_custom(path, bitmap_type, Some(hid_units), Some(num_layers))
    }

    /// Load featurizer structure and instantiate a fresh JGMP neural network (cold start).
    pub fn load_cold_start_jgmp(
        path: impl AsRef<Path>,
        bitmap_size: usize,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let (jgmp_feat, dummy_feat, mut model_cfg) =
            load_cold_start_graph_state(path.as_ref(), bitmap_size)?;

        let num_tables = jgmp_feat.num_tables();
        let num_joins = jgmp_feat.num_joins().max(256);
        let jgmp_cfg = model_cfg
            .jgmp_cfg
            .unwrap_or_else(|| crate::jgmp_model::JgmpModelConfig {
                num_tables,
                num_joins,
                bitmap_size,
                ..Default::default()
            });

        let jgmp_model = crate::jgmp_model::JgmpModel::new(jgmp_cfg.clone(), default_device());
        model_cfg.model_type = ModelType::Jgmp;
        model_cfg.jgmp_cfg = Some(jgmp_cfg);

        Ok(Self::from_default_parts(
            AnyModel::Jgmp(jgmp_model),
            dummy_feat,
            Some(jgmp_feat),
            model_cfg,
            0.0,
        ))
    }

    /// Instantiate a cold-start MSCN estimator directly from a prepared `Featurizer`.
    pub fn new_cold_start_from_featurizer(
        mut featurizer: Featurizer,
        hid_units: Option<i64>,
        num_hidden_layers: Option<i64>,
    ) -> Self {
        featurizer.init_feature_mapping();
        let loss_type = default_loss_type();
        let h = hid_units.unwrap_or(128);
        let l = num_hidden_layers.unwrap_or(2);
        let model_cfg = ModelConfig {
            hid_units: h,
            other_hid_units: Some(h),
            num_hidden_layers: l,
            sample_feats: featurizer.table_features_len as i64,
            predicate_feats: featurizer.max_pred_len as i64,
            join_feats: featurizer.join_features_len as i64,
            max_tables: featurizer.max_tables,
            max_preds: featurizer.max_preds,
            max_joins: featurizer.max_joins,
            model_type: ModelType::Mscn,
            use_setconv_flow: loss_type == LossType::FlowLoss,
            ..ModelConfig::default()
        };

        let model = AnyModel::new(model_cfg.clone(), default_device());
        Self::from_parts(
            model,
            featurizer,
            None,
            model_cfg,
            loss_type,
            FlowCostModel::HashJoin,
            true,
            default_flow_weight(),
            default_flow_mse_weight(),
            1,
            0.0,
        )
    }

    /// Instantiate a cold-start MSCN estimator directly from runtime schema metadata
    /// without requiring a pre-existing checkpoint file.
    pub fn new_cold_start_from_schema(
        tables: &[String],
        column_stats: HashMap<String, crate::featurizer::ColumnStat>,
        joins: &[String],
        bitmap_type: BitmapType,
        hid_units: Option<i64>,
        num_hidden_layers: Option<i64>,
    ) -> Self {
        let mut feat_cfg = FeaturizerConfig::default();
        configure_featurizer_bitmaps(&mut feat_cfg, bitmap_type);

        let mut featurizer = Featurizer::new(feat_cfg);
        for t in tables {
            let norm = t.trim().to_lowercase();
            if !norm.is_empty() {
                featurizer.tables.insert(norm.clone());
                featurizer.aliases.entry(norm.clone()).or_insert(norm);
            }
        }
        featurizer.column_stats = column_stats;
        for j in joins {
            featurizer.joins.insert(j.clone());
        }
        // Leave min_val/max_val on a sane log-cardinality range for cold start.
        featurizer.min_val = 0.0;
        featurizer.max_val = 20.0;
        featurizer.max_tables = tables.len().max(8);
        featurizer.max_preds = 32;
        featurizer.max_joins = joins.len().max(16);
        featurizer.init_feature_mapping();
        featurizer.seen_tabs.clear();
        featurizer.seen_joins.clear();
        featurizer.seen_preds.clear();
        featurizer.seen_like_preds.clear();
        featurizer.check_experience = true;

        let loss_type = default_loss_type();
        let h = hid_units.unwrap_or(128);
        let l = num_hidden_layers.unwrap_or(2);
        let model_cfg = ModelConfig {
            hid_units: h,
            other_hid_units: Some(h),
            num_hidden_layers: l,
            sample_feats: featurizer.table_features_len as i64,
            predicate_feats: featurizer.max_pred_len as i64,
            join_feats: featurizer.join_features_len as i64,
            max_tables: featurizer.max_tables,
            max_preds: featurizer.max_preds,
            max_joins: featurizer.max_joins,
            model_type: ModelType::Mscn,
            use_setconv_flow: loss_type == LossType::FlowLoss,
            ..ModelConfig::default()
        };

        let model = AnyModel::new(model_cfg.clone(), default_device());
        Self::from_parts(
            model,
            featurizer,
            None,
            model_cfg,
            loss_type,
            FlowCostModel::HashJoin,
            true,
            default_flow_weight(),
            default_flow_mse_weight(),
            1,
            0.0,
        )
    }

    /// Instantiate a cold-start JGMP estimator directly from runtime table metadata
    /// without requiring a pre-existing checkpoint file.
    pub fn new_cold_start_jgmp_from_schema(
        tables: &[String],
        joins: &[String],
        bitmap_size: usize,
    ) -> Self {
        Self::new_cold_start_jgmp_from_schema_with_constraints(tables, joins, bitmap_size, &[], &[])
    }

    /// Instantiate a cold-start JGMP estimator with explicit primary-key and foreign-key
    /// constraints registered before join expansion.
    pub fn new_cold_start_jgmp_from_schema_with_constraints(
        tables: &[String],
        joins: &[String],
        bitmap_size: usize,
        primary_keys: &[(String, String)],
        foreign_keys: &[(String, String, String, String)],
    ) -> Self {
        let mut jgmp_feat = JgmpFeaturizer::new_empty(bitmap_size);
        let mut dummy_feat = Featurizer::new_with_sample_context(FeaturizerConfig::default(), None);
        for t in tables {
            let norm = t.trim().to_lowercase();
            if !norm.is_empty() {
                jgmp_feat.register_table(&norm);
                jgmp_feat.register_alias(&norm, &norm);
                dummy_feat.tables.insert(norm.clone());
                dummy_feat.aliases.entry(norm.clone()).or_insert(norm);
            }
        }
        for (table, col) in primary_keys {
            jgmp_feat.register_primary_key(table, col);
        }
        for (fk_table, fk_col, pk_table, pk_col) in foreign_keys {
            jgmp_feat.register_foreign_key(fk_table, fk_col, pk_table, pk_col);
        }
        for j in joins {
            jgmp_feat.register_join_with_fk_expansion(j);
            dummy_feat.joins.insert(j.clone());
        }
        dummy_feat.min_val = 0.0;
        dummy_feat.max_val = 20.0;
        dummy_feat.init_feature_mapping();
        dummy_feat.seen_tabs.clear();
        dummy_feat.seen_joins.clear();
        dummy_feat.seen_preds.clear();
        dummy_feat.seen_like_preds.clear();
        dummy_feat.check_experience = true;

        let num_tables = jgmp_feat.num_tables().max(1);
        let num_joins = jgmp_feat.num_joins().max(256);
        let jgmp_cfg = crate::jgmp_model::JgmpModelConfig {
            num_tables,
            num_joins,
            bitmap_size,
            ..Default::default()
        };
        let jgmp_model = crate::jgmp_model::JgmpModel::new(jgmp_cfg.clone(), default_device());
        let model_cfg = ModelConfig {
            model_type: ModelType::Jgmp,
            jgmp_cfg: Some(jgmp_cfg),
            ..Default::default()
        };

        Self::from_default_parts(
            AnyModel::Jgmp(jgmp_model),
            dummy_feat,
            Some(jgmp_feat),
            model_cfg,
            0.0,
        )
    }

    /// Train a default model and save it to `path` if the checkpoint does not exist.
    pub fn load_or_train(
        path: impl AsRef<Path>,
        bitmap_type: BitmapType,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let path = path.as_ref();
        if path.exists() {
            return Self::load(path, bitmap_type);
        }

        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }

        if crate::is_lce_verbose() {
            eprintln!(
                "[LCE] No checkpoint found at {:?}; training default model",
                path
            );
        }

        let mut cfg = EstimatorConfig::default();
        configure_featurizer_bitmaps(&mut cfg.featurizer, bitmap_type);

        let estimator = Self::train(cfg)?;
        estimator.save(path)?;
        if crate::is_lce_verbose() {
            eprintln!("[LCE] Saved trained model to {:?}", path);
        }
        Ok(estimator)
    }

    /// Save just the weights in candle's safetensors format.
    pub fn save_weights(&self, path: impl AsRef<Path>) -> Result<(), Box<dyn std::error::Error>> {
        self.model.save_weights(path.as_ref())
    }

    /// Load weights saved by [`Self::save_weights`] into an already-constructed estimator.
    pub fn load_weights(
        &mut self,
        path: impl AsRef<Path>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        self.model.load_weights(path.as_ref())?;
        self.clear_cache();
        Ok(())
    }

    #[doc(hidden)]
    pub fn from_jgmp_for_test(
        model: crate::jgmp_model::JgmpModel,
        featurizer: Featurizer,
        jgmp_featurizer: JgmpFeaturizer,
        model_cfg: ModelConfig,
    ) -> Self {
        Self::from_default_parts(
            AnyModel::Jgmp(model),
            featurizer,
            Some(jgmp_featurizer),
            model_cfg,
            0.0,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sample_evaluator::{SampleContext, TableSample};
    use std::sync::Arc;

    #[test]
    fn test_checkpoint_roundtrip_with_sample_context() {
        let mut feat_cfg = FeaturizerConfig {
            feat_onlyseen_preds: false,
            ..Default::default()
        };
        configure_featurizer_bitmaps(&mut feat_cfg, BitmapType::Sample);
        let mut featurizer = Featurizer::new_with_sample_context(feat_cfg, None);
        featurizer.tables.insert("title".to_string());
        featurizer
            .aliases
            .insert("t".to_string(), "title".to_string());
        featurizer.seen_tabs.insert("title".to_string());
        featurizer
            .seen_preds
            .entry("t.production_year".to_string())
            .or_default()
            .insert(">".to_string());
        featurizer.init_feature_mapping();

        let model_cfg = ModelConfig {
            sample_feats: featurizer.table_features_len as i64,
            predicate_feats: featurizer.max_pred_len as i64,
            join_feats: featurizer.join_features_len as i64,
            max_tables: featurizer.max_tables,
            max_preds: featurizer.max_preds,
            max_joins: featurizer.max_joins,
            ..Default::default()
        };

        let model = AnyModel::new(model_cfg.clone(), default_device());
        let mut est =
            CardinalityEstimator::from_default_parts(model, featurizer, None, model_cfg, 0.0);
        est.set_check_experience(false);
        est.set_fallback_unseen(false);

        let mut cols = HashMap::new();
        cols.insert(
            "production_year".to_string(),
            vec![Some("2010".to_string()), Some("2020".to_string())],
        );
        let mut ctx = SampleContext::default();
        ctx.samples.insert(
            "title".to_string(),
            TableSample {
                name: "title".to_string(),
                num_rows: 2,
                columns: cols,
                id_columns: HashMap::new(),
            },
        );
        ctx.join_col_samples.insert(
            ("title".to_string(), "id".to_string()),
            TableSample {
                name: "title".to_string(),
                num_rows: 1,
                columns: HashMap::new(),
                id_columns: HashMap::new(),
            },
        );
        est.set_sample_context(Arc::new(ctx));

        let q = SubplanQuery {
            query_name: Some("test_q".to_string()),
            tables: vec!["title".to_string()],
            predicates: vec![],
            joins: vec![],
        };
        let pred_before = est.estimate_one(&q).expect("estimate before");

        let tmp = std::env::temp_dir().join("optd_ckpt_roundtrip_test.json");
        est.save(&tmp).expect("save checkpoint");
        let loaded = CardinalityEstimator::load_checkpoint(&tmp).expect("load checkpoint");
        let _ = std::fs::remove_file(&tmp);

        assert!(loaded.featurizer.cfg.sample_bitmap);
        assert!(!loaded.featurizer.cfg.feat_onlyseen_preds);
        assert!(!loaded.featurizer.check_experience);
        assert!(!loaded.fallback_unseen);

        let loaded_ctx = loaded.sample_context().expect("restored sample context");
        assert_eq!(loaded_ctx.samples.len(), 1);
        assert!(loaded_ctx.samples.contains_key("title"));
        assert!(
            loaded_ctx
                .join_col_samples
                .contains_key(&("title".to_string(), "id".to_string()))
        );

        let pred_after = loaded.estimate_one(&q).expect("estimate after");
        assert!(
            (pred_before - pred_after).abs() < 1e-4,
            "Prediction mismatch after checkpoint reload: before={pred_before}, after={pred_after}"
        );
    }

    #[test]
    fn test_checkpoint_rejects_old_format_version() {
        let mut feat = Featurizer::new_with_sample_context(FeaturizerConfig::default(), None);
        feat.tables.insert("title".to_string());
        feat.init_feature_mapping();
        let est = CardinalityEstimator::new_cold_start_from_featurizer(feat, Some(16), Some(1));

        let tmp = std::env::temp_dir().join("optd_ckpt_old_version_test.json");
        est.save(&tmp).expect("save checkpoint");
        let mut v: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&tmp).unwrap()).unwrap();
        v["format_version"] = serde_json::json!(1);
        std::fs::write(&tmp, serde_json::to_string(&v).unwrap()).unwrap();

        let err = match CardinalityEstimator::load_checkpoint(&tmp) {
            Ok(_) => panic!("expected old checkpoint version to be rejected"),
            Err(e) => e,
        };
        let _ = std::fs::remove_file(&tmp);
        assert!(
            err.to_string()
                .contains("unsupported checkpoint format version 1"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn test_jgmp_unseen_fallback_and_counters() {
        let mut est = CardinalityEstimator::new_cold_start_jgmp_from_schema(
            &["orders".to_string(), "customers".to_string()],
            &["orders.cust_id = customers.id".to_string()],
            4,
        );
        let unseen_q = SubplanQuery {
            query_name: None,
            tables: vec!["mystery_table".to_string()],
            predicates: vec![],
            joins: vec![],
        };

        // Fallback enabled -> returns Err and increments unseen counter.
        let before = super::super::unseen_stats();
        est.set_fallback_unseen(true);
        assert!(
            est.estimate_one(&unseen_q).is_err(),
            "JGMP must fall back on unseen table when fallback_unseen=true"
        );
        let after_fb = super::super::unseen_stats();
        assert!(
            after_fb.tables > before.tables,
            "expected unseen_tables counter to increase with fallback=true: {before:?} -> {after_fb:?}"
        );

        // Fallback disabled -> succeeds using UNKNOWN_ID and still increments unseen counter.
        est.set_fallback_unseen(false);
        let pred = est
            .estimate_one(&unseen_q)
            .expect("JGMP should succeed when fallback_unseen=false");
        assert!(pred.is_finite() && pred >= 1.0);
        let after_no_fb = super::super::unseen_stats();
        assert!(
            after_no_fb.tables > after_fb.tables,
            "expected unseen_tables counter to increase with fallback=false: {after_fb:?} -> {after_no_fb:?}"
        );
    }
}
