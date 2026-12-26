use candle_core::{DType, Device, Tensor};
use candle_nn::{AdamW, Optimizer, ParamsAdamW};
use lce::estimator::{CardinalityEstimator, SubplanQuery};
use lce::featurizer::{Predicate, PredicateValue};
use lce::jgmp_featurizer::{JgmpBatch, JgmpEdge, JgmpFeaturizer, JgmpGraph, JgmpNode};
use lce::jgmp_model::{JgmpModel, JgmpModelConfig, MultiHeadAttentionConv};
use lce::model::{ModelConfig, ModelType};

#[test]
fn test_jgmp_featurizer_and_batching() {
    let dev = Device::Cpu;
    let mut featurizer = JgmpFeaturizer::new(64);

    let join_id = featurizer.get_or_register_join("t.id = ci.movie_id");
    assert_eq!(join_id, 1);

    let tables = vec!["t".to_string(), "ci".to_string()];
    let predicates = vec![Predicate {
        column: "t.production_year".to_string(),
        operator: "gt".to_string(),
        value: PredicateValue::Int(2000),
    }];
    let joins = vec!["t.id = ci.movie_id".to_string()];

    let graph = featurizer.featurize_subplan(&tables, &predicates, &joins, 100.0);
    assert_eq!(graph.nodes.len(), 2);
    assert_eq!(graph.edges.len(), 2); // Bidirectional forward and reverse edges

    // Batch a single graph
    let batch = JgmpBatch::from_graphs(&[&graph], featurizer.num_joins(), &dev).unwrap();
    assert_eq!(batch.num_queries, 1);
    assert_eq!(batch.num_nodes, 2);
    assert_eq!(batch.num_edges, 2);
    assert_eq!(batch.shared_node_tables.dims(), &[2]);
    assert_eq!(batch.shared_node_samples.dims(), &[2, 64]);
    assert_eq!(batch.shared_node_cards.dims(), &[2, 1]);
    assert_eq!(batch.edge_index.dims(), &[2, 2]);
    assert_eq!(batch.edge_attr.dims(), &[2, featurizer.num_joins() + 1]);
    assert_eq!(batch.node_dest_matrix.dims(), &[2, 2]);
    assert_eq!(batch.query_dest_matrix.dims(), &[1, 2]);
    assert_eq!(batch.target.dims(), &[1, 1]);
}

#[test]
fn test_jgmp_conv_layer() {
    let dev = Device::Cpu;
    let in_node_size = 16;
    let edge_size = 8;
    let towers = 4;
    let size_per_tower = 4;
    let out_node_size = towers * size_per_tower;

    let varmap = candle_nn::VarMap::new();
    let vb = candle_nn::VarBuilder::from_varmap(&varmap, DType::F32, &dev);

    let conv = MultiHeadAttentionConv::new(
        in_node_size,
        edge_size,
        out_node_size,
        towers,
        size_per_tower,
        vb,
    )
    .unwrap();

    // 2 nodes, 2 edges
    let x = Tensor::randn(0.0f32, 1.0, (2, in_node_size), &dev).unwrap();
    let edge_index = Tensor::from_slice(&[0u32, 1, 1, 0], (2, 2), &dev).unwrap();
    let edge_attr = Tensor::randn(0.0f32, 1.0, (2, edge_size), &dev).unwrap();
    let dest_matrix = Tensor::from_slice(&[0.0f32, 1.0, 1.0, 0.0], (2, 2), &dev).unwrap();

    let out = conv
        .forward(&x, &edge_index, &edge_attr, &dest_matrix)
        .unwrap();
    assert_eq!(out.dims(), &[2, out_node_size]);
}

#[test]
fn test_jgmp_model_forward_and_autograd() {
    let dev = Device::Cpu;
    let config = JgmpModelConfig {
        num_tables: 21,
        num_joins: 5,
        bitmap_size: 16,
        sample_layer_size: 16,
        node_size: 32,
        use_node_mlp: true,
        edge_size: 8,
        conv_layers: 2,
        towers: 2,
        size_per_tower: 8,
        node_aggregate_head_size: 8,
        node_aggregate_heads: 2,
        final_size: 64,
    };

    let model = JgmpModel::new(config, dev.clone());

    let g1 = JgmpGraph {
        nodes: vec![
            JgmpNode {
                alias: "t".to_string(),
                table_id: 1,
                sample_bitmap: vec![0.0; 16],
                log_cardinality: 10.0,
            },
            JgmpNode {
                alias: "ci".to_string(),
                table_id: 2,
                sample_bitmap: vec![0.0; 16],
                log_cardinality: 12.0,
            },
        ],
        edges: vec![
            JgmpEdge {
                src_node_idx: 0,
                dst_node_idx: 1,
                join_id: 0,
                direction: 1.0,
            },
            JgmpEdge {
                src_node_idx: 1,
                dst_node_idx: 0,
                join_id: 0,
                direction: 0.0,
            },
        ],
        target_cardinality: 8.5,
    };

    let batch = JgmpBatch::from_graphs(&[&g1], 5, &dev).unwrap();
    let pred = model.forward(&batch).unwrap();
    assert_eq!(pred.dims(), &[1, 1]);

    // Backward step
    let opt_params = ParamsAdamW {
        lr: 1e-3,
        ..Default::default()
    };
    let mut opt = AdamW::new(model.varmap().all_vars(), opt_params).unwrap();
    let diff = (&pred - &batch.target).unwrap();
    let loss = diff.sqr().unwrap().mean_all().unwrap();
    opt.backward_step(&loss).unwrap();
}

#[test]
fn test_jgmp_save_load_checkpoint() {
    let dev = Device::Cpu;
    let mut featurizer = JgmpFeaturizer::new(32);
    featurizer.get_or_register_join("t.id = mi.movie_id");
    featurizer.record_trained_features(
        &["t".to_string(), "mi".to_string()],
        &["t.id = mi.movie_id".to_string()],
    );

    let jgmp_cfg = JgmpModelConfig {
        num_tables: featurizer.num_tables(),
        num_joins: featurizer.num_joins(),
        bitmap_size: 32,
        ..Default::default()
    };

    let jgmp_model = JgmpModel::new(jgmp_cfg.clone(), dev.clone());
    let model_cfg = ModelConfig {
        model_type: ModelType::Jgmp,
        jgmp_cfg: Some(jgmp_cfg),
        ..Default::default()
    };

    let tmp_file = std::env::temp_dir().join("jgmp_test_ckpt.json");

    let dummy_feat = lce::featurizer::Featurizer::new(lce::featurizer::FeaturizerConfig::default());
    let estimator =
        CardinalityEstimator::from_jgmp_for_test(jgmp_model, dummy_feat, featurizer, model_cfg);

    estimator.save(&tmp_file).unwrap();
    let loaded = CardinalityEstimator::load(&tmp_file, lce::estimator::BitmapType::None).unwrap();
    assert!(loaded.jgmp_featurizer().is_some());

    let q = SubplanQuery {
        query_name: None,
        tables: vec!["t".to_string(), "mi".to_string()],
        predicates: vec![],
        joins: vec!["t.id = mi.movie_id".to_string()],
    };
    let est1 = estimator.estimate_one(&q).unwrap();
    let est2 = loaded.estimate_one(&q).unwrap();
    assert!(
        (est1 - est2).abs() < 1e-4,
        "Predictions must match: {est1} vs {est2}"
    );

    let _ = std::fs::remove_file(&tmp_file);
}

#[test]
fn test_jgmp_inference_end_to_end() {
    let mut jgmp_feat = JgmpFeaturizer::new(64);
    jgmp_feat.get_or_register_join("t.id = ci.movie_id");
    jgmp_feat.record_trained_features(
        &["t".to_string(), "ci".to_string()],
        &["t.id = ci.movie_id".to_string()],
    );

    let jgmp_cfg = JgmpModelConfig {
        num_tables: jgmp_feat.num_tables(),
        num_joins: jgmp_feat.num_joins(),
        bitmap_size: jgmp_feat.bitmap_size,
        ..Default::default()
    };

    let jgmp_model = JgmpModel::new(jgmp_cfg.clone(), Device::Cpu);
    let model_cfg = ModelConfig {
        model_type: ModelType::Jgmp,
        jgmp_cfg: Some(jgmp_cfg),
        ..Default::default()
    };

    let dummy_feat = lce::featurizer::Featurizer::new(lce::featurizer::FeaturizerConfig::default());
    let estimator =
        CardinalityEstimator::from_jgmp_for_test(jgmp_model, dummy_feat, jgmp_feat, model_cfg);

    let q1 = SubplanQuery {
        query_name: None,
        tables: vec!["t".to_string(), "ci".to_string()],
        predicates: vec![Predicate {
            column: "t.production_year".to_string(),
            operator: "gt".to_string(),
            value: PredicateValue::Int(2000),
        }],
        joins: vec!["t.id = ci.movie_id".to_string()],
    };

    let est = estimator.estimate_one(&q1).unwrap();
    assert!(
        est >= 1.0,
        "Estimated cardinality must be >= 1.0, got {est}"
    );

    let batch_ests = estimator.estimate_batch(&[q1.clone(), q1]).unwrap();
    assert_eq!(batch_ests.len(), 2);
    assert!(batch_ests[0] >= 1.0);
    assert!(batch_ests[1] >= 1.0);
}

#[test]
fn test_jgmp_cache_and_clear() {
    let mut jgmp_feat = JgmpFeaturizer::new(64);
    jgmp_feat.register_table("title");
    jgmp_feat.register_table("cast_info");
    jgmp_feat.register_alias("t", "title");
    jgmp_feat.register_alias("ci", "cast_info");
    jgmp_feat.get_or_register_join("t.id = ci.movie_id");
    jgmp_feat.record_trained_features(
        &["t".to_string(), "ci".to_string()],
        &["t.id = ci.movie_id".to_string()],
    );

    let jgmp_cfg = JgmpModelConfig {
        num_tables: jgmp_feat.num_tables(),
        num_joins: jgmp_feat.num_joins().max(16),
        bitmap_size: jgmp_feat.bitmap_size,
        ..Default::default()
    };

    let jgmp_model = JgmpModel::new(jgmp_cfg.clone(), Device::Cpu);
    let model_cfg = ModelConfig {
        model_type: ModelType::Jgmp,
        jgmp_cfg: Some(jgmp_cfg),
        ..Default::default()
    };

    let dummy_feat = lce::featurizer::Featurizer::new(lce::featurizer::FeaturizerConfig::default());
    let estimator =
        CardinalityEstimator::from_jgmp_for_test(jgmp_model, dummy_feat, jgmp_feat, model_cfg);

    assert!(estimator.is_cache_enabled());
    assert_eq!(estimator.cache_size(), 0);

    let q1 = SubplanQuery {
        query_name: None,
        tables: vec!["t".to_string(), "ci".to_string()],
        predicates: vec![Predicate {
            column: "t.production_year".to_string(),
            operator: "gt".to_string(),
            value: PredicateValue::Int(2000),
        }],
        joins: vec!["t.id = ci.movie_id".to_string()],
    };

    let est1 = estimator.estimate_one(&q1).unwrap();
    assert_eq!(estimator.cache_size(), 1);

    // Reversed order query should hit the same cache entry
    let q2 = SubplanQuery {
        query_name: Some("other".into()),
        tables: vec!["ci".to_string(), "t".to_string()],
        predicates: vec![Predicate {
            column: "t.production_year".to_string(),
            operator: "gt".to_string(),
            value: PredicateValue::Int(2000),
        }],
        joins: vec!["ci.movie_id = t.id".to_string()],
    };

    let est2 = estimator.estimate_one(&q2).unwrap();
    assert_eq!(estimator.cache_size(), 1);
    assert_eq!(est1, est2);

    // Clear cache
    estimator.clear_cache();
    assert_eq!(estimator.cache_size(), 0);
}

#[test]
fn test_fk_pk_edge_direction_invariance() {
    let mut featurizer = JgmpFeaturizer::new(16);
    featurizer.register_primary_key("title", "id");
    featurizer.register_foreign_key("cast_info", "movie_id", "title", "id");
    featurizer.get_or_register_join("t.id = ci.movie_id");

    let tables = vec!["t".to_string(), "ci".to_string()];
    let g1 = featurizer.featurize_subplan(&tables, &[], &["t.id = ci.movie_id".to_string()], 5.0);
    let g2 = featurizer.featurize_subplan(&tables, &[], &["ci.movie_id = t.id".to_string()], 5.0);

    assert_eq!(g1.edges.len(), 2);
    assert_eq!(g2.edges.len(), 2);
    // FK (ci, node 1) -> PK (t, node 0) must always get direction = 1.0
    for g in [&g1, &g2] {
        assert_eq!(g.edges[0].src_node_idx, 1);
        assert_eq!(g.edges[0].dst_node_idx, 0);
        assert_eq!(g.edges[0].direction, 1.0);
        assert_eq!(g.edges[1].src_node_idx, 0);
        assert_eq!(g.edges[1].dst_node_idx, 1);
        assert_eq!(g.edges[1].direction, 0.0);
    }
}

#[test]
fn test_self_join_distinct_aliases_and_predicates() {
    let mut featurizer = JgmpFeaturizer::new(16);
    featurizer.get_or_register_join("t.id = mc1.movie_id");
    featurizer.get_or_register_join("t.id = mc2.movie_id");

    // Provide a mock sample context with two movie_companies rows differing on company_type_id
    let mut cols = std::collections::HashMap::new();
    cols.insert(
        "company_type_id".to_string(),
        vec![Some("1".to_string()), Some("2".to_string())],
    );
    let mut samples = std::collections::HashMap::new();
    samples.insert(
        "movie_companies".to_string(),
        lce::sample_evaluator::TableSample {
            name: "movie_companies".to_string(),
            num_rows: 2,
            columns: cols,
            id_columns: std::collections::HashMap::new(),
        },
    );
    featurizer.sample_ctx = Some(std::sync::Arc::new(lce::sample_evaluator::SampleContext {
        samples,
        ..Default::default()
    }));

    let tables = vec!["mc1".to_string(), "mc2".to_string(), "t".to_string()];
    let preds = vec![
        Predicate {
            column: "mc1.company_type_id".to_string(),
            operator: "eq".to_string(),
            value: PredicateValue::Int(1),
        },
        Predicate {
            column: "mc2.company_type_id".to_string(),
            operator: "eq".to_string(),
            value: PredicateValue::Int(2),
        },
    ];
    let joins = vec![
        "t.id = mc1.movie_id".to_string(),
        "t.id = mc2.movie_id".to_string(),
    ];
    let g = featurizer.featurize_subplan(&tables, &preds, &joins, 4.0);
    assert_eq!(g.nodes.len(), 3);
    assert_eq!(g.edges.len(), 4);
    // mc1 and mc2 match opposite rows, so their bitmaps must not bleed into each other
    assert_ne!(g.nodes[0].sample_bitmap, g.nodes[1].sample_bitmap);
}

#[test]
fn test_jgmp_compact_defaults_and_relation_loss() {
    let cfg = JgmpModelConfig::default();
    assert!(!cfg.use_node_mlp);
    assert_eq!(cfg.node_aggregate_head_size, 128);

    let dev = Device::Cpu;
    let lesser = Tensor::from_slice(&[5.0f32, 2.0], (2, 1), &dev).unwrap();
    let greater = Tensor::from_slice(&[3.0f32, 4.0], (2, 1), &dev).unwrap();
    let loss = lce::jgmp_training::compute_relation_loss(&lesser, &greater)
        .unwrap()
        .to_scalar::<f32>()
        .unwrap();
    // Row 0 violates by (5 - 3)^2 = 4.0, row 1 has no violation -> mean = 2.0
    assert!((loss - 2.0).abs() < 1e-5, "Expected 2.0, got {loss}");
}

#[test]
fn test_jgmp_fs_fk_canonicalization_connected_components_and_monotonicity() {
    // 1. Greedy feature selection + full_sample_selectivity + filtered node log_cardinality
    let mut cols = std::collections::HashMap::new();
    cols.insert(
        "production_year".to_string(),
        vec![
            Some("1970".to_string()),
            Some("1975".to_string()),
            Some("2000".to_string()),
            Some("2000".to_string()),
            Some("2010".to_string()),
        ],
    );
    let sample = lce::sample_evaluator::TableSample {
        name: "title".to_string(),
        num_rows: 5,
        columns: cols,
        id_columns: std::collections::HashMap::new(),
    };
    let p_2000 = vec![Predicate {
        column: "t.production_year".to_string(),
        operator: "eq".to_string(),
        value: PredicateValue::Int(2000),
    }];
    let p_gt_1990 = vec![Predicate {
        column: "t.production_year".to_string(),
        operator: "gt".to_string(),
        value: PredicateValue::Int(1990),
    }];
    assert!((sample.full_sample_selectivity(&p_2000) - 0.4).abs() < 1e-9);

    let mut samples = std::collections::HashMap::new();
    samples.insert("title".to_string(), sample);

    let mut feat = JgmpFeaturizer::new(16);
    feat.sample_ctx = Some(std::sync::Arc::new(lce::sample_evaluator::SampleContext {
        samples,
        ..Default::default()
    }));
    let mut table_preds = std::collections::HashMap::new();
    table_preds.insert("title".to_string(), vec![p_2000.clone(), p_gt_1990.clone()]);
    feat.fit_feature_selected_samples(&table_preds);
    assert!(
        !feat
            .selected_sample_indices
            .get("title")
            .expect("FS indices should be fitted for title")
            .is_empty()
    );

    // Filtered node gets lower log_cardinality than unfiltered base table.
    feat.register_primary_key("title", "id");
    feat.register_foreign_key("cast_info", "movie_id", "title", "id");
    feat.register_foreign_key("movie_keyword", "movie_id", "title", "id");
    feat.register_join_with_fk_expansion("ci.movie_id = mk.movie_id");
    let filt_g = feat.featurize_subplan(&["t".to_string()], &p_2000, &[], 0.0);
    let unfilt_g = feat.featurize_subplan(&["t".to_string()], &[], &[], 0.0);
    assert!(filt_g.nodes[0].log_cardinality < unfilt_g.nodes[0].log_cardinality);

    // 2. fk-fk canonicalization adds virtual `title` PK node when `t` is absent
    let fk_fk_g = feat.featurize_subplan(
        &["ci".to_string(), "mk".to_string()],
        &[],
        &["ci.movie_id = mk.movie_id".to_string()],
        0.0,
    );
    assert_eq!(fk_fk_g.nodes.len(), 3);
    assert_eq!(fk_fk_g.nodes[2].alias, "__virtual_title");
    assert_eq!(fk_fk_g.edges.len(), 4);

    // Connected components splits disconnected tables while keeping connected fk-fk graph intact
    assert_eq!(fk_fk_g.connected_components().len(), 1);
    let disc_g = feat.featurize_subplan(&["ci".to_string(), "t".to_string()], &[], &[], 0.0);
    assert_eq!(disc_g.connected_components().len(), 2);

    // 3. Monotonicity relaxation covers both predicate reset (incl. log_cardinality) and leaf PK drop
    let rel_pred = lce::jgmp_training::relax_graph_for_monotonicity(&filt_g, Some(&feat), 0)
        .expect("filtered single-table graph should relax predicate");
    assert!((rel_pred.nodes[0].log_cardinality - unfilt_g.nodes[0].log_cardinality).abs() < 1e-4);

    let g_fk_pk = feat.featurize_subplan(
        &["t".to_string(), "ci".to_string()],
        &[],
        &["t.id = ci.movie_id".to_string()],
        0.0,
    );
    let rel_fk = lce::jgmp_training::relax_graph_for_monotonicity(&g_fk_pk, Some(&feat), 0)
        .expect("unfiltered fk-pk graph should drop leaf PK node");
    assert_eq!(rel_fk.nodes.len(), 1);
    assert_eq!(rel_fk.nodes[0].alias, "ci");
    assert!(rel_fk.edges.is_empty());
}
