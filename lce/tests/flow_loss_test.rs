use candle_core::{Device, Tensor};
use lce::flow_loss::{
    FlowCostModel, FlowGraph, SOURCE_NODE_CONST, candle_surrogate_loss,
    compute_optimization_variables, evaluate_flow_loss, invert_matrix, mat_vec_mul,
};
use lce::qrep::SubplanKey;

#[test]
fn test_matrix_inversion() {
    // 3x3 known invertible matrix
    let a = vec![4.0f32, 1.0, 2.0, 1.0, 3.0, 0.0, 2.0, 0.0, 5.0];
    let n = 3;
    let inv = invert_matrix(&a, n).expect("inversion should succeed");

    // Check a * inv == I
    for r in 0..n {
        for c in 0..n {
            let mut dot = 0.0f32;
            for k in 0..n {
                dot += a[r * n + k] * inv[k * n + c];
            }
            let expected = if r == c { 1.0 } else { 0.0 };
            assert!(
                (dot - expected).abs() < 1e-4,
                "a * inv at ({}, {}) = {}, expected {}",
                r,
                c,
                dot,
                expected
            );
        }
    }
}

#[test]
fn test_synthetic_flow_loss_and_gradients() {
    // Synthetic 3-table join lattice:
    // Nodes:
    // 0: [t1]
    // 1: [t2]
    // 2: [t3]
    // 3: [t1, t2]
    // 4: [t2, t3]
    // 5: [t1, t2, t3] (final node)
    let nodes = vec![
        SubplanKey::new(vec!["t1".into()]),
        SubplanKey::new(vec!["t2".into()]),
        SubplanKey::new(vec!["t3".into()]),
        SubplanKey::new(vec!["t1".into(), "t2".into()]),
        SubplanKey::new(vec!["t2".into(), "t3".into()]),
        SubplanKey::new(vec!["t1".into(), "t2".into(), "t3".into()]),
    ];
    let n = nodes.len();
    let final_node = 5;

    // Edges (two competing join paths into [t1, t2, t3]):
    // 0: source -> 0 [t1]
    // 1: source -> 1 [t2]
    // 2: source -> 2 [t3]
    // 3: 0 [t1] + 1 [t2] -> 3 [t1, t2]
    // 4: 1 [t2] + 2 [t3] -> 4 [t2, t3]
    // 5: 3 [t1, t2] + 2 [t3] -> 5 [t1, t2, t3]
    // 6: 4 [t2, t3] + 0 [t1] -> 5 [t1, t2, t3]
    let edges_head = vec![0, 1, 2, 3, 4, 5, 5];
    let edges_tail = vec![
        SOURCE_NODE_CONST,
        SOURCE_NODE_CONST,
        SOURCE_NODE_CONST,
        0, // tail: [t1]
        1, // tail: [t2]
        3, // tail: [t1, t2]
        4, // tail: [t2, t3]
    ];
    let edges_cost_node1 = vec![
        SOURCE_NODE_CONST,
        SOURCE_NODE_CONST,
        SOURCE_NODE_CONST,
        0, // t1
        1, // t2
        3, // [t1, t2]
        4, // [t2, t3]
    ];
    let edges_cost_node2 = vec![
        SOURCE_NODE_CONST,
        SOURCE_NODE_CONST,
        SOURCE_NODE_CONST,
        1, // t2
        2, // t3
        2, // t3
        0, // t1
    ];
    let nilj = vec![0, 0, 0, 4, 4, 2, 2];
    let true_cards = vec![100.0f32, 200.0, 300.0, 50.0, 75.0, 10.0];

    let min_val = 0.0;
    let max_val = 14.0;
    let m = edges_head.len();

    let mut true_c = vec![1.0f32; m];
    let mut dgdx_dummy = vec![0.0f32; n * m];
    let mut g = vec![0.0f32; n * n];
    let mut q = vec![0.0f32; m * n];

    compute_optimization_variables(
        &true_cards,
        min_val,
        max_val,
        &edges_cost_node1,
        &edges_cost_node2,
        &edges_head,
        &edges_tail,
        &nilj,
        n,
        m,
        FlowCostModel::HashJoin,
        &mut true_c,
        &mut dgdx_dummy,
        &mut g,
        &mut q,
    );

    let inv_g = invert_matrix(&g, n).expect("g should be invertible");
    let mut g_v = vec![0.0f32; n];
    g_v[final_node] = 1.0;
    let v = mat_vec_mul(&inv_g, &g_v, n, n);
    let opt_flow_loss =
        lce::flow_loss::compute_flow_cost(&edges_head, &edges_tail, &q, &v, &true_c, n, m);
    assert!(opt_flow_loss > 0.0, "optimal flow loss must be positive");

    let graph = FlowGraph {
        nodes,
        final_node,
        edges_head,
        edges_tail,
        edges_cost_node1,
        edges_cost_node2,
        nilj,
        true_cards: true_cards.clone(),
        opt_flow_loss,
        true_c,
    };

    // When predictions match true cardinalities:
    let range = (max_val - min_val) as f32;
    let true_yhat: Vec<f32> = true_cards
        .iter()
        .map(|&c| (c.ln() / range) - min_val as f32)
        .collect();

    let (loss_at_opt, grad_at_opt) = evaluate_flow_loss(
        &true_yhat,
        &graph,
        min_val,
        max_val,
        FlowCostModel::HashJoin,
        true,
    )
    .expect("evaluation at optimum should succeed");

    println!("Loss at true cardinalities: {}", loss_at_opt);
    assert!(
        (loss_at_opt - 1.0).abs() < 1e-3,
        "Normalized flow loss at true cardinalities should be ~1.0, got {}",
        loss_at_opt
    );
    assert_eq!(grad_at_opt.len(), n);

    // When predictions deviate from true cardinalities:
    let perturbed_yhat: Vec<f32> = true_yhat.iter().map(|&y| y + 0.5).collect();
    let (loss_perturbed, grad_perturbed) = evaluate_flow_loss(
        &perturbed_yhat,
        &graph,
        min_val,
        max_val,
        FlowCostModel::HashJoin,
        true,
    )
    .expect("evaluation at perturbed should succeed");

    println!("Perturbed loss: {}", loss_perturbed);
    assert!(loss_perturbed > 0.0);
    assert_eq!(grad_perturbed.len(), n);
    assert!(grad_perturbed.iter().any(|&g| g.abs() > 1e-6));

    // Test Candle surrogate loss backward compatibility
    let device = Device::Cpu;
    let pred_t = Tensor::from_slice(&perturbed_yhat, (n, 1), &device).unwrap();
    let surrogate = candle_surrogate_loss(&pred_t, &grad_perturbed, &device).unwrap();
    assert_eq!(surrogate.dims(), &[] as &[usize]);
}

#[test]
fn test_flow_loss_training_integration() {
    use lce::estimator::{CardinalityEstimator, EstimatorConfig, LossType, SubplanQuery};
    use std::path::PathBuf;

    let sampled_dir = std::env::var_os("OPTD_LCE_SAMPLED_JOB_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            lce::paths::resolve_relative_path(&[
                "queries_json/sampled_job_Q5",
                "../queries_json/sampled_job_Q5",
            ])
        });

    if !sampled_dir.exists() {
        eprintln!("Skipping integration test: sampled_job_Q5 directory not found");
        return;
    }

    let cfg = EstimatorConfig {
        train_dir: sampled_dir.clone(),
        val_dir: sampled_dir.clone(),
        train_samples: 1000,
        val_samples: 500,
        epochs: 2,
        batch_size: 64,
        flow_batch_size: 1,
        lr: 1e-4,
        hidden_size: 32,
        num_layers: 2,
        file_chunk_size: 10,
        log_every: 1,
        device: Device::Cpu,
        early_stopping_patience: 0,
        random_split: true,
        loss_type: LossType::FlowLoss,
        flow_cost_model: FlowCostModel::HashJoin,
        normalize_flow_loss: true,
        ..Default::default()
    };

    let est = CardinalityEstimator::train(cfg).expect("Flow loss training should succeed");

    let q = SubplanQuery {
        query_name: None,
        tables: vec!["t".into()],
        predicates: vec![],
        joins: vec![],
    };
    let card = est.estimate_one(&q).expect("Inference should succeed");
    assert!(
        card >= 1.0,
        "Estimated cardinality should be >= 1.0, got {}",
        card
    );
}

#[test]
fn test_flow_cost_model_c_evaluate_and_grad() {
    let nodes = vec![
        SubplanKey::new(vec!["a".into()]),
        SubplanKey::new(vec!["b".into()]),
        SubplanKey::new(vec!["c".into()]),
        SubplanKey::new(vec!["a".into(), "b".into()]),
        SubplanKey::new(vec!["a".into(), "c".into()]),
        SubplanKey::new(vec!["a".into(), "b".into(), "c".into()]),
    ];
    let n = nodes.len();
    let final_node = 5;

    // Path 1: (a JOIN b [equijoin nilj=4]) JOIN c [equijoin nilj=2]
    // Path 2: (a JOIN c [non-equijoin nilj=3]) JOIN b [equijoin nilj=2]
    let edges_head = vec![0, 1, 2, 3, 4, 5, 5];
    let edges_tail = vec![
        SOURCE_NODE_CONST,
        SOURCE_NODE_CONST,
        SOURCE_NODE_CONST,
        0,
        0,
        3,
        4,
    ];
    let edges_cost_node1 = vec![
        SOURCE_NODE_CONST,
        SOURCE_NODE_CONST,
        SOURCE_NODE_CONST,
        0,
        0,
        3,
        4,
    ];
    let edges_cost_node2 = vec![
        SOURCE_NODE_CONST,
        SOURCE_NODE_CONST,
        SOURCE_NODE_CONST,
        1,
        2,
        2,
        1,
    ];
    let nilj = vec![0, 0, 0, 4, 3, 2, 2];
    let true_cards = vec![100.0f32, 200.0, 50.0, 40.0, 800.0, 20.0];

    let min_val = 2.0;
    let max_val = 12.0;
    let m = edges_head.len();

    let mut true_c = vec![1.0f32; m];
    let mut dgdx_dummy = vec![0.0f32; n * m];
    let mut g = vec![0.0f32; n * n];
    let mut q = vec![0.0f32; m * n];
    compute_optimization_variables(
        &true_cards,
        min_val,
        max_val,
        &edges_cost_node1,
        &edges_cost_node2,
        &edges_head,
        &edges_tail,
        &nilj,
        n,
        m,
        FlowCostModel::C,
        &mut true_c,
        &mut dgdx_dummy,
        &mut g,
        &mut q,
    );

    let inv_g = invert_matrix(&g, n).expect("g should be invertible for FlowCostModel::C");
    let mut g_v = vec![0.0f32; n];
    g_v[final_node] = 1.0;
    let v = mat_vec_mul(&inv_g, &g_v, n, n);
    let opt_flow_loss =
        lce::flow_loss::compute_flow_cost(&edges_head, &edges_tail, &q, &v, &true_c, n, m);
    assert!(opt_flow_loss > 0.0 && opt_flow_loss.is_finite());

    let graph = FlowGraph {
        nodes,
        final_node,
        edges_head,
        edges_tail,
        edges_cost_node1,
        edges_cost_node2,
        nilj,
        true_cards: true_cards.clone(),
        opt_flow_loss,
        true_c,
    };

    let range = (max_val - min_val) as f32;
    let true_yhat: Vec<f32> = true_cards
        .iter()
        .map(|&c| (c.ln() - min_val as f32) / range)
        .collect();
    let (loss_opt, grad_opt) =
        evaluate_flow_loss(&true_yhat, &graph, min_val, max_val, FlowCostModel::C, true)
            .expect("FlowCostModel::C eval at true cards should succeed");
    assert!(
        (loss_opt - 1.0).abs() < 1e-3,
        "Expected normalized CostModel::C loss ~1.0 at true yhat, got {}",
        loss_opt
    );
    assert!(grad_opt.iter().all(|g| g.is_finite()));

    // Overestimate the cheap equijoin subplan `ab` (node 3) while keeping join conductances well above 1e-6.
    let mut perturbed = true_yhat.clone();
    perturbed[3] = 0.7;
    let (loss_bad, grad_bad) =
        evaluate_flow_loss(&perturbed, &graph, min_val, max_val, FlowCostModel::C, true)
            .expect("FlowCostModel::C eval at perturbed cards should succeed");
    assert!(loss_bad.is_finite() && loss_bad > loss_opt);
    assert!(grad_bad.iter().all(|g| g.is_finite()));
}

#[test]
fn test_flow_loss_with_mse_anchor_training() {
    use lce::estimator::{CardinalityEstimator, EstimatorConfig, LossType, SubplanQuery};
    use std::path::PathBuf;

    let sampled_dir = std::env::var_os("OPTD_LCE_SAMPLED_JOB_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            lce::paths::resolve_relative_path(&[
                "queries_json/sampled_job_Q5",
                "../queries_json/sampled_job_Q5",
            ])
        });

    if !sampled_dir.exists() {
        eprintln!("Skipping integration test: sampled_job_Q5 directory not found");
        return;
    }

    let cfg = EstimatorConfig {
        train_dir: sampled_dir.clone(),
        val_dir: sampled_dir,
        train_samples: 1000,
        val_samples: 500,
        epochs: 3,
        batch_size: 64,
        flow_batch_size: 1,
        lr: 1e-4,
        hidden_size: 32,
        num_layers: 2,
        file_chunk_size: 10,
        log_every: 1,
        device: Device::Cpu,
        early_stopping_patience: 0,
        random_split: true,
        loss_type: LossType::FlowLoss,
        flow_cost_model: FlowCostModel::C,
        normalize_flow_loss: true,
        flow_weight: 0.1,
        flow_mse_weight: 1.0,
        ..Default::default()
    };

    let est = CardinalityEstimator::train(cfg)
        .expect("MSE-anchored FlowCostModel::C training should succeed");

    let q = SubplanQuery {
        query_name: None,
        tables: vec!["t".into()],
        predicates: vec![],
        joins: vec![],
    };
    let card = est.estimate_one(&q).expect("Inference should succeed");
    assert!(
        card.is_finite() && (1.0..1e11).contains(&card),
        "Anchored cardinality estimate should stay bounded and finite, got {}",
        card
    );
}
