use candle_core::{DType, Device, Tensor};
use lce::estimator::{BitmapType, CardinalityEstimator, SubplanQuery};
use lce::featurizer::Predicate;
use lce::model::{ModelConfig, MscnModel, XBatch};
use std::path::PathBuf;

#[test]
fn test_mscn_model_forward() {
    let device = Device::Cpu;
    let cfg = ModelConfig {
        sample_feats: 10,
        predicate_feats: 12,
        join_feats: 8,
        flow_feats: 0,
        hid_units: 64,
        num_hidden_layers: 2,
        n_out: 1,
        use_sigmoid: true,
        ..Default::default()
    };

    let model = MscnModel::new(cfg, device.clone());
    let batch_size = 4;
    let max_t = 3;
    let max_p = 4;
    let max_j = 2;

    let xbatch = XBatch {
        table: Tensor::randn(0.0f32, 1.0f32, (batch_size, max_t, 10), &device).unwrap(),
        tmask: Tensor::ones((batch_size, max_t, 1), DType::F32, &device).unwrap(),
        pred: Tensor::randn(0.0f32, 1.0f32, (batch_size, max_p, 12), &device).unwrap(),
        pmask: Tensor::ones((batch_size, max_p, 1), DType::F32, &device).unwrap(),
        join: Tensor::randn(0.0f32, 1.0f32, (batch_size, max_j, 8), &device).unwrap(),
        jmask: Tensor::ones((batch_size, max_j, 1), DType::F32, &device).unwrap(),
        flow: Tensor::zeros((batch_size, 0), DType::F32, &device).unwrap(),
        target: Tensor::zeros((batch_size, 1), DType::F32, &device).unwrap(),
    };

    let out = model.forward_t(&xbatch, false).unwrap();
    assert_eq!(out.dims(), &[batch_size, 1]);

    let vals = out.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    for v in vals {
        assert!(
            (0.0..=1.0).contains(&v),
            "sigmoid output must be in [0, 1], got {}",
            v
        );
    }
}

#[test]
fn test_weights_roundtrip() {
    let device = Device::Cpu;
    let cfg = ModelConfig {
        sample_feats: 5,
        predicate_feats: 6,
        join_feats: 4,
        hid_units: 32,
        num_hidden_layers: 2,
        ..Default::default()
    };

    let model1 = MscnModel::new(cfg.clone(), device.clone());
    let weights = model1.collect_weights();
    assert!(!weights.is_empty(), "weights map should not be empty");

    let mut model2 = MscnModel::new(cfg, device);
    model2
        .load_state_dict(&weights)
        .expect("load_state_dict failed");
    let weights2 = model2.collect_weights();

    for (k, v1) in &weights {
        let v2 = weights2
            .get(k)
            .expect("missing key in re-collected weights");
        assert_eq!(v1, v2, "mismatched weights for {}", k);
    }
}

#[test]
fn test_safetensors_roundtrip() {
    let device = Device::Cpu;
    let cfg = ModelConfig {
        sample_feats: 6,
        predicate_feats: 6,
        join_feats: 4,
        hid_units: 32,
        num_hidden_layers: 2,
        ..Default::default()
    };

    let model1 = MscnModel::new(cfg.clone(), device.clone());
    let tmp_path = std::env::temp_dir().join("test_model_weights.safetensors");

    model1.save_weights(&tmp_path).expect("save_weights failed");
    assert!(tmp_path.exists());

    let mut model2 = MscnModel::new(cfg, device.clone());
    model2.load_weights(&tmp_path).expect("load_weights failed");

    let xbatch = XBatch {
        table: Tensor::randn(0.0f32, 1.0f32, (2, 2, 6), &device).unwrap(),
        tmask: Tensor::ones((2, 2, 1), DType::F32, &device).unwrap(),
        pred: Tensor::randn(0.0f32, 1.0f32, (2, 2, 6), &device).unwrap(),
        pmask: Tensor::ones((2, 2, 1), DType::F32, &device).unwrap(),
        join: Tensor::randn(0.0f32, 1.0f32, (2, 2, 4), &device).unwrap(),
        jmask: Tensor::ones((2, 2, 1), DType::F32, &device).unwrap(),
        flow: Tensor::zeros((2, 0), DType::F32, &device).unwrap(),
        target: Tensor::zeros((2, 1), DType::F32, &device).unwrap(),
    };

    let out1 = model1
        .forward_t(&xbatch, false)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    let out2 = model2
        .forward_t(&xbatch, false)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();

    assert_eq!(out1, out2, "outputs must match after safetensors load");
    let _ = std::fs::remove_file(tmp_path);
}

#[test]
fn test_load_existing_json_model() {
    let model_path = std::env::var_os("OPTD_LCE_TEST_MODEL_PATH")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            lce::paths::resolve_relative_path(&[
                "models/mscn_model_job_only_no_bitmap.json",
                "lce/models/mscn_model_job_only_no_bitmap.json",
            ])
        });
    if !model_path.exists() {
        eprintln!("Skipping test_load_existing_json_model: model file not found");
        return;
    }

    let estimator = CardinalityEstimator::load(&model_path, BitmapType::None)
        .expect("Failed to load existing json checkpoint into candle model");

    let query = SubplanQuery {
        query_name: None,
        tables: vec!["title".into(), "movie_companies".into()],
        predicates: vec![Predicate {
            column: "title.production_year".into(),
            operator: "eq".into(),
            value: lce::featurizer::PredicateValue::Int(2005),
        }],
        joins: vec!["title.id,movie_companies.movie_id".into()],
    };

    let est_single = estimator.estimate_one(&query).expect("estimate_one failed");
    assert!(
        est_single >= 1.0,
        "estimated cardinality must be >= 1.0, got {}",
        est_single
    );

    let est_batch = estimator
        .estimate_batch(&[query.clone(), query.clone()])
        .expect("estimate_batch failed");
    assert_eq!(est_batch.len(), 2);
    let rel_diff = (est_batch[0] - est_single).abs() / est_single;
    println!(
        "est_single = {}, est_batch = {:?}, rel_diff = {}",
        est_single, est_batch, rel_diff
    );
    assert!(
        rel_diff < 1e-4,
        "relative difference must be < 0.01%, got {}",
        rel_diff
    );
}
