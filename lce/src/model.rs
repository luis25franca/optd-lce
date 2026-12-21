//! model.rs — MSCN / SetConv / JGMP model built on `candle`.
//!
//! The architecture is identical to the Python `MSCNModel` and to the
//! `MscnModel` in `main.rs`.  This file adds two integration layers:
//!
//! 1. `XBatch` — the tensor bundle consumed by `forward_t`, directly usable
//!    by training and evaluation.
//!
//! 2. Bridge methods (`collect_weights`, `load_state_dict`, `forward_slice`)
//!    that let `estimator.rs` work with plain `Vec<f32>` feature vectors
//!    produced by the featurizer, without exposing internal tensor types in the public
//!    API.

use candle_core::{DType, Device, Tensor};
use candle_nn::{self, Linear, Module, VarBuilder, VarMap};
use std::collections::HashMap;

// ---------------------------------------------------------------------------
// ModelConfig
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize, Default)]
pub enum ModelType {
    #[default]
    Mscn,
    Jgmp,
}

/// Mirror of the Python `ModelConfig` dataclass.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ModelConfig {
    pub hid_units: i64,
    pub other_hid_units: Option<i64>,
    pub num_hidden_layers: i64,
    pub n_out: i64,
    pub inp_dropout: f64,
    pub hl_dropout: f64,
    pub comb_dropout: f64,
    pub use_sigmoid: bool,
    pub sample_feats: i64,
    pub predicate_feats: i64,
    pub join_feats: i64,
    pub flow_feats: i64,
    #[serde(default)]
    pub model_type: ModelType,
    #[serde(default)]
    pub jgmp_cfg: Option<crate::jgmp_model::JgmpModelConfig>,
    #[serde(default)]
    pub max_tables: usize,
    #[serde(default)]
    pub max_preds: usize,
    #[serde(default)]
    pub max_joins: usize,
    #[serde(default)]
    pub query_mask_p: f64,
    #[serde(default)]
    pub use_setconv_flow: bool,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            hid_units: 128,
            other_hid_units: None,
            num_hidden_layers: 2,
            n_out: 1,
            inp_dropout: 0.0,
            hl_dropout: 0.0,
            comb_dropout: 0.0,
            use_sigmoid: true,
            sample_feats: 0,
            predicate_feats: 0,
            join_feats: 0,
            flow_feats: 0,
            model_type: ModelType::Mscn,
            jgmp_cfg: None,
            max_tables: 0,
            max_preds: 0,
            max_joins: 0,
            query_mask_p: 0.0,
            use_setconv_flow: false,
        }
    }
}

impl ModelConfig {
    /// Compute per-branch hidden sizes, matching the Python `__init__` logic.
    pub fn branch_sizes(&self) -> (i64, i64, i64, i64) {
        let h = self.hid_units;
        if self.use_setconv_flow {
            let s = if self.sample_feats > 0 { h } else { 0 };
            let p = if self.predicate_feats > 0 { h } else { 0 };
            let j = if self.join_feats > 0 { h } else { 0 };
            let combined_hid = self.other_hid_units.unwrap_or(h);
            return (s, p, j, combined_hid);
        }
        let (s, p, j) = if h < 4 {
            (
                self.sample_feats * h,
                self.predicate_feats * h,
                self.join_feats * h,
            )
        } else {
            (
                h.min(2 * self.sample_feats),
                h.min(2 * self.predicate_feats),
                h.min(2 * self.join_feats),
            )
        };
        let combined_hid = if h < 4 {
            (s + p + j) * h
        } else {
            self.other_hid_units.unwrap_or(h)
        };
        (s, p, j, combined_hid)
    }
}

// ---------------------------------------------------------------------------
// XBatch — tensor bundle for one forward/backward pass
// ---------------------------------------------------------------------------

/// All tensors needed for a single forward pass.
/// Shapes follow the MSCN convention:
///   `table` / `pred` / `join`  →  `[batch, max_set_size, feat_dim]`
///   `*mask`                    →  `[batch, max_set_size, 1]`
///   `flow`                     →  `[batch, flow_feats]`   (or `[batch, 0]`)
///   `target`                   →  `[batch, 1]`
pub struct XBatch {
    pub table: Tensor,
    pub pred: Tensor,
    pub join: Tensor,
    pub flow: Tensor,
    pub tmask: Tensor,
    pub pmask: Tensor,
    pub jmask: Tensor,
    pub target: Tensor,
}

// ---------------------------------------------------------------------------
// Dropout Helper
// ---------------------------------------------------------------------------

fn apply_dropout(xs: &Tensor, drop_p: f64, train: bool) -> candle_core::Result<Tensor> {
    if !train || drop_p <= 0.0 {
        Ok(xs.clone())
    } else {
        candle_nn::ops::dropout(xs, drop_p as f32)
    }
}

// ---------------------------------------------------------------------------
// Helper: build XBatch from slices (shared by forward_slice implementations)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
pub fn pack_xbatch_from_slices(
    dev: &Device,
    batch: usize,
    table_data: &[f32],
    max_t: usize,
    t_dim: usize,
    tmask: &[f32],
    pred_data: &[f32],
    max_p: usize,
    p_dim: usize,
    pmask: &[f32],
    join_data: &[f32],
    max_j: usize,
    j_dim: usize,
    jmask: &[f32],
) -> candle_core::Result<XBatch> {
    let bs = batch;

    let total_len = table_data.len()
        + pred_data.len()
        + join_data.len()
        + tmask.len()
        + pmask.len()
        + jmask.len();

    let mut mega = Vec::with_capacity(total_len);
    mega.extend_from_slice(table_data);
    mega.extend_from_slice(pred_data);
    mega.extend_from_slice(join_data);
    mega.extend_from_slice(tmask);
    mega.extend_from_slice(pmask);
    mega.extend_from_slice(jmask);

    let mega_tensor = if total_len == 0 {
        Tensor::zeros(&[0], DType::F32, dev)?
    } else {
        Tensor::from_slice(&mega, total_len, dev)?
    };

    let mut offset = 0usize;
    let mut slice_3d = |len: usize, d0: usize, d1: usize| -> candle_core::Result<Tensor> {
        if d0 == 0 || d1 == 0 || len == 0 {
            offset += len;
            Tensor::zeros((bs, d0, d1), DType::F32, dev)
        } else {
            let t = mega_tensor.narrow(0, offset, len)?.reshape((bs, d0, d1))?;
            offset += len;
            Ok(t)
        }
    };

    let table = slice_3d(table_data.len(), max_t, t_dim)?;
    let pred = slice_3d(pred_data.len(), max_p, p_dim)?;
    let join = slice_3d(join_data.len(), max_j, j_dim)?;

    let mut slice_mask = |len: usize, d0: usize, d1: usize| -> candle_core::Result<Tensor> {
        if d0 == 0 || d1 == 0 || len == 0 {
            offset += len;
            Tensor::zeros((bs, 0, 1), DType::F32, dev)
        } else {
            let t = mega_tensor.narrow(0, offset, len)?.reshape((bs, d0, d1))?;
            offset += len;
            // Takes index 0 along feature dim, giving [bs, d0, 1]
            t.narrow(2, 0, 1)
        }
    };

    let tmask_t = slice_mask(tmask.len(), max_t, t_dim)?;
    let pmask_t = slice_mask(pmask.len(), max_p, p_dim)?;
    let jmask_t = slice_mask(jmask.len(), max_j, j_dim)?;

    Ok(XBatch {
        table,
        pred,
        join,
        flow: Tensor::zeros((bs, 0), DType::F32, dev)?,
        tmask: tmask_t,
        pmask: pmask_t,
        jmask: jmask_t,
        target: Tensor::zeros((bs, 1), DType::F32, dev)?,
    })
}

// ---------------------------------------------------------------------------
// MscnModel
// ---------------------------------------------------------------------------

pub struct MscnModel {
    pub cfg: ModelConfig,
    pub varmap: VarMap,
    sample_mlps: Vec<Linear>,
    predicate_mlps: Vec<Linear>,
    join_mlps: Vec<Linear>,
    flow_mlps: Vec<Linear>,
    out_mlp1: Linear,
    out_mlp2: Linear,
    device: Device,
}

/// Type alias matching Python's `SetConv = MSCNModel`.
pub type SetConv = MscnModel;

/// Deprecated alias kept for compatibility with earlier generated code.
pub type MSCNModel = MscnModel;

impl MscnModel {
    // -----------------------------------------------------------------------
    // Construction
    // -----------------------------------------------------------------------

    pub fn new(cfg: ModelConfig, device: Device) -> Self {
        let varmap = VarMap::new();
        Self::build(cfg, varmap, device)
    }

    fn build(cfg: ModelConfig, varmap: VarMap, device: Device) -> Self {
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
        let (sample_hid, pred_hid, join_hid, combined_hid) = cfg.branch_sizes();

        let build_mlp = |vb: VarBuilder, in_f: i64, hid_f: i64| -> Vec<Linear> {
            let mut mlps = Vec::new();
            if in_f == 0 {
                return mlps;
            }
            mlps.push(
                candle_nn::linear(in_f as usize, hid_f as usize, vb.pp("0"))
                    .expect("failed to create linear layer 0"),
            );
            for i in 1..cfg.num_hidden_layers {
                mlps.push(
                    candle_nn::linear(hid_f as usize, hid_f as usize, vb.pp(i.to_string()))
                        .expect("failed to create hidden linear layer"),
                );
            }
            mlps
        };

        let flow_mlps = if cfg.use_setconv_flow {
            build_mlp(vb.pp("flow_mlps"), cfg.flow_feats, cfg.hid_units)
        } else {
            Vec::new()
        };
        let flow_branch_dim = if cfg.use_setconv_flow && cfg.flow_feats > 0 {
            cfg.hid_units
        } else {
            cfg.flow_feats
        };
        let combined_in = sample_hid + pred_hid + join_hid + flow_branch_dim;
        let out_mlp2_in = if cfg.use_setconv_flow {
            combined_hid
        } else {
            combined_hid + cfg.flow_feats
        };

        let sample_mlps = build_mlp(vb.pp("sample_mlps"), cfg.sample_feats, sample_hid);
        let predicate_mlps = build_mlp(vb.pp("predicate_mlps"), cfg.predicate_feats, pred_hid);
        let join_mlps = build_mlp(vb.pp("join_mlps"), cfg.join_feats, join_hid);

        let out_mlp1 = candle_nn::linear(
            combined_in as usize,
            combined_hid as usize,
            vb.pp("out_mlp1"),
        )
        .expect("failed to create out_mlp1");
        let out_mlp2 =
            candle_nn::linear(out_mlp2_in as usize, cfg.n_out as usize, vb.pp("out_mlp2"))
                .expect("failed to create out_mlp2");

        Self {
            cfg,
            varmap,
            sample_mlps,
            predicate_mlps,
            join_mlps,
            flow_mlps,
            out_mlp1,
            out_mlp2,
            device,
        }
    }

    // -----------------------------------------------------------------------
    // Set-branch pooling  (shared by all three branches)
    // -----------------------------------------------------------------------

    /// Apply MLP layers element-wise then mean-pool over the set dimension.
    ///
    /// `features` : `[batch, set_size, feat_dim]`
    /// `mask`     : `[batch, set_size, 1]`  — 1.0 for real elements, 0.0 for padding
    /// Returns    : `[batch, hid_dim]`
    fn process_branch(
        &self,
        features: &Tensor,
        mask: &Tensor,
        mlps: &[Linear],
        train: bool,
    ) -> candle_core::Result<Tensor> {
        let dims = features.dims();
        let (batch, set_size, feat_dim) = (dims[0], dims[1], dims[2]);

        // Query Feature Masking (Robust-MSCN, Negi et al. VLDB 2023)
        let effective_mask = if train && self.cfg.query_mask_p > 0.0 {
            let rand = Tensor::rand(0.0f32, 1.0f32, mask.shape(), mask.device())?;
            let keep = rand
                .le(1.0 - self.cfg.query_mask_p as f32)?
                .to_dtype(DType::F32)?;
            mask.broadcast_mul(&keep)?
        } else {
            mask.clone()
        };

        let masked_features = if train && self.cfg.query_mask_p > 0.0 {
            features.broadcast_mul(&effective_mask)?
        } else {
            features.clone()
        };

        // Flatten to [batch*set_size, feat_dim], apply dropout, run MLP layers
        let mut hid = masked_features.reshape((batch * set_size, feat_dim))?;
        hid = apply_dropout(&hid, self.cfg.inp_dropout, train)?;

        for (layer_idx, mlp) in mlps.iter().enumerate() {
            hid = mlp.forward(&hid)?.relu()?;
            if !(self.cfg.use_setconv_flow && layer_idx > 0) {
                hid = apply_dropout(&hid, self.cfg.hl_dropout, train)?;
            }
        }

        // Reshape to [batch, set_size, hid_dim]
        let hid_dim = hid.dims()[1];
        let mut hid = hid.reshape((batch, set_size, hid_dim))?;

        // Zero padding slots using mask: [batch, set_size, 1] broadcasts with [batch, set_size, hid_dim]
        hid = hid.broadcast_mul(&effective_mask)?;

        // Sum over set dimension (dim 1) -> [batch, hid_dim]
        let sum_hid = hid.sum(1)?;

        // Norm is sum of mask over set dimension: [batch, 1]
        let norm = effective_mask.sum(1)?;
        let clamped_norm = norm.clamp(1e-9f32, f32::MAX)?;
        let pooled = sum_hid.broadcast_div(&clamped_norm)?;

        // If a set has no elements (norm == 0), zero out its output
        let is_empty = norm.eq(0.0)?.broadcast_as(pooled.shape())?;
        let zeros = Tensor::zeros_like(&pooled)?;
        is_empty.where_cond(&zeros, &pooled)
    }

    // -----------------------------------------------------------------------
    // Forward pass (train=true enables dropout)
    // -----------------------------------------------------------------------

    pub fn forward_t(&self, xbatch: &XBatch, train: bool) -> candle_core::Result<Tensor> {
        let mut tocat: Vec<Tensor> = Vec::new();

        if self.cfg.sample_feats != 0 {
            tocat.push(self.process_branch(
                &xbatch.table,
                &xbatch.tmask,
                &self.sample_mlps,
                train,
            )?);
        }
        if self.cfg.predicate_feats != 0 {
            tocat.push(self.process_branch(
                &xbatch.pred,
                &xbatch.pmask,
                &self.predicate_mlps,
                train,
            )?);
        }
        if self.cfg.join_feats != 0 {
            tocat.push(self.process_branch(&xbatch.join, &xbatch.jmask, &self.join_mlps, train)?);
        }

        // Flow features: SetConvFlow transforms via flow_mlps once; SetConv concats raw flow twice.
        let flow_processed = if self.cfg.flow_feats != 0 {
            let mut fd = apply_dropout(&xbatch.flow, self.cfg.inp_dropout, train)?;
            if self.cfg.use_setconv_flow {
                for (layer_idx, mlp) in self.flow_mlps.iter().enumerate() {
                    fd = mlp.forward(&fd)?.relu()?;
                    if layer_idx == 0 {
                        fd = apply_dropout(&fd, self.cfg.hl_dropout, train)?;
                    }
                }
                tocat.push(fd);
                None
            } else {
                tocat.push(fd.clone());
                Some(fd)
            }
        } else {
            None
        };

        let tocat_refs: Vec<&Tensor> = tocat.iter().collect();
        let mut hid = Tensor::cat(&tocat_refs, 1)?;
        hid = apply_dropout(&hid, self.cfg.comb_dropout, train)?;
        hid = self.out_mlp1.forward(&hid)?.relu()?;

        if let Some(fd) = flow_processed {
            hid = Tensor::cat(&[&hid, &fd], 1)?;
        }

        let out = self.out_mlp2.forward(&hid)?;
        if self.cfg.use_sigmoid {
            candle_nn::ops::sigmoid(&out)
        } else {
            Ok(out)
        }
    }

    // -----------------------------------------------------------------------
    // Device helpers
    // -----------------------------------------------------------------------

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Kept for API compatibility with pre-allocation routines.
    pub fn init_scratchpad(&self, _capacity: usize) {}

    // -----------------------------------------------------------------------
    // Bridge: Vec<f32> → Tensor → forward → Vec<f32>
    // -----------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    pub fn forward_slice(
        &self,
        batch: usize,
        table_data: &[f32],
        max_t: usize,
        t_dim: usize,
        tmask: &[f32],
        pred_data: &[f32],
        max_p: usize,
        p_dim: usize,
        pmask: &[f32],
        join_data: &[f32],
        max_j: usize,
        j_dim: usize,
        jmask: &[f32],
    ) -> Vec<f32> {
        let xbatch = pack_xbatch_from_slices(
            &self.device,
            batch,
            table_data,
            max_t,
            t_dim,
            tmask,
            pred_data,
            max_p,
            p_dim,
            pmask,
            join_data,
            max_j,
            j_dim,
            jmask,
        )
        .expect("pack_xbatch_from_slices failed");

        let out = self.forward_t(&xbatch, false).expect("forward_t failed");
        let _ = self.device.synchronize();

        let flat = out.flatten_all().expect("flatten failed");
        flat.to_vec1::<f32>().expect("to_vec1 failed")
    }

    // -----------------------------------------------------------------------
    // Weight collection / loading  (for checkpoint save/load)
    // -----------------------------------------------------------------------

    /// Export all parameters as a `{name: Vec<f32>}` map.
    pub fn collect_weights(&self) -> HashMap<String, Vec<f32>> {
        let mut m = HashMap::new();
        let data = self.varmap.data().lock().unwrap();
        for (name, var) in data.iter() {
            let tensor = var.as_tensor();
            let flat = tensor
                .flatten_all()
                .expect("collect_weights: flatten failed");
            let v: Vec<f32> = flat.to_vec1().expect("collect_weights: to_vec1 failed");
            m.insert(name.clone(), v);
        }
        m
    }

    /// Load weights from a `{name: Vec<f32>}` map.
    pub fn load_state_dict(
        &mut self,
        state: &HashMap<String, Vec<f32>>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let data = self.varmap.data().lock().unwrap();
        for (name, var) in data.iter() {
            if let Some(flat_data) = state.get(name) {
                let shape = var.shape();
                let numel = shape.elem_count();
                if flat_data.len() != numel {
                    return Err(format!(
                        "load_state_dict: '{}' size mismatch — got {}, expected {}",
                        name,
                        flat_data.len(),
                        numel,
                    )
                    .into());
                }
                let tensor = Tensor::from_slice(flat_data, shape, var.device())?;
                var.set(&tensor)?;
            }
        }
        Ok(())
    }

    /// Save weights to a `.safetensors` file via candle.
    pub fn save_weights(&self, path: &std::path::Path) -> Result<(), Box<dyn std::error::Error>> {
        self.varmap.save(path)?;
        Ok(())
    }

    /// Load weights from a `.safetensors` file via candle.
    pub fn load_weights(
        &mut self,
        path: &std::path::Path,
    ) -> Result<(), Box<dyn std::error::Error>> {
        self.varmap.load(path)?;
        Ok(())
    }

    /// Return the total number of trainable parameters in the model.
    pub fn param_count(&self) -> usize {
        let mut count = 0;
        let data = self.varmap.data().lock().unwrap();
        for (_, var) in data.iter() {
            count += var.shape().elem_count();
        }
        count
    }
}

// ---------------------------------------------------------------------------
// AnyModel
// ---------------------------------------------------------------------------

pub enum AnyModel {
    Mscn(MscnModel),
    Jgmp(crate::jgmp_model::JgmpModel),
}

impl AnyModel {
    pub fn new(cfg: ModelConfig, device: Device) -> Self {
        match cfg.model_type {
            ModelType::Jgmp => {
                let j_cfg = cfg.jgmp_cfg.clone().unwrap_or_default();
                AnyModel::Jgmp(crate::jgmp_model::JgmpModel::new(j_cfg, device))
            }
            ModelType::Mscn => AnyModel::Mscn(MscnModel::new(cfg, device)),
        }
    }

    pub fn param_count(&self) -> usize {
        match self {
            AnyModel::Mscn(m) => m.param_count(),
            AnyModel::Jgmp(m) => {
                let data = m.varmap().data().lock().unwrap();
                data.values().map(|v| v.shape().elem_count()).sum()
            }
        }
    }

    pub fn forward_t(&self, xbatch: &XBatch, train: bool) -> candle_core::Result<Tensor> {
        match self {
            AnyModel::Mscn(m) => m.forward_t(xbatch, train),
            AnyModel::Jgmp(_) => {
                candle_core::bail!("forward_t called on JGMP model: use forward_jgmp instead")
            }
        }
    }

    pub fn forward_jgmp(
        &self,
        batch: &crate::jgmp_featurizer::JgmpBatch,
    ) -> candle_core::Result<Tensor> {
        match self {
            AnyModel::Jgmp(m) => m.forward(batch),
            _ => candle_core::bail!("forward_jgmp called on non-JGMP model"),
        }
    }

    pub fn device(&self) -> &Device {
        match self {
            AnyModel::Mscn(m) => m.device(),
            AnyModel::Jgmp(m) => m.device(),
        }
    }

    pub fn varmap(&self) -> &VarMap {
        match self {
            AnyModel::Mscn(m) => &m.varmap,
            AnyModel::Jgmp(m) => m.varmap(),
        }
    }

    pub fn collect_weights(&self) -> HashMap<String, Vec<f32>> {
        match self {
            AnyModel::Mscn(m) => m.collect_weights(),
            AnyModel::Jgmp(m) => m.collect_weights(),
        }
    }

    pub fn load_state_dict(
        &mut self,
        state: &HashMap<String, Vec<f32>>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        match self {
            AnyModel::Mscn(m) => m.load_state_dict(state),
            AnyModel::Jgmp(m) => m.load_state_dict(state),
        }
    }

    pub fn save_weights(&self, path: &std::path::Path) -> Result<(), Box<dyn std::error::Error>> {
        match self {
            AnyModel::Mscn(m) => m.save_weights(path),
            AnyModel::Jgmp(m) => m.save_weights(path),
        }
    }

    pub fn load_weights(
        &mut self,
        path: &std::path::Path,
    ) -> Result<(), Box<dyn std::error::Error>> {
        match self {
            AnyModel::Mscn(m) => m.load_weights(path),
            AnyModel::Jgmp(m) => m.load_weights(path),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_slice(
        &self,
        batch: usize,
        table_data: &[f32],
        max_t: usize,
        t_dim: usize,
        tmask: &[f32],
        pred_data: &[f32],
        max_p: usize,
        p_dim: usize,
        pmask: &[f32],
        join_data: &[f32],
        max_j: usize,
        j_dim: usize,
        jmask: &[f32],
    ) -> Vec<f32> {
        match self {
            AnyModel::Mscn(m) => m.forward_slice(
                batch, table_data, max_t, t_dim, tmask, pred_data, max_p, p_dim, pmask, join_data,
                max_j, j_dim, jmask,
            ),
            AnyModel::Jgmp(_) => vec![0.0f32; batch],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_query_feature_masking() {
        let cfg = ModelConfig {
            sample_feats: 4,
            predicate_feats: 6,
            join_feats: 4,
            query_mask_p: 0.5,
            ..Default::default()
        };

        let dev = Device::Cpu;
        let model = MscnModel::new(cfg.clone(), dev.clone());

        // Create a synthetic batch with 2 queries, 2 tables, 3 predicates, 1 join
        let bs = 2;
        let xbatch = XBatch {
            table: Tensor::ones((bs, 2, 4), DType::F32, &dev).unwrap(),
            pred: Tensor::ones((bs, 3, 6), DType::F32, &dev).unwrap(),
            join: Tensor::ones((bs, 1, 4), DType::F32, &dev).unwrap(),
            flow: Tensor::zeros((bs, 0), DType::F32, &dev).unwrap(),
            tmask: Tensor::ones((bs, 2, 1), DType::F32, &dev).unwrap(),
            pmask: Tensor::ones((bs, 3, 1), DType::F32, &dev).unwrap(),
            jmask: Tensor::ones((bs, 1, 1), DType::F32, &dev).unwrap(),
            target: Tensor::zeros((bs, 1), DType::F32, &dev).unwrap(),
        };

        // Inference mode (train = false) MUST be deterministic despite query_mask_p > 0
        let out_inf1 = model.forward_t(&xbatch, false).unwrap();
        let out_inf2 = model.forward_t(&xbatch, false).unwrap();
        let diff = (out_inf1 - out_inf2)
            .unwrap()
            .abs()
            .unwrap()
            .sum_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert_eq!(diff, 0.0, "Inference must be deterministic");

        // When query_mask_p is 0.0, training forward pass is deterministic
        let mut cfg_no_mask = cfg.clone();
        cfg_no_mask.query_mask_p = 0.0;
        cfg_no_mask.inp_dropout = 0.0;
        cfg_no_mask.hl_dropout = 0.0;
        cfg_no_mask.comb_dropout = 0.0;
        let model_no_mask = MscnModel::new(cfg_no_mask, dev.clone());
        let out_nomask1 = model_no_mask.forward_t(&xbatch, true).unwrap();
        let out_nomask2 = model_no_mask.forward_t(&xbatch, true).unwrap();
        let diff_nomask = (out_nomask1 - out_nomask2)
            .unwrap()
            .abs()
            .unwrap()
            .sum_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert_eq!(
            diff_nomask, 0.0,
            "Training without dropout/masking must be deterministic"
        );
    }

    #[test]
    fn test_setconv_flow_branch_sizes_and_forward() {
        let cfg = ModelConfig {
            hid_units: 64,
            sample_feats: 4,
            predicate_feats: 6,
            join_feats: 4,
            flow_feats: 5,
            use_setconv_flow: true,
            ..Default::default()
        };

        assert_eq!(cfg.branch_sizes(), (64, 64, 64, 64));

        let dev = Device::Cpu;
        let model = MscnModel::new(cfg, dev.clone());
        assert_eq!(model.out_mlp1.weight().dims(), &[64, 256]);
        assert_eq!(model.out_mlp2.weight().dims(), &[1, 64]);

        let bs = 2;
        let xbatch = XBatch {
            table: Tensor::ones((bs, 2, 4), DType::F32, &dev).unwrap(),
            pred: Tensor::ones((bs, 2, 6), DType::F32, &dev).unwrap(),
            join: Tensor::ones((bs, 1, 4), DType::F32, &dev).unwrap(),
            flow: Tensor::ones((bs, 5), DType::F32, &dev).unwrap(),
            tmask: Tensor::ones((bs, 2, 1), DType::F32, &dev).unwrap(),
            pmask: Tensor::ones((bs, 2, 1), DType::F32, &dev).unwrap(),
            jmask: Tensor::ones((bs, 1, 1), DType::F32, &dev).unwrap(),
            target: Tensor::zeros((bs, 1), DType::F32, &dev).unwrap(),
        };
        let out = model.forward_t(&xbatch, false).unwrap();
        assert_eq!(out.dims(), &[bs, 1]);
    }
}
