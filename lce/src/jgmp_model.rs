//! jgmp_model.rs — Pure Rust Candle implementation of the JGMP (Join Graph Message Passing) architecture.
//!
//! Features:
//! - Table-conditioned sample bitmap projections.
//! - Bidirectional foreign-key directional edge MLPs.
//! - Multi-Head Attention Message Passing (`MultiHeadAttentionConv`) with edge-gated attention.
//! - Layer-wise skip connections.
//! - Global Multi-Head Attention graph pooling with node count awareness.
//! - Final cardinality prediction MLP.

use std::collections::HashMap;

use candle_core::{DType, Device, Module, Result, Tensor};
use candle_nn::{Linear, VarBuilder, VarMap, linear};
use serde::{Deserialize, Serialize};

use crate::jgmp_featurizer::JgmpBatch;

fn leaky_relu(t: &Tensor) -> Result<Tensor> {
    let neg = (t * 0.01)?;
    t.maximum(&neg)
}

/// Numerically stable per-segment softmax over a 0/1 incidence matrix `dest_matrix` (`[B, M]`)
/// and element logits `gate` (`[M, 1]`).
pub(crate) fn segmented_softmax(gate: &Tensor, dest_matrix: &Tensor) -> Result<Tensor> {
    let m = gate.dim(0)?;
    if m == 0 {
        return Ok(gate.clone());
    }
    let gate_row = gate.reshape((1, m))?;
    let neg_mask = dest_matrix.affine(1e20, -1e20)?;
    let masked = (dest_matrix.broadcast_mul(&gate_row)? + neg_mask)?;
    let has_elem = dest_matrix
        .sum(1)?
        .gt(0.0f32)?
        .to_dtype(gate.dtype())?
        .unsqueeze(1)?;
    let seg_max = masked.max(1)?.unsqueeze(1)?.mul(&has_elem)?.detach();
    let elem_max = dest_matrix.t()?.matmul(&seg_max)?;

    let elem_active = dest_matrix
        .sum(0)?
        .gt(0.0f32)?
        .to_dtype(gate.dtype())?
        .unsqueeze(1)?;
    let shifted = (gate - elem_max)?.mul(&elem_active)?;
    let exp_gate = shifted.exp()?.mul(&elem_active)?;
    let sum_exp = dest_matrix.matmul(&exp_gate)?;
    let norm_factor = dest_matrix.t()?.matmul(&sum_exp)?;
    exp_gate.broadcast_div(&(norm_factor + 1e-9)?)
}

/// Project node sample bitmaps using table-conditioned linear weights (`matmul(W_t, s) + b_t`),
/// matching `BulkJGMPCardinalityModel` and `BulkMSCNCardinalityModel` in `dbis-ukon/jgmp` (linear, no activation).
pub(crate) fn project_table_samples(
    samples: &Tensor,
    table_ids: &Tensor,
    layers: &[Linear],
) -> Result<Tensor> {
    let num_nodes = samples.dim(0)?;
    let num_tables = layers.len();
    if num_nodes == 0 || num_tables == 0 {
        return Ok(samples.clone());
    }
    let tables_u32 = table_ids.to_vec1::<u32>()?;
    if num_nodes == 1 {
        let t_idx = (tables_u32[0] as usize).min(num_tables - 1);
        return layers[t_idx].forward(samples);
    }

    // Group node indices by table_id so we issue at most `<= num_tables` batched
    // Linear calls instead of `num_nodes` individual 1-row projections.
    let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); num_tables];
    for (node_idx, &t) in tables_u32.iter().enumerate() {
        let t_idx = (t as usize).min(num_tables - 1);
        buckets[t_idx].push(node_idx as u32);
    }
    let active_groups = buckets.iter().filter(|b| !b.is_empty()).count();
    if active_groups == 1 {
        let t_idx = (tables_u32[0] as usize).min(num_tables - 1);
        return layers[t_idx].forward(samples);
    }

    let dev = samples.device();
    let mut projected_chunks: Vec<Tensor> = Vec::with_capacity(active_groups);
    let mut inv_perm: Vec<u32> = vec![0; num_nodes];
    let mut cursor = 0u32;
    for (t_idx, node_indices) in buckets.into_iter().enumerate() {
        if node_indices.is_empty() {
            continue;
        }
        let idx_tensor = Tensor::from_slice(&node_indices, node_indices.len(), dev)?;
        let sub_samples = samples.index_select(&idx_tensor, 0)?;
        projected_chunks.push(layers[t_idx].forward(&sub_samples)?);
        for orig_pos in node_indices {
            inv_perm[orig_pos as usize] = cursor;
            cursor += 1;
        }
    }
    let refs: Vec<&Tensor> = projected_chunks.iter().collect();
    let stacked = Tensor::cat(&refs, 0)?;
    let inv_tensor = Tensor::from_slice(&inv_perm, num_nodes, dev)?;
    stacked.index_select(&inv_tensor, 0)
}

fn default_use_node_mlp() -> bool {
    true
}

/// Configuration parameters for the JGMP architecture.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JgmpModelConfig {
    pub num_tables: usize,
    pub num_joins: usize,
    pub bitmap_size: usize,
    pub sample_layer_size: usize,
    pub node_size: usize,
    #[serde(default = "default_use_node_mlp")]
    pub use_node_mlp: bool,
    pub edge_size: usize,
    pub conv_layers: usize,
    pub towers: usize,
    pub size_per_tower: usize,
    pub node_aggregate_head_size: usize,
    pub node_aggregate_heads: usize,
    pub final_size: usize,
}

impl Default for JgmpModelConfig {
    fn default() -> Self {
        Self {
            num_tables: 21,
            num_joins: 32,
            bitmap_size: 16,
            sample_layer_size: 32,
            node_size: 64,
            use_node_mlp: false,
            edge_size: 8,
            conv_layers: 3,
            towers: 4,
            size_per_tower: 8,
            node_aggregate_head_size: 128,
            node_aggregate_heads: 8,
            final_size: 256,
        }
    }
}

/// A single Multi-Head Attention Message Passing convolution layer.
pub struct MultiHeadAttentionConv {
    pre_layer: Linear,
    gate_layers: Vec<Linear>,
    val_layers: Vec<Linear>,
    out_layer: Linear,
    num_heads: usize,
    head_size: usize,
}

impl MultiHeadAttentionConv {
    pub fn new(
        in_node_size: usize,
        edge_size: usize,
        out_node_size: usize,
        num_heads: usize,
        head_size: usize,
        vb: VarBuilder,
    ) -> Result<Self> {
        let pre_layer = linear(in_node_size + edge_size, in_node_size, vb.pp("pre"))?;

        let mut gate_layers = Vec::with_capacity(num_heads);
        let mut val_layers = Vec::with_capacity(num_heads);

        for h in 0..num_heads {
            let gate = linear(in_node_size, 1, vb.pp(format!("gate_{}", h)))?;
            let val = linear(in_node_size, head_size, vb.pp(format!("val_{}", h)))?;
            gate_layers.push(gate);
            val_layers.push(val);
        }

        let aggr_size = num_heads * head_size + 1;
        let out_layer = linear(in_node_size + aggr_size, out_node_size, vb.pp("out"))?;

        Ok(Self {
            pre_layer,
            gate_layers,
            val_layers,
            out_layer,
            num_heads,
            head_size,
        })
    }

    pub fn forward(
        &self,
        x: &Tensor,
        edge_index: &Tensor,
        edge_attr: &Tensor,
        node_dest_matrix: &Tensor,
    ) -> Result<Tensor> {
        let num_edges = edge_attr.dim(0)?;
        if num_edges == 0 {
            // No edges: propagate x with zero message
            let zero_aggr = Tensor::zeros(
                (x.dim(0)?, self.num_heads * self.head_size + 1),
                DType::F32,
                x.device(),
            )?;
            let out_in = Tensor::cat(&[x, &zero_aggr], 1)?;
            return leaky_relu(&self.out_layer.forward(&out_in)?);
        }

        // 1. Gather source node embeddings
        let src_idx = edge_index.get(0)?.to_dtype(DType::U32)?;
        let x_src = x.index_select(&src_idx, 0)?;

        // 2. Compute edge messages
        let msg_in = Tensor::cat(&[&x_src, edge_attr], 1)?;
        let m = leaky_relu(&self.pre_layer.forward(&msg_in)?)?;

        // 3. Multi-head attentional aggregation
        let mut head_outputs = Vec::with_capacity(self.num_heads);
        for h in 0..self.num_heads {
            let gate = self.gate_layers[h].forward(&m)?;
            let val = self.val_layers[h].forward(&m)?;

            // Numerically stable segmented softmax over incoming edges
            let alpha = segmented_softmax(&gate, node_dest_matrix)?;

            let val_weighted = val.broadcast_mul(&alpha)?;
            let z_h = node_dest_matrix.matmul(&val_weighted)?;
            head_outputs.push(z_h);
        }

        // In-degree count feature
        let count = node_dest_matrix.sum(1)?.unsqueeze(1)?;
        let mut aggr_components: Vec<&Tensor> = head_outputs.iter().collect();
        aggr_components.push(&count);
        let messages = Tensor::cat(&aggr_components, 1)?;

        // 4. Update node embedding
        let out_in = Tensor::cat(&[x, &messages], 1)?;
        leaky_relu(&self.out_layer.forward(&out_in)?)
    }
}

/// The complete Join Graph Message Passing (JGMP) network.
pub struct JgmpModel {
    pub config: JgmpModelConfig,
    varmap: VarMap,
    pub device: Device,
    table_sample_layers: Vec<Linear>,
    node_mlp: Option<Linear>,
    edge_mlp: Linear,
    conv_layers: Vec<MultiHeadAttentionConv>,
    pool_gate_layers: Vec<Linear>,
    pool_val_layers: Vec<Linear>,
    final_linear1: Linear,
    final_linear2: Linear,
}

impl JgmpModel {
    pub fn new(config: JgmpModelConfig, device: Device) -> Self {
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);

        let mut table_sample_layers = Vec::with_capacity(config.num_tables);
        for t in 0..config.num_tables {
            let layer = linear(
                config.bitmap_size,
                config.sample_layer_size,
                vb.pp(format!("table_sample_{}", t)),
            )
            .expect("failed to create table sample layer");
            table_sample_layers.push(layer);
        }

        let node_mlp = if config.use_node_mlp {
            Some(
                linear(
                    config.sample_layer_size + 1,
                    config.node_size,
                    vb.pp("node_mlp"),
                )
                .expect("failed to create node mlp"),
            )
        } else {
            None
        };
        let initial_node_size = if config.use_node_mlp {
            config.node_size
        } else {
            config.sample_layer_size + 1
        };

        let edge_mlp = linear(config.num_joins + 1, config.edge_size, vb.pp("edge_mlp"))
            .expect("failed to create edge mlp");

        let mut conv_layers = Vec::with_capacity(config.conv_layers);
        let mut cur_node_size = initial_node_size;
        let conv_out_size = config.towers * config.size_per_tower;

        for l in 0..config.conv_layers {
            let conv = MultiHeadAttentionConv::new(
                cur_node_size,
                config.edge_size,
                conv_out_size,
                config.towers,
                config.size_per_tower,
                vb.pp(format!("conv_{}", l)),
            )
            .expect("failed to create conv layer");
            conv_layers.push(conv);
            cur_node_size = conv_out_size;
        }

        // Skip connection node size: initial_node_size + (conv_layers * conv_out_size)
        let total_skip_size = initial_node_size + config.conv_layers * conv_out_size;

        let mut pool_gate_layers = Vec::with_capacity(config.node_aggregate_heads);
        let mut pool_val_layers = Vec::with_capacity(config.node_aggregate_heads);
        for h in 0..config.node_aggregate_heads {
            let gate = linear(total_skip_size, 1, vb.pp(format!("pool_gate_{}", h)))
                .expect("failed to create pool gate");
            let val = linear(
                total_skip_size,
                config.node_aggregate_head_size,
                vb.pp(format!("pool_val_{}", h)),
            )
            .expect("failed to create pool val");
            pool_gate_layers.push(gate);
            pool_val_layers.push(val);
        }

        let pool_out_size = config.node_aggregate_heads * config.node_aggregate_head_size + 1;
        let final_linear1 = linear(pool_out_size, config.final_size, vb.pp("final_1"))
            .expect("failed to create final_1");
        let final_linear2 =
            linear(config.final_size, 1, vb.pp("final_2")).expect("failed to create final_2");

        Self {
            config,
            varmap,
            device,
            table_sample_layers,
            node_mlp,
            edge_mlp,
            conv_layers,
            pool_gate_layers,
            pool_val_layers,
            final_linear1,
            final_linear2,
        }
    }

    pub fn varmap(&self) -> &VarMap {
        &self.varmap
    }

    pub fn varmap_mut(&mut self) -> &mut VarMap {
        &mut self.varmap
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn save_weights(
        &self,
        path: &std::path::Path,
    ) -> std::result::Result<(), Box<dyn std::error::Error>> {
        self.varmap.save(path)?;
        Ok(())
    }

    pub fn load_weights(
        &mut self,
        path: &std::path::Path,
    ) -> std::result::Result<(), Box<dyn std::error::Error>> {
        self.varmap.load(path)?;
        Ok(())
    }

    pub fn forward(&self, batch: &JgmpBatch) -> Result<Tensor> {
        let num_nodes = batch.num_nodes;
        if num_nodes == 0 {
            return Tensor::zeros((batch.num_queries, 1), DType::F32, batch.target.device());
        }

        // 1. Table-conditioned sample projections (linear, matching upstream BulkJGMPCardinalityModel)
        let sample_embed = project_table_samples(
            &batch.shared_node_samples,
            &batch.shared_node_tables,
            &self.table_sample_layers,
        )?;

        // 2. Initial node embeddings: [samples, log_card] -> optional node_mlp
        let node_in = Tensor::cat(&[&sample_embed, &batch.shared_node_cards], 1)?;
        let mut cur_nodes = match &self.node_mlp {
            Some(mlp) => leaky_relu(&mlp.forward(&node_in)?)?,
            None => node_in,
        };

        // 3. Edge embeddings: edge_attr -> edge_mlp
        let edge_embed = if batch.num_edges > 0 {
            leaky_relu(&self.edge_mlp.forward(&batch.edge_attr)?)?
        } else {
            Tensor::zeros(
                (0, self.config.edge_size),
                DType::F32,
                batch.target.device(),
            )?
        };

        // 4. Message passing with skip connections
        let mut skip_nodes = Vec::with_capacity(self.conv_layers.len() + 1);
        skip_nodes.push(cur_nodes.clone());

        for conv in &self.conv_layers {
            cur_nodes = conv.forward(
                &cur_nodes,
                &batch.edge_index,
                &edge_embed,
                &batch.node_dest_matrix,
            )?;
            skip_nodes.push(cur_nodes.clone());
        }

        let skip_refs: Vec<&Tensor> = skip_nodes.iter().collect();
        let all_nodes = Tensor::cat(&skip_refs, 1)?; // [N, total_skip_size]

        // 5. Global Multi-Head Attention Graph Pooling
        let mut pool_heads = Vec::with_capacity(self.config.node_aggregate_heads);
        let single_graph = batch.num_queries == 1;
        for h in 0..self.config.node_aggregate_heads {
            let gate = self.pool_gate_layers[h].forward(&all_nodes)?;
            let val = self.pool_val_layers[h].forward(&all_nodes)?;

            if single_graph {
                let beta = candle_nn::ops::softmax(&gate, 0)?;
                let g_h = val.broadcast_mul(&beta)?.sum_keepdim(0)?;
                pool_heads.push(g_h);
            } else {
                let beta = segmented_softmax(&gate, &batch.query_dest_matrix)?;
                let val_weighted = val.broadcast_mul(&beta)?;
                let g_h = batch.query_dest_matrix.matmul(&val_weighted)?;
                pool_heads.push(g_h);
            }
        }

        // Query node count
        let q_count = if single_graph {
            Tensor::from_slice(&[num_nodes as f32], (1, 1), all_nodes.device())?
        } else {
            batch.query_dest_matrix.sum(1)?.unsqueeze(1)?
        };
        let mut pool_components: Vec<&Tensor> = pool_heads.iter().collect();
        pool_components.push(&q_count);
        let graph_repr = Tensor::cat(&pool_components, 1)?; // [Q, pool_out_size]

        // 6. Final prediction MLP
        let h1 = leaky_relu(&self.final_linear1.forward(&graph_repr)?)?;
        let out = self.final_linear2.forward(&h1)?;
        Ok(out)
    }

    /// Collect all trainable parameters into a serializable HashMap.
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

    /// Load parameters from a weight map.
    pub fn load_state_dict(
        &mut self,
        state: &HashMap<String, Vec<f32>>,
    ) -> std::result::Result<(), Box<dyn std::error::Error>> {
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
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn project_table_samples_batched_matches_per_node() {
        let dev = Device::Cpu;
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &dev);
        let layers: Vec<Linear> = (0..4)
            .map(|t| linear(8, 16, vb.pp(format!("t_{t}"))).unwrap())
            .collect();

        let samples = Tensor::randn(0.0f32, 1.0, (10, 8), &dev).unwrap();
        let table_ids = Tensor::from_slice(&[2u32, 0, 3, 2, 1, 0, 3, 2, 1, 0], 10, &dev).unwrap();
        let batched = project_table_samples(&samples, &table_ids, &layers)
            .unwrap()
            .to_vec2::<f32>()
            .unwrap();

        let ids_vec = table_ids.to_vec1::<u32>().unwrap();
        for (i, &tid) in ids_vec.iter().enumerate() {
            let expected = layers[tid as usize]
                .forward(&samples.narrow(0, i, 1).unwrap())
                .unwrap()
                .to_vec2::<f32>()
                .unwrap();
            for (a, b) in batched[i].iter().zip(expected[0].iter()) {
                assert!((a - b).abs() < 1e-5, "mismatch: {a} vs {b}");
            }
        }
    }
}
