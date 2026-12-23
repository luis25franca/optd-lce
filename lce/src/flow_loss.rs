//! flow_loss.rs — Flow Loss for cardinality estimation.
//!
//! Adapted from the Cardinality Estimation Benchmark (CEB) by Learned Systems Group (Negi et al.):
//! "Flow-Loss: Learning Cardinality Estimation with Physical Plan Feedback".
//!
//! Frames query optimization as an electrical network / min-cost flow problem over
//! the directed acyclic graph (DAG) of query subplans (the Subset Graph).
//!
//! Uses pure Rust linear algebra and closed-form analytical sensitivity gradients (df/dg, dC/dg).

use candle_core::{Device, Tensor};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

use crate::qrep::{QueryRep, SubplanKey};

pub const SOURCE_NODE_CONST: usize = usize::MAX;
pub const NILJ_CONSTANT: f32 = 0.001;
pub const CARD_DIVIDER: f32 = 0.001;

/// Supported physical cost models for edge transitions in the subset graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum FlowCostModel {
    /// Pure hash join cost model: Cost = card1 + card2 (matching CEB cost_model8 / cost_model9).
    HashJoin,
    /// Nested Loop Index Join vs Hash Join cost model (matching CEB cost_model11 / 'C').
    #[default]
    C,
}

/// The subplan DAG and edge topology extracted from a query's SubsetGraph.
#[derive(Debug, Clone)]
pub struct FlowGraph {
    pub nodes: Vec<SubplanKey>,
    pub final_node: usize,
    pub edges_head: Vec<usize>,
    pub edges_tail: Vec<usize>,
    pub edges_cost_node1: Vec<usize>,
    pub edges_cost_node2: Vec<usize>,
    pub nilj: Vec<i32>,
    pub true_cards: Vec<f32>,
    /// Precomputed optimal flow loss with true ground-truth cardinalities.
    pub opt_flow_loss: f32,
    /// Ground-truth true cost vector across edges.
    pub true_c: Vec<f32>,
}

impl FlowGraph {
    /// Build a schema-generic `FlowGraph` from observed `(SubplanKey, actual_rows)` subplans
    /// and join predicates (e.g., accumulated from DataFusion execution telemetry).
    ///
    /// Returns `None` if fewer than 2 nodes are present, no multi-table subplan exists, no valid
    /// join transitions exist, or the Laplacian matrix `G` is singular.
    pub fn from_subplans(
        subplans: &[(SubplanKey, f64)],
        joins: &[String],
        min_val: f64,
        max_val: f64,
        cost_model: FlowCostModel,
    ) -> Option<Self> {
        if subplans.len() < 2 {
            return None;
        }

        // Deduplicate by sorted SubplanKey, keeping the latest positive cardinality observation.
        let mut card_by_key: HashMap<SubplanKey, f32> = HashMap::with_capacity(subplans.len());
        for (key, actual) in subplans {
            if key.is_empty() {
                continue;
            }
            let val = if actual.is_finite() {
                (*actual as f32).max(1.0)
            } else {
                1.0
            };
            card_by_key.insert(key.clone(), val);
        }

        let mut nodes: Vec<SubplanKey> = card_by_key.keys().cloned().collect();
        if nodes.len() < 2 {
            return None;
        }
        nodes.sort();

        let n = nodes.len();
        let mut node_dict: HashMap<SubplanKey, usize> = HashMap::with_capacity(n);
        let mut final_node = 0usize;
        let mut max_len = 0usize;
        let mut true_cards = vec![1.0f32; n];

        for (i, node) in nodes.iter().enumerate() {
            node_dict.insert(node.clone(), i);
            true_cards[i] = card_by_key[node];
            if node.len() > max_len {
                max_len = node.len();
                final_node = i;
            }
        }
        if max_len < 2 {
            return None;
        }

        // Pre-parse join endpoints into `(table_a, table_b, is_equijoin)`.
        let parsed_joins: Vec<(String, String, bool)> = joins
            .iter()
            .filter_map(|j| {
                let (op, is_eq) = if j.contains("!=") || j.contains("<>") {
                    if j.contains("!=") {
                        ("!=", false)
                    } else {
                        ("<>", false)
                    }
                } else if j.contains('=') {
                    ("=", true)
                } else {
                    return None;
                };
                let (lhs, rhs) = j.split_once(op)?;
                let t1 = lhs.trim().split('.').next()?.trim().to_string();
                let t2 = rhs.trim().split('.').next()?.trim().to_string();
                if t1.is_empty() || t2.is_empty() {
                    None
                } else {
                    Some((t1, t2, is_eq))
                }
            })
            .collect();

        let mut edges_head: Vec<usize> = Vec::new();
        let mut edges_tail: Vec<usize> = Vec::new();
        let mut edges_cost_node1: Vec<usize> = Vec::new();
        let mut edges_cost_node2: Vec<usize> = Vec::new();
        let mut nilj: Vec<i32> = Vec::new();

        // 1. Single-table base edges from virtual SOURCE.
        for (i, node) in nodes.iter().enumerate() {
            if node.len() == 1 {
                edges_head.push(i);
                edges_tail.push(SOURCE_NODE_CONST);
                edges_cost_node1.push(SOURCE_NODE_CONST);
                edges_cost_node2.push(SOURCE_NODE_CONST);
                nilj.push(0);
            }
        }

        // 2. Multi-table join edges: `tail -> head` when `|head| == |tail| + 1` and `tail ⊂ head`.
        for (head_idx, head_key) in nodes.iter().enumerate() {
            if head_key.len() < 2 {
                continue;
            }
            let head_set: HashSet<&str> = head_key.aliases().iter().map(String::as_str).collect();
            for (tail_idx, tail_key) in nodes.iter().enumerate() {
                if head_key.len() != tail_key.len() + 1 {
                    continue;
                }
                let tail_set: HashSet<&str> =
                    tail_key.aliases().iter().map(String::as_str).collect();
                if !tail_set.is_subset(&head_set) {
                    continue;
                }
                let mut diff = head_set.difference(&tail_set);
                let Some(&new_alias) = diff.next() else {
                    continue;
                };
                if diff.next().is_some() {
                    continue;
                }
                let single_key = SubplanKey::new(vec![new_alias.to_string()]);
                let Some(&single_idx) = node_dict.get(&single_key) else {
                    continue;
                };

                let mut connected = parsed_joins.is_empty();
                let mut has_non_equi = false;
                for (t1, t2, is_eq) in &parsed_joins {
                    let touches = (t1 == new_alias && tail_set.contains(t2.as_str()))
                        || (t2 == new_alias && tail_set.contains(t1.as_str()));
                    if touches {
                        connected = true;
                        if !*is_eq {
                            has_non_equi = true;
                        }
                    }
                }
                if !connected && !parsed_joins.is_empty() {
                    // Allow cross-join transition only if no join-filtered edge matches.
                    continue;
                }

                let nilj_type = if tail_key.len() == 1 {
                    4 // single-table prefix
                } else if has_non_equi {
                    3 // non-equijoin: disallow NILJ
                } else {
                    2 // equijoin
                };
                edges_head.push(head_idx);
                edges_tail.push(tail_idx);
                edges_cost_node1.push(tail_idx);
                edges_cost_node2.push(single_idx);
                nilj.push(nilj_type);
            }
        }

        finalize_flow_graph(
            nodes,
            final_node,
            edges_head,
            edges_tail,
            edges_cost_node1,
            edges_cost_node2,
            nilj,
            true_cards,
            min_val,
            max_val,
            cost_model,
        )
    }

    /// Build a `FlowGraph` from a `QueryRep` (or return None if the query has < 2 tables or no subset graph).
    pub fn from_qrep(
        qrep: &QueryRep,
        min_val: f64,
        max_val: f64,
        cost_model: FlowCostModel,
    ) -> Option<Self> {
        let subsetg = &qrep.subset_graph;
        if subsetg.nodes.is_empty() {
            return None;
        }

        // Collect all subplan nodes excluding any source node representation, sorted.
        let mut nodes: Vec<SubplanKey> = subsetg
            .nodes
            .iter()
            .map(|n| n.key.clone())
            .filter(|k| !k.is_empty())
            .collect();

        if nodes.is_empty() {
            return None;
        }

        nodes.sort();
        nodes.dedup();

        let n = nodes.len();
        let mut node_dict: HashMap<SubplanKey, usize> = HashMap::with_capacity(n);
        let mut final_node = 0usize;
        let mut max_len = 0usize;

        for (i, node) in nodes.iter().enumerate() {
            node_dict.insert(node.clone(), i);
            if node.len() > max_len {
                max_len = node.len();
                final_node = i;
            }
        }

        // Extract true cardinalities for each node.
        let mut true_cards = vec![1.0f32; n];
        for (i, node_key) in nodes.iter().enumerate() {
            if let Some(sub_node) = subsetg.node(node_key)
                && let Some(ref c) = sub_node.cardinality
            {
                true_cards[i] = (c.actual as f32).max(1.0);
            }
        }

        let mut edges_head: Vec<usize> = Vec::new();
        let mut edges_tail: Vec<usize> = Vec::new();
        let mut edges_cost_node1: Vec<usize> = Vec::new();
        let mut edges_cost_node2: Vec<usize> = Vec::new();
        let mut nilj: Vec<i32> = Vec::new();

        // 1. Single-table base edges from virtual SOURCE to each 1-table node.
        for (i, node) in nodes.iter().enumerate() {
            if node.len() == 1 {
                edges_head.push(i);
                edges_tail.push(SOURCE_NODE_CONST);
                edges_cost_node1.push(SOURCE_NODE_CONST);
                edges_cost_node2.push(SOURCE_NODE_CONST);
                nilj.push(0);
            }
        }

        // 2. Multi-table join edges: edge from smaller prefix subset `tail` to `head`.
        // In subset_graph, directed edges go from larger to smaller: src (superset) -> dst (subset).
        for (src_key, dst_key) in subsetg.edges() {
            if src_key.len() == dst_key.len() + 1
                && let (Some(&head_idx), Some(&tail_idx)) =
                    (node_dict.get(src_key), node_dict.get(dst_key))
            {
                // Find the single table difference: src_key - dst_key
                let head_set: HashSet<&String> = src_key.aliases().iter().collect();
                let tail_set: HashSet<&String> = dst_key.aliases().iter().collect();
                let diff: Vec<String> =
                    head_set.difference(&tail_set).map(|&s| s.clone()).collect();

                if diff.len() == 1 {
                    let single_table_key = SubplanKey::new(diff);
                    if let Some(&single_idx) = node_dict.get(&single_table_key) {
                        edges_head.push(head_idx);
                        edges_tail.push(tail_idx);
                        edges_cost_node1.push(tail_idx);
                        edges_cost_node2.push(single_idx);

                        // Determine NILJ flag based on join structure (matching CEB flow_loss.py)
                        let nilj_type = if dst_key.len() == 1 {
                            4 // single-table prefix
                        } else {
                            let new_alias = &single_table_key.aliases()[0];
                            let mut fkey_join = true;
                            for (_, dst_alias, edge) in qrep
                                .join_graph
                                .edges()
                                .filter(|(s, _, _)| *s == new_alias.as_str())
                            {
                                if dst_key.contains(dst_alias)
                                    && (edge.join_condition.contains("!=")
                                        || edge.join_condition.contains("<>"))
                                {
                                    fkey_join = false;
                                    break;
                                }
                            }
                            if fkey_join {
                                2 // index-nested loop joinable
                            } else {
                                3 // non-equijoin: disallow NILJ
                            }
                        };
                        nilj.push(nilj_type);
                    }
                }
            }
        }

        finalize_flow_graph(
            nodes,
            final_node,
            edges_head,
            edges_tail,
            edges_cost_node1,
            edges_cost_node2,
            nilj,
            true_cards,
            min_val,
            max_val,
            cost_model,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn finalize_flow_graph(
    nodes: Vec<SubplanKey>,
    final_node: usize,
    edges_head: Vec<usize>,
    edges_tail: Vec<usize>,
    edges_cost_node1: Vec<usize>,
    edges_cost_node2: Vec<usize>,
    nilj: Vec<i32>,
    true_cards: Vec<f32>,
    min_val: f64,
    max_val: f64,
    cost_model: FlowCostModel,
) -> Option<FlowGraph> {
    if edges_head.is_empty() {
        return None;
    }

    let n = nodes.len();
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
        cost_model,
        &mut true_c,
        &mut dgdx_dummy,
        &mut g,
        &mut q,
    );

    let inv_g = invert_matrix(&g, n).ok()?;

    let mut g_v = vec![0.0f32; n];
    g_v[final_node] = 1.0;
    let v = mat_vec_mul(&inv_g, &g_v, n, n);

    // Compute optimal flow loss: sum_i true_c[i] * (Q v)_i^2
    let opt_flow_loss = compute_flow_cost(&edges_head, &edges_tail, &q, &v, &true_c, n, m);

    Some(FlowGraph {
        nodes,
        final_node,
        edges_head,
        edges_tail,
        edges_cost_node1,
        edges_cost_node2,
        nilj,
        true_cards,
        opt_flow_loss: opt_flow_loss.max(1e-6),
        true_c,
    })
}

/// Compute optimization variables: edge costs, derivatives dgdxT, Laplacian G, and incidence matrix Q.
#[allow(clippy::too_many_arguments)]
pub fn compute_optimization_variables(
    ests: &[f32],
    min_val: f64,
    max_val: f64,
    edges_cost_node1: &[usize],
    edges_cost_node2: &[usize],
    edges_head: &[usize],
    edges_tail: &[usize],
    nilj: &[i32],
    num_nodes: usize,
    num_edges: usize,
    cost_model: FlowCostModel,
    costs: &mut [f32],
    dgdx_t: &mut [f32],
    g: &mut [f32],
    q: &mut [f32],
) {
    g.fill(0.0);
    q.fill(0.0);
    dgdx_t.fill(0.0);

    let scale_f = (max_val - min_val) as f32;

    for i in 0..num_edges {
        let head_node = edges_head[i];
        let tail_node = edges_tail[i];

        if edges_cost_node1[i] == SOURCE_NODE_CONST {
            costs[i] = 1.0;
            let cond = 1.0;
            q[i * num_nodes + head_node] = cond;
            g[head_node * num_nodes + head_node] += cond;
            continue;
        }

        let node1 = edges_cost_node1[i];
        let node2 = edges_cost_node2[i];
        let card1 = ests[node1].max(1.0);
        let card2 = ests[node2].max(1.0);

        match cost_model {
            FlowCostModel::HashJoin => {
                let cost = (CARD_DIVIDER * card1 + CARD_DIVIDER * card2).max(1e-4);
                costs[i] = cost;
                let cost_sq = cost * cost;
                dgdx_t[node1 * num_edges + i] = -(scale_f * card1 * CARD_DIVIDER) / cost_sq;
                dgdx_t[node2 * num_edges + i] = -(scale_f * card2 * CARD_DIVIDER) / cost_sq;
            }
            FlowCostModel::C => {
                // Cost model 11 from CEB: min(card1 * card2, nilj_cost)
                let nilj_val = nilj[i];
                let nilj_cost = if nilj_val == 1 || nilj_val == 4 {
                    card2 + NILJ_CONSTANT * card1
                } else if nilj_val == 2 {
                    card1 + NILJ_CONSTANT * card2
                } else {
                    1e10
                };

                let hash_or_cartesian_cost = card1 * card2;
                if hash_or_cartesian_cost < nilj_cost {
                    let cost = hash_or_cartesian_cost.max(1e-4);
                    costs[i] = cost;
                    dgdx_t[node1 * num_edges + i] = -scale_f / cost;
                    dgdx_t[node2 * num_edges + i] = -scale_f / cost;
                } else {
                    let cost = nilj_cost.max(1e-4);
                    costs[i] = cost;
                    let cost_sq = cost * cost;
                    if nilj_val == 1 || nilj_val == 4 {
                        dgdx_t[node1 * num_edges + i] =
                            -(scale_f * card1 * NILJ_CONSTANT) / cost_sq;
                        dgdx_t[node2 * num_edges + i] = -(scale_f * card2) / cost_sq;
                    } else {
                        dgdx_t[node1 * num_edges + i] = -(scale_f * card1) / cost_sq;
                        dgdx_t[node2 * num_edges + i] =
                            -(scale_f * card2 * NILJ_CONSTANT) / cost_sq;
                    }
                }
            }
        }

        let cond = 1.0 / costs[i].max(1e-6);
        q[i * num_nodes + head_node] = cond;
        g[head_node * num_nodes + head_node] += cond;

        if tail_node != SOURCE_NODE_CONST {
            q[i * num_nodes + tail_node] = -cond;
            g[tail_node * num_nodes + tail_node] += cond;
            g[head_node * num_nodes + tail_node] -= cond;
            g[tail_node * num_nodes + head_node] -= cond;
        }
    }

    // Add tiny diagonal regularization to G to ensure invertibility
    for j in 0..num_nodes {
        g[j * num_nodes + j] += 1e-6;
    }
}

/// Compute total flow cost: `sum_i true_c[i] * (Q v)_i^2`
pub fn compute_flow_cost(
    edges_head: &[usize],
    edges_tail: &[usize],
    q: &[f32],
    v: &[f32],
    true_c: &[f32],
    num_nodes: usize,
    num_edges: usize,
) -> f32 {
    let mut total = 0.0f32;
    for i in 0..num_edges {
        let head = edges_head[i];
        let tail = edges_tail[i];
        let mut flow = q[i * num_nodes + head] * v[head];
        if tail != SOURCE_NODE_CONST {
            flow += q[i * num_nodes + tail] * v[tail];
        }
        total += true_c[i] * (flow * flow);
    }
    total
}

/// Evaluate forward flow loss and analytical gradients for a single query.
pub fn evaluate_flow_loss(
    yhat: &[f32],
    graph: &FlowGraph,
    min_val: f64,
    max_val: f64,
    cost_model: FlowCostModel,
    normalize: bool,
) -> Result<(f32, Vec<f32>), String> {
    let n = graph.nodes.len();
    let m = graph.edges_head.len();

    if yhat.len() != n {
        return Err(format!(
            "yhat length ({}) does not match graph nodes ({})",
            yhat.len(),
            n
        ));
    }

    // Unnormalize yhat to cardinality estimates: est = exp(yhat * (max - min) + min)
    let mut est_cards = vec![1.0f32; n];
    let mut clamped_low = vec![false; n];
    let mut clamped_high = vec![false; n];
    let range = (max_val - min_val) as f32;
    let min_f = min_val as f32;
    let max_log_card = 1e12_f32.ln();

    for i in 0..n {
        let unnorm = yhat[i] * range + min_f;
        if unnorm <= 0.0 {
            clamped_low[i] = true;
            est_cards[i] = 1.0;
        } else if unnorm >= max_log_card {
            clamped_high[i] = true;
            est_cards[i] = 1e12;
        } else {
            est_cards[i] = unnorm.exp();
        }
    }

    let mut pred_c = vec![1.0f32; m];
    let mut dgdx_t = vec![0.0f32; n * m];
    let mut g = vec![0.0f32; n * n];
    let mut q = vec![0.0f32; m * n];

    compute_optimization_variables(
        &est_cards,
        min_val,
        max_val,
        &graph.edges_cost_node1,
        &graph.edges_cost_node2,
        &graph.edges_head,
        &graph.edges_tail,
        &graph.nilj,
        n,
        m,
        cost_model,
        &mut pred_c,
        &mut dgdx_t,
        &mut g,
        &mut q,
    );

    let inv_g = invert_matrix(&g, n)?;

    let mut g_v = vec![0.0f32; n];
    g_v[graph.final_node] = 1.0;
    let v = mat_vec_mul(&inv_g, &g_v, n, n);

    let raw_loss = compute_flow_cost(
        &graph.edges_head,
        &graph.edges_tail,
        &q,
        &v,
        &graph.true_c,
        n,
        m,
    );

    let loss = if normalize {
        raw_loss / graph.opt_flow_loss
    } else {
        raw_loss
    };

    // -----------------------------------------------------------------------
    // Backward Pass: Analytical closed-form sensitivity gradients
    // -----------------------------------------------------------------------

    // 1. QinvG = Q * invG (M x N)
    let mut q_inv_g = vec![0.0f32; m * n];
    for i in 0..m {
        let head = graph.edges_head[i];
        let tail = graph.edges_tail[i];
        for j in 0..n {
            let mut val = q[i * n + head] * inv_g[head * n + j];
            if tail != SOURCE_NODE_CONST {
                val += q[i * n + tail] * inv_g[tail * n + j];
            }
            q_inv_g[i * n + j] = val;
        }
    }

    // 2. tQv: M-dim vector of edge flows weighted by true cost: 2 * true_c[i] * (Q v)_i
    let mut t_qv = vec![0.0f32; m];
    for i in 0..m {
        let head = graph.edges_head[i];
        let tail = graph.edges_tail[i];
        let mut flow = q[i * n + head] * v[head];
        if tail != SOURCE_NODE_CONST {
            flow += q[i * n + tail] * v[tail];
        }
        t_qv[i] = flow * graph.true_c[i] * 2.0;
    }

    // 3. dcdg: M-dim vector: dcdg[i] = sum_j df_dg[i, j] * t_qv[j]
    let mut dcdg = vec![0.0f32; m];
    for (i, dcdg_val) in dcdg.iter_mut().enumerate().take(m) {
        let hnode = graph.edges_head[i];
        let tnode = graph.edges_tail[i];
        let vh = v[hnode];
        let vt = if tnode != SOURCE_NODE_CONST {
            v[tnode]
        } else {
            0.0
        };

        let mut sum_dcdg = 0.0f32;
        for (j, &tqv_j) in t_qv.iter().enumerate().take(m) {
            let qgh = if i == j { 1.0 } else { 0.0 };
            let qgt = if i == j { -1.0 } else { 0.0 };

            let mut dfdg = vh * (qgh - q_inv_g[j * n + hnode]);
            if tnode != SOURCE_NODE_CONST {
                dfdg += vh * q_inv_g[j * n + tnode];
                dfdg += vt * (qgt + q_inv_g[j * n + hnode] - q_inv_g[j * n + tnode]);
            }

            sum_dcdg += dfdg * tqv_j;
        }
        *dcdg_val = sum_dcdg;
    }

    // 4. yhat_grad: N-dim vector: yhat_grad[k] = sum_i dgdx_t[k, i] * dcdg[i]
    let mut yhat_grad = vec![0.0f32; n];
    for k in 0..n {
        let mut g_k = 0.0f32;
        for i in 0..m {
            g_k += dgdx_t[k * m + i] * dcdg[i];
        }
        if normalize {
            g_k /= graph.opt_flow_loss;
        }
        // Zero out gradient pushing further into the [1.0, 1e12] clamp saturation boundary.
        if (clamped_low[k] && g_k > 0.0) || (clamped_high[k] && g_k < 0.0) {
            g_k = 0.0;
        }
        yhat_grad[k] = g_k;
    }

    Ok((loss, yhat_grad))
}

// ---------------------------------------------------------------------------
// Linear Algebra Helpers (Pure Rust, Zero C/C++ dependencies)
// ---------------------------------------------------------------------------

/// Matrix-vector multiplication: y = A * x, where A is (rows x cols).
pub fn mat_vec_mul(a: &[f32], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; rows];
    for (r, y_r) in y.iter_mut().enumerate().take(rows) {
        let mut sum = 0.0f32;
        let r_offset = r * cols;
        for (c, &x_c) in x.iter().enumerate().take(cols) {
            sum += a[r_offset + c] * x_c;
        }
        *y_r = sum;
    }
    y
}

/// Invert an (n x n) matrix using LU decomposition with partial pivoting.
pub fn invert_matrix(a: &[f32], n: usize) -> Result<Vec<f32>, String> {
    if n == 0 {
        return Err("Cannot invert 0x0 matrix".to_string());
    }
    if n == 1 {
        let v = a[0];
        if v.abs() < 1e-12 {
            return Err("Matrix is singular (1x1 zero)".to_string());
        }
        return Ok(vec![1.0 / v]);
    }

    // Augmented matrix [A | I]
    let mut aug = vec![0.0f32; n * 2 * n];
    for r in 0..n {
        for c in 0..n {
            aug[r * 2 * n + c] = a[r * n + c];
        }
        aug[r * 2 * n + (n + r)] = 1.0;
    }

    // Gauss-Jordan elimination with partial pivoting
    let cols2 = 2 * n;
    for i in 0..n {
        // Find pivot
        let mut max_row = i;
        let mut max_val = aug[i * cols2 + i].abs();
        for r in (i + 1)..n {
            let val = aug[r * cols2 + i].abs();
            if val > max_val {
                max_val = val;
                max_row = r;
            }
        }

        if max_val < 1e-9 {
            return Err("Matrix is singular or ill-conditioned".to_string());
        }

        // Swap rows
        if max_row != i {
            for c in 0..cols2 {
                aug.swap(i * cols2 + c, max_row * cols2 + c);
            }
        }

        // Normalize pivot row
        let pivot = aug[i * cols2 + i];
        let inv_pivot = 1.0 / pivot;
        for c in 0..cols2 {
            aug[i * cols2 + c] *= inv_pivot;
        }

        // Eliminate column in other rows
        for r in 0..n {
            if r != i {
                let factor = aug[r * cols2 + i];
                if factor.abs() > 1e-12 {
                    for c in 0..cols2 {
                        aug[r * cols2 + c] -= factor * aug[i * cols2 + c];
                    }
                }
            }
        }
    }

    // Extract right half
    let mut inv = vec![0.0f32; n * n];
    for r in 0..n {
        for c in 0..n {
            inv[r * n + c] = aug[r * cols2 + (n + c)];
        }
    }

    Ok(inv)
}

/// Create a surrogate loss tensor in Candle that propagates exact analytical flow loss gradients
/// during `opt.backward_step(&surrogate)`.
///
/// Mathematical rationale:
/// Given pred tensor $\hat{\mathbf{y}}$ and analytical gradient vector $\mathbf{g} = \frac{\partial \mathcal{L}}{\partial \hat{\mathbf{y}}}$,
/// the surrogate scalar $\mathcal{L}_{\text{surr}} = \sum_i \hat{y}_i \cdot g_i$ satisfies:
/// $\frac{\partial \mathcal{L}_{\text{surr}}}{\partial \hat{y}_i} = g_i$.
pub fn candle_surrogate_loss(
    preds: &Tensor,
    analytical_grad: &[f32],
    device: &Device,
) -> candle_core::Result<Tensor> {
    let grad_t = Tensor::from_slice(analytical_grad, (analytical_grad.len(), 1), device)?;
    (preds * grad_t)?.sum_all()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_flow_loss_nonzero_min_val_unnorm_and_grad() {
        // 5 nodes: a (0), b (1), ab (2), ac (3), abc (4)
        // Two competing paths to abc: ab -> abc (node1=ab, node2=c_leaf_via_0) vs ac -> abc
        let min_val = 2.0f64;
        let max_val = 12.0f64;

        let true_cards = vec![100.0f32, 200.0f32, 50.0f32, 800.0f32, 400.0f32];
        // Edges:
        // 0: SOURCE -> a (0)
        // 1: SOURCE -> b (1)
        // 2: a(0) -> ab(2)   [cost_node1=0, cost_node2=1]
        // 3: a(0) -> ac(3)   [cost_node1=0, cost_node2=1]
        // 4: ab(2) -> abc(4) [cost_node1=2, cost_node2=1]
        // 5: ac(3) -> abc(4) [cost_node1=3, cost_node2=1]
        let edges_head = vec![0, 1, 2, 3, 4, 4];
        let edges_tail = vec![SOURCE_NODE_CONST, SOURCE_NODE_CONST, 0, 0, 2, 3];
        let edges_cost_node1 = vec![SOURCE_NODE_CONST, SOURCE_NODE_CONST, 0, 0, 2, 3];
        let edges_cost_node2 = vec![SOURCE_NODE_CONST, SOURCE_NODE_CONST, 1, 1, 1, 1];
        let nilj = vec![0, 0, 4, 4, 2, 2];

        let n = 5;
        let m = 6;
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
        let inv_g = invert_matrix(&g, n).unwrap();
        let mut g_v = vec![0.0f32; n];
        g_v[4] = 1.0;
        let v = mat_vec_mul(&inv_g, &g_v, n, n);
        let opt_flow_loss = compute_flow_cost(&edges_head, &edges_tail, &q, &v, &true_c, n, m);

        let graph = FlowGraph {
            nodes: vec![
                SubplanKey::new(vec!["a".into()]),
                SubplanKey::new(vec!["b".into()]),
                SubplanKey::new(vec!["a".into(), "b".into()]),
                SubplanKey::new(vec!["a".into(), "c".into()]),
                SubplanKey::new(vec!["a".into(), "b".into(), "c".into()]),
            ],
            final_node: 4,
            edges_head,
            edges_tail,
            edges_cost_node1,
            edges_cost_node2,
            nilj,
            true_cards: true_cards.clone(),
            opt_flow_loss: opt_flow_loss.max(1e-6),
            true_c,
        };

        // True normalized yhat = (ln(card) - min_val) / (max_val - min_val)
        let true_yhat: Vec<f32> = true_cards
            .iter()
            .map(|&c| ((c.ln() as f64 - min_val) / (max_val - min_val)) as f32)
            .collect();
        let (loss_at_true, _) = evaluate_flow_loss(
            &true_yhat,
            &graph,
            min_val,
            max_val,
            FlowCostModel::HashJoin,
            true,
        )
        .unwrap();
        assert!(
            (loss_at_true - 1.0).abs() < 1e-4,
            "At true normalized yhat, normalized FlowLoss must be ~1.0 even when min_val > 0, got {}",
            loss_at_true
        );

        // Perturb ab cardinality (node 2) significantly so flow splits suboptimally
        let mut yhat = true_yhat;
        yhat[2] += 0.35;
        let (_loss, grad) = evaluate_flow_loss(
            &yhat,
            &graph,
            min_val,
            max_val,
            FlowCostModel::HashJoin,
            true,
        )
        .unwrap();
        let eps = 5e-3f32;
        let mut y_plus = yhat.clone();
        y_plus[2] += eps;
        let mut y_minus = yhat.clone();
        y_minus[2] -= eps;
        let (l_plus, _) = evaluate_flow_loss(
            &y_plus,
            &graph,
            min_val,
            max_val,
            FlowCostModel::HashJoin,
            true,
        )
        .unwrap();
        let (l_minus, _) = evaluate_flow_loss(
            &y_minus,
            &graph,
            min_val,
            max_val,
            FlowCostModel::HashJoin,
            true,
        )
        .unwrap();
        let fd = (l_plus - l_minus) / (2.0 * eps);
        let rel_err = (fd - grad[2]).abs() / fd.abs().max(1e-6);
        assert!(
            grad[2].abs() > 1e-4 && rel_err < 0.02,
            "Analytical gradient {} disagreed with finite-difference {} (rel_err={})",
            grad[2],
            fd,
            rel_err
        );
    }

    #[test]
    fn test_flow_graph_non_equijoin_sets_nilj_3() {
        use crate::qrep::{
            CardinalityInfo, JoinEdge, JoinGraph, JoinNode, SubsetEdge, SubsetGraph, SubsetNode,
        };

        let qrep = QueryRep {
            name: "test".to_string(),
            template_name: "test".to_string(),
            workload: "job".to_string(),
            sql: String::new(),
            join_graph: JoinGraph {
                directed: false,
                nodes: vec![
                    JoinNode {
                        id: "a".into(),
                        real_name: "a".into(),
                        predicates: vec![],
                        pred_cols: vec![],
                        pred_types: vec![],
                        pred_vals: vec![],
                    },
                    JoinNode {
                        id: "b".into(),
                        real_name: "b".into(),
                        predicates: vec![],
                        pred_cols: vec![],
                        pred_types: vec![],
                        pred_vals: vec![],
                    },
                    JoinNode {
                        id: "c".into(),
                        real_name: "c".into(),
                        predicates: vec![],
                        pred_cols: vec![],
                        pred_types: vec![],
                        pred_vals: vec![],
                    },
                ],
                adjacency: vec![
                    vec![
                        JoinEdge {
                            id: "b".into(),
                            join_condition: "a.id = b.aid".into(),
                        },
                        JoinEdge {
                            id: "c".into(),
                            join_condition: "a.id != c.aid".into(),
                        },
                    ],
                    vec![JoinEdge {
                        id: "a".into(),
                        join_condition: "a.id = b.aid".into(),
                    }],
                    vec![JoinEdge {
                        id: "a".into(),
                        join_condition: "a.id != c.aid".into(),
                    }],
                ],
            },
            subset_graph: SubsetGraph {
                nodes: vec![
                    SubsetNode {
                        key: SubplanKey::new(vec!["a".into()]),
                        cardinality: Some(CardinalityInfo {
                            actual: 100.0,
                            expected: None,
                            total: None,
                        }),
                        exec_time: None,
                    },
                    SubsetNode {
                        key: SubplanKey::new(vec!["b".into()]),
                        cardinality: Some(CardinalityInfo {
                            actual: 200.0,
                            expected: None,
                            total: None,
                        }),
                        exec_time: None,
                    },
                    SubsetNode {
                        key: SubplanKey::new(vec!["c".into()]),
                        cardinality: Some(CardinalityInfo {
                            actual: 300.0,
                            expected: None,
                            total: None,
                        }),
                        exec_time: None,
                    },
                    SubsetNode {
                        key: SubplanKey::new(vec!["a".into(), "b".into()]),
                        cardinality: Some(CardinalityInfo {
                            actual: 150.0,
                            expected: None,
                            total: None,
                        }),
                        exec_time: None,
                    },
                    SubsetNode {
                        key: SubplanKey::new(vec!["a".into(), "b".into(), "c".into()]),
                        cardinality: Some(CardinalityInfo {
                            actual: 50.0,
                            expected: None,
                            total: None,
                        }),
                        exec_time: None,
                    },
                ],
                adjacency: vec![
                    vec![],
                    vec![],
                    vec![],
                    vec![
                        SubsetEdge {
                            target: SubplanKey::new(vec!["a".into()]),
                        },
                        SubsetEdge {
                            target: SubplanKey::new(vec!["b".into()]),
                        },
                    ],
                    vec![SubsetEdge {
                        target: SubplanKey::new(vec!["a".into(), "b".into()]),
                    }],
                ],
            },
        };
        let fg = FlowGraph::from_qrep(&qrep, 0.0, 10.0, FlowCostModel::C).unwrap();
        assert!(
            fg.nilj.contains(&3),
            "Expected non-equijoin transition edge to get nilj=3, got {:?}",
            fg.nilj
        );
    }

    #[test]
    fn test_flow_graph_from_subplans_single_path_and_diamond() {
        let single_tbl = vec![(SubplanKey::new(vec!["a".into()]), 100.0)];
        assert!(
            FlowGraph::from_subplans(&single_tbl, &[], 0.0, 10.0, FlowCostModel::HashJoin)
                .is_none()
        );

        // 3-table single executed path: a, b, c, (a,b), (a,b,c)
        let chain = vec![
            (SubplanKey::new(vec!["a".into()]), 100.0),
            (SubplanKey::new(vec!["b".into()]), 200.0),
            (SubplanKey::new(vec!["c".into()]), 50.0),
            (SubplanKey::new(vec!["a".into(), "b".into()]), 150.0),
            (
                SubplanKey::new(vec!["a".into(), "b".into(), "c".into()]),
                80.0,
            ),
        ];
        let joins = vec!["a.id = b.a_id".to_string(), "b.id = c.b_id".to_string()];
        let fg = FlowGraph::from_subplans(&chain, &joins, 0.0, 10.0, FlowCostModel::HashJoin)
            .expect("chain subplans should yield a FlowGraph");
        assert_eq!(fg.nodes.len(), 5);
        assert!(fg.opt_flow_loss.is_finite() && fg.opt_flow_loss > 0.0);

        let ests: Vec<f32> = fg
            .true_cards
            .iter()
            .map(|&c| ((c.ln() - 0.0) / 10.0) * 1.1)
            .collect();
        let (loss, grads) =
            evaluate_flow_loss(&ests, &fg, 0.0, 10.0, FlowCostModel::HashJoin, true).unwrap();
        assert!(loss.is_finite());
        assert_eq!(grads.len(), fg.nodes.len());
        assert!(grads.iter().all(|g| g.is_finite()));

        // Multi-path diamond adds (b, c) alternative edge into (a, b, c).
        let mut diamond = chain;
        diamond.push((SubplanKey::new(vec!["b".into(), "c".into()]), 60.0));
        let fg_d = FlowGraph::from_subplans(&diamond, &joins, 0.0, 10.0, FlowCostModel::HashJoin)
            .expect("diamond subplans should yield a FlowGraph");
        assert_eq!(fg_d.nodes.len(), 6);
        assert!(
            fg_d.edges_head.len() > fg.edges_head.len(),
            "diamond should contain both join paths"
        );
    }
}
