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
                let parse_tbl = |side: &str| {
                    let s = side.trim();
                    s.rsplit_once('.')
                        .map(|(t, _)| t.trim())
                        .unwrap_or(s)
                        .to_string()
                };
                let t1 = parse_tbl(lhs);
                let t2 = parse_tbl(rhs);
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

        // 2. Multi-table join edges: allow both left-deep (`|head| == |tail| + 1`) and bushy
        // binary splits (`tail ⊂ head` with `comp = head \ tail` present in `node_dict`).
        for (head_idx, head_key) in nodes.iter().enumerate() {
            if head_key.len() < 2 {
                continue;
            }
            let head_set: HashSet<&str> = head_key.aliases().iter().map(String::as_str).collect();
            for (tail_idx, tail_key) in nodes.iter().enumerate() {
                if tail_key.is_empty() || tail_key.len() >= head_key.len() {
                    continue;
                }
                let tail_set: HashSet<&str> =
                    tail_key.aliases().iter().map(String::as_str).collect();
                if !tail_set.is_subset(&head_set) {
                    continue;
                }
                let comp_aliases: Vec<String> = head_set
                    .difference(&tail_set)
                    .map(|&s| s.to_string())
                    .collect();
                if comp_aliases.is_empty() {
                    continue;
                }
                let comp_key = SubplanKey::new(comp_aliases);
                let Some(&comp_idx) = node_dict.get(&comp_key) else {
                    continue;
                };
                let comp_set: HashSet<&str> =
                    comp_key.aliases().iter().map(String::as_str).collect();

                let mut connected = parsed_joins.is_empty();
                let mut has_non_equi = false;
                for (t1, t2, is_eq) in &parsed_joins {
                    let touches = (tail_set.contains(t1.as_str())
                        && comp_set.contains(t2.as_str()))
                        || (tail_set.contains(t2.as_str()) && comp_set.contains(t1.as_str()));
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

                let nilj_type = if comp_key.len() > 1 || has_non_equi {
                    3 // bushy or non-equijoin: disallow NILJ
                } else if tail_key.len() == 1 {
                    4 // single-table prefix
                } else {
                    2 // equijoin
                };
                edges_head.push(head_idx);
                edges_tail.push(tail_idx);
                edges_cost_node1.push(tail_idx);
                edges_cost_node2.push(comp_idx);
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

/// Default L2 norm clip threshold for per-query FlowLoss analytical gradients.
pub const DEFAULT_FLOW_GRAD_CLIP_NORM: f32 = 1.0;

/// Clip a gradient vector in place if its L2 norm exceeds `max_norm`.
pub fn clip_grad_l2_norm(grad: &mut [f32], max_norm: f32) {
    if max_norm <= 0.0 || !max_norm.is_finite() {
        return;
    }
    let norm_sq: f64 = grad.iter().map(|&g| (g as f64) * (g as f64)).sum();
    let norm = norm_sq.sqrt();
    if norm > max_norm as f64 && norm.is_finite() {
        let scale = (max_norm as f64 / norm) as f32;
        for g in grad.iter_mut() {
            *g *= scale;
        }
    }
}

/// Remove nodes unreachable from `SOURCE_NODE_CONST` via `tail -> head` edges
/// so the reduced Laplacian `G` is strictly positive-definite without diagonal leakage.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn prune_unreachable_nodes(
    nodes: Vec<SubplanKey>,
    final_node: usize,
    edges_head: Vec<usize>,
    edges_tail: Vec<usize>,
    edges_cost_node1: Vec<usize>,
    edges_cost_node2: Vec<usize>,
    nilj: Vec<i32>,
    true_cards: Vec<f32>,
) -> Option<(
    Vec<SubplanKey>,
    usize,
    Vec<usize>,
    Vec<usize>,
    Vec<usize>,
    Vec<usize>,
    Vec<i32>,
    Vec<f32>,
)> {
    let n = nodes.len();
    if n == 0 || final_node >= n {
        return None;
    }

    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut reachable = vec![false; n];
    let mut queue = std::collections::VecDeque::new();

    for (&head, &tail) in edges_head.iter().zip(edges_tail.iter()) {
        if head >= n {
            continue;
        }
        if tail == SOURCE_NODE_CONST {
            if !reachable[head] {
                reachable[head] = true;
                queue.push_back(head);
            }
        } else if tail < n {
            adj[tail].push(head);
        }
    }

    while let Some(u) = queue.pop_front() {
        for &v in &adj[u] {
            if !reachable[v] {
                reachable[v] = true;
                queue.push_back(v);
            }
        }
    }

    if !reachable[final_node] {
        return None;
    }

    let mut remap: Vec<Option<usize>> = vec![None; n];
    let mut new_nodes = Vec::with_capacity(n);
    let mut new_true_cards = Vec::with_capacity(n);
    for i in 0..n {
        if reachable[i] {
            remap[i] = Some(new_nodes.len());
            new_nodes.push(nodes[i].clone());
            new_true_cards.push(true_cards[i]);
        }
    }
    let new_final_node = remap[final_node]?;

    let mut new_head = Vec::with_capacity(edges_head.len());
    let mut new_tail = Vec::with_capacity(edges_tail.len());
    let mut new_c1 = Vec::with_capacity(edges_cost_node1.len());
    let mut new_c2 = Vec::with_capacity(edges_cost_node2.len());
    let mut new_nilj = Vec::with_capacity(nilj.len());

    for i in 0..edges_head.len() {
        let Some(nh) = remap.get(edges_head[i]).copied().flatten() else {
            continue;
        };
        let nt = if edges_tail[i] == SOURCE_NODE_CONST {
            SOURCE_NODE_CONST
        } else if let Some(m) = remap.get(edges_tail[i]).copied().flatten() {
            m
        } else {
            continue;
        };
        let nc1 = if edges_cost_node1[i] == SOURCE_NODE_CONST {
            SOURCE_NODE_CONST
        } else if let Some(m) = remap.get(edges_cost_node1[i]).copied().flatten() {
            m
        } else {
            continue;
        };
        let nc2 = if edges_cost_node2[i] == SOURCE_NODE_CONST {
            SOURCE_NODE_CONST
        } else if let Some(m) = remap.get(edges_cost_node2[i]).copied().flatten() {
            m
        } else {
            continue;
        };
        new_head.push(nh);
        new_tail.push(nt);
        new_c1.push(nc1);
        new_c2.push(nc2);
        new_nilj.push(nilj[i]);
    }

    if new_head.is_empty() {
        return None;
    }

    Some((
        new_nodes,
        new_final_node,
        new_head,
        new_tail,
        new_c1,
        new_c2,
        new_nilj,
        new_true_cards,
    ))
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

    let (
        nodes,
        final_node,
        edges_head,
        edges_tail,
        edges_cost_node1,
        edges_cost_node2,
        nilj,
        true_cards,
    ) = prune_unreachable_nodes(
        nodes,
        final_node,
        edges_head,
        edges_tail,
        edges_cost_node1,
        edges_cost_node2,
        nilj,
        true_cards,
    )?;

    let n = nodes.len();
    let m = edges_head.len();
    let true_cards_f64: Vec<f64> = true_cards.iter().map(|&c| c as f64).collect();
    let mut true_c_f64 = vec![1.0f64; m];
    let mut dgdx_dummy = vec![0.0f64; n * m];
    let mut g = vec![0.0f64; n * n];
    let mut q = vec![0.0f64; m * n];

    compute_optimization_variables_f64(
        &true_cards_f64,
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
        &mut true_c_f64,
        &mut dgdx_dummy,
        &mut g,
        &mut q,
    );

    let inv_g = invert_matrix_f64(&g, n).ok()?;

    let mut g_v = vec![0.0f64; n];
    g_v[final_node] = 1.0;
    let v = mat_vec_mul_f64(&inv_g, &g_v, n, n);

    // Compute optimal flow loss: sum_i true_c[i] * (Q v)_i^2
    let opt_flow_loss = compute_flow_cost_f64(&edges_head, &edges_tail, &q, &v, &true_c_f64, n, m);
    let true_c: Vec<f32> = true_c_f64.into_iter().map(|c| c as f32).collect();

    Some(FlowGraph {
        nodes,
        final_node,
        edges_head,
        edges_tail,
        edges_cost_node1,
        edges_cost_node2,
        nilj,
        true_cards,
        opt_flow_loss: (opt_flow_loss as f32).max(1e-6),
        true_c,
    })
}

/// Compute optimization variables in `f64` for numerical stability on high-dynamic-range
/// cardinality graphs (edge costs, derivatives `dgdx_t`, reduced Laplacian `G`, and `Q`).
#[allow(clippy::too_many_arguments)]
pub fn compute_optimization_variables_f64(
    ests: &[f64],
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
    costs: &mut [f64],
    dgdx_t: &mut [f64],
    g: &mut [f64],
    q: &mut [f64],
) {
    g.fill(0.0);
    q.fill(0.0);
    dgdx_t.fill(0.0);

    let scale_f = max_val - min_val;
    let card_divider = CARD_DIVIDER as f64;
    let nilj_const = NILJ_CONSTANT as f64;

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
                let cost = (card_divider * card1 + card_divider * card2).max(1e-4);
                costs[i] = cost;
                let cost_sq = cost * cost;
                dgdx_t[node1 * num_edges + i] = -(scale_f * card1 * card_divider) / cost_sq;
                dgdx_t[node2 * num_edges + i] = -(scale_f * card2 * card_divider) / cost_sq;
            }
            FlowCostModel::C => {
                // Cost model 11 from CEB: min(card1 * card2, nilj_cost)
                let nilj_val = nilj[i];
                let nilj_cost = if nilj_val == 1 || nilj_val == 4 {
                    card2 + nilj_const * card1
                } else if nilj_val == 2 {
                    card1 + nilj_const * card2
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
                        dgdx_t[node1 * num_edges + i] = -(scale_f * card1 * nilj_const) / cost_sq;
                        dgdx_t[node2 * num_edges + i] = -(scale_f * card2) / cost_sq;
                    } else {
                        dgdx_t[node1 * num_edges + i] = -(scale_f * card1) / cost_sq;
                        dgdx_t[node2 * num_edges + i] = -(scale_f * card2 * nilj_const) / cost_sq;
                    }
                }
            }
        }

        let cond = 1.0 / costs[i].max(1e-12);
        q[i * num_nodes + head_node] = cond;
        g[head_node * num_nodes + head_node] += cond;

        if tail_node != SOURCE_NODE_CONST {
            q[i * num_nodes + tail_node] = -cond;
            g[tail_node * num_nodes + tail_node] += cond;
            g[head_node * num_nodes + tail_node] -= cond;
            g[tail_node * num_nodes + head_node] -= cond;
        }
    }
    // No diagonal leak-to-ground regularizer: every node in a pruned graph is reachable
    // from the grounded SOURCE, so the reduced Laplacian G is strictly positive-definite.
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
    let ests_f64: Vec<f64> = ests.iter().map(|&v| v as f64).collect();
    let mut costs_f64 = vec![0.0f64; costs.len()];
    let mut dgdx_f64 = vec![0.0f64; dgdx_t.len()];
    let mut g_f64 = vec![0.0f64; g.len()];
    let mut q_f64 = vec![0.0f64; q.len()];

    compute_optimization_variables_f64(
        &ests_f64,
        min_val,
        max_val,
        edges_cost_node1,
        edges_cost_node2,
        edges_head,
        edges_tail,
        nilj,
        num_nodes,
        num_edges,
        cost_model,
        &mut costs_f64,
        &mut dgdx_f64,
        &mut g_f64,
        &mut q_f64,
    );

    for (dst, src) in costs.iter_mut().zip(costs_f64) {
        *dst = src as f32;
    }
    for (dst, src) in dgdx_t.iter_mut().zip(dgdx_f64) {
        *dst = src as f32;
    }
    for (dst, src) in g.iter_mut().zip(g_f64) {
        *dst = src as f32;
    }
    for (dst, src) in q.iter_mut().zip(q_f64) {
        *dst = src as f32;
    }
}

/// Compute total flow cost in `f64`: `sum_i true_c[i] * (Q v)_i^2`.
pub fn compute_flow_cost_f64(
    edges_head: &[usize],
    edges_tail: &[usize],
    q: &[f64],
    v: &[f64],
    true_c: &[f64],
    num_nodes: usize,
    num_edges: usize,
) -> f64 {
    let mut total = 0.0f64;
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
    let q_f64: Vec<f64> = q.iter().map(|&x| x as f64).collect();
    let v_f64: Vec<f64> = v.iter().map(|&x| x as f64).collect();
    let tc_f64: Vec<f64> = true_c.iter().map(|&x| x as f64).collect();
    compute_flow_cost_f64(
        edges_head, edges_tail, &q_f64, &v_f64, &tc_f64, num_nodes, num_edges,
    ) as f32
}

/// Evaluate forward flow loss and analytical gradients for a single query.
///
/// The Laplacian construction, matrix solve, and closed-form sensitivity pass all execute in
/// `f64` to preserve precision on ill-conditioned graphs; only the final loss and gradient are
/// converted back to `f32`.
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

    // Unnormalize yhat to cardinality estimates in f64: est = exp(yhat * (max - min) + min)
    let mut est_cards = vec![1.0f64; n];
    let mut clamped_low = vec![false; n];
    let mut clamped_high = vec![false; n];
    let range = max_val - min_val;
    let max_log_card = 1e12_f64.ln();

    for i in 0..n {
        let unnorm = (yhat[i] as f64) * range + min_val;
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

    let mut pred_c = vec![1.0f64; m];
    let mut dgdx_t = vec![0.0f64; n * m];
    let mut g = vec![0.0f64; n * n];
    let mut q = vec![0.0f64; m * n];

    compute_optimization_variables_f64(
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

    let inv_g = invert_matrix_f64(&g, n)?;

    let mut g_v = vec![0.0f64; n];
    g_v[graph.final_node] = 1.0;
    let v = mat_vec_mul_f64(&inv_g, &g_v, n, n);

    let true_c_f64: Vec<f64> = graph.true_c.iter().map(|&c| c as f64).collect();
    let opt_loss_f64 = (graph.opt_flow_loss as f64).max(1e-12);
    let raw_loss = compute_flow_cost_f64(
        &graph.edges_head,
        &graph.edges_tail,
        &q,
        &v,
        &true_c_f64,
        n,
        m,
    );

    let loss = if normalize {
        raw_loss / opt_loss_f64
    } else {
        raw_loss
    };

    // -----------------------------------------------------------------------
    // Backward Pass: Analytical closed-form sensitivity gradients (f64)
    // -----------------------------------------------------------------------

    // 1. QinvG = Q * invG (M x N)
    let mut q_inv_g = vec![0.0f64; m * n];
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
    let mut t_qv = vec![0.0f64; m];
    for i in 0..m {
        let head = graph.edges_head[i];
        let tail = graph.edges_tail[i];
        let mut flow = q[i * n + head] * v[head];
        if tail != SOURCE_NODE_CONST {
            flow += q[i * n + tail] * v[tail];
        }
        t_qv[i] = flow * true_c_f64[i] * 2.0;
    }

    // 3. dcdg: M-dim vector: dcdg[i] = sum_j df_dg[i, j] * t_qv[j]
    let mut dcdg = vec![0.0f64; m];
    for (i, dcdg_val) in dcdg.iter_mut().enumerate().take(m) {
        let hnode = graph.edges_head[i];
        let tnode = graph.edges_tail[i];
        let vh = v[hnode];
        let vt = if tnode != SOURCE_NODE_CONST {
            v[tnode]
        } else {
            0.0
        };

        let mut sum_dcdg = 0.0f64;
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
        let mut g_k = 0.0f64;
        for i in 0..m {
            g_k += dgdx_t[k * m + i] * dcdg[i];
        }
        if normalize {
            g_k /= opt_loss_f64;
        }
        // Zero out gradient pushing further into the [1.0, 1e12] clamp saturation boundary.
        if (clamped_low[k] && g_k > 0.0) || (clamped_high[k] && g_k < 0.0) {
            g_k = 0.0;
        }
        yhat_grad[k] = g_k as f32;
    }

    Ok((loss as f32, yhat_grad))
}

// ---------------------------------------------------------------------------
// Linear Algebra Helpers (Pure Rust, Zero C/C++ dependencies)
// ---------------------------------------------------------------------------

/// Matrix-vector multiplication in `f64`: `y = A * x`, where `A` is `(rows x cols)`.
pub fn mat_vec_mul_f64(a: &[f64], x: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let mut y = vec![0.0f64; rows];
    for (r, y_r) in y.iter_mut().enumerate().take(rows) {
        let mut sum = 0.0f64;
        let r_offset = r * cols;
        for (c, &x_c) in x.iter().enumerate().take(cols) {
            sum += a[r_offset + c] * x_c;
        }
        *y_r = sum;
    }
    y
}

/// Matrix-vector multiplication: y = A * x, where A is (rows x cols).
pub fn mat_vec_mul(a: &[f32], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let a_f64: Vec<f64> = a.iter().map(|&v| v as f64).collect();
    let x_f64: Vec<f64> = x.iter().map(|&v| v as f64).collect();
    mat_vec_mul_f64(&a_f64, &x_f64, rows, cols)
        .into_iter()
        .map(|v| v as f32)
        .collect()
}

/// Invert an `(n x n)` matrix in `f64` using Gauss-Jordan elimination with partial pivoting.
pub fn invert_matrix_f64(a: &[f64], n: usize) -> Result<Vec<f64>, String> {
    if n == 0 {
        return Err("Cannot invert 0x0 matrix".to_string());
    }
    if n == 1 {
        let v = a[0];
        if v.abs() < 1e-24 {
            return Err("Matrix is singular (1x1 zero)".to_string());
        }
        return Ok(vec![1.0 / v]);
    }

    // Augmented matrix [A | I]
    let mut aug = vec![0.0f64; n * 2 * n];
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

        if max_val < 1e-18 {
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
                if factor.abs() > 1e-24 {
                    for c in 0..cols2 {
                        aug[r * cols2 + c] -= factor * aug[i * cols2 + c];
                    }
                }
            }
        }
    }

    // Extract right half
    let mut inv = vec![0.0f64; n * n];
    for r in 0..n {
        for c in 0..n {
            inv[r * n + c] = aug[r * cols2 + (n + c)];
        }
    }

    Ok(inv)
}

/// Invert an (n x n) matrix using Gauss-Jordan elimination with partial pivoting (backed by `f64`).
pub fn invert_matrix(a: &[f32], n: usize) -> Result<Vec<f32>, String> {
    let a_f64: Vec<f64> = a.iter().map(|&v| v as f64).collect();
    invert_matrix_f64(&a_f64, n).map(|inv| inv.into_iter().map(|v| v as f32).collect())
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

    #[test]
    fn test_single_path_large_table_has_no_leak_and_zero_grad() {
        // Simulate JOB-scale single executed path with cast_info (~3.6e7 rows).
        // Without the +1e-6 diagonal leak, flow is strictly conserved on the single path:
        // normalized loss == 1.0 and analytical gradients are ~0 even at wrong estimates.
        let chain = vec![
            (SubplanKey::new(vec!["ci".into()]), 36_244_344.0),
            (SubplanKey::new(vec!["t".into()]), 2_528_312.0),
            (SubplanKey::new(vec!["ci".into(), "t".into()]), 36_244_344.0),
        ];
        let joins = vec!["t.id = ci.movie_id".to_string()];
        let fg = FlowGraph::from_subplans(&chain, &joins, 0.0, 18.0, FlowCostModel::HashJoin)
            .expect("single-path graph should be invertible without diagonal leak");

        // Severely perturb predicted cardinalities.
        let bad_yhat = vec![0.1f32, 0.9f32, 0.2f32];
        let (loss, grad) =
            evaluate_flow_loss(&bad_yhat, &fg, 0.0, 18.0, FlowCostModel::HashJoin, true).unwrap();
        assert!(
            (loss - 1.0).abs() < 1e-4,
            "single-path normalized loss must stay 1.0 without leak-to-ground, got {loss}"
        );
        assert!(
            grad.iter().all(|g| g.is_finite() && g.abs() < 1e-6),
            "single-path gradients must be ~0 without leak-to-ground, got {grad:?}"
        );
    }

    #[test]
    fn test_prune_unreachable_node_yields_invertible_graph() {
        // Node 2 ("orphan") has no path from SOURCE_NODE_CONST.
        let nodes = vec![
            SubplanKey::new(vec!["a".into()]),
            SubplanKey::new(vec!["b".into()]),
            SubplanKey::new(vec!["orphan".into()]),
            SubplanKey::new(vec!["a".into(), "b".into()]),
        ];
        let fg = finalize_flow_graph(
            nodes,
            3,
            vec![0, 1, 3],
            vec![SOURCE_NODE_CONST, SOURCE_NODE_CONST, 0],
            vec![SOURCE_NODE_CONST, SOURCE_NODE_CONST, 0],
            vec![SOURCE_NODE_CONST, SOURCE_NODE_CONST, 1],
            vec![0, 0, 4],
            vec![100.0, 200.0, 999.0, 150.0],
            0.0,
            10.0,
            FlowCostModel::HashJoin,
        )
        .expect("unreachable orphan node should be pruned cleanly");
        assert_eq!(fg.nodes.len(), 3);
        assert!(
            fg.nodes
                .iter()
                .all(|k| !k.aliases().contains(&"orphan".to_string()))
        );
        assert_eq!(fg.final_node, 2);
    }

    #[test]
    fn test_invert_matrix_f64_handles_ill_conditioned_laplacian() {
        // Reduced Laplacian with kappa(G) ~ 1e8 (exceeds f32 ~7-digit precision).
        let eps = 1e-8_f64;
        let g = vec![1.0 + eps, -eps, -eps, eps];
        let inv = invert_matrix_f64(&g, 2).expect("f64 inversion should succeed");
        for r in 0..2 {
            for c in 0..2 {
                let mut dot = 0.0f64;
                for k in 0..2 {
                    dot += g[r * 2 + k] * inv[k * 2 + c];
                }
                let expected = if r == c { 1.0 } else { 0.0 };
                assert!(
                    (dot - expected).abs() < 1e-6,
                    "g * inv at ({r}, {c}) = {dot}, expected {expected}"
                );
            }
        }
    }

    #[test]
    fn test_clip_grad_l2_norm() {
        let mut small = vec![0.3f32, 0.4];
        clip_grad_l2_norm(&mut small, DEFAULT_FLOW_GRAD_CLIP_NORM);
        assert!((small[0] - 0.3).abs() < 1e-6);
        assert!((small[1] - 0.4).abs() < 1e-6);

        let mut big = vec![30.0f32, 40.0];
        clip_grad_l2_norm(&mut big, DEFAULT_FLOW_GRAD_CLIP_NORM);
        let norm = (big[0] * big[0] + big[1] * big[1]).sqrt();
        assert!((norm - DEFAULT_FLOW_GRAD_CLIP_NORM).abs() < 1e-5);
    }

    #[test]
    fn test_from_subplans_schema_qualified_names() {
        let subplans = vec![
            (SubplanKey::new(vec!["s2.items".into()]), 500.0),
            (SubplanKey::new(vec!["s2.cats".into()]), 20.0),
            (
                SubplanKey::new(vec!["s2.items".into(), "s2.cats".into()]),
                100.0,
            ),
        ];
        let joins = vec!["s2.items.cat_id = s2.cats.id".to_string()];
        let fg = FlowGraph::from_subplans(&subplans, &joins, 0.0, 10.0, FlowCostModel::HashJoin)
            .expect("schema-qualified subplans should produce a valid FlowGraph");
        assert_eq!(fg.nodes.len(), 3);
        let yhat: Vec<f32> = fg
            .true_cards
            .iter()
            .map(|&c| (c.max(1.0).ln() / 10.0).clamp(0.0, 1.0))
            .collect();
        let (loss, grad) =
            evaluate_flow_loss(&yhat, &fg, 0.0, 10.0, FlowCostModel::HashJoin, true).unwrap();
        assert!(loss.is_finite());
        assert!(grad.iter().all(|g| g.is_finite()));
    }

    #[test]
    fn test_from_subplans_bushy_four_table_plan() {
        // Bushy plan (a ⋈ b) ⋈ (c ⋈ d) with no 3-table intermediate nodes.
        let subplans = vec![
            (SubplanKey::new(vec!["a".into()]), 100.0),
            (SubplanKey::new(vec!["b".into()]), 200.0),
            (SubplanKey::new(vec!["c".into()]), 150.0),
            (SubplanKey::new(vec!["d".into()]), 80.0),
            (SubplanKey::new(vec!["a".into(), "b".into()]), 300.0),
            (SubplanKey::new(vec!["c".into(), "d".into()]), 120.0),
            (
                SubplanKey::new(vec!["a".into(), "b".into(), "c".into(), "d".into()]),
                500.0,
            ),
        ];
        let joins = vec![
            "a.id = b.a_id".to_string(),
            "b.c_id = c.id".to_string(),
            "c.d_id = d.id".to_string(),
        ];
        let fg = FlowGraph::from_subplans(&subplans, &joins, 0.0, 10.0, FlowCostModel::HashJoin)
            .expect("bushy 4-table plan should produce a reachable FlowGraph");
        assert_eq!(fg.nodes.len(), 7);
        let ab_idx = fg
            .nodes
            .iter()
            .position(|k| k == &SubplanKey::new(vec!["a".into(), "b".into()]))
            .unwrap();
        let cd_idx = fg
            .nodes
            .iter()
            .position(|k| k == &SubplanKey::new(vec!["c".into(), "d".into()]))
            .unwrap();
        let incoming: Vec<(usize, i32)> = fg
            .edges_head
            .iter()
            .enumerate()
            .filter(|&(_, &h)| h == fg.final_node)
            .map(|(ei, _)| (fg.edges_tail[ei], fg.nilj[ei]))
            .collect();
        assert!(incoming.contains(&(ab_idx, 3)));
        assert!(incoming.contains(&(cd_idx, 3)));

        let yhat: Vec<f32> = fg
            .true_cards
            .iter()
            .map(|&c| (c.max(1.0).ln() / 10.0).clamp(0.0, 1.0))
            .collect();
        let (loss, grad) =
            evaluate_flow_loss(&yhat, &fg, 0.0, 10.0, FlowCostModel::HashJoin, true).unwrap();
        assert!(loss.is_finite());
        assert!(grad.iter().all(|g| g.is_finite()));
    }
}
