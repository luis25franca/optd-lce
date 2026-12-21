//! qrep.rs — query representation: deserialisation and graph accessors.
//!
//! Mirrors `query_representation/query.py` and the relevant parts of
//! `query_representation/utils.py`, adapted for JSON input (no pkl, no networkx).
//!
//! ## JSON format
//!
//! Each `.json` file contains a top-level object with three keys:
//!
//! ```json
//! {
//!   "sql": "SELECT COUNT(*) ...",
//!   "join_graph":   { "directed": false, "nodes": [...], "adjacency": [...] },
//!   "subset_graph": { "directed": true,  "nodes": [...], "adjacency": [...] }
//! }
//! ```
//!
//! ### join_graph nodes
//! Each node carries the table alias, its real name, and any filter predicates:
//! ```json
//! { "id": "t",
//!   "real_name": "title",
//!   "predicates": [" t.production_year>1977"],
//!   "pred_cols":  ["t.production_year"],
//!   "pred_types": ["lt"],
//!   "pred_vals":  [[1977, null]] }
//! ```
//!
//! ### join_graph adjacency entries
//! Each entry names the neighbouring alias and the join condition:
//! ```json
//! { "id": "mc", "join_condition": "t.id = mc.movie_id" }
//! ```
//!
//! ### subset_graph nodes
//! Node ids are **JSON arrays** of sorted alias strings:
//! ```json
//! { "id": ["mc", "t"],
//!   "cardinality": { "actual": 412564, "expected": 185227, "total": 1087137 } }
//! ```
//!
//! ### subset_graph adjacency entries
//! Neighbour ids are also arrays:
//! ```json
//! { "id": ["t"] }
//! ```

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use serde::Deserialize;
use serde_json::Value;

use crate::featurizer::PredicateValue;

// ---------------------------------------------------------------------------
// Shared cardinality / exec-time info
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize)]
pub struct CardinalityInfo {
    /// True cardinality (actual row count).
    #[serde(default)]
    pub actual: f64,
    /// PostgreSQL estimate.
    pub expected: Option<f64>,
    /// Total rows in the base table (used for selectivity normalisation).
    pub total: Option<f64>,
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct ExecTime {
    pub actual: Option<f64>,
}

// ---------------------------------------------------------------------------
// Join-graph  (undirected)
// ---------------------------------------------------------------------------

/// One node in the join graph — represents a single table alias.
#[derive(Debug, Clone, Deserialize)]
pub struct JoinNode {
    /// Alias used in the SQL query (e.g. `"t"`).
    pub id: String,
    /// Actual table name (e.g. `"title"`).
    #[serde(default)]
    pub real_name: String,
    /// Raw predicate strings for this table.
    #[serde(default)]
    pub predicates: Vec<String>,
    /// Column names referenced in predicates (e.g. `"t.production_year"`).
    #[serde(default)]
    pub pred_cols: Vec<String>,
    /// Operator type for each predicate (e.g. `"lt"`, `"eq"`, `"ilike"`).
    #[serde(default)]
    pub pred_types: Vec<String>,
    /// Predicate values — may be a scalar, `[lo, hi]` for ranges, or a list for IN.
    /// `null` means open-ended (e.g. `[1977, null]` = `> 1977`).
    #[serde(default)]
    pub pred_vals: Vec<Value>,
}

/// One adjacency-list entry in the join graph.
#[derive(Debug, Clone, Deserialize)]
pub struct JoinEdge {
    /// Target alias.
    pub id: String,
    /// SQL join condition string (e.g. `"t.id = mc.movie_id"`).
    #[serde(default)]
    pub join_condition: String,
}

/// The join graph: nodes are table aliases, edges are join conditions.
#[derive(Debug, Clone, Deserialize)]
pub struct JoinGraph {
    pub nodes: Vec<JoinNode>,
    pub adjacency: Vec<Vec<JoinEdge>>,
    #[serde(default)]
    pub directed: bool,
}

impl JoinGraph {
    /// Iterate `(alias, node)` pairs.
    pub fn nodes(&self) -> impl Iterator<Item = (&str, &JoinNode)> {
        self.nodes.iter().map(|n| (n.id.as_str(), n))
    }

    /// Iterate `(src_alias, dst_alias, edge)` triples.
    /// In an undirected graph each physical edge appears twice (once per direction).
    pub fn edges(&self) -> impl Iterator<Item = (&str, &str, &JoinEdge)> {
        self.nodes
            .iter()
            .zip(self.adjacency.iter())
            .flat_map(|(src, adj)| adj.iter().map(move |e| (src.id.as_str(), e.id.as_str(), e)))
    }

    /// Unique join condition strings (deduplicated across both directions).
    pub fn unique_join_conditions(&self) -> Vec<&str> {
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        for (_, _, e) in self.edges() {
            if !e.join_condition.is_empty() && seen.insert(&e.join_condition) {
                out.push(e.join_condition.as_str());
            }
        }
        out
    }

    /// Look up a node by alias.
    pub fn node(&self, alias: &str) -> Option<&JoinNode> {
        self.nodes.iter().find(|n| n.id == alias)
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Number of unique join conditions (undirected edges).
    pub fn edge_count(&self) -> usize {
        self.adjacency
            .iter()
            .flat_map(|adj| adj.iter())
            .filter(|e| !e.join_condition.is_empty())
            .count()
            / 2 // each undirected edge is stored in both directions
    }

    /// Alias → real table name map.
    pub fn alias_map(&self) -> HashMap<String, String> {
        self.nodes
            .iter()
            .filter(|n| !n.real_name.is_empty())
            .map(|n| (n.id.clone(), n.real_name.clone()))
            .collect()
    }

    /// All table aliases present in this query.
    pub fn aliases(&self) -> Vec<&str> {
        self.nodes.iter().map(|n| n.id.as_str()).collect()
    }

    /// All real table names present in this query.
    pub fn tables(&self) -> Vec<&str> {
        self.nodes.iter().map(|n| n.real_name.as_str()).collect()
    }
}

// ---------------------------------------------------------------------------
// Subset-graph  (directed)
// ---------------------------------------------------------------------------

/// A subplan key: a sorted list of table aliases.
/// Mirrors the Python tuple-of-aliases used as networkx node keys.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SubplanKey(pub Vec<String>);

impl SubplanKey {
    pub fn new(mut aliases: Vec<String>) -> Self {
        aliases.sort();
        SubplanKey(aliases)
    }

    pub fn aliases(&self) -> &[String] {
        &self.0
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// True if this key contains the given alias.
    pub fn contains(&self, alias: &str) -> bool {
        self.0.iter().any(|a| a == alias)
    }
}

impl std::fmt::Display for SubplanKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "[{}]", self.0.join(", "))
    }
}

/// One node in the subset graph — represents one subplan (set of joined tables).
#[derive(Debug, Clone)]
pub struct SubsetNode {
    /// Sorted list of aliases in this subplan.
    pub key: SubplanKey,
    pub cardinality: Option<CardinalityInfo>,
    pub exec_time: Option<ExecTime>,
}

/// One adjacency-list entry in the subset graph.
#[derive(Debug, Clone)]
pub struct SubsetEdge {
    /// The subplan this edge points to.
    pub target: SubplanKey,
}

/// The subset graph: nodes are subplans, edges point from larger to smaller.
#[derive(Debug, Clone)]
pub struct SubsetGraph {
    pub nodes: Vec<SubsetNode>,
    pub adjacency: Vec<Vec<SubsetEdge>>,
}

impl SubsetGraph {
    /// Iterate `(key, node)` pairs.
    pub fn nodes(&self) -> impl Iterator<Item = (&SubplanKey, &SubsetNode)> {
        self.nodes.iter().map(|n| (&n.key, n))
    }

    /// Iterate `(src_key, dst_key, ())` triples.
    pub fn edges(&self) -> impl Iterator<Item = (&SubplanKey, &SubplanKey)> {
        self.nodes
            .iter()
            .zip(self.adjacency.iter())
            .flat_map(|(src, adj)| adj.iter().map(move |e| (&src.key, &e.target)))
    }

    /// Look up a subplan node by key.
    pub fn node(&self, key: &SubplanKey) -> Option<&SubsetNode> {
        self.nodes.iter().find(|n| &n.key == key)
    }

    /// Subplan key for the full join (all tables).
    pub fn full_join_key(&self) -> Option<&SubplanKey> {
        self.nodes.iter().map(|n| &n.key).max_by_key(|k| k.len())
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }
}

// ---------------------------------------------------------------------------
// Raw deserialisation helpers for subset_graph
// (node ids are JSON arrays, not strings)
// ---------------------------------------------------------------------------

/// Deserialise a JSON value that may be either a string alias or an array
/// of alias strings into a `SubplanKey`.
fn parse_subplan_id(v: &Value) -> Option<SubplanKey> {
    match v {
        Value::String(s) => {
            // Single-alias node stored as a plain string
            Some(SubplanKey::new(vec![s.clone()]))
        }
        Value::Array(arr) => {
            let aliases: Vec<String> = arr
                .iter()
                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                .collect();
            if aliases.is_empty() {
                None
            } else {
                Some(SubplanKey::new(aliases))
            }
        }
        _ => None,
    }
}

// Intermediate structs for serde before we convert ids to SubplanKey
#[derive(Deserialize)]
struct RawSubsetNode {
    pub id: Value,
    pub cardinality: Option<CardinalityInfo>,
    pub exec_time: Option<ExecTime>,
}

#[derive(Deserialize)]
struct RawSubsetEdge {
    pub id: Value,
}

#[derive(Deserialize)]
struct RawSubsetGraph {
    pub nodes: Vec<RawSubsetNode>,
    pub adjacency: Vec<Vec<RawSubsetEdge>>,
    #[allow(dead_code)]
    #[serde(default)]
    pub directed: bool,
}

impl TryFrom<RawSubsetGraph> for SubsetGraph {
    type Error = String;

    fn try_from(raw: RawSubsetGraph) -> Result<Self, Self::Error> {
        let nodes: Vec<SubsetNode> = raw
            .nodes
            .into_iter()
            .map(|rn| {
                let key = parse_subplan_id(&rn.id)
                    .ok_or_else(|| format!("unparseable subset node id: {:?}", rn.id))?;
                Ok(SubsetNode {
                    key,
                    cardinality: rn.cardinality,
                    exec_time: rn.exec_time,
                })
            })
            .collect::<Result<_, String>>()?;

        let adjacency: Vec<Vec<SubsetEdge>> = raw
            .adjacency
            .into_iter()
            .map(|adj_list| {
                adj_list
                    .into_iter()
                    .filter_map(|re| parse_subplan_id(&re.id).map(|target| SubsetEdge { target }))
                    .collect()
            })
            .collect();

        Ok(SubsetGraph { nodes, adjacency })
    }
}

// ---------------------------------------------------------------------------
// QueryRep  (top-level document)
// ---------------------------------------------------------------------------

/// A complete query representation, loaded from one JSON file.
#[derive(Debug, Clone)]
pub struct QueryRep {
    /// File name (back-filled from path if absent in JSON).
    pub name: String,
    /// Template directory name (e.g. `"1a"`).
    pub template_name: String,
    /// Workload name (e.g. `"job"`).
    pub workload: String,
    /// Original SQL string.
    pub sql: String,
    /// Join graph (alias nodes + join-condition edges).
    pub join_graph: JoinGraph,
    /// Subset graph (subplan nodes + containment edges).
    pub subset_graph: SubsetGraph,
}

// Raw intermediate for serde
#[derive(Deserialize)]
struct RawQueryRep {
    #[serde(default)]
    name: String,
    #[serde(default)]
    template_name: String,
    #[serde(default)]
    workload: String,
    #[serde(default)]
    sql: String,
    join_graph: JoinGraph,
    subset_graph: RawSubsetGraph,
}

// ---------------------------------------------------------------------------
// Python query.py equivalents
// ---------------------------------------------------------------------------

impl QueryRep {
    // --- get_tables ----------------------------------------------------------

    /// Return `(tables, aliases)` — mirrors Python's `get_tables(qrep)`.
    pub fn get_tables(&self) -> (Vec<&str>, Vec<&str>) {
        let aliases = self.join_graph.aliases();
        let tables = self.join_graph.tables();
        (tables, aliases)
    }

    // --- get_predicates ------------------------------------------------------

    /// Return `(pred_cols, pred_types, pred_vals)` across all table nodes.
    /// Mirrors Python's `get_predicates(qrep)`.
    pub fn get_predicates(&self) -> (Vec<&str>, Vec<&str>, Vec<&Value>) {
        let mut cols = Vec::new();
        let mut types = Vec::new();
        let mut vals = Vec::new();

        for node in &self.join_graph.nodes {
            if node.pred_cols.is_empty() {
                continue;
            }
            for ((col, ty), val) in node
                .pred_cols
                .iter()
                .zip(&node.pred_types)
                .zip(&node.pred_vals)
            {
                cols.push(col.as_str());
                types.push(ty.as_str());
                vals.push(val);
            }
        }
        (cols, types, vals)
    }

    // --- get_joins -----------------------------------------------------------

    /// Return all unique join condition strings.
    /// Mirrors Python's `get_joins(qrep)`.
    pub fn get_joins(&self) -> Vec<&str> {
        self.join_graph.unique_join_conditions()
    }

    // --- get_true_cardinalities ----------------------------------------------

    /// Map from `SubplanKey` → true cardinality.
    /// Mirrors Python's `get_true_cardinalities(qrep)`.
    pub fn get_true_cardinalities(&self) -> HashMap<&SubplanKey, f64> {
        self.subset_graph
            .nodes()
            .filter_map(|(key, node)| node.cardinality.as_ref().map(|c| (key, c.actual)))
            .collect()
    }

    // --- get_postgres_cardinalities ------------------------------------------

    /// Map from `SubplanKey` → PostgreSQL estimate.
    /// Mirrors Python's `get_postgres_cardinalities(qrep)`.
    pub fn get_postgres_cardinalities(&self) -> HashMap<&SubplanKey, f64> {
        self.subset_graph
            .nodes()
            .filter_map(|(key, node)| {
                node.cardinality
                    .as_ref()
                    .and_then(|c| c.expected)
                    .map(|e| (key, e))
            })
            .collect()
    }

    // --- subplan_to_sql ------------------------------------------------------

    /// Reconstruct the `SELECT COUNT(*)` SQL for a given subplan.
    /// Mirrors Python's `subplan_to_sql(qrep, subplan_node)`.
    pub fn subplan_to_sql(&self, key: &SubplanKey) -> String {
        let alias_set: HashSet<&str> = key.aliases().iter().map(|s| s.as_str()).collect();

        // FROM clause
        let mut froms: Vec<String> = key
            .aliases()
            .iter()
            .filter_map(|alias| {
                self.join_graph.node(alias).map(|n| {
                    if n.real_name.is_empty() {
                        alias.clone()
                    } else {
                        format!("{} AS {}", n.real_name, alias)
                    }
                })
            })
            .collect();
        froms.sort();

        // WHERE conditions: predicates + join conditions
        let mut conds: Vec<String> = Vec::new();

        for alias in key.aliases() {
            if let Some(node) = self.join_graph.node(alias) {
                for pred in &node.predicates {
                    let p = pred.trim().to_string();
                    if !p.is_empty() && !conds.contains(&p) {
                        conds.push(p);
                    }
                }
            }
        }

        let mut seen_joins = HashSet::new();
        for (src, dst, edge) in self.join_graph.edges() {
            if alias_set.contains(src) && alias_set.contains(dst) {
                let jc = edge.join_condition.trim().to_string();
                if !jc.is_empty() && seen_joins.insert(jc.clone()) {
                    conds.push(jc);
                }
            }
        }
        conds.sort();

        let from_clause = froms.join(" , ");
        if conds.is_empty() {
            format!("SELECT COUNT(*) FROM {}", from_clause)
        } else {
            format!(
                "SELECT COUNT(*) FROM {} WHERE {}",
                from_clause,
                conds.join(" AND ")
            )
        }
    }
}

// ---------------------------------------------------------------------------
// Value normalisation helpers (mirrors Python pred_val handling)
// ---------------------------------------------------------------------------

/// Convert a `serde_json::Value` into the typed `PredicateValue` that
/// the featurizer expects.
pub fn value_to_pred_value(v: &Value) -> PredicateValue {
    match v {
        Value::Null => PredicateValue::Null,
        Value::Bool(b) => PredicateValue::Bool(*b),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                PredicateValue::Int(i)
            } else {
                PredicateValue::Float(n.as_f64().unwrap_or(0.0))
            }
        }
        Value::String(s) => PredicateValue::Str(s.clone()),
        Value::Array(arr) => PredicateValue::List(arr.iter().map(value_to_pred_value).collect()),
        Value::Object(map) => PredicateValue::Dict(
            map.iter()
                .map(|(k, v)| (k.clone(), value_to_pred_value(v)))
                .collect(),
        ),
    }
}

/// Flatten a pred_val into string tokens for `seen_preds` tracking.
/// Handles scalars, `[lo, hi]` range pairs, `{"literal": ...}` dicts, and nulls.
pub fn flatten_pred_val_to_strings(v: &Value) -> Vec<String> {
    match v {
        Value::Null => vec![],
        Value::Bool(b) => vec![b.to_string()],
        Value::Number(n) => vec![n.to_string()],
        Value::String(s) => vec![s.clone()],
        Value::Array(arr) => arr.iter().flat_map(flatten_pred_val_to_strings).collect(),
        Value::Object(map) => {
            if let Some(lit) = map.get("literal") {
                flatten_pred_val_to_strings(lit)
            } else {
                vec![]
            }
        }
    }
}

/// Try to interpret a pred_val as `f64` for column min/max tracking.
pub fn try_val_as_f64(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => s.parse::<f64>().ok(),
        Value::Array(arr) => arr.iter().find_map(try_val_as_f64),
        Value::Object(m) => m.get("literal").and_then(try_val_as_f64),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// File I/O
// ---------------------------------------------------------------------------

/// Load one `.json` query-rep file.
/// Back-fills `name`, `template_name`, and `workload` from the file path
/// when they are absent in the JSON (matching Python's `load_qdata` behaviour).
pub fn load_qrep(path: &Path) -> Result<QueryRep, Box<dyn std::error::Error>> {
    let text = std::fs::read_to_string(path)?;
    let raw: RawQueryRep = serde_json::from_str(&text).map_err(|e| {
        Box::new(std::io::Error::other(format!(
            "Failed to parse {:?}: {}",
            path, e
        ))) as Box<dyn std::error::Error>
    })?;

    let subset_graph = SubsetGraph::try_from(raw.subset_graph).map_err(|e| {
        Box::new(std::io::Error::other(format!(
            "subset_graph in {:?}: {}",
            path, e
        ))) as Box<dyn std::error::Error>
    })?;

    let mut qrep = QueryRep {
        name: raw.name,
        template_name: raw.template_name,
        workload: raw.workload,
        sql: raw.sql,
        join_graph: raw.join_graph,
        subset_graph,
    };

    if qrep.name.is_empty() {
        qrep.name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_string();
    }
    if qrep.template_name.is_empty() {
        qrep.template_name = path
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_string();
    }
    if qrep.workload.is_empty() {
        qrep.workload = path
            .parent()
            .and_then(|p| p.parent())
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_string();
    }

    Ok(qrep)
}

/// Load and validate a batch of `.json` files.
/// Skips files where any subset_graph node is missing cardinality or has
/// `actual < 1` — matching Python's `load_qdata` filter exactly.
pub fn load_qdata(paths: &[PathBuf]) -> Vec<QueryRep> {
    let mut out = Vec::new();
    for path in paths {
        let qrep = match load_qrep(path) {
            Ok(q) => q,
            Err(e) => {
                eprintln!("load_qrep {:?}: {}", path, e);
                continue;
            }
        };

        let skip = qrep
            .subset_graph
            .nodes
            .iter()
            .any(|n| match &n.cardinality {
                None => true,
                Some(c) => c.actual < 1.0 || c.expected.is_none(),
            });
        if skip {
            continue;
        }

        out.push(qrep);
    }
    out
}
