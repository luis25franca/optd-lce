//! jgmp_featurizer.rs — Join Graph featurizer for the JGMP model.
//!
//! Converts subplan queries and QueryRep JSON structures into explicit Join Graphs:
//! - Nodes represent table instances, characterized by table identity, in-memory sample bitmaps,
//!   and base table cardinalities.
//! - Edges represent join predicates, bidirectional with a foreign-key direction flag.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;

use candle_core::{Device, Tensor};
use serde::{Deserialize, Serialize};

use crate::featurizer::Predicate;
use crate::qrep::load_qdata;
use crate::sample_evaluator::{SampleContext, find_and_load_samples};

/// Default bitmap dimension (number of rows evaluated from each table sample).
pub const DEFAULT_BITMAP_SIZE: usize = 16;

/// Reserved ID for unseen tables and joins so real IDs start at 1.
pub const UNKNOWN_ID: usize = 0;

/// Sentinel name stored at index [`UNKNOWN_ID`] in `id_to_table` and `id_to_join`.
pub const UNKNOWN_NAME: &str = "__unknown__";

/// Known table schema for JOB workload.
pub const JOB_TABLES: &[&str] = &[
    "aka_name",
    "aka_title",
    "cast_info",
    "char_name",
    "comp_cast_type",
    "company_name",
    "company_type",
    "complete_cast",
    "info_type",
    "keyword",
    "kind_type",
    "link_type",
    "movie_companies",
    "movie_info",
    "movie_info_idx",
    "movie_keyword",
    "movie_link",
    "name",
    "person_info",
    "role_type",
    "title",
];

/// Known table schema for TPC-H workload.
pub const TPCH_TABLES: &[&str] = &[
    "customer", "lineitem", "nation", "orders", "part", "partsupp", "region", "supplier",
];

/// Known table alias mappings in JOB and TPC-H queries.
pub fn alias_to_table_name(alias: &str) -> &str {
    crate::resolve_table_alias(alias)
}

/// Approximate base table row counts in JOB and TPC-H (used when no single-table estimate is available).
pub fn default_table_rows(table: &str) -> f64 {
    match table {
        // JOB tables
        "aka_name" => 901_343.0,
        "aka_title" => 361_472.0,
        "cast_info" => 36_244_344.0,
        "char_name" => 3_140_339.0,
        "comp_cast_type" => 4.0,
        "company_name" => 234_997.0,
        "company_type" => 4.0,
        "complete_cast" => 135_086.0,
        "info_type" => 113.0,
        "keyword" => 134_170.0,
        "kind_type" => 7.0,
        "link_type" => 18.0,
        "movie_companies" => 2_609_129.0,
        "movie_info" => 14_835_720.0,
        "movie_info_idx" => 1_380_035.0,
        "movie_keyword" => 4_523_930.0,
        "movie_link" => 29_997.0,
        "name" => 4_167_491.0,
        "person_info" => 2_963_664.0,
        "role_type" => 12.0,
        "title" => 2_528_312.0,
        // TPC-H (SF 0.1)
        "lineitem" => 600_572.0,
        "orders" => 150_000.0,
        "partsupp" => 80_000.0,
        "part" => 20_000.0,
        "customer" => 15_000.0,
        "supplier" => 1_000.0,
        "nation" => 25.0,
        "region" => 5.0,
        _ => 100_000.0,
    }
}

/// A node in the join graph representing a table instance.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JgmpNode {
    pub alias: String,
    pub table_id: usize,
    pub sample_bitmap: Vec<f32>,
    pub log_cardinality: f32,
}

/// An undirected join edge between two table nodes, decomposed into directed edges.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JgmpEdge {
    pub src_node_idx: usize,
    pub dst_node_idx: usize,
    pub join_id: usize,
    /// 1.0 for forward (FK->PK or original order), 0.0 for reverse.
    pub direction: f32,
}

/// A parsed Join Graph for a single query subplan.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JgmpGraph {
    pub nodes: Vec<JgmpNode>,
    pub edges: Vec<JgmpEdge>,
    pub target_cardinality: f32,
}

type PgSingleTableFn = Arc<dyn Fn(&str, &[Predicate]) -> Option<f64> + Send + Sync>;
type NodeFeatureCache = Arc<std::sync::RwLock<HashMap<String, (Vec<f32>, f32)>>>;

/// Optional callback estimating filtered single-table row count (`PostgreSQL EXPLAIN`).
#[derive(Clone)]
pub struct PgSingleTableEstimator(pub PgSingleTableFn);

impl std::fmt::Debug for PgSingleTableEstimator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("PgSingleTableEstimator(<fn>)")
    }
}

/// Featurizer configuration and state for JGMP.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JgmpFeaturizer {
    pub table_to_id: HashMap<String, usize>,
    pub id_to_table: Vec<String>,
    pub join_to_id: HashMap<String, usize>,
    pub id_to_join: Vec<String>,
    #[serde(default)]
    pub alias_to_table: HashMap<String, String>,
    pub bitmap_size: usize,
    pub min_val: f64,
    pub max_val: f64,
    #[serde(default)]
    pub selected_sample_indices: HashMap<String, Vec<usize>>,
    #[serde(default)]
    pub use_pg_estimates: bool,
    /// Optional exact base-table row counts overriding hardcoded JOB/TPC-H defaults.
    #[serde(default)]
    pub table_row_counts: HashMap<String, f64>,
    /// Dynamically registered primary-key columns per table (`table -> {col_names}`, lowercase).
    #[serde(default)]
    pub primary_keys: HashMap<String, HashSet<String>>,
    /// Dynamically registered foreign-key relationships (`"fk_table.fk_col" -> (pk_table, pk_col)`, lowercase).
    #[serde(default)]
    pub foreign_keys: HashMap<String, (String, String)>,
    #[serde(skip)]
    pub sample_ctx: Option<Arc<SampleContext>>,
    #[serde(skip)]
    pub pg_single_table_estimator: Option<PgSingleTableEstimator>,
    #[serde(skip)]
    pub node_feature_cache: NodeFeatureCache,
}

impl Default for JgmpFeaturizer {
    fn default() -> Self {
        Self::new(DEFAULT_BITMAP_SIZE)
    }
}

impl JgmpFeaturizer {
    pub fn new(bitmap_size: usize) -> Self {
        let mut table_to_id = HashMap::new();
        let mut id_to_table = vec![UNKNOWN_NAME.to_string()];
        for &t in JOB_TABLES.iter().chain(TPCH_TABLES.iter()) {
            if !table_to_id.contains_key(t) {
                let id = id_to_table.len();
                table_to_id.insert(t.to_string(), id);
                id_to_table.push(t.to_string());
            }
        }

        let sample_ctx = find_and_load_samples().ok().map(Arc::new);

        Self {
            table_to_id,
            id_to_table,
            join_to_id: HashMap::new(),
            id_to_join: vec![UNKNOWN_NAME.to_string()],
            alias_to_table: HashMap::new(),
            bitmap_size,
            min_val: 0.0,
            max_val: 16.0,
            selected_sample_indices: HashMap::new(),
            use_pg_estimates: false,
            table_row_counts: HashMap::new(),
            primary_keys: HashMap::new(),
            foreign_keys: HashMap::new(),
            sample_ctx,
            pg_single_table_estimator: None,
            node_feature_cache: Arc::new(std::sync::RwLock::new(HashMap::new())),
        }
    }

    /// Create an empty featurizer with no pre-registered tables and no disk sample I/O.
    pub fn new_empty(bitmap_size: usize) -> Self {
        Self {
            table_to_id: HashMap::new(),
            id_to_table: vec![UNKNOWN_NAME.to_string()],
            join_to_id: HashMap::new(),
            id_to_join: vec![UNKNOWN_NAME.to_string()],
            alias_to_table: HashMap::new(),
            bitmap_size,
            min_val: 0.0,
            max_val: 16.0,
            selected_sample_indices: HashMap::new(),
            use_pg_estimates: false,
            table_row_counts: HashMap::new(),
            primary_keys: HashMap::new(),
            foreign_keys: HashMap::new(),
            sample_ctx: None,
            pg_single_table_estimator: None,
            node_feature_cache: Arc::new(std::sync::RwLock::new(HashMap::new())),
        }
    }

    /// Clears the per-table node feature cache (call after updating sample context or PG estimator).
    pub fn clear_node_cache(&self) {
        if let Ok(mut guard) = self.node_feature_cache.write() {
            guard.clear();
        }
    }

    pub fn reload_samples(&mut self) {
        if self.sample_ctx.is_none() {
            self.sample_ctx = find_and_load_samples().ok().map(Arc::new);
        }
    }

    pub fn num_tables(&self) -> usize {
        self.id_to_table.len().max(1)
    }

    pub fn num_joins(&self) -> usize {
        self.id_to_join.len().max(1)
    }

    /// Count how many table references and join conditions in a subplan are absent
    /// from the featurizer's registered vocabulary.
    pub fn count_unseen(&self, tables: &[String], joins: &[String]) -> (u64, u64) {
        let mut unseen_tables = 0u64;
        for alias in tables {
            let table_name = self.resolve_alias(alias);
            if !self.table_to_id.contains_key(table_name) {
                unseen_tables += 1;
            }
        }
        let mut unseen_joins = 0u64;
        for join_str in joins {
            let canon = self.canonicalize_join(join_str);
            if !self.join_to_id.contains_key(&canon) {
                unseen_joins += 1;
            }
        }
        (unseen_tables, unseen_joins)
    }

    /// Return the base row count for `table`, preferring configured `table_row_counts`
    /// over the built-in JOB/TPC-H fallback estimates.
    pub fn table_rows(&self, table: &str) -> f64 {
        self.table_row_counts
            .get(table)
            .or_else(|| self.table_row_counts.get(&table.to_lowercase()))
            .copied()
            .filter(|&v| v.is_finite() && v > 0.0)
            .unwrap_or_else(|| default_table_rows(table))
    }

    /// Register a primary-key column for `table` (case-insensitive).
    pub fn register_primary_key(&mut self, table: &str, col: &str) {
        let t = table.trim().to_ascii_lowercase();
        let c = col.trim().to_ascii_lowercase();
        if t.is_empty() || c.is_empty() {
            return;
        }
        self.register_table(&t);
        self.primary_keys.entry(t).or_default().insert(c);
    }

    /// Register a foreign-key relationship `(fk_table, fk_col) -> (pk_table, pk_col)`
    /// (case-insensitive), also recording `(pk_table, pk_col)` as a primary key.
    pub fn register_foreign_key(
        &mut self,
        fk_table: &str,
        fk_col: &str,
        pk_table: &str,
        pk_col: &str,
    ) {
        let ft = fk_table.trim().to_ascii_lowercase();
        let fc = fk_col.trim().to_ascii_lowercase();
        let pt = pk_table.trim().to_ascii_lowercase();
        let pc = pk_col.trim().to_ascii_lowercase();
        if ft.is_empty() || fc.is_empty() || pt.is_empty() || pc.is_empty() {
            return;
        }
        self.register_table(&ft);
        self.register_table(&pt);
        self.primary_keys
            .entry(pt.clone())
            .or_default()
            .insert(pc.clone());
        self.foreign_keys.insert(format!("{ft}.{fc}"), (pt, pc));
    }

    /// Return whether `col` is a primary key of `table`.
    ///
    /// Explicitly registered primary keys for `table` take precedence over the built-in
    /// JOB/TPC-H fallback heuristic.
    pub fn is_primary_key(&self, table: &str, col: &str) -> bool {
        let t = table.trim().to_ascii_lowercase();
        let c = col.trim().to_ascii_lowercase();
        if let Some(cols) = self.primary_keys.get(&t) {
            return cols.contains(&c);
        }
        is_primary_key_column(&t, &c)
    }

    /// Return the target primary key `(pk_table, pk_col)` referenced by foreign-key column
    /// `(table, col)`, checking dynamic registrations before built-in JOB/TPC-H mappings.
    pub fn fk_target_pk(&self, table: &str, col: &str) -> Option<(String, String)> {
        let t = table.trim().to_ascii_lowercase();
        let c = col.trim().to_ascii_lowercase();
        if let Some(target) = self.foreign_keys.get(&format!("{t}.{c}")) {
            return Some(target.clone());
        }
        fk_target_pk_table(&t, &c).map(|(pt, pc)| (pt.to_string(), pc.to_string()))
    }

    pub fn register_alias(&mut self, alias: &str, table: &str) {
        self.alias_to_table
            .insert(alias.to_lowercase(), table.to_lowercase());
    }

    pub fn register_table(&mut self, table: &str) -> usize {
        let table_lower = table.to_lowercase();
        if let Some(&id) = self.table_to_id.get(&table_lower) {
            id
        } else {
            let id = self.id_to_table.len();
            self.table_to_id.insert(table_lower.clone(), id);
            self.id_to_table.push(table_lower);
            id
        }
    }

    pub fn resolve_alias<'a>(&'a self, alias: &'a str) -> &'a str {
        if let Some(t) = self.alias_to_table.get(alias) {
            t.as_str()
        } else {
            alias_to_table_name(alias)
        }
    }

    pub fn canonicalize_join(&self, join_str: &str) -> String {
        let parts: Vec<&str> = if join_str.contains('=') {
            join_str.split('=').map(|s| s.trim()).collect()
        } else if join_str.contains(',') {
            join_str.split(',').map(|s| s.trim()).collect()
        } else {
            return join_str.trim().to_string();
        };

        if parts.len() == 2 {
            let resolve_col = |col: &str| -> String {
                let col_clean = col.replace(' ', "");
                let mut splits = col_clean.splitn(2, '.');
                let alias = splits.next().unwrap_or("");
                let c = splits.next().unwrap_or("");
                let real_table = self.resolve_alias(alias);
                if c.is_empty() {
                    real_table.to_string()
                } else {
                    format!("{}.{}", real_table, c)
                }
            };

            let left = resolve_col(parts[0]);
            let right = resolve_col(parts[1]);

            if left <= right {
                format!("{} = {}", left, right)
            } else {
                format!("{} = {}", right, left)
            }
        } else {
            join_str.trim().to_string()
        }
    }

    /// Register a join condition and return its index.
    pub fn get_or_register_join(&mut self, join_cond: &str) -> usize {
        let canon = self.canonicalize_join(join_cond);
        if let Some(&id) = self.join_to_id.get(&canon) {
            id
        } else {
            let id = self.id_to_join.len();
            self.join_to_id.insert(canon.clone(), id);
            self.id_to_join.push(canon);
            id
        }
    }

    /// Register `join_cond` and, for `fk-fk` equi-joins pointing to a known primary key,
    /// also register the canonical `fk -> pk` edges created during join-graph canonicalization.
    pub fn register_join_with_fk_expansion(&mut self, join_cond: &str) {
        self.get_or_register_join(join_cond);
        if let Some((alias1, col1, alias2, col2)) = parse_join_endpoints(join_cond) {
            let t1 = self.resolve_alias(&alias1).to_string();
            let t2 = self.resolve_alias(&alias2).to_string();
            let pk1 = self.is_primary_key(&t1, &col1);
            let pk2 = self.is_primary_key(&t2, &col2);
            if !pk1
                && !pk2
                && let Some((pk_table, pk_col)) = self.fk_target_pk(&t1, &col1)
                && self.fk_target_pk(&t2, &col2).as_ref()
                    == Some(&(pk_table.clone(), pk_col.clone()))
            {
                let e1 = format!("{t1}.{col1} = {pk_table}.{pk_col}");
                let e2 = format!("{t2}.{col2} = {pk_table}.{pk_col}");
                self.register_table(&pk_table);
                self.get_or_register_join(&e1);
                self.get_or_register_join(&e2);
            }
        }
    }

    /// Scope `predicates` belonging to table `alias` within a subplan `tables` list.
    pub fn extract_local_predicates(
        &self,
        tables: &[String],
        alias: &str,
        predicates: &[Predicate],
    ) -> Vec<Predicate> {
        let table_name = self.resolve_alias(alias);
        let table_alias_set: HashSet<&str> = tables.iter().map(|s| s.as_str()).collect();
        predicates
            .iter()
            .filter(|p| {
                let parts: Vec<&str> = p.column.split('.').collect();
                if parts.len() >= 2 {
                    if parts[0] == alias {
                        true
                    } else if table_alias_set.contains(parts[0]) {
                        false
                    } else {
                        self.resolve_alias(parts[0]) == table_name
                    }
                } else if tables.len() == 1 {
                    true
                } else {
                    let col = parts[0];
                    match table_name {
                        "lineitem" => col.starts_with("l_"),
                        "orders" => col.starts_with("o_"),
                        "customer" => col.starts_with("c_"),
                        "part" => col.starts_with("p_") && !col.starts_with("ps_"),
                        "partsupp" => col.starts_with("ps_"),
                        "supplier" => col.starts_with("s_"),
                        "nation" => col.starts_with("n_"),
                        "region" => col.starts_with("r_"),
                        _ => parts[0] == alias || parts[0] == table_name,
                    }
                }
            })
            .cloned()
            .collect()
    }

    /// Run Farahat greedy unsupervised feature selection per table over observed training predicates
    /// so each table's `bitmap_size` slots pick diverse, non-redundant sample rows (`16 FS`).
    pub fn fit_feature_selected_samples(
        &mut self,
        table_predicates: &HashMap<String, Vec<Vec<Predicate>>>,
    ) {
        let Some(ref ctx) = self.sample_ctx else {
            return;
        };
        if self.bitmap_size == 0 {
            return;
        }
        for (raw_table, pred_lists) in table_predicates {
            let table_name = self.resolve_alias(raw_table).to_string();
            let Some(sample) = ctx.samples.get(&table_name) else {
                continue;
            };
            let limit = sample.num_rows.min(1000);
            if limit == 0 {
                continue;
            }

            // Build deduplicated predicate occurrences starting with the unfiltered table row.
            let mut unique_preds: Vec<Vec<Predicate>> = vec![Vec::new()];
            let mut seen_pred_keys: HashSet<String> = HashSet::new();
            seen_pred_keys.insert(String::new());
            for preds in pred_lists {
                if preds.is_empty() {
                    continue;
                }
                let mut key_parts: Vec<String> = preds.iter().map(|p| format!("{p:?}")).collect();
                key_parts.sort();
                let key = key_parts.join(" && ");
                if seen_pred_keys.insert(key) {
                    unique_preds.push(preds.clone());
                }
            }
            if unique_preds.len() < 2 {
                continue;
            }

            // Evaluate each sample row across all predicate occurrences and drop all-zero,
            // all-one, and duplicate columns before greedy feature selection.
            let mut seen_cols: HashSet<Vec<u8>> = HashSet::new();
            let mut candidate_cols: Vec<(usize, Vec<f64>)> = Vec::new();
            let m = unique_preds.len();
            for row_idx in 0..limit {
                let mut bits = Vec::with_capacity(m);
                let mut ones = 0usize;
                for preds in &unique_preds {
                    let hit = preds.is_empty() || sample.row_matches_predicates(row_idx, preds);
                    if hit {
                        ones += 1;
                        bits.push(1u8);
                    } else {
                        bits.push(0u8);
                    }
                }
                if ones == 0 || ones == m || !seen_cols.insert(bits.clone()) {
                    continue;
                }
                let col_f64: Vec<f64> = bits.into_iter().map(f64::from).collect();
                candidate_cols.push((row_idx, col_f64));
            }

            if candidate_cols.is_empty() {
                continue;
            }
            if candidate_cols.len() <= self.bitmap_size {
                let chosen: Vec<usize> = candidate_cols.into_iter().map(|(idx, _)| idx).collect();
                self.selected_sample_indices.insert(table_name, chosen);
                continue;
            }

            let n = candidate_cols.len();
            let mut matrix = vec![vec![0.0f64; n]; m];
            for (c_idx, (_, col_vec)) in candidate_cols.iter().enumerate() {
                for (r_idx, &val) in col_vec.iter().enumerate() {
                    matrix[r_idx][c_idx] = val;
                }
            }
            let selected_local = greedy_feature_selection(&matrix, self.bitmap_size, 1e-4);
            if !selected_local.is_empty() {
                let chosen: Vec<usize> = selected_local
                    .into_iter()
                    .map(|local_idx| candidate_cols[local_idx].0)
                    .collect();
                self.selected_sample_indices.insert(table_name, chosen);
            }
        }
    }

    /// Compute the sample bitmap for a given table and local predicates.
    pub fn compute_sample_bitmap(&self, table_name: &str, preds: &[Predicate]) -> Vec<f32> {
        if let Some(ref ctx) = self.sample_ctx
            && let Some(sample) = ctx.samples.get(table_name)
        {
            if let Some(indices) = self.selected_sample_indices.get(table_name)
                && !indices.is_empty()
            {
                return sample.evaluate_selected_bitmap(preds, indices, self.bitmap_size);
            }
            if preds.is_empty() {
                return vec![1.0f32; self.bitmap_size];
            }
            return sample.evaluate_strided_bitmap(preds, self.bitmap_size);
        }
        if preds.is_empty() {
            return vec![1.0f32; self.bitmap_size];
        }
        // Fallback when no sample data is available for a filtered table.
        vec![0.5f32; self.bitmap_size]
    }

    /// Featurize a single query subplan into a JgmpGraph.
    pub fn featurize_query(
        &self,
        tables: &[String],
        predicates: &[Predicate],
        joins: &[String],
        target_card: f32,
    ) -> JgmpGraph {
        let mut nodes = Vec::with_capacity(tables.len());
        let mut alias_to_idx = HashMap::new();

        // 1. Build Nodes
        for (idx, alias) in tables.iter().enumerate() {
            let table_name = self.resolve_alias(alias);
            let table_id = self
                .table_to_id
                .get(table_name)
                .copied()
                .unwrap_or(UNKNOWN_ID);
            let local_preds = self.extract_local_predicates(tables, alias, predicates);

            let mut pred_parts: Vec<String> = local_preds
                .iter()
                .map(|p| format!("{}:{}:{:?}", p.column, p.operator, p.value))
                .collect();
            pred_parts.sort();
            let cache_key = format!(
                "{}|{}|{}",
                table_name,
                self.use_pg_estimates,
                pred_parts.join("&&")
            );
            let cached = self
                .node_feature_cache
                .read()
                .ok()
                .and_then(|g| g.get(&cache_key).cloned());

            let (sample_bitmap, log_card) = if let Some((bm, lc)) = cached {
                (bm, lc)
            } else {
                let sample_bitmap = self.compute_sample_bitmap(table_name, &local_preds);
                let base_rows = self.table_rows(table_name);
                let est_rows = if local_preds.is_empty() {
                    base_rows
                } else if self.use_pg_estimates
                    && let Some(ref pg_est) = self.pg_single_table_estimator
                    && let Some(pg_rows) = (pg_est.0)(table_name, &local_preds)
                {
                    pg_rows.max(1.0)
                } else if let Some(ref ctx) = self.sample_ctx
                    && let Some(sample) = ctx.samples.get(table_name)
                {
                    (base_rows * sample.full_sample_selectivity(&local_preds)).max(1.0)
                } else {
                    base_rows
                };
                let log_card = (est_rows.ln() as f32).max(0.0);
                if let Ok(mut guard) = self.node_feature_cache.write() {
                    guard.insert(cache_key, (sample_bitmap.clone(), log_card));
                }
                (sample_bitmap, log_card)
            };

            nodes.push(JgmpNode {
                alias: alias.clone(),
                table_id,
                sample_bitmap,
                log_cardinality: log_card,
            });
            alias_to_idx.insert(alias.clone(), idx);
        }

        let find_edge_nodes = |alias1: &str, alias2: &str| -> Option<(usize, usize)> {
            let u_opt = alias_to_idx.get(alias1).copied().or_else(|| {
                let resolved = self.resolve_alias(alias1);
                tables
                    .iter()
                    .position(|a| self.resolve_alias(a) == resolved)
            });
            let u = u_opt?;
            let v_opt = alias_to_idx.get(alias2).copied().or_else(|| {
                let resolved = self.resolve_alias(alias2);
                tables
                    .iter()
                    .enumerate()
                    .find(|&(idx, a)| idx != u && self.resolve_alias(a) == resolved)
                    .map(|(idx, _)| idx)
            });
            let v = v_opt?;
            if u == v { None } else { Some((u, v)) }
        };

        // 2. Build Edges: emit fk-pk edges first, then canonicalize fk-fk joins through
        // an existing or virtual PK node (Paper Section 3.5 Fig. 3), deduplicating redundant edges.
        let mut edges = Vec::new();
        let mut seen_edges: HashSet<(usize, usize, usize, bool)> = HashSet::new();
        let mut connected_pk: HashMap<(usize, String), usize> = HashMap::new();
        let mut virtual_pk_nodes: HashMap<String, usize> = HashMap::new();
        let mut fk_fk_joins: Vec<(usize, String, usize, String, String)> = Vec::new();

        let mut push_edge_pair =
            |edges: &mut Vec<JgmpEdge>, fk_idx: usize, pk_idx: usize, join_id: usize| {
                if seen_edges.insert((fk_idx, pk_idx, join_id, true)) {
                    edges.push(JgmpEdge {
                        src_node_idx: fk_idx,
                        dst_node_idx: pk_idx,
                        join_id,
                        direction: 1.0,
                    });
                }
                if seen_edges.insert((pk_idx, fk_idx, join_id, false)) {
                    edges.push(JgmpEdge {
                        src_node_idx: pk_idx,
                        dst_node_idx: fk_idx,
                        join_id,
                        direction: 0.0,
                    });
                }
            };

        for join_str in joins {
            let canon = self.canonicalize_join(join_str);
            let join_id = self.join_to_id.get(&canon).copied().unwrap_or(UNKNOWN_ID);

            if let Some((alias1, col1, alias2, col2)) = parse_join_endpoints(join_str)
                && let Some((u, v)) = find_edge_nodes(&alias1, &alias2)
            {
                let t1 = self.resolve_alias(&tables[u]).to_string();
                let t2 = self.resolve_alias(&tables[v]).to_string();
                let pk1 = self.is_primary_key(&t1, &col1);
                let pk2 = self.is_primary_key(&t2, &col2);

                if pk1 || pk2 {
                    let (fk_idx, pk_idx) = if pk1
                        && (!pk2 || (t1.as_str(), col1.as_str()) > (t2.as_str(), col2.as_str()))
                    {
                        (v, u)
                    } else {
                        (u, v)
                    };
                    push_edge_pair(&mut edges, fk_idx, pk_idx, join_id);
                    if !pk1 && pk2 {
                        if let Some((pk_table, _)) = self.fk_target_pk(&t1, &col1)
                            && pk_table == t2
                        {
                            connected_pk.insert((fk_idx, pk_table), pk_idx);
                        }
                    } else if pk1
                        && !pk2
                        && let Some((pk_table, _)) = self.fk_target_pk(&t2, &col2)
                        && pk_table == t1
                    {
                        connected_pk.insert((fk_idx, pk_table), pk_idx);
                    }
                } else {
                    fk_fk_joins.push((u, col1, v, col2, join_str.clone()));
                }
            }
        }

        for (u, col1, v, col2, raw_join) in fk_fk_joins {
            let t1 = self.resolve_alias(&tables[u]).to_string();
            let t2 = self.resolve_alias(&tables[v]).to_string();
            if let Some((pk_table, pk_col)) = self.fk_target_pk(&t1, &col1)
                && self.fk_target_pk(&t2, &col2).as_ref()
                    == Some(&(pk_table.clone(), pk_col.clone()))
            {
                let pk_idx = connected_pk
                    .get(&(u, pk_table.clone()))
                    .copied()
                    .or_else(|| connected_pk.get(&(v, pk_table.clone())).copied())
                    .or_else(|| virtual_pk_nodes.get(&pk_table).copied())
                    .unwrap_or_else(|| {
                        let idx = nodes.len();
                        let pk_table_id = self
                            .table_to_id
                            .get(&pk_table)
                            .copied()
                            .unwrap_or(UNKNOWN_ID);
                        nodes.push(JgmpNode {
                            alias: format!("__virtual_{pk_table}"),
                            table_id: pk_table_id,
                            sample_bitmap: self.compute_sample_bitmap(&pk_table, &[]),
                            log_cardinality: (self.table_rows(&pk_table).ln() as f32).max(0.0),
                        });
                        virtual_pk_nodes.insert(pk_table.clone(), idx);
                        idx
                    });

                let e1_str = format!("{t1}.{col1} = {pk_table}.{pk_col}");
                let e2_str = format!("{t2}.{col2} = {pk_table}.{pk_col}");
                let e1_id = self
                    .join_to_id
                    .get(&self.canonicalize_join(&e1_str))
                    .copied()
                    .unwrap_or(UNKNOWN_ID);
                let e2_id = self
                    .join_to_id
                    .get(&self.canonicalize_join(&e2_str))
                    .copied()
                    .unwrap_or(UNKNOWN_ID);
                push_edge_pair(&mut edges, u, pk_idx, e1_id);
                push_edge_pair(&mut edges, v, pk_idx, e2_id);
                connected_pk.insert((u, pk_table.clone()), pk_idx);
                connected_pk.insert((v, pk_table), pk_idx);
            } else {
                let canon = self.canonicalize_join(&raw_join);
                let join_id = self.join_to_id.get(&canon).copied().unwrap_or(UNKNOWN_ID);
                let (fk_idx, pk_idx) =
                    if (t1.as_str(), col1.as_str()) <= (t2.as_str(), col2.as_str()) {
                        (u, v)
                    } else {
                        (v, u)
                    };
                push_edge_pair(&mut edges, fk_idx, pk_idx, join_id);
            }
        }

        JgmpGraph {
            nodes,
            edges,
            target_cardinality: target_card,
        }
    }

    pub fn featurize_subplan(
        &self,
        tables: &[String],
        predicates: &[Predicate],
        joins: &[String],
        target_card: f32,
    ) -> JgmpGraph {
        self.featurize_query(tables, predicates, joins, target_card)
    }
}

/// Batched tensors for feeding into the JGMP Candle model.
pub struct JgmpBatch {
    pub num_queries: usize,
    pub num_nodes: usize,
    pub num_edges: usize,
    pub shared_node_tables: Tensor,
    pub shared_node_samples: Tensor,
    pub shared_node_cards: Tensor,
    pub edge_index: Tensor,
    pub edge_attr: Tensor,
    pub my_batch: Tensor,
    pub node_dest_matrix: Tensor,
    pub query_dest_matrix: Tensor,
    pub query_edge_dest_matrix: Tensor,
    pub target: Tensor,
}

impl JgmpBatch {
    /// Construct a batched graph tensor representation from a slice of `JgmpGraph`s.
    pub fn from_graphs(
        graphs: &[&JgmpGraph],
        num_joins: usize,
        device: &Device,
    ) -> candle_core::Result<Self> {
        let num_queries = graphs.len();
        let mut total_nodes = 0usize;
        let mut total_edges = 0usize;

        for g in graphs {
            total_nodes += g.nodes.len();
            total_edges += g.edges.len();
        }

        let mut node_tables_vec: Vec<u32> = Vec::with_capacity(total_nodes);
        let mut node_samples_vec: Vec<f32> = Vec::new();
        let mut node_cards_vec: Vec<f32> = Vec::with_capacity(total_nodes);
        let mut my_batch_vec: Vec<u32> = Vec::with_capacity(total_nodes);
        let mut targets_vec: Vec<f32> = Vec::with_capacity(num_queries);

        let mut edge_src_vec: Vec<u32> = Vec::with_capacity(total_edges);
        let mut edge_dst_vec: Vec<u32> = Vec::with_capacity(total_edges);
        let mut edge_attr_vec: Vec<f32> = Vec::with_capacity(total_edges * (num_joins + 1));

        let mut node_dest_matrix_data: Vec<f32> = vec![0.0f32; total_nodes * total_edges];
        let mut query_dest_matrix_data: Vec<f32> = vec![0.0f32; num_queries * total_nodes];
        let mut query_edge_dest_matrix_data: Vec<f32> = vec![0.0f32; num_queries * total_edges];

        let mut node_offset = 0usize;
        let mut edge_offset = 0usize;

        for (q_idx, g) in graphs.iter().enumerate() {
            targets_vec.push(g.target_cardinality);

            for (local_n_idx, n) in g.nodes.iter().enumerate() {
                let global_n_idx = node_offset + local_n_idx;
                node_tables_vec.push(n.table_id as u32);
                node_samples_vec.extend_from_slice(&n.sample_bitmap);
                node_cards_vec.push(n.log_cardinality);
                my_batch_vec.push(q_idx as u32);

                if total_nodes > 0 {
                    query_dest_matrix_data[q_idx * total_nodes + global_n_idx] = 1.0;
                }
            }

            for e in &g.edges {
                let global_src = (node_offset + e.src_node_idx) as u32;
                let global_dst = (node_offset + e.dst_node_idx) as u32;

                edge_src_vec.push(global_src);
                edge_dst_vec.push(global_dst);

                // One-hot join + direction
                let mut attr = vec![0.0f32; num_joins + 1];
                if e.join_id < num_joins {
                    attr[e.join_id] = 1.0;
                }
                attr[num_joins] = e.direction;
                edge_attr_vec.extend_from_slice(&attr);

                if total_edges > 0 {
                    node_dest_matrix_data[(global_dst as usize) * total_edges + edge_offset] = 1.0;
                    query_edge_dest_matrix_data[q_idx * total_edges + edge_offset] = 1.0;
                }
                edge_offset += 1;
            }

            node_offset += g.nodes.len();
        }

        let bitmap_size = node_samples_vec
            .len()
            .checked_div(total_nodes)
            .unwrap_or(DEFAULT_BITMAP_SIZE);

        let shared_node_tables = Tensor::from_slice(&node_tables_vec, total_nodes, device)?;
        let shared_node_samples =
            Tensor::from_slice(&node_samples_vec, (total_nodes, bitmap_size), device)?;
        let shared_node_cards = Tensor::from_slice(&node_cards_vec, (total_nodes, 1), device)?;
        let my_batch = Tensor::from_slice(&my_batch_vec, total_nodes, device)?;
        let target = Tensor::from_slice(&targets_vec, (num_queries, 1), device)?;

        let edge_index_flat: Vec<u32> = edge_src_vec.into_iter().chain(edge_dst_vec).collect();
        let edge_index = Tensor::from_slice(&edge_index_flat, (2, total_edges), device)?;
        let edge_attr = Tensor::from_slice(&edge_attr_vec, (total_edges, num_joins + 1), device)?;

        let node_dest_matrix =
            Tensor::from_slice(&node_dest_matrix_data, (total_nodes, total_edges), device)?;
        let query_dest_matrix =
            Tensor::from_slice(&query_dest_matrix_data, (num_queries, total_nodes), device)?;
        let query_edge_dest_matrix = Tensor::from_slice(
            &query_edge_dest_matrix_data,
            (num_queries, total_edges),
            device,
        )?;

        Ok(Self {
            num_queries,
            num_nodes: total_nodes,
            num_edges: total_edges,
            shared_node_tables,
            shared_node_samples,
            shared_node_cards,
            edge_index,
            edge_attr,
            my_batch,
            node_dest_matrix,
            query_dest_matrix,
            query_edge_dest_matrix,
            target,
        })
    }
}

impl JgmpGraph {
    /// Partition this join graph into connected components (for independent cross-product factors).
    pub fn connected_components(&self) -> Vec<JgmpGraph> {
        self.clone().into_connected_components()
    }

    /// Consume and partition this join graph into connected components without cloning
    /// in the common single-component case.
    pub fn into_connected_components(self) -> Vec<JgmpGraph> {
        if self.nodes.len() <= 1 {
            return vec![self];
        }
        let n = self.nodes.len();
        let mut adj = vec![Vec::new(); n];
        for e in &self.edges {
            if e.src_node_idx < n && e.dst_node_idx < n {
                adj[e.src_node_idx].push(e.dst_node_idx);
                adj[e.dst_node_idx].push(e.src_node_idx);
            }
        }
        let mut visited = vec![false; n];
        let mut components = Vec::new();
        for start in 0..n {
            if visited[start] {
                continue;
            }
            let mut stack = vec![start];
            let mut comp = Vec::new();
            visited[start] = true;
            while let Some(u) = stack.pop() {
                comp.push(u);
                for &v in &adj[u] {
                    if !visited[v] {
                        visited[v] = true;
                        stack.push(v);
                    }
                }
            }
            comp.sort_unstable();
            components.push(comp);
        }
        if components.len() <= 1 {
            return vec![self];
        }
        components
            .into_iter()
            .map(|comp| {
                let mut remap = HashMap::with_capacity(comp.len());
                let mut sub_nodes = Vec::with_capacity(comp.len());
                for (new_idx, old_idx) in comp.into_iter().enumerate() {
                    remap.insert(old_idx, new_idx);
                    sub_nodes.push(self.nodes[old_idx].clone());
                }
                let sub_edges = self
                    .edges
                    .iter()
                    .filter_map(|e| {
                        let s = remap.get(&e.src_node_idx).copied()?;
                        let d = remap.get(&e.dst_node_idx).copied()?;
                        Some(JgmpEdge {
                            src_node_idx: s,
                            dst_node_idx: d,
                            join_id: e.join_id,
                            direction: e.direction,
                        })
                    })
                    .collect();
                JgmpGraph {
                    nodes: sub_nodes,
                    edges: sub_edges,
                    target_cardinality: self.target_cardinality,
                }
            })
            .collect()
    }
}

/// Port of Farahat et al. greedy unsupervised feature selection (`dbis-ukon/jgmp`).
pub fn greedy_feature_selection(matrix: &[Vec<f64>], k: usize, regularization: f64) -> Vec<usize> {
    let m = matrix.len();
    let n = matrix.first().map(|r| r.len()).unwrap_or(0);
    if m == 0 || n == 0 || k == 0 {
        return Vec::new();
    }

    // ATA[i][j] = sum_r A[r][i] * A[r][j]
    let mut ata = vec![vec![0.0f64; n]; n];
    for i in 0..n {
        for j in i..n {
            let mut dot = 0.0f64;
            for row in matrix {
                dot += row[i] * row[j];
            }
            ata[i][j] = dot;
            ata[j][i] = dot;
        }
    }

    let mut f = vec![0.0f64; n];
    let mut g = vec![0.0f64; n];
    for i in 0..n {
        f[i] = ata[i].iter().map(|&v| v * v).sum();
        g[i] = ata[i][i];
    }

    let mut chosen = Vec::with_capacity(k.min(n));
    let mut chosen_set = HashSet::with_capacity(k.min(n));
    let mut omega: Vec<Vec<f64>> = Vec::with_capacity(k.min(n));

    for t in 0..k.min(n) {
        let max_f = f.iter().copied().fold(0.0f64, f64::max);
        if max_f <= 1e-10 {
            break;
        }
        let mut best_l = None;
        let mut best_score = f64::NEG_INFINITY;
        for j in 0..n {
            if chosen_set.contains(&j) {
                continue;
            }
            let sc = f[j] / (g[j] + regularization);
            if sc > best_score {
                best_score = sc;
                best_l = Some(j);
            }
        }
        let Some(l) = best_l else {
            break;
        };
        if best_score <= 1e-10 {
            break;
        }

        let mut delta = vec![0.0f64; n];
        for j in 0..n {
            let mut prev_proj = 0.0f64;
            for om in &omega {
                prev_proj += om[l] * om[j];
            }
            delta[j] = ata[j][l] - prev_proj;
        }
        if delta[l] <= 1e-12 {
            break;
        }
        let denom = delta[l].sqrt();
        let om_t: Vec<f64> = delta.into_iter().map(|d| d / denom).collect();

        // Update residual column norms f and g
        let mut omega_sum = vec![0.0f64; n];
        for prev_om in &omega {
            let dot_t_prev: f64 = om_t.iter().zip(prev_om.iter()).map(|(a, b)| a * b).sum();
            for j in 0..n {
                omega_sum[j] += prev_om[j] * dot_t_prev;
            }
        }
        let om_t_norm_sq: f64 = om_t.iter().map(|&v| v * v).sum();
        for j in 0..n {
            let ata_om: f64 = ata[j].iter().zip(om_t.iter()).map(|(a, b)| a * b).sum();
            f[j] = (f[j] - 2.0 * om_t[j] * (ata_om - omega_sum[j])
                + om_t_norm_sq * om_t[j] * om_t[j])
                .max(0.0);
            g[j] = (g[j] - om_t[j] * om_t[j]).max(0.0);
        }

        chosen.push(l);
        chosen_set.insert(l);
        omega.push(om_t);
        let _ = t;
    }

    chosen
}

/// Return the canonical primary key `(table, column)` referenced by foreign-key column `(table, col)`.
fn fk_target_pk_table(table_name: &str, col_name: &str) -> Option<(&'static str, &'static str)> {
    let col = col_name.trim().to_ascii_lowercase();
    match (table_name, col.as_str()) {
        // IMDb JOB foreign keys
        (_, "movie_id")
        | ("movie_link", "linked_movie_id")
        | ("aka_title" | "title", "episode_of_id") => Some(("title", "id")),
        (_, "person_id") => Some(("name", "id")),
        ("movie_companies", "company_id") => Some(("company_name", "id")),
        ("movie_companies", "company_type_id") => Some(("company_type", "id")),
        ("movie_keyword", "keyword_id") => Some(("keyword", "id")),
        ("aka_title" | "title", "kind_id") => Some(("kind_type", "id")),
        (_, "info_type_id") => Some(("info_type", "id")),
        ("cast_info", "role_id") => Some(("role_type", "id")),
        ("cast_info", "person_role_id") => Some(("char_name", "id")),
        ("movie_link", "link_type_id") => Some(("link_type", "id")),
        ("complete_cast", "subject_id" | "status_id") => Some(("comp_cast_type", "id")),
        // TPC-H foreign keys
        ("orders", "o_custkey") => Some(("customer", "c_custkey")),
        ("lineitem", "l_orderkey") => Some(("orders", "o_orderkey")),
        ("lineitem", "l_partkey") | ("partsupp", "ps_partkey") => Some(("part", "p_partkey")),
        ("lineitem", "l_suppkey") | ("partsupp", "ps_suppkey") => Some(("supplier", "s_suppkey")),
        ("customer", "c_nationkey") | ("supplier", "s_nationkey") => {
            Some(("nation", "n_nationkey"))
        }
        ("nation", "n_regionkey") => Some(("region", "r_regionkey")),
        _ => None,
    }
}

/// Return whether `col_name` is a primary key column for `table_name` in JOB or TPC-H.
fn is_primary_key_column(table_name: &str, col_name: &str) -> bool {
    let col = col_name.trim().to_ascii_lowercase();
    if col == "id" {
        return true;
    }
    matches!(
        (table_name, col.as_str()),
        ("region", "r_regionkey")
            | ("nation", "n_nationkey")
            | ("part", "p_partkey")
            | ("supplier", "s_suppkey")
            | ("customer", "c_custkey")
            | ("orders", "o_orderkey")
    )
}

/// Extract `(left_alias, left_col, right_alias, right_col)` from a join clause.
pub(crate) fn parse_join_endpoints(join_clause: &str) -> Option<(String, String, String, String)> {
    let parts: Vec<&str> = if join_clause.contains('=') {
        join_clause.split('=').collect()
    } else if join_clause.contains(',') {
        join_clause.split(',').collect()
    } else {
        return None;
    };
    if parts.len() != 2 {
        return None;
    }
    let left = parts[0].trim();
    let right = parts[1].trim();

    let (left_alias, left_col) = left.split_once('.')?;
    let (right_alias, right_col) = right.split_once('.')?;

    Some((
        left_alias.trim().to_string(),
        left_col.trim().to_string(),
        right_alias.trim().to_string(),
        right_col.trim().to_string(),
    ))
}

/// Extract all JgmpGraph samples from a list of query JSON files.
pub fn extract_jgmp_samples(
    files: &[PathBuf],
    max_samples: usize,
    featurizer: &mut JgmpFeaturizer,
    file_chunk: usize,
) -> Vec<JgmpGraph> {
    let mut all_graphs = Vec::new();

    // Pass 1: collect join vocabulary across all files
    for chunk in files.chunks(file_chunk) {
        let qreps = load_qdata(chunk);
        for qrep in &qreps {
            for (_, _, edge) in qrep.join_graph.edges() {
                featurizer.get_or_register_join(&edge.join_condition);
            }
        }
    }

    // Pass 2: featurize subplan queries
    for chunk in files.chunks(file_chunk) {
        let qreps = load_qdata(chunk);
        for qrep in qreps {
            for (key, sub_node) in qrep.subset_graph.nodes() {
                if let Some(ref c) = sub_node.cardinality {
                    if c.actual < 1.0 {
                        continue;
                    }
                    let actual = c.actual as f32;
                    let target = actual.max(1.0).ln().max(0.0);

                    let alias_set: HashSet<&str> =
                        key.aliases().iter().map(|s| s.as_str()).collect();

                    let predicates: Vec<Predicate> = key
                        .aliases()
                        .iter()
                        .flat_map(|alias| {
                            qrep.join_graph
                                .node(alias)
                                .map(|node| {
                                    node.pred_cols
                                        .iter()
                                        .enumerate()
                                        .map(|(ci, col)| Predicate {
                                            column: col.clone(),
                                            operator: node
                                                .pred_types
                                                .get(ci)
                                                .cloned()
                                                .unwrap_or_default(),
                                            value: node
                                                .pred_vals
                                                .get(ci)
                                                .map(crate::qrep::value_to_pred_value)
                                                .unwrap_or(crate::featurizer::PredicateValue::Null),
                                        })
                                        .collect::<Vec<_>>()
                                })
                                .unwrap_or_default()
                        })
                        .collect();

                    let joins: Vec<String> = qrep
                        .join_graph
                        .edges()
                        .filter(|(s, d, _)| alias_set.contains(s) && alias_set.contains(d))
                        .map(|(_, _, e)| e.join_condition.clone())
                        .collect();

                    let graph =
                        featurizer.featurize_query(key.aliases(), &predicates, &joins, target);
                    all_graphs.push(graph);

                    if all_graphs.len() >= max_samples {
                        return all_graphs;
                    }
                }
            }
        }
    }

    all_graphs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dynamic_pk_fk_direction_virtual_pk_and_serde_roundtrip() {
        let mut feat = JgmpFeaturizer::new(4);
        feat.register_table("users");
        feat.register_table("orders");
        feat.register_table("reviews");
        feat.table_row_counts.insert("users".to_string(), 250_000.0);
        feat.register_primary_key("users", "user_pk");
        feat.register_foreign_key("orders", "buyer_id", "users", "user_pk");
        feat.register_foreign_key("reviews", "author_id", "users", "user_pk");
        feat.register_join_with_fk_expansion("orders.buyer_id = users.user_pk");
        feat.register_join_with_fk_expansion("orders.buyer_id = reviews.author_id");

        // Verify FK -> PK edge directionality on non-JOB schema.
        let pk_graph = feat.featurize_query(
            &["orders".to_string(), "users".to_string()],
            &[],
            &["orders.buyer_id = users.user_pk".to_string()],
            0.0,
        );
        let fk_to_pk = pk_graph
            .edges
            .iter()
            .find(|e| e.src_node_idx == 0 && e.dst_node_idx == 1)
            .expect("orders -> users edge");
        let pk_to_fk = pk_graph
            .edges
            .iter()
            .find(|e| e.src_node_idx == 1 && e.dst_node_idx == 0)
            .expect("users -> orders edge");
        assert_eq!(fk_to_pk.direction, 1.0);
        assert_eq!(pk_to_fk.direction, 0.0);

        // Verify FK-FK join canonicalizes through virtual PK node using configured row count.
        let fk_fk_graph = feat.featurize_query(
            &["orders".to_string(), "reviews".to_string()],
            &[],
            &["orders.buyer_id = reviews.author_id".to_string()],
            0.0,
        );
        assert_eq!(fk_fk_graph.nodes.len(), 3);
        let virtual_idx = fk_fk_graph
            .nodes
            .iter()
            .position(|n| n.alias == "__virtual_users")
            .expect("virtual users PK node");
        let expected_log_rows = 250_000.0f64.ln() as f32;
        assert!(
            (fk_fk_graph.nodes[virtual_idx].log_cardinality - expected_log_rows).abs() < 1e-4,
            "expected {expected_log_rows}, got {}",
            fk_fk_graph.nodes[virtual_idx].log_cardinality
        );
        assert!(
            fk_fk_graph.edges.iter().any(|e| e.src_node_idx == 0
                && e.dst_node_idx == virtual_idx
                && e.direction == 1.0)
        );
        assert!(
            fk_fk_graph.edges.iter().any(|e| e.src_node_idx == 1
                && e.dst_node_idx == virtual_idx
                && e.direction == 1.0)
        );
        assert!(
            feat.join_to_id
                .contains_key("orders.buyer_id = users.user_pk")
        );
        assert!(
            feat.join_to_id
                .contains_key("reviews.author_id = users.user_pk")
        );

        // Verify JSON serialization round-trip succeeds (string map keys only).
        let json = serde_json::to_string(&feat).expect("serialize JgmpFeaturizer");
        let restored: JgmpFeaturizer =
            serde_json::from_str(&json).expect("deserialize JgmpFeaturizer");
        assert!(restored.is_primary_key("users", "user_pk"));
        assert_eq!(
            restored.fk_target_pk("orders", "buyer_id"),
            Some(("users".to_string(), "user_pk".to_string()))
        );
    }

    #[test]
    fn unknown_id_is_reserved_and_real_ids_start_at_one() {
        let mut feat = JgmpFeaturizer::new_empty(4);
        assert_eq!(feat.id_to_table[UNKNOWN_ID], UNKNOWN_NAME);
        assert_eq!(feat.id_to_join[UNKNOWN_ID], UNKNOWN_NAME);

        let tid = feat.register_table("orders");
        assert_eq!(tid, 1);
        let jid = feat.get_or_register_join("orders.customer_id = customers.id");
        assert_eq!(jid, 1);

        let g = feat.featurize_query(
            &["unseen_tbl".to_string(), "orders".to_string()],
            &[],
            &["unseen_tbl.x = orders.x".to_string()],
            0.0,
        );
        assert_eq!(g.nodes[0].table_id, UNKNOWN_ID);
        assert_eq!(g.nodes[1].table_id, 1);
        assert!(g.edges.iter().all(|e| e.join_id == UNKNOWN_ID));

        let (ut, uj) = feat.count_unseen(
            &["unseen_tbl".to_string(), "orders".to_string()],
            &["unseen_tbl.x = orders.x".to_string()],
        );
        assert_eq!((ut, uj), (1, 1));
    }
}
