use crate::featurizer::{Predicate, PredicateValue};
use csv::ReaderBuilder;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use std::sync::OnceLock;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TableSample {
    pub name: String,
    pub num_rows: usize,
    // Maps column_name -> Vec<Option<String>>
    pub columns: HashMap<String, Vec<Option<String>>>,
    pub id_columns: HashMap<String, Vec<Option<usize>>>,
}

mod tuple_key_map_serde {
    use super::TableSample;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    use std::collections::HashMap;

    pub fn serialize<S: Serializer>(
        map: &HashMap<(String, String), TableSample>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let pairs: Vec<(&(String, String), &TableSample)> = map.iter().collect();
        pairs.serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<HashMap<(String, String), TableSample>, D::Error> {
        let pairs: Vec<((String, String), TableSample)> = Vec::deserialize(deserializer)?;
        Ok(pairs.into_iter().collect())
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SampleContext {
    pub samples: HashMap<String, TableSample>,
    pub join_samples: HashMap<String, TableSample>,
    #[serde(with = "tuple_key_map_serde")]
    pub join_col_samples: HashMap<(String, String), TableSample>,
}

// TODO: headerless JOB/TPC-H CSV schemas are kept only for offline benchmark/demo sample
// compatibility. Move behind a benchmark/demo feature once all sample loaders use headered CSVs
// or embedded `SampleContext` payloads.
fn get_schemas() -> &'static HashMap<&'static str, Vec<&'static str>> {
    static SCHEMAS: OnceLock<HashMap<&'static str, Vec<&'static str>>> = OnceLock::new();
    SCHEMAS.get_or_init(|| {
        let mut m = HashMap::new();
        m.insert(
            "aka_name",
            vec![
                "id",
                "person_id",
                "name",
                "imdb_index",
                "name_pcode_cf",
                "name_pcode_nf",
                "surname_pcode",
                "md5sum",
            ],
        );
        m.insert(
            "aka_title",
            vec![
                "id",
                "movie_id",
                "title",
                "imdb_index",
                "kind_id",
                "production_year",
                "phonetic_code",
                "episode_of_id",
                "season_nr",
                "episode_nr",
                "note",
                "md5sum",
            ],
        );
        m.insert(
            "cast_info",
            vec![
                "id",
                "person_id",
                "movie_id",
                "person_role_id",
                "note",
                "nr_order",
                "role_id",
            ],
        );
        m.insert(
            "char_name",
            vec![
                "id",
                "name",
                "imdb_index",
                "imdb_id",
                "name_pcode_nf",
                "surname_pcode",
                "md5sum",
            ],
        );
        m.insert("comp_cast_type", vec!["id", "kind"]);
        m.insert(
            "company_name",
            vec![
                "id",
                "name",
                "country_code",
                "imdb_id",
                "name_pcode_nf",
                "name_pcode_sf",
                "md5sum",
            ],
        );
        m.insert("company_type", vec!["id", "kind"]);
        m.insert(
            "complete_cast",
            vec!["id", "movie_id", "subject_id", "status_id"],
        );
        m.insert("info_type", vec!["id", "info"]);
        m.insert("keyword", vec!["id", "keyword", "phonetic_code"]);
        m.insert("kind_type", vec!["id", "kind"]);
        m.insert("link_type", vec!["id", "link"]);
        m.insert(
            "movie_companies",
            vec!["id", "movie_id", "company_id", "company_type_id", "note"],
        );
        m.insert(
            "movie_info",
            vec!["id", "movie_id", "info_type_id", "info", "note"],
        );
        m.insert(
            "movie_info_idx",
            vec!["id", "movie_id", "info_type_id", "info", "note"],
        );
        m.insert("movie_keyword", vec!["id", "movie_id", "keyword_id"]);
        m.insert(
            "movie_link",
            vec!["id", "movie_id", "linked_movie_id", "link_type_id"],
        );
        m.insert(
            "name",
            vec![
                "id",
                "name",
                "imdb_index",
                "imdb_id",
                "gender",
                "name_pcode_cf",
                "name_pcode_nf",
                "surname_pcode",
                "md5sum",
            ],
        );
        m.insert(
            "person_info",
            vec!["id", "person_id", "info_type_id", "info", "note"],
        );
        m.insert("role_type", vec!["id", "role"]);
        m.insert(
            "title",
            vec![
                "id",
                "title",
                "imdb_index",
                "kind_id",
                "production_year",
                "imdb_id",
                "phonetic_code",
                "episode_of_id",
                "season_nr",
                "episode_nr",
                "series_years",
                "md5sum",
            ],
        );
        // TPC-H Schemas
        m.insert(
            "customer",
            vec![
                "c_custkey",
                "c_name",
                "c_address",
                "c_nationkey",
                "c_phone",
                "c_acctbal",
                "c_mktsegment",
                "c_comment",
            ],
        );
        m.insert(
            "lineitem",
            vec![
                "l_orderkey",
                "l_partkey",
                "l_suppkey",
                "l_linenumber",
                "l_quantity",
                "l_extendedprice",
                "l_discount",
                "l_tax",
                "l_returnflag",
                "l_linestatus",
                "l_shipdate",
                "l_commitdate",
                "l_receiptdate",
                "l_shipinstruct",
                "l_shipmode",
                "l_comment",
            ],
        );
        m.insert(
            "nation",
            vec!["n_nationkey", "n_name", "n_regionkey", "n_comment"],
        );
        m.insert(
            "orders",
            vec![
                "o_orderkey",
                "o_custkey",
                "o_orderstatus",
                "o_totalprice",
                "o_orderdate",
                "o_orderpriority",
                "o_clerk",
                "o_shippriority",
                "o_comment",
            ],
        );
        m.insert(
            "part",
            vec![
                "p_partkey",
                "p_name",
                "p_mfgr",
                "p_brand",
                "p_type",
                "p_size",
                "p_container",
                "p_retailprice",
                "p_comment",
            ],
        );
        m.insert(
            "partsupp",
            vec![
                "ps_partkey",
                "ps_suppkey",
                "ps_availqty",
                "ps_supplycost",
                "ps_comment",
            ],
        );
        m.insert("region", vec!["r_regionkey", "r_name", "r_comment"]);
        m.insert(
            "supplier",
            vec![
                "s_suppkey",
                "s_name",
                "s_address",
                "s_nationkey",
                "s_phone",
                "s_acctbal",
                "s_comment",
            ],
        );
        m
    })
}

fn load_csv_sample_with_limit(
    path: &Path,
    table_name: &str,
    col_names: &[&str],
    max_rows: Option<usize>,
) -> Result<TableSample, Box<dyn std::error::Error>> {
    let file = File::open(path)?;
    let mut rdr = ReaderBuilder::new()
        .has_headers(false)
        .quote(b'"')
        .escape(Some(b'\\'))
        .double_quote(true)
        .flexible(true)
        .from_reader(file);

    let mut columns: HashMap<String, Vec<Option<String>>> = HashMap::new();
    for col in col_names {
        columns.insert(col.to_string(), Vec::new());
    }

    let mut row_count = 0;
    for result in rdr.records() {
        if let Some(limit) = max_rows
            && row_count >= limit
        {
            break;
        }
        let record = result?;
        for (i, val) in record.iter().enumerate() {
            if i < col_names.len() {
                let col_name = col_names[i];
                let cell_opt = if val.is_empty() || val == "\\N" {
                    None
                } else {
                    Some(val.to_string())
                };
                columns.get_mut(col_name).unwrap().push(cell_opt);
            }
        }
        for &col_name in &col_names[record.len()..] {
            columns.get_mut(col_name).unwrap().push(None);
        }
        row_count += 1;
    }

    let mut id_columns = HashMap::new();
    for (col, vals) in &columns {
        let ids: Vec<Option<usize>> = vals
            .iter()
            .map(|opt| opt.as_ref().and_then(|s| s.parse::<usize>().ok()))
            .collect();
        id_columns.insert(col.clone(), ids);
    }

    Ok(TableSample {
        name: table_name.to_string(),
        num_rows: row_count,
        columns,
        id_columns,
    })
}

fn load_csv_sample_from_headers(
    path: &Path,
    table_name: &str,
    max_rows: Option<usize>,
) -> Result<Option<TableSample>, Box<dyn std::error::Error>> {
    let file = File::open(path)?;
    let mut rdr = ReaderBuilder::new()
        .has_headers(true)
        .quote(b'"')
        .escape(Some(b'\\'))
        .double_quote(true)
        .flexible(true)
        .from_reader(file);

    let headers: Vec<String> = rdr
        .headers()?
        .iter()
        .map(|h| h.trim().to_string())
        .filter(|h| !h.is_empty())
        .collect();
    if headers.is_empty() {
        return Ok(None);
    }

    let mut columns: HashMap<String, Vec<Option<String>>> = HashMap::new();
    for col in &headers {
        columns.insert(col.clone(), Vec::new());
    }

    let mut row_count = 0;
    for result in rdr.records() {
        if let Some(limit) = max_rows
            && row_count >= limit
        {
            break;
        }
        let record = result?;
        for (i, col_name) in headers.iter().enumerate() {
            let cell_opt = record.get(i).and_then(|val| {
                if val.is_empty() || val == "\\N" {
                    None
                } else {
                    Some(val.to_string())
                }
            });
            columns.get_mut(col_name).unwrap().push(cell_opt);
        }
        row_count += 1;
    }

    let mut id_columns = HashMap::new();
    for (col, vals) in &columns {
        let ids: Vec<Option<usize>> = vals
            .iter()
            .map(|opt| opt.as_ref().and_then(|s| s.parse::<usize>().ok()))
            .collect();
        id_columns.insert(col.clone(), ids);
    }

    Ok(Some(TableSample {
        name: table_name.to_string(),
        num_rows: row_count,
        columns,
        id_columns,
    }))
}

impl SampleContext {
    pub fn load_from_dir<P: AsRef<Path>>(dir: P) -> Result<Self, Box<dyn std::error::Error>> {
        Self::load_from_dir_with_limit(dir, Some(1000))
    }

    pub fn load_from_dir_with_limit<P: AsRef<Path>>(
        dir: P,
        max_rows: Option<usize>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        Self::load_from_dir_skipping(dir, max_rows, &HashMap::new())
    }

    fn load_from_dir_skipping<P: AsRef<Path>>(
        dir: P,
        max_rows: Option<usize>,
        existing_samples: &HashMap<String, TableSample>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let mut samples = HashMap::new();
        let mut join_col_samples = HashMap::new();
        let schemas = get_schemas();

        for entry in std::fs::read_dir(dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.extension().is_some_and(|ext| ext == "csv") {
                let stem = path.file_stem().unwrap().to_string_lossy().into_owned();
                if let Some((table_name, join_col)) = stem.split_once("__") {
                    if let Some(col_names) = schemas.get(table_name) {
                        let sample =
                            load_csv_sample_with_limit(&path, table_name, col_names, max_rows)?;
                        join_col_samples
                            .insert((table_name.to_string(), join_col.to_string()), sample);
                    } else if let Some(sample) =
                        load_csv_sample_from_headers(&path, table_name, max_rows)?
                    {
                        join_col_samples
                            .insert((table_name.to_string(), join_col.to_string()), sample);
                    }
                } else if !existing_samples.contains_key(stem.as_str()) {
                    if let Some(col_names) = schemas.get(stem.as_str()) {
                        let sample = load_csv_sample_with_limit(&path, &stem, col_names, max_rows)?;
                        samples.insert(stem, sample);
                    } else if let Some(sample) =
                        load_csv_sample_from_headers(&path, &stem, max_rows)?
                    {
                        samples.insert(stem, sample);
                    }
                }
            }
        }

        Ok(SampleContext {
            samples,
            join_samples: HashMap::new(),
            join_col_samples,
        })
    }
}

pub fn find_and_load_samples() -> Result<SampleContext, Box<dyn std::error::Error>> {
    let paths = crate::paths::lce_paths();
    let mut all_samples = HashMap::new();
    let mut all_join_samples = HashMap::new();
    for path in &paths.sample_dirs {
        if path.is_dir()
            && let Ok(ctx) = SampleContext::load_from_dir_skipping(path, Some(1000), &all_samples)
            && !ctx.samples.is_empty()
        {
            if crate::is_lce_verbose() {
                eprintln!(
                    "[Samples] Loaded {} table samples from {:?}",
                    ctx.samples.len(),
                    path
                );
            }
            for (k, v) in ctx.samples {
                all_samples.entry(k).or_insert(v);
            }
        }
    }

    let mut all_join_col_samples = HashMap::new();
    for path in &paths.join_sample_dirs {
        if path.is_dir()
            && let Ok(ctx) = SampleContext::load_from_dir_with_limit(path, None)
            && (!ctx.samples.is_empty() || !ctx.join_col_samples.is_empty())
        {
            if crate::is_lce_verbose() {
                eprintln!(
                    "[Samples] Loaded {} correlated join samples (+ {} per-col edge samples) from {:?}",
                    ctx.samples.len(),
                    ctx.join_col_samples.len(),
                    path
                );
            }
            for (k, v) in ctx.samples {
                all_join_samples.entry(k).or_insert(v);
            }
            for (k, v) in ctx.join_col_samples {
                all_join_col_samples.entry(k).or_insert(v);
            }
            break;
        }
    }

    if !all_samples.is_empty() {
        return Ok(SampleContext {
            samples: all_samples,
            join_samples: all_join_samples,
            join_col_samples: all_join_col_samples,
        });
    }
    Err("Could not find table sample CSV files in any candidate location".into())
}

fn eval_range_list_cell(
    cell: &str,
    lo: &PredicateValue,
    hi: &PredicateValue,
    inclusive: bool,
) -> bool {
    let check_bound = |bound: &PredicateValue, is_lower: bool| -> bool {
        if matches!(bound, PredicateValue::Null) {
            return true;
        }
        if let (Ok(cell_num), Some(bound_num)) = (cell.parse::<f64>(), bound.try_as_f64()) {
            match (is_lower, inclusive) {
                (true, false) => cell_num > bound_num,
                (true, true) => cell_num >= bound_num,
                (false, false) => cell_num < bound_num,
                (false, true) => cell_num <= bound_num,
            }
        } else {
            let clean_cell = cell.trim_matches('\'').trim_matches('"');
            let flat = bound.flatten();
            let Some(first) = flat.first() else {
                return true;
            };
            let clean_val = first.trim_matches('\'').trim_matches('"');
            match (is_lower, inclusive) {
                (true, false) => clean_cell > clean_val,
                (true, true) => clean_cell >= clean_val,
                (false, false) => clean_cell < clean_val,
                (false, true) => clean_cell <= clean_val,
            }
        }
    };
    check_bound(lo, true) && check_bound(hi, false)
}

fn eval_pred_cell(cell: &str, op: &str, val: &PredicateValue) -> bool {
    let op_lower = op.to_lowercase();
    match op_lower.as_str() {
        ">" | ">=" | "gt" | "gte" | "<" | "<=" | "lt" | "lte" | "between" => {
            if let PredicateValue::List(items) = val
                && items.len() == 2
            {
                let inclusive = op_lower == "between"
                    || op_lower.contains('=')
                    || op_lower.contains("lte")
                    || op_lower.contains("gte");
                return eval_range_list_cell(cell, &items[0], &items[1], inclusive);
            }
            let is_gt = op_lower.starts_with('>') || op_lower.starts_with("gt");
            let inclusive =
                op_lower.contains('=') || op_lower.contains("gte") || op_lower.contains("lte");
            if let (Ok(cell_num), Some(val_num)) = (cell.parse::<f64>(), val.try_as_f64()) {
                match (is_gt, inclusive) {
                    (true, true) => cell_num >= val_num,
                    (true, false) => cell_num > val_num,
                    (false, true) => cell_num <= val_num,
                    (false, false) => cell_num < val_num,
                }
            } else {
                let clean_cell = cell.trim_matches('\'').trim_matches('"');
                let flat = val.flatten();
                if let Some(first) = flat.first() {
                    let clean_val = first.trim_matches('\'').trim_matches('"');
                    match (is_gt, inclusive) {
                        (true, true) => clean_cell >= clean_val,
                        (true, false) => clean_cell > clean_val,
                        (false, true) => clean_cell <= clean_val,
                        (false, false) => clean_cell < clean_val,
                    }
                } else {
                    false
                }
            }
        }
        "=" | "eq" => {
            let scalar = match val {
                PredicateValue::List(items) if items.len() == 1 => &items[0],
                other => other,
            };
            if let (Ok(cell_num), Some(val_num)) = (cell.parse::<f64>(), scalar.try_as_f64()) {
                (cell_num - val_num).abs() < 1e-9
            } else {
                let clean_cell = cell.trim_matches('\'').trim_matches('"');
                let flat = scalar.flatten();
                if flat.is_empty() {
                    false
                } else {
                    let clean_val = flat[0].trim_matches('\'').trim_matches('"');
                    clean_cell == clean_val
                }
            }
        }
        "!=" | "<>" | "neq" => {
            let scalar = match val {
                PredicateValue::List(items) if items.len() == 1 => &items[0],
                other => other,
            };
            if let (Ok(cell_num), Some(val_num)) = (cell.parse::<f64>(), scalar.try_as_f64()) {
                (cell_num - val_num).abs() >= 1e-9
            } else {
                let clean_cell = cell.trim_matches('\'').trim_matches('"');
                let flat = val.flatten();
                if flat.is_empty() {
                    true
                } else {
                    let clean_val = flat[0].trim_matches('\'').trim_matches('"');
                    clean_cell != clean_val
                }
            }
        }
        "like" | "like_char" => {
            let flat = val.flatten();
            !flat.is_empty() && sql_like_match(cell, &flat[0], false)
        }
        "ilike" => {
            let flat = val.flatten();
            !flat.is_empty() && sql_like_match(cell, &flat[0], true)
        }
        "not_like" | "not like" => {
            let flat = val.flatten();
            !flat.is_empty() && !sql_like_match(cell, &flat[0], false)
        }
        "not_ilike" | "not ilike" => {
            let flat = val.flatten();
            !flat.is_empty() && !sql_like_match(cell, &flat[0], true)
        }
        "in" => {
            let flat = val.flatten();
            let clean_cell = cell.trim_matches('\'').trim_matches('"');
            for v in flat {
                if clean_cell == v.trim_matches('\'').trim_matches('"') {
                    return true;
                }
            }
            false
        }
        "not_in" | "not in" => {
            let flat = val.flatten();
            let clean_cell = cell.trim_matches('\'').trim_matches('"');
            for v in flat {
                if clean_cell == v.trim_matches('\'').trim_matches('"') {
                    return false;
                }
            }
            true
        }
        _ => false,
    }
}

fn sql_like_match(text: &str, pattern: &str, case_insensitive: bool) -> bool {
    let t_chars: Vec<char> = if case_insensitive {
        text.to_lowercase().chars().collect()
    } else {
        text.chars().collect()
    };
    let p_raw: Vec<char> = if case_insensitive {
        pattern.to_lowercase().chars().collect()
    } else {
        pattern.chars().collect()
    };

    #[derive(Clone, Copy)]
    enum Token {
        AnySeq,
        AnyChar,
        Literal(char),
    }

    let mut tokens = Vec::with_capacity(p_raw.len());
    let mut i = 0;
    while i < p_raw.len() {
        match p_raw[i] {
            '\\' if i + 1 < p_raw.len() => {
                tokens.push(Token::Literal(p_raw[i + 1]));
                i += 2;
            }
            '%' => {
                if !matches!(tokens.last(), Some(Token::AnySeq)) {
                    tokens.push(Token::AnySeq);
                }
                i += 1;
            }
            '_' => {
                tokens.push(Token::AnyChar);
                i += 1;
            }
            c => {
                tokens.push(Token::Literal(c));
                i += 1;
            }
        }
    }

    let m = tokens.len();
    let mut prev = vec![false; m + 1];
    prev[0] = true;
    for j in 0..m {
        if matches!(tokens[j], Token::AnySeq) {
            prev[j + 1] = prev[j];
        }
    }

    let mut curr = vec![false; m + 1];
    for &tc in &t_chars {
        curr[0] = false;
        for j in 0..m {
            curr[j + 1] = match tokens[j] {
                Token::AnySeq => curr[j] || prev[j + 1],
                Token::AnyChar => prev[j],
                Token::Literal(pc) => prev[j] && tc == pc,
            };
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[m]
}

fn decode_or_branches(val: &PredicateValue) -> Option<Vec<Vec<Predicate>>> {
    let PredicateValue::List(branches) = val else {
        return None;
    };
    let mut out = Vec::with_capacity(branches.len());
    for branch in branches {
        let PredicateValue::List(items) = branch else {
            return None;
        };
        let mut branch_preds = Vec::with_capacity(items.len());
        for item in items {
            let PredicateValue::Dict(map) = item else {
                return None;
            };
            let column = match map.get("col") {
                Some(PredicateValue::Str(s)) => s.clone(),
                _ => return None,
            };
            let operator = match map.get("op") {
                Some(PredicateValue::Str(s)) => s.clone(),
                _ => return None,
            };
            let value = map.get("val")?.clone();
            branch_preds.push(Predicate {
                column,
                operator,
                value,
            });
        }
        out.push(branch_preds);
    }
    Some(out)
}

impl TableSample {
    /// Return whether row `row_idx` satisfies all `predicates`.
    pub fn row_matches_predicates(&self, row_idx: usize, predicates: &[Predicate]) -> bool {
        for pred in predicates {
            if pred.operator.eq_ignore_ascii_case("or") {
                let Some(branches) = decode_or_branches(&pred.value) else {
                    return false;
                };
                if !branches
                    .iter()
                    .any(|branch| self.row_matches_predicates(row_idx, branch))
                {
                    return false;
                }
                continue;
            }
            let parts: Vec<&str> = pred.column.split('.').collect();
            let field_name = if parts.len() == 2 {
                parts[1]
            } else {
                &pred.column
            };

            let Some(col_vals) = self.columns.get(field_name) else {
                return false;
            };
            let is_null_op = matches!(pred.operator.to_lowercase().as_str(), "is_null" | "is null");
            let is_not_null_op = matches!(
                pred.operator.to_lowercase().as_str(),
                "is_not_null" | "is not null"
            );

            match &col_vals[row_idx] {
                Some(cell_val) => {
                    if is_null_op
                        || (!is_not_null_op
                            && !eval_pred_cell(cell_val, &pred.operator, &pred.value))
                    {
                        return false;
                    }
                }
                None => {
                    if !is_null_op {
                        return false;
                    }
                }
            }
        }
        true
    }

    pub fn evaluate(&self, predicates: &[Predicate]) -> Vec<usize> {
        let limit = self.num_rows.min(1000);
        (0..limit)
            .filter(|&row_idx| self.row_matches_predicates(row_idx, predicates))
            .collect()
    }

    /// Evaluate a fixed-length sample bitmap by taking `bitmap_size` uniformly strided
    /// single-tuple positions across the buffered sample rows (`0..num_rows.min(1000)`).
    pub fn evaluate_strided_bitmap(
        &self,
        predicates: &[Predicate],
        bitmap_size: usize,
    ) -> Vec<f32> {
        let mut bitmap = vec![0.0f32; bitmap_size];
        if bitmap_size == 0 || self.num_rows == 0 {
            return bitmap;
        }
        if predicates.is_empty() {
            bitmap.fill(1.0);
            return bitmap;
        }
        let limit = self.num_rows.min(1000);
        for (b, slot) in bitmap.iter_mut().enumerate() {
            let row_idx = if limit >= bitmap_size {
                (b * limit) / bitmap_size
            } else {
                b % limit
            };
            if self.row_matches_predicates(row_idx, predicates) {
                *slot = 1.0;
            }
        }
        bitmap
    }

    /// Evaluate a sample bitmap at feature-selected sample row indices, zero-padding
    /// any remaining slots up to `bitmap_size` (matching `dbis-ukon/jgmp`).
    pub fn evaluate_selected_bitmap(
        &self,
        predicates: &[Predicate],
        selected_rows: &[usize],
        bitmap_size: usize,
    ) -> Vec<f32> {
        let mut bitmap = vec![0.0f32; bitmap_size];
        if bitmap_size == 0 || self.num_rows == 0 {
            return bitmap;
        }
        for (b, &row_idx) in selected_rows.iter().take(bitmap_size).enumerate() {
            if row_idx < self.num_rows
                && (predicates.is_empty() || self.row_matches_predicates(row_idx, predicates))
            {
                bitmap[b] = 1.0;
            }
        }
        bitmap
    }

    /// Estimate single-table predicate selectivity across the full in-memory sample
    /// (`0..num_rows.min(1000)`), using Laplace smoothing `0.5 / limit` when 0 rows match.
    pub fn full_sample_selectivity(&self, predicates: &[Predicate]) -> f64 {
        if predicates.is_empty() || self.num_rows == 0 {
            return 1.0;
        }
        let limit = self.num_rows.min(1000);
        let hits = (0..limit)
            .filter(|&row_idx| self.row_matches_predicates(row_idx, predicates))
            .count();
        if hits > 0 {
            hits as f64 / limit as f64
        } else {
            0.5 / limit as f64
        }
    }

    /// Dynamically extract the integer join key values for rows matching the predicates.
    pub fn evaluate_join_keys(
        &self,
        predicates: &[Predicate],
        join_col: &str,
    ) -> std::collections::HashSet<usize> {
        let mut keys = std::collections::HashSet::new();
        let matched_rows = self.evaluate(predicates);
        let parts: Vec<&str> = join_col.split('.').collect();
        let col_name = if parts.len() == 2 { parts[1] } else { join_col };
        if let Some(ids) = self.id_columns.get(col_name) {
            for row_idx in matched_rows {
                if let Some(Some(id_val)) = ids.get(row_idx) {
                    keys.insert(*id_val);
                }
            }
        }
        keys
    }
}

impl SampleContext {
    pub fn evaluate_join_keys(
        &self,
        table_name: &str,
        predicates: &[Predicate],
        join_col: &str,
    ) -> std::collections::HashSet<usize> {
        if let Some(sample) = self
            .join_col_samples
            .get(&(table_name.to_string(), join_col.to_string()))
            .or_else(|| self.join_samples.get(table_name))
            .or_else(|| self.samples.get(table_name))
        {
            sample.evaluate_join_keys(predicates, join_col)
        } else {
            std::collections::HashSet::new()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sample_evaluation_predicates() {
        let mut columns = HashMap::new();
        columns.insert(
            "title".to_string(),
            vec![
                Some("Spider-Man".to_string()),
                Some("Batman Begins".to_string()),
                Some("Iron Man".to_string()),
                None,
            ],
        );

        let table = TableSample {
            name: "movie".to_string(),
            num_rows: 4,
            columns,
            id_columns: HashMap::new(),
        };

        // 1. LIKE '%Spider%'
        let p_like = vec![Predicate {
            column: "movie.title".to_string(),
            operator: "like".to_string(),
            value: PredicateValue::Str("%Spider%".to_string()),
        }];
        assert_eq!(table.evaluate(&p_like), vec![0]);

        // 2. NOT LIKE '%Spider%'
        let p_not_like = vec![Predicate {
            column: "movie.title".to_string(),
            operator: "not_like".to_string(),
            value: PredicateValue::Str("%Spider%".to_string()),
        }];
        assert_eq!(table.evaluate(&p_not_like), vec![1, 2]);

        // 3. IN ('Iron Man', 'Batman Begins')
        let p_in = vec![Predicate {
            column: "movie.title".to_string(),
            operator: "in".to_string(),
            value: PredicateValue::List(vec![
                PredicateValue::Str("Iron Man".to_string()),
                PredicateValue::Str("Batman Begins".to_string()),
            ]),
        }];
        assert_eq!(table.evaluate(&p_in), vec![1, 2]);

        // 4. NOT IN ('Iron Man')
        let p_not_in = vec![Predicate {
            column: "movie.title".to_string(),
            operator: "not_in".to_string(),
            value: PredicateValue::List(vec![PredicateValue::Str("Iron Man".to_string())]),
        }];
        assert_eq!(table.evaluate(&p_not_in), vec![0, 1]);

        // 5. IS NULL
        let p_null = vec![Predicate {
            column: "movie.title".to_string(),
            operator: "is_null".to_string(),
            value: PredicateValue::Null,
        }];
        assert_eq!(table.evaluate(&p_null), vec![3]);

        // 6. IS NOT NULL
        let p_not_null = vec![Predicate {
            column: "movie.title".to_string(),
            operator: "is_not_null".to_string(),
            value: PredicateValue::Null,
        }];
        assert_eq!(table.evaluate(&p_not_null), vec![0, 1, 2]);

        // 7. Multi-wildcard LIKE & anchored LIKE
        let p_multi_like = vec![Predicate {
            column: "movie.title".to_string(),
            operator: "like".to_string(),
            value: PredicateValue::Str("%S_id%Man%".to_string()),
        }];
        assert_eq!(table.evaluate(&p_multi_like), vec![0]);

        let p_prefix_like = vec![Predicate {
            column: "movie.title".to_string(),
            operator: "like".to_string(),
            value: PredicateValue::Str("Man%".to_string()),
        }];
        assert!(table.evaluate(&p_prefix_like).is_empty());

        // 8. General OR predicate
        let mut b1 = HashMap::new();
        b1.insert(
            "col".to_string(),
            PredicateValue::Str("movie.title".to_string()),
        );
        b1.insert("op".to_string(), PredicateValue::Str("=".to_string()));
        b1.insert(
            "val".to_string(),
            PredicateValue::Str("Batman Begins".to_string()),
        );
        let mut b2 = HashMap::new();
        b2.insert(
            "col".to_string(),
            PredicateValue::Str("movie.title".to_string()),
        );
        b2.insert("op".to_string(), PredicateValue::Str("like".to_string()));
        b2.insert("val".to_string(), PredicateValue::Str("Iron%".to_string()));
        let p_or = vec![Predicate {
            column: "movie".to_string(),
            operator: "or".to_string(),
            value: PredicateValue::List(vec![
                PredicateValue::List(vec![PredicateValue::Dict(b1)]),
                PredicateValue::List(vec![PredicateValue::Dict(b2)]),
            ]),
        }];
        assert_eq!(table.evaluate(&p_or), vec![1, 2]);
    }

    #[test]
    fn test_load_custom_headered_csv_sample() {
        let dir =
            std::env::temp_dir().join(format!("lce_custom_csv_sample_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("sensor_readings.csv"),
            "id,temp,status\n1,20.5,ok\n2,35.0,alert\n3,15.0,ok\n",
        )
        .unwrap();

        let ctx = SampleContext::load_from_dir(&dir).unwrap();
        let _ = std::fs::remove_dir_all(&dir);

        let table = ctx.samples.get("sensor_readings").expect("custom table");
        assert_eq!(table.num_rows, 3);
        let preds = vec![Predicate {
            column: "sensor_readings.temp".to_string(),
            operator: ">".to_string(),
            value: PredicateValue::Float(25.0),
        }];
        assert_eq!(table.evaluate(&preds), vec![1]);
    }

    #[test]
    fn test_eval_pred_cell_handles_qrep_range_lists_numerically() {
        // QueryRep encodes `> 1977` as ("lt", [1977, null]) and `< 4` as ("lt", [null, 4]).
        let gt_1977 = PredicateValue::List(vec![PredicateValue::Int(1977), PredicateValue::Null]);
        assert!(eval_pred_cell("2000", "lt", &gt_1977));
        assert!(!eval_pred_cell("1977", "lt", &gt_1977));
        assert!(!eval_pred_cell("1950", "lt", &gt_1977));

        let lt_4 = PredicateValue::List(vec![PredicateValue::Null, PredicateValue::Int(4)]);
        assert!(eval_pred_cell("2", "lt", &lt_4));
        assert!(!eval_pred_cell("4", "lt", &lt_4));
        assert!(!eval_pred_cell("10", "lt", &lt_4));

        // Ensure numeric comparison, not lexicographic string comparison ("100000" > "71403").
        let gt_71403 = PredicateValue::List(vec![PredicateValue::Int(71403), PredicateValue::Null]);
        assert!(eval_pred_cell("100000", "lt", &gt_71403));
        assert!(!eval_pred_cell("8000", "lt", &gt_71403));

        // Two-sided open and closed ranges.
        let open_range =
            PredicateValue::List(vec![PredicateValue::Int(1990), PredicateValue::Int(2010)]);
        assert!(eval_pred_cell("2000", "lt", &open_range));
        assert!(!eval_pred_cell("1990", "lt", &open_range));
        assert!(!eval_pred_cell("2010", "lt", &open_range));
        assert!(eval_pred_cell("1990", "lte", &open_range));
        assert!(eval_pred_cell("2010", "lte", &open_range));

        // Single-element list equality uses numeric comparison.
        let eq_10 = PredicateValue::List(vec![PredicateValue::Int(10)]);
        assert!(eval_pred_cell("10.0", "eq", &eq_10));
        assert!(!eval_pred_cell("11", "eq", &eq_10));
    }
}
