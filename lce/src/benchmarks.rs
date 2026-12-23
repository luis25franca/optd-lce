//! Benchmark-specific schemas, aliases, row counts, and join maps (JOB/IMDb, TPC-H, STATS, Ergast).
//!
//! Generic online training and schema-driven inference paths (`Featurizer::new_with_sample_context`,
//! `JgmpFeaturizer::new_empty`, `OnlineLceTrainer`) do not rely on these definitions by default.

use std::collections::HashMap;

/// Known table schema for the IMDb JOB workload.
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

/// Known table schema for the TPC-H workload.
pub const TPCH_TABLES: &[&str] = &[
    "customer", "lineitem", "nation", "orders", "part", "partsupp", "region", "supplier",
];

/// Standard IMDb/JOB and TPC-H table alias pairs (`(alias, canonical_table)`).
pub const STANDARD_BENCHMARK_ALIASES: &[(&str, &str)] = &[
    // JOB / IMDB
    ("t", "title"),
    ("t1", "title"),
    ("t2", "title"),
    ("title", "title"),
    ("ci", "cast_info"),
    ("cast_info", "cast_info"),
    ("mc", "movie_companies"),
    ("mc1", "movie_companies"),
    ("mc2", "movie_companies"),
    ("movie_companies", "movie_companies"),
    ("mi", "movie_info"),
    ("movie_info", "movie_info"),
    ("mi_idx", "movie_info_idx"),
    ("movie_info_idx", "movie_info_idx"),
    ("mk", "movie_keyword"),
    ("movie_keyword", "movie_keyword"),
    ("k", "keyword"),
    ("keyword", "keyword"),
    ("n", "name"),
    ("n1", "name"),
    ("n2", "name"),
    ("name", "name"),
    ("cn", "company_name"),
    ("cn1", "company_name"),
    ("cn2", "company_name"),
    ("company_name", "company_name"),
    ("ct", "company_type"),
    ("company_type", "company_type"),
    ("it", "info_type"),
    ("it1", "info_type"),
    ("it2", "info_type"),
    ("it3", "info_type"),
    ("info_type", "info_type"),
    ("kt", "kind_type"),
    ("kind_type", "kind_type"),
    ("an", "aka_name"),
    ("aka_name", "aka_name"),
    ("at", "aka_title"),
    ("aka_title", "aka_title"),
    ("chn", "char_name"),
    ("char_name", "char_name"),
    ("cc", "complete_cast"),
    ("complete_cast", "complete_cast"),
    ("cct1", "comp_cast_type"),
    ("cct2", "comp_cast_type"),
    ("comp_cast_type", "comp_cast_type"),
    ("ml", "movie_link"),
    ("movie_link", "movie_link"),
    ("lt", "link_type"),
    ("link_type", "link_type"),
    ("pi", "person_info"),
    ("person_info", "person_info"),
    ("rt", "role_type"),
    ("role_type", "role_type"),
    // TPC-H
    ("c", "customer"),
    ("customer", "customer"),
    ("l", "lineitem"),
    ("lineitem", "lineitem"),
    ("o", "orders"),
    ("orders", "orders"),
    ("p", "part"),
    ("part", "part"),
    ("ps", "partsupp"),
    ("partsupp", "partsupp"),
    ("r", "region"),
    ("region", "region"),
    ("s", "supplier"),
    ("supplier", "supplier"),
    ("nation", "nation"),
];

fn match_canonical_alias(alias: &str) -> Option<&'static str> {
    STANDARD_BENCHMARK_ALIASES
        .iter()
        .find(|&&(a, _)| a.eq_ignore_ascii_case(alias))
        .map(|&(_, table)| table)
}

/// Map standard IMDb/JOB and TPC-H table aliases (and underscore-numbered self-join instances)
/// to their canonical table name.
pub fn resolve_table_alias(alias: &str) -> &str {
    if let Some(canonical) = match_canonical_alias(alias) {
        return canonical;
    }

    let stripped = alias.trim_end_matches(|c: char| c.is_ascii_digit());
    if stripped.len() < alias.len()
        && !stripped.is_empty()
        && let Some(canonical) = match_canonical_alias(stripped)
    {
        return canonical;
    }

    if let Some((prefix, suffix)) = alias.rsplit_once('_')
        && !prefix.is_empty()
        && !suffix.is_empty()
        && suffix.bytes().all(|b| b.is_ascii_digit())
    {
        prefix
    } else {
        alias
    }
}

/// Returns whether an unqualified column name matches a known TPC-H table prefix.
pub fn is_tpch_column_for_table(table_name: &str, col: &str) -> bool {
    match table_name {
        "lineitem" => col.starts_with("l_"),
        "orders" => col.starts_with("o_"),
        "customer" => col.starts_with("c_"),
        "part" => col.starts_with("p_") && !col.starts_with("ps_"),
        "partsupp" => col.starts_with("ps_"),
        "supplier" => col.starts_with("s_"),
        "nation" => col.starts_with("n_"),
        "region" => col.starts_with("r_"),
        _ => false,
    }
}

/// Approximate base-table row counts for JOB and TPC-H (SF 0.1), used only as a fallback
/// when callers do not provide exact `table_row_counts`.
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

pub fn build_join_map_imdb() -> HashMap<String, String> {
    let mut m = HashMap::new();
    let entries = [
        ("title.id", "movie_id"),
        ("movie_info.movie_id", "movie_id"),
        ("cast_info.movie_id", "movie_id"),
        ("movie_keyword.movie_id", "movie_id"),
        ("movie_companies.movie_id", "movie_id"),
        ("movie_link.movie_id", "movie_id"),
        ("movie_info_idx.movie_id", "movie_id"),
        ("movie_link.linked_movie_id", "movie_id"),
        ("aka_title.movie_id", "movie_id"),
        ("complete_cast.movie_id", "movie_id"),
        ("movie_keyword.keyword_id", "keyword"),
        ("keyword.id", "keyword"),
        ("name.id", "person_id"),
        ("aka_name.id", "person_id"),
        ("person_info.person_id", "person_id"),
        ("cast_info.person_id", "person_id"),
        ("aka_name.person_id", "person_id"),
        ("title.kind_id", "kind_id"),
        ("aka_title.kind_id", "kind_id"),
        ("kind_type.id", "kind_id"),
        ("cast_info.role_id", "role_id"),
        ("role_type.id", "role_id"),
        ("cast_info.person_role_id", "char_id"),
        ("char_name.id", "char_id"),
        ("movie_info.info_type_id", "info_id"),
        ("movie_info_idx.info_type_id", "info_id"),
        ("person_info.info_type_id", "info_id"),
        ("info_type.id", "info_id"),
        ("movie_companies.company_type_id", "company_type"),
        ("company_type.id", "company_type"),
        ("movie_companies.company_id", "company_id"),
        ("company_name.id", "company_id"),
        ("movie_link.link_type_id", "link_id"),
        ("link_type.id", "link_id"),
        ("complete_cast.status_id", "subject"),
        ("complete_cast.subject_id", "subject"),
        ("comp_cast_type.id", "subject"),
    ];
    for (k, v) in &entries {
        m.insert(k.to_string(), v.to_string());
    }
    m
}

pub fn build_join_map_stats() -> HashMap<String, String> {
    let mut m = HashMap::new();
    let entries = [
        ("badges.id", "badge_id"),
        ("badges.userid", "user_id"),
        ("comments.userid", "user_id"),
        ("comments.postid", "post_id"),
        ("comments.id", "comment_id"),
        ("posthistory.id", "history_id"),
        ("posthistory.postid", "post_id"),
        ("posthistory.userid", "user_id"),
        ("postlinks.id", "link_id"),
        ("postlinks.postid", "post_id"),
        ("postlinks.relatedpostid", "post_id"),
        ("postlinks.linktypeid", "link_type_id"),
        ("posts.id", "post_id"),
        ("posts.posttypeid", "post_type_id"),
        ("posts.owneruserid", "user_id"),
        ("posts.lasteditoruserid", "user_id"),
        ("tags.id", "tag_id"),
        ("users.id", "user_id"),
        ("votes.id", "vote_id"),
        ("votes.postid", "post_id"),
        ("votes.userid", "user_id"),
        ("badges.Id", "badge_id"),
        ("badges.UserId", "user_id"),
        ("comments.UserId", "user_id"),
        ("comments.PostId", "post_id"),
        ("postHistory.Id", "history_id"),
        ("postHistory.PostId", "post_id"),
        ("postHistory.UserId", "user_id"),
        ("postLinks.Id", "link_id"),
        ("postLinks.PostId", "post_id"),
        ("postLinks.RelatedPostId", "post_id"),
        ("postLinks.LinkTypeId", "link_type_id"),
        ("posts.Id", "post_id"),
        ("posts.PostTypeId", "post_type_id"),
        ("posts.OwnerUserId", "user_id"),
        ("posts.LastEditorUserId", "user_id"),
        ("tags.Id", "tag_id"),
        ("tags.ExcerptPostId", "post_id"),
        ("users.Id", "user_id"),
        ("votes.Id", "vote_id"),
        ("votes.PostId", "post_id"),
        ("votes.UserId", "user_id"),
    ];
    for (k, v) in &entries {
        m.insert(k.to_string(), v.to_string());
    }
    m
}

pub fn build_join_map_ergast() -> HashMap<String, String> {
    let mut m = HashMap::new();
    let entries = [
        ("results.resultId", "result_id"),
        ("drivers.driverId", "driver_id"),
        ("results.driverId", "driver_id"),
        ("lapTimes.driverId", "driver_id"),
        ("qualifying.driverId", "driver_id"),
        ("pitStops.driverId", "driver_id"),
        ("driverStandings.driverId", "driver_id"),
        ("races.raceId", "race_id"),
        ("results.raceId", "race_id"),
        ("lapTimes.raceId", "race_id"),
        ("qualifying.raceId", "race_id"),
        ("constructorResults.raceId", "race_id"),
        ("constructorStandings.raceId", "race_id"),
        ("pitStops.raceId", "race_id"),
        ("driverStandings.raceId", "race_id"),
        ("constructors.constructorId", "constructor_id"),
        ("results.constructorId", "constructor_id"),
        ("constructorStandings.constructorId", "constructor_id"),
        ("constructorResults.constructorId", "constructor_id"),
        ("qualifying.constructorId", "constructor_id"),
        ("circuits.circuitId", "circuit_id"),
        ("races.circuitId", "circuit_id"),
        ("status.statusId", "status_id"),
        ("results.statusId", "status_id"),
    ];
    for (k, v) in &entries {
        m.insert(k.to_string(), v.to_string());
    }
    m
}

pub fn build_join_map_synth() -> HashMap<String, String> {
    let mut m = HashMap::new();
    m.insert("synth_primary.id".to_string(), "pid".to_string());
    m.insert("synth_foreign.tid".to_string(), "pid".to_string());
    m
}

pub fn build_join_map_tpch() -> HashMap<String, String> {
    let mut m = HashMap::new();
    let entries = [
        ("customer.c_custkey", "custkey"),
        ("orders.o_custkey", "custkey"),
        ("orders.o_orderkey", "orderkey"),
        ("lineitem.l_orderkey", "orderkey"),
        ("part.p_partkey", "partkey"),
        ("partsupp.ps_partkey", "partkey"),
        ("lineitem.l_partkey", "partkey"),
        ("supplier.s_suppkey", "suppkey"),
        ("partsupp.ps_suppkey", "suppkey"),
        ("lineitem.l_suppkey", "suppkey"),
        ("nation.n_nationkey", "nationkey"),
        ("customer.c_nationkey", "nationkey"),
        ("supplier.s_nationkey", "nationkey"),
        ("region.r_regionkey", "regionkey"),
        ("nation.n_regionkey", "regionkey"),
    ];
    for (k, v) in &entries {
        m.insert(k.to_string(), v.to_string());
    }
    m
}
