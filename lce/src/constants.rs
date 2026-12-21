use std::collections::HashMap;

pub const NEW_JOIN_TABLE_TEMPLATE: &str = "{TABLE}_{JOINKEY}_{SS}{NUM}";
pub const TIMEOUT_CARD: u64 = 150_001_000_000;

pub fn format_join_table_key(table: &str, joinkey: &str, ss: &str, num: usize) -> String {
    format!("{}_{}_{}{}", table, joinkey, ss, num)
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
