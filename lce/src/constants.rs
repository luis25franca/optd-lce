pub const NEW_JOIN_TABLE_TEMPLATE: &str = "{TABLE}_{JOINKEY}_{SS}{NUM}";
pub const TIMEOUT_CARD: u64 = 150_001_000_000;

pub fn format_join_table_key(table: &str, joinkey: &str, ss: &str, num: usize) -> String {
    format!("{}_{}_{}{}", table, joinkey, ss, num)
}

pub use crate::benchmarks::{
    build_join_map_ergast, build_join_map_imdb, build_join_map_stats, build_join_map_synth,
    build_join_map_tpch,
};
