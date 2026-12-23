//! Startup-configurable relative filesystem paths for `lce`.
//!
//! All defaults are relative (no machine-specific absolute paths or
//! `CARGO_MANIFEST_DIR` baking). Users can override them at startup via
//! environment variables or programmatically with [`set_lce_paths`]:
//!
//! - `OPTD_LCE_SAMPLE_DIRS`: path-list (`:` on Unix, `;` on Windows) of CSV sample directories.
//! - `OPTD_LCE_JOIN_SAMPLE_DIRS`: path-list of correlated join sample directories.
//! - `OPTD_LCE_TRAIN_DIR`: default training query-JSON directory.
//! - `OPTD_LCE_VAL_DIR`: default validation query-JSON directory.
//! - `OPTD_LCE_MODEL_PATH`: optional startup checkpoint path.

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::{OnceLock, RwLock};

// TODO: these default candidate paths exist for offline QueryRep/JOB/TPC-H demos and tests.
// Move them behind a benchmark/demo feature or require explicit env/config overrides once all
// offline loaders use self-describing checkpoints.

/// Default relative candidate directories for table CSV samples.
pub const DEFAULT_SAMPLE_DIRS: &[&str] = &[
    "data/tpch",
    "../data/tpch",
    "../../data/tpch",
    "data/imdb_uniform_1k",
    "../data/imdb_uniform_1k",
    "../../data/imdb_uniform_1k",
    "data/imdb",
    "../data/imdb",
    "../../data/imdb",
];

/// Default relative candidate directories for correlated join CSV samples.
pub const DEFAULT_JOIN_SAMPLE_DIRS: &[&str] = &[
    "data/imdb_correlated",
    "../data/imdb_correlated",
    "../../data/imdb_correlated",
];

/// Default relative candidate directories for training query-rep JSON files.
pub const DEFAULT_TRAIN_DIR_CANDIDATES: &[&str] = &[
    "queries_json/joblight_train",
    "../queries_json/joblight_train",
    "../../queries_json/joblight_train",
];

/// Default relative candidate directories for validation query-rep JSON files.
pub const DEFAULT_VAL_DIR_CANDIDATES: &[&str] = &[
    "queries_json/job",
    "../queries_json/job",
    "../../queries_json/job",
];

/// Return the first candidate path that exists on disk, or the first candidate
/// as a relative fallback if none exist.
pub fn resolve_relative_path(candidates: &[&str]) -> PathBuf {
    for &cand in candidates {
        let p = Path::new(cand);
        if p.exists() {
            return p.to_path_buf();
        }
    }
    candidates.first().map(PathBuf::from).unwrap_or_default()
}

/// Startup-configurable paths used by `lce` and `optd-core`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LcePaths {
    pub sample_dirs: Vec<PathBuf>,
    pub join_sample_dirs: Vec<PathBuf>,
    pub train_dir: PathBuf,
    pub val_dir: PathBuf,
    pub model_path: Option<PathBuf>,
}

impl Default for LcePaths {
    fn default() -> Self {
        Self::from_env()
    }
}

impl LcePaths {
    /// Build path configuration from process environment variables with relative defaults.
    pub fn from_env() -> Self {
        Self::from_lookup(|name| std::env::var_os(name))
    }

    /// Build path configuration from an arbitrary lookup closure (useful for testing
    /// without mutating process-global environment variables).
    pub fn from_lookup<F>(lookup: F) -> Self
    where
        F: Fn(&str) -> Option<OsString>,
    {
        let parse_path_list = |var: &str, defaults: &[&str]| -> Vec<PathBuf> {
            if let Some(raw) = lookup(var)
                && !raw.is_empty()
            {
                let parsed: Vec<PathBuf> = std::env::split_paths(&raw)
                    .filter(|p| !p.as_os_str().is_empty())
                    .collect();
                if !parsed.is_empty() {
                    return parsed;
                }
            }
            defaults.iter().map(PathBuf::from).collect()
        };

        let parse_single_path = |var: &str, defaults: &[&str]| -> PathBuf {
            if let Some(raw) = lookup(var)
                && !raw.is_empty()
            {
                return PathBuf::from(raw);
            }
            resolve_relative_path(defaults)
        };

        let model_path = lookup("OPTD_LCE_MODEL_PATH")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from);

        Self {
            sample_dirs: parse_path_list("OPTD_LCE_SAMPLE_DIRS", DEFAULT_SAMPLE_DIRS),
            join_sample_dirs: parse_path_list(
                "OPTD_LCE_JOIN_SAMPLE_DIRS",
                DEFAULT_JOIN_SAMPLE_DIRS,
            ),
            train_dir: parse_single_path("OPTD_LCE_TRAIN_DIR", DEFAULT_TRAIN_DIR_CANDIDATES),
            val_dir: parse_single_path("OPTD_LCE_VAL_DIR", DEFAULT_VAL_DIR_CANDIDATES),
            model_path,
        }
    }
}

static LCE_PATHS: OnceLock<RwLock<LcePaths>> = OnceLock::new();

fn paths_store() -> &'static RwLock<LcePaths> {
    LCE_PATHS.get_or_init(|| RwLock::new(LcePaths::from_env()))
}

/// Returns a snapshot of the active startup [`LcePaths`].
pub fn lce_paths() -> LcePaths {
    paths_store()
        .read()
        .expect("LCE_PATHS lock poisoned")
        .clone()
}

/// Replaces the process-wide [`LcePaths`] configuration.
pub fn set_lce_paths(paths: LcePaths) {
    *paths_store().write().expect("LCE_PATHS lock poisoned") = paths;
}

/// Re-reads all `OPTD_LCE_*` path environment variables into the global store.
pub fn reload_lce_paths_from_env() -> LcePaths {
    let refreshed = LcePaths::from_env();
    set_lce_paths(refreshed.clone());
    refreshed
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn defaults_are_relative_and_have_no_machine_specific_paths() {
        let paths = LcePaths::from_lookup(|_| None);
        assert!(!paths.sample_dirs.is_empty());
        assert!(!paths.join_sample_dirs.is_empty());
        for p in paths
            .sample_dirs
            .iter()
            .chain(paths.join_sample_dirs.iter())
        {
            assert!(!p.is_absolute(), "expected relative path, got {p:?}");
            assert!(
                !p.to_string_lossy().contains("/home/wsluis"),
                "unexpected machine-specific path {p:?}"
            );
        }
        assert!(!paths.train_dir.is_absolute());
        assert!(!paths.val_dir.is_absolute());
        assert!(paths.model_path.is_none());
    }

    #[test]
    fn from_lookup_parses_overrides_and_ignores_unset_model() {
        let sample_list = std::env::join_paths(["custom/a", "custom/b"]).unwrap();
        let join_list = std::env::join_paths(["custom/joins"]).unwrap();
        let mut vars: HashMap<&str, OsString> = HashMap::new();
        vars.insert("OPTD_LCE_SAMPLE_DIRS", sample_list);
        vars.insert("OPTD_LCE_JOIN_SAMPLE_DIRS", join_list);
        vars.insert("OPTD_LCE_TRAIN_DIR", OsString::from("custom/train"));
        vars.insert("OPTD_LCE_VAL_DIR", OsString::from("custom/val"));
        vars.insert("OPTD_LCE_MODEL_PATH", OsString::from("custom/model.json"));

        let paths = LcePaths::from_lookup(|k| vars.get(k).cloned());
        assert_eq!(
            paths.sample_dirs,
            vec![PathBuf::from("custom/a"), PathBuf::from("custom/b")]
        );
        assert_eq!(paths.join_sample_dirs, vec![PathBuf::from("custom/joins")]);
        assert_eq!(paths.train_dir, PathBuf::from("custom/train"));
        assert_eq!(paths.val_dir, PathBuf::from("custom/val"));
        assert_eq!(paths.model_path, Some(PathBuf::from("custom/model.json")));

        vars.remove("OPTD_LCE_MODEL_PATH");
        let unset = LcePaths::from_lookup(|k| vars.get(k).cloned());
        assert_eq!(unset.model_path, None);
    }
}
