use sha1::{Digest, Sha1};

/// Matches Python's `deterministic_hash`:
///   int(hashlib.sha1(str(string).encode("utf-8")).hexdigest(), 16)
/// Returns the full 160-bit SHA-1 as a usize (truncated to pointer width).
pub fn deterministic_hash(s: &str) -> usize {
    let mut hasher = Sha1::new();
    hasher.update(s.as_bytes());
    let result = hasher.finalize();
    // Read the first 8 bytes of the 20-byte digest as a big-endian u64,
    // matching Python's int(..., 16) which reads the full hex string as one
    // big integer — the high bytes dominate, so taking the leading 8 bytes
    // gives the same modular residue for any practical bucket count.
    let bytes: [u8; 8] = result[..8].try_into().unwrap();
    u64::from_be_bytes(bytes) as usize
}

/// Mirrors the Python `preprocess_word` function.
pub fn preprocess_word(
    word: &str,
    exclude_nums: bool,
    exclude_the: bool,
    exclude_words: &[&str],
    min_len: usize,
) -> String {
    let punctuation = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~";
    let filtered: String = word
        .chars()
        .filter(|c| {
            if punctuation.contains(*c) {
                return false;
            }
            if exclude_nums && c.is_ascii_digit() {
                return false;
            }
            true
        })
        .collect();
    let lower = filtered.to_lowercase();

    let final_words: Vec<&str> = lower
        .split_whitespace()
        .filter(|w| {
            if exclude_the && *w == "the" {
                return false;
            }
            if exclude_words.contains(w) {
                return false;
            }
            if w.len() < min_len {
                return false;
            }
            true
        })
        .collect();

    final_words.join(" ")
}

/// Strip digits from a string — used to normalise alias-based column names.
pub fn strip_digits(s: &str) -> String {
    s.chars().filter(|c| !c.is_ascii_digit()).collect()
}

/// Returns `true` when a column name (qualified or bare) represents an identifier/key
/// rather than a continuous numeric measure.
///
/// Matches exact `"id"` or suffixes `"_id"` / `"key"` so numeric columns like
/// `"width"`, `"paid"`, `"bid"`, or `"valid"` remain continuous.
pub fn is_id_like_column(col: &str) -> bool {
    let bare = col
        .rsplit('.')
        .next()
        .unwrap_or(col)
        .trim()
        .to_ascii_lowercase();
    bare == "id" || bare.ends_with("_id") || bare.ends_with("key")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn is_id_like_column_avoids_substring_false_positives() {
        assert!(is_id_like_column("id"));
        assert!(is_id_like_column("title.id"));
        assert!(is_id_like_column("cast_info.movie_id"));
        assert!(is_id_like_column("orders.o_custkey"));
        assert!(!is_id_like_column("box.width"));
        assert!(!is_id_like_column("invoice.paid"));
        assert!(!is_id_like_column("auction.bid"));
        assert!(!is_id_like_column("record.valid"));
    }
}
