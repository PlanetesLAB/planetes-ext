//! Text parsing and fixed-width field helpers.

/// Parses a comma-separated list, trimming brackets, quotes, and whitespace.
///
/// Handles both plain lists such as `"[H2, CO, H2O]"` and NumPy-style entries
/// such as `"np.str_('H2')"`. Empty items are dropped.
///
/// # Examples
/// ```
/// use planetes_ext::text::parse_list;
///
/// assert_eq!(parse_list("[H2, CO, H2O]"), ["H2", "CO", "H2O"]);
/// assert_eq!(parse_list("['H2', 'CO']"), ["H2", "CO"]);
/// assert_eq!(parse_list("np.str_('H2')"), ["H2"]);
/// assert!(parse_list("[]").is_empty());
/// ```
#[must_use]
#[inline]
pub fn parse_list(s: &str) -> Vec<String> {
    let s = s.trim();
    let s = s.trim_matches(&['[', ']'][..]);

    if s.is_empty() {
        return Vec::new();
    }

    s.split(',')
        .map(|item| {
            let item = item.trim();
            if let Some(start) = item.find("np.str_(") {
                // Handle new-style single-element lists.
                let inner = &item[start + 8..];
                inner.trim_matches(&['(', ')', '\'', '"'][..]).to_string()
            } else {
                // Old-style lists.
                item.trim_matches(&['\'', '"'][..]).to_string()
            }
        })
        .filter(|item| !item.is_empty())
        .collect()
}

/// Returns the trimmed slice of `line` between `start` and `end`.
///
/// `end` is clamped to the line length. Returns `None` when the range is
/// empty, out of bounds, not aligned with UTF-8 character boundaries, or
/// contains only whitespace.
///
/// # Examples
/// ```
/// use planetes_ext::text::get_field;
///
/// let line = "H2   1.0e-4";
/// assert_eq!(get_field(line, 0, 2), Some("H2"));
/// assert_eq!(get_field(line, 5, 11), Some("1.0e-4"));
/// assert_eq!(get_field(line, 5, 100), Some("1.0e-4"));
/// assert_eq!(get_field(line, 2, 5), None);
/// ```
#[must_use]
#[inline]
pub fn get_field(line: &str, start: usize, end: usize) -> Option<&str> {
    if start >= line.len() {
        return None;
    }

    let end = end.min(line.len());
    let slice = line.get(start..end)?;
    let trimmed = slice.trim();

    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed)
    }
}

/// Computes the Levenshtein edit distance between `left` and `right` in
/// Unicode scalar values (`char`).
///
/// # Examples
/// ```
/// use planetes_ext::text::levenshtein;
///
/// assert_eq!(levenshtein("kitten", "sitting"), 3);
/// assert_eq!(levenshtein("co", "13co"), 2);
/// assert_eq!(levenshtein("h2o", "h2o"), 0);
/// ```
#[must_use]
pub fn levenshtein(left: &str, right: &str) -> usize {
    let right_chars: Vec<char> = right.chars().collect();
    let m = right_chars.len();
    let mut prev: Vec<usize> = (0..=m).collect();
    let mut curr = vec![0; m + 1];

    for (i, lc) in left.chars().enumerate() {
        curr[0] = i + 1;
        for (j, &rc) in right_chars.iter().enumerate() {
            let cost = usize::from(lc != rc);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        prev.copy_from_slice(&curr);
    }
    prev[m]
}

/// Returns up to `limit` deduplicated candidates closest to `query`
/// (case-insensitive), ranked by Levenshtein distance and then
/// lexicographically.
///
/// Candidates are retained when their edit distance is at most
/// $\max(\lfloor |q| / 2 \rfloor, 2)$ or when they contain `query` as a
/// case-insensitive substring.
///
/// # Examples
/// ```
/// use planetes_ext::text::closest_matches;
///
/// let candidates = ["co", "13co", "c18o", "cs", "hcn"];
/// assert_eq!(closest_matches("coo", candidates, 3), ["co", "c18o", "cs"]);
/// assert!(closest_matches("zzzzzzzz", candidates, 3).is_empty());
/// ```
#[must_use]
pub fn closest_matches<'a>(
    query: &str,
    candidates: impl IntoIterator<Item = &'a str>,
    limit: usize,
) -> Vec<&'a str> {
    if query.is_empty() || limit == 0 {
        return Vec::new();
    }
    let query_lower = query.to_lowercase();
    let max_distance = (query_lower.chars().count() / 2).max(2);

    let mut scored: Vec<(usize, &str)> = candidates
        .into_iter()
        .filter_map(|candidate| {
            let cand_lower = candidate.to_lowercase();
            let dist = levenshtein(&query_lower, &cand_lower);
            (dist <= max_distance || cand_lower.contains(&query_lower)).then_some((dist, candidate))
        })
        .collect();

    scored.sort_by(|(dist_a, name_a), (dist_b, name_b)| {
        dist_a.cmp(dist_b).then_with(|| name_a.cmp(name_b))
    });
    scored.dedup_by(|(_, a), (_, b)| a == b);
    scored
        .into_iter()
        .take(limit)
        .map(|(_, name)| name)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{closest_matches, get_field, levenshtein, parse_list};

    #[test]
    fn test_parse_list_plain() {
        assert_eq!(parse_list("[H2, CO, H2O]"), ["H2", "CO", "H2O"]);
    }

    #[test]
    fn test_parse_list_quoted() {
        assert_eq!(parse_list("['H2', \"CO\", 'H2O']"), ["H2", "CO", "H2O"]);
    }

    #[test]
    fn test_parse_list_numpy_style() {
        assert_eq!(parse_list("np.str_('H2')"), ["H2"]);
        assert_eq!(parse_list("[np.str_('H2'), np.str_(\"CO\")]"), ["H2", "CO"]);
    }

    #[test]
    fn test_parse_list_trims_whitespace_and_empty_items() {
        assert_eq!(parse_list("  [ H2 , , CO ]  "), ["H2", "CO"]);
    }

    #[test]
    fn test_parse_list_empty() {
        assert_eq!(parse_list(""), Vec::<String>::new());
        assert_eq!(parse_list("[]"), Vec::<String>::new());
        assert_eq!(parse_list("[ ]"), Vec::<String>::new());
    }

    #[test]
    fn test_get_field_basic() {
        let line = "H2   1.0e-4";
        assert_eq!(get_field(line, 0, 2), Some("H2"));
        assert_eq!(get_field(line, 5, 11), Some("1.0e-4"));
    }

    #[test]
    fn test_get_field_clamps_end() {
        let line = "H2   1.0e-4";
        assert_eq!(get_field(line, 5, 100), Some("1.0e-4"));
    }

    #[test]
    fn test_get_field_out_of_bounds() {
        let line = "H2   1.0e-4";
        assert_eq!(get_field(line, line.len(), line.len() + 1), None);
        assert_eq!(get_field(line, 5, 4), None);
    }

    #[test]
    fn test_get_field_whitespace_only() {
        let line = "H2   1.0e-4";
        assert_eq!(get_field(line, 2, 5), None);
    }

    #[test]
    fn test_get_field_utf8_boundaries() {
        let line = "αβγ";
        assert_eq!(get_field(line, 0, 2), Some("α"));
        assert_eq!(get_field(line, 2, 4), Some("β"));
        // Splitting a multi-byte character returns None instead of panicking.
        assert_eq!(get_field(line, 1, 3), None);
    }

    #[test]
    fn test_levenshtein() {
        assert_eq!(levenshtein("", ""), 0);
        assert_eq!(levenshtein("abc", ""), 3);
        assert_eq!(levenshtein("", "abc"), 3);
        assert_eq!(levenshtein("kitten", "sitting"), 3);
        assert_eq!(levenshtein("αβγ", "αδγ"), 1);
    }

    #[test]
    fn test_closest_matches() {
        let candidates = ["co", "13co", "c18o", "cs", "hco+", "so2@highT", "hcn", "co"];
        assert_eq!(
            closest_matches("coo", candidates, 3),
            vec!["co", "c18o", "cs"]
        );
        assert_eq!(
            closest_matches("SO2@hight", candidates, 2),
            vec!["so2@highT"]
        );
        assert_eq!(
            closest_matches("zzzzzzzz", ["nh3", "h2o", "ch3oh"], 3),
            [] as [&str; 0]
        );
        assert_eq!(closest_matches("", candidates, 3), [] as [&str; 0]);
        assert_eq!(closest_matches("co", candidates, 0), [] as [&str; 0]);
    }
}
