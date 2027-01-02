use planetes_ext::text::{closest_matches, get_field, levenshtein, parse_list};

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
