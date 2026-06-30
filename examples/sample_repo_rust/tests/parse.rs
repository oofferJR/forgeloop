use sample_repo_rust::parse;

#[test]
fn parses_leading_int() {
    assert_eq!(parse("42,foo"), Some(42));
}

#[test]
fn empty_is_none() {
    assert_eq!(parse(""), None);
}
