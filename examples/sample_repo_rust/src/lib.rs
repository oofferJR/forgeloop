/// Return the leading integer of a comma-separated string, or `None` if there isn't one.
///
/// BUG: returns `Some(0)` for empty input instead of `None`.
pub fn parse(input: &str) -> Option<i64> {
    let first = input.split(',').next().unwrap_or("");
    Some(first.parse::<i64>().unwrap_or(0))
}
