//! Expand compact sequences used by the long token references.
use serde_json::Value;

pub fn token_ids(input: &Value, label: &str) -> Vec<u32> {
    match (input.get("token_ids"), input.get("token_ids_range_end")) {
        (Some(ids), None) => serde_json::from_value(ids.clone()).unwrap(),
        (None, Some(end)) => {
            let end: u32 = serde_json::from_value(end.clone()).unwrap();
            (0..end).collect()
        }
        _ => panic!("Expected exactly one token sequence in {label}"),
    }
}
