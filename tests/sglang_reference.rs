use crustmark::{
    Profile, SglangAlgorithm, SglangPrf, SglangProfile, SglangRelease, WatermarkDetector,
};
use serde_json::Value;
use std::path::Path;

// SGLang reports a p-value. The decision threshold belongs to the crustmark profile.
const THRESHOLD: f64 = 0.01;

fn assert_relative(actual: f64, expected: f64, tolerance: f64, label: &str) {
    assert!(
        (actual - expected).abs() <= expected.abs() * tolerance,
        "{label}: expected {expected}, got {actual}"
    );
}

#[test]
fn gumbel_matches_sglang_detect_tokens() {
    for release in [
        SglangRelease::V0_5_22,
        SglangRelease::V0_5_23,
        SglangRelease::V1_0_0,
        SglangRelease::V1_0_1,
    ] {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join(format!("tests/fixtures/sglang/{release}/gumbel.json"));
        let fixture: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        assert_eq!(fixture["engine"], "sglang");
        assert_eq!(fixture["version"], release.to_string());
        assert_eq!(fixture["commit"], release.commit());
        assert_eq!(fixture["algorithm"], "gumbel");
        let references = fixture["references"].as_array().unwrap();
        assert_eq!(references.len(), 16);
        for reference in references {
            check_case(release, reference);
        }
    }
}

fn check_case(release: SglangRelease, reference: &Value) {
    let name = reference["name"].as_str().unwrap();
    let case = format!("SGLang {release} {name}");
    let input = &reference["in"];
    let key = input["key"].as_str().unwrap().trim_start_matches("0x");
    let detector = WatermarkDetector::from_profile(&Profile::Sglang(SglangProfile {
        release,
        algorithm: SglangAlgorithm::Gumbel,
        prf: SglangPrf::MurmurHash3,
        key: u64::from_str_radix(key, 16).unwrap(),
        context_window: serde_json::from_value(input["context_window"].clone()).unwrap(),
        max_contexts: serde_json::from_value(input["max_contexts"].clone()).unwrap(),
        threshold: THRESHOLD,
    }))
    .unwrap();
    let tokens: Vec<u32> = serde_json::from_value(input["token_ids"].clone()).unwrap();
    let prompt: Vec<u32> = serde_json::from_value(input["prompt_token_ids"].clone()).unwrap();
    let result = if prompt.is_empty() {
        detector.detect(&tokens)
    } else {
        detector.detect_with_prompt(&tokens, &prompt)
    };
    let expected = &reference["out"]["combined"];
    assert_eq!(expected["num_contexts"], result.num_scored_tokens, "{case}");
    assert_relative(
        result.score,
        expected["score"].as_f64().unwrap(),
        1e-12,
        &format!("{case} score"),
    );
    let p = expected["p_value"].as_f64().unwrap();
    // At 4096 contexts the integer gamma recurrence and SGLang's lgamma
    // calculation differ by about 4.7e-12 relative to the reference.
    let tolerance = if name == "default_limit" {
        1e-11
    } else {
        1e-12
    };
    assert_relative(result.p_value, p, tolerance, &format!("{case} p-value"));
    assert_eq!(result.is_watermarked, p <= THRESHOLD, "{case}");
}

#[test]
fn prompt_alone_does_not_contribute_scores() {
    let detector = WatermarkDetector::from_profile(&Profile::Sglang(SglangProfile {
        release: SglangRelease::V1_0_1,
        algorithm: SglangAlgorithm::Gumbel,
        prf: SglangPrf::MurmurHash3,
        key: 42,
        context_window: 2,
        max_contexts: 4096,
        threshold: THRESHOLD,
    }))
    .unwrap();

    let result = detector.detect_with_prompt(&[], &[1, 2, 3]);
    assert_eq!(result.num_scored_tokens, 0);
    assert_eq!(result.score, 0.0);
    assert_eq!(result.p_value, 1.0);
    assert!(!result.is_watermarked);
}
