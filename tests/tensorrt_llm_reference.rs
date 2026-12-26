use crustmark::{
    BuildError, ConfigError, ConfigParameter, Profile, SchemeId, TensorRtLlmAlgorithm,
    TensorRtLlmDeduplication, TensorRtLlmPrf, TensorRtLlmProfile, TensorRtLlmRelease,
    TensorRtLlmSchemeId, WatermarkDetector, resolve,
};
use serde_json::{Value, from_value};

const SINGLE: &str = include_str!("fixtures/tokens/tensorrt_llm/1.4.0rc7/gumbel.json");
const DUAL: &str = include_str!("fixtures/tokens/tensorrt_llm/1.4.0rc7/gumbel_dual_key.json");

fn profile(algorithm: &str, input: &Value) -> TensorRtLlmProfile {
    profile_with_key(algorithm, input, input["key"].as_u64().unwrap())
}

fn profile_with_key(algorithm: &str, input: &Value, key: u64) -> TensorRtLlmProfile {
    let prf = input["prf"].as_str().unwrap().parse().unwrap();
    let context_width = from_value(input["context_width"].clone()).unwrap();
    let deduplicate_contexts = input["deduplicate_contexts"]
        .as_str()
        .unwrap()
        .parse()
        .unwrap();
    let deduplicate_contexts_max_history =
        from_value(input["deduplicate_contexts_max_history"].clone()).unwrap();
    let algorithm = match algorithm {
        "gumbel" => TensorRtLlmAlgorithm::Gumbel {
            prf,
            key,
            context_width,
            deduplicate_contexts,
            deduplicate_contexts_max_history,
        },
        "gumbel_dual_key" => TensorRtLlmAlgorithm::GumbelDualKey {
            prf,
            key,
            context_width,
            deduplicate_contexts,
            deduplicate_contexts_max_history,
        },
        _ => panic!("unexpected algorithm: {algorithm}"),
    };
    TensorRtLlmProfile {
        release: TensorRtLlmRelease::V1_4_0Rc7,
        algorithm,
        threshold: input["p_value_threshold"].as_f64().unwrap(),
    }
}

fn check_fixture(json: &str, name: &str, scheme: TensorRtLlmSchemeId, count: usize) {
    let data: Value = serde_json::from_str(json).unwrap();
    assert_eq!(data["engine"], "tensorrt_llm");
    assert_eq!(data["algorithm"], name);
    let release = data["version"]
        .as_str()
        .unwrap()
        .parse::<TensorRtLlmRelease>()
        .unwrap();
    assert_eq!(release, TensorRtLlmRelease::V1_4_0Rc7);
    assert_eq!(release.to_string(), data["version"]);
    let cases = data["references"].as_array().unwrap();
    assert_eq!(cases.len(), count);
    for case in cases {
        let input = &case["in"];
        let expected = &case["out"];
        let label = format!("{name}/{}", case["name"]);
        let settings = profile(name, input);
        assert_eq!(settings.algorithm.to_string(), name);
        let profile = Profile::TensorRtLlm(settings);
        assert_eq!(profile.commit(), data["commit"]);
        assert_eq!(resolve(&profile), Ok(SchemeId::TensorRtLlm(scheme)));
        let detector = WatermarkDetector::from_profile(&profile).unwrap();
        let ids: Vec<u32> = from_value(input["token_ids"].clone()).unwrap();
        let prompt: Option<Vec<u32>> = from_value(input["prompt_token_ids"].clone()).unwrap();
        let result = match prompt {
            None => detector.detect(&ids),
            Some(prompt) => detector.detect_with_prompt(&ids, &prompt),
        };
        check_result(result, expected, ids.len(), &label);
    }
}

fn check_result(result: crustmark::Detection, expected: &Value, length: usize, label: &str) {
    assert_eq!(length, expected["num_tokens"], "{label}");
    assert_eq!(result.num_scored_tokens, expected["num_scored"], "{label}");
    assert_eq!(result.is_watermarked, expected["is_watermarked"], "{label}");
    for (field, actual) in [("score", result.score), ("p_value", result.p_value)] {
        let reference = expected[field].as_f64().unwrap();
        assert!(
            (actual - reference).abs() <= 1e-12 * reference.abs(),
            "{label} {field}: expected {reference}, got {actual}"
        );
    }
}

#[test]
fn gumbel_matches_tensorrt_llm() {
    check_fixture(SINGLE, "gumbel", TensorRtLlmSchemeId::GumbelPhiloxV1, 22);
}

#[test]
fn gumbel_dual_key_matches_tensorrt_llm() {
    check_fixture(
        DUAL,
        "gumbel_dual_key",
        TensorRtLlmSchemeId::GumbelDualKeyPhiloxV1,
        32,
    );
}

#[test]
fn threshold_is_exclusive_and_debug_redacts_both_variants() {
    for json in [SINGLE, DUAL] {
        let fixture: Value = serde_json::from_str(json).unwrap();
        let input = &fixture["references"][0]["in"];
        let settings = profile(fixture["algorithm"].as_str().unwrap(), input);
        let ids = [7, 11, 13, 7, 11, 17];
        for debug in [
            format!("{:?}", settings.algorithm),
            format!("{:#?}", settings.algorithm),
        ] {
            assert!(debug.contains("[REDACTED]"));
            assert!(!debug.contains("42"));
        }
        let detect = |threshold| {
            let profile = Profile::TensorRtLlm(TensorRtLlmProfile {
                threshold,
                ..settings.clone()
            });
            WatermarkDetector::from_profile(&profile)
                .unwrap()
                .detect(&ids)
        };
        let p = detect(0.01).p_value;
        assert!(!detect(p).is_watermarked);
        assert!(detect(p.next_up()).is_watermarked);
    }
}

#[test]
fn invalid_history_fails_during_construction() {
    let profile = Profile::TensorRtLlm(TensorRtLlmProfile {
        release: TensorRtLlmRelease::V1_4_0Rc7,
        algorithm: TensorRtLlmAlgorithm::GumbelDualKey {
            prf: TensorRtLlmPrf::Philox,
            key: 42,
            context_width: 2,
            deduplicate_contexts: TensorRtLlmDeduplication::All,
            deduplicate_contexts_max_history: Some(0),
        },
        threshold: 0.01,
    });
    assert!(matches!(
        WatermarkDetector::from_profile(&profile),
        Err(BuildError::Config(ConfigError::Zero {
            parameter: ConfigParameter::DeduplicateContextsMaxHistory
        }))
    ));
}

#[cfg(feature = "text")]
#[test]
fn text_preserves_missing_empty_and_nonempty_prompts() {
    for json in [SINGLE, DUAL] {
        let fixture: Value = serde_json::from_str(json).unwrap();
        let settings = profile(
            fixture["algorithm"].as_str().unwrap(),
            &fixture["references"][0]["in"],
        );
        let profile = Profile::TensorRtLlm(settings);
        let tokenizer = tokenizers::from_str(include_str!("data/minimal_tokenizer.json")).unwrap();
        let text = crustmark::TextDetector::from_profile(&profile, tokenizer).unwrap();
        let tokens = WatermarkDetector::from_profile(&profile).unwrap();
        for (result, expected, count) in [
            (
                text.detect_text("hello world").unwrap(),
                tokens.detect(&[7, 11]),
                0,
            ),
            (
                text.detect_text_with_prompt("hello world", "").unwrap(),
                tokens.detect_with_prompt(&[7, 11], &[]),
                2,
            ),
            (
                text.detect_text_with_prompt("hello world", "world")
                    .unwrap(),
                tokens.detect_with_prompt(&[7, 11], &[11]),
                2,
            ),
        ] {
            assert_eq!(result.num_scored_tokens, count);
            assert_eq!(result.score, expected.score);
            assert_eq!(result.p_value, expected.p_value);
            assert_eq!(result.is_watermarked, expected.is_watermarked);
        }
    }
}
