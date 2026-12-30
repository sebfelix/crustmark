#[path = "common/assertions.rs"]
mod assertions;
#[path = "common/token_ids.rs"]
mod token_ids;
use assertions::assert_relative;

use crustmark::{
    BuildError, ConfigError, ConfigParameter, Engine, Profile, ResolveError, SchemeId,
    TensorRtLlmAlgorithm, TensorRtLlmDeduplication, TensorRtLlmPrf, TensorRtLlmProfile,
    TensorRtLlmRelease, TensorRtLlmSchemeId, WatermarkDetector, resolve,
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
        release: TensorRtLlmRelease::V1_4_0_RC7,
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
    assert_eq!(release, TensorRtLlmRelease::V1_4_0_RC7);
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
        assert_eq!(profile.commit(), Some(data["commit"].as_str().unwrap()));
        assert_eq!(resolve(&profile), Ok(SchemeId::TensorRtLlm(scheme)));
        let detector = WatermarkDetector::from_profile(&profile).unwrap();
        let ids = token_ids::token_ids(input, &label);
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
        assert_relative(actual, reference, 1e-12, &format!("{label} {field}"));
    }
}

#[test]
fn gumbel_matches_tensorrt_llm() {
    check_fixture(SINGLE, "gumbel", TensorRtLlmSchemeId::GumbelPhiloxV1, 25);
}

#[test]
fn gumbel_dual_key_matches_tensorrt_llm() {
    check_fixture(
        DUAL,
        "gumbel_dual_key",
        TensorRtLlmSchemeId::GumbelDualKeyPhiloxV1,
        35,
    );
}

#[test]
fn only_the_verified_candidate_is_supported() {
    let fixture: Value = serde_json::from_str(SINGLE).unwrap();
    for version in ["1.4.0rc6", "1.4.0rc8", "1.4.0", "1.4.1"] {
        let mut settings = profile("gumbel", &fixture["references"][0]["in"]);
        settings.release = TensorRtLlmRelease::parse(version).unwrap();
        let expected = ResolveError::UnsupportedRelease {
            engine: Engine::TensorRtLlm,
            version: settings.release.version,
        };
        let profile = Profile::TensorRtLlm(settings);
        assert_eq!(profile.commit(), None);
        assert_eq!(resolve(&profile).unwrap_err(), expected, "{version}");
        assert_eq!(
            WatermarkDetector::from_profile(&profile).err(),
            Some(BuildError::Resolve(expected)),
            "{version}"
        );
    }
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
fn both_schemes_validate_context_before_threshold() {
    for json in [SINGLE, DUAL] {
        let fixture: Value = serde_json::from_str(json).unwrap();
        let algorithm = fixture["algorithm"].as_str().unwrap();
        let mut input = fixture["references"][0]["in"].clone();
        input["p_value_threshold"] = 0.0.into();
        for width in [0, 65] {
            input["context_width"] = width.into();
            let settings = Profile::TensorRtLlm(profile(algorithm, &input));
            assert_eq!(
                WatermarkDetector::from_profile(&settings).err(),
                Some(BuildError::Config(ConfigError::OutOfRange {
                    parameter: ConfigParameter::ContextWidth,
                    min: 1,
                    max: 64,
                })),
                "{algorithm}, width={width}"
            );
        }
        input["context_width"] = 2.into();
        let settings = Profile::TensorRtLlm(profile(algorithm, &input));
        assert_eq!(
            WatermarkDetector::from_profile(&settings).err(),
            Some(BuildError::Config(ConfigError::InvalidOpenProbability {
                parameter: ConfigParameter::Threshold,
            })),
            "{algorithm}"
        );
    }
}

#[test]
fn invalid_history_fails_during_construction() {
    let profile = Profile::TensorRtLlm(TensorRtLlmProfile {
        release: TensorRtLlmRelease::V1_4_0_RC7,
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

mod generated_text {
    use super::*;

    const MODEL: &str = "Qwen/Qwen3-0.6B";
    const REVISION: &str = "c1899de289a04d12100db370d81485cdf75e47ca";
    const FIXTURES: [(&str, &str); 2] = [
        (
            "gumbel_dual_key",
            include_str!(
                "fixtures/text/tensorrt_llm/1.4.0rc7/gumbel_dual_key_qwen3_0_6b_generated.json"
            ),
        ),
        (
            "gumbel",
            include_str!("fixtures/text/tensorrt_llm/1.4.0rc7/gumbel_qwen3_0_6b_generated.json"),
        ),
    ];

    #[test]
    fn qwen_tokens_match_nvidia_for_correct_wrong_and_unmarked_cases() {
        for (algorithm, json) in FIXTURES {
            let data: Value = serde_json::from_str(json).unwrap();
            let release = TensorRtLlmRelease::V1_4_0_RC7;
            assert_eq!(data["engine"], "tensorrt_llm");
            assert_eq!(data["version"], release.to_string());
            assert_eq!(data["commit"], release.commit().unwrap());
            assert_eq!(data["algorithm"], algorithm);
            assert_eq!(data["tokenizer"]["repo_id"], MODEL);
            assert_eq!(data["tokenizer"]["commit"], REVISION);
            let cases = data["references"].as_array().unwrap();
            assert_eq!(cases.len(), 2);
            for (name, marked) in [
                ("generated_watermarked_essay", true),
                ("generated_unmarked_essay", false),
            ] {
                let case = cases.iter().find(|c| c["name"] == name).unwrap();
                let input = &case["in"];
                let meta = &case["generation"];
                assert_eq!(meta["model_repo_id"], MODEL);
                assert_eq!(meta["model_commit"], REVISION);
                assert_eq!(meta["watermarking"], marked);
                assert_eq!(input["p_value_threshold"], 0.01);
                let mut ids: Vec<u32> = from_value(input["token_ids"].clone()).unwrap();
                let prompt: Vec<u32> = from_value(input["prompt_token_ids"].clone()).unwrap();
                assert!(!prompt.is_empty());
                let label = format!("{algorithm}/{name}");
                let detector = WatermarkDetector::from_profile(&Profile::TensorRtLlm(profile(
                    algorithm, input,
                )))
                .unwrap();
                assert_eq!(case["out"]["is_watermarked"], marked);
                check_result(
                    detector.detect_with_prompt(&ids, &prompt),
                    &case["out"],
                    ids.len(),
                    &label,
                );
                if marked {
                    let wrong = &case["alternate_detections"][0];
                    assert_ne!(input["key"], wrong["key"]);
                    let key = wrong["key"].as_u64().unwrap();
                    let wrong_detector = WatermarkDetector::from_profile(&Profile::TensorRtLlm(
                        profile_with_key(algorithm, input, key),
                    ))
                    .unwrap();
                    assert_eq!(wrong["out"]["is_watermarked"], false);
                    check_result(
                        wrong_detector.detect_with_prompt(&ids, &prompt),
                        &wrong["out"],
                        ids.len(),
                        &format!("{label}/wrong_key"),
                    );
                }
                let terminal: Vec<u32> = from_value(meta["terminal_token_ids"].clone()).unwrap();
                ids.extend(terminal);
                assert!(
                    (meta["min_tokens"].as_u64().unwrap()..=meta["max_tokens"].as_u64().unwrap())
                        .contains(&(ids.len() as u64))
                );
                assert_eq!(meta["output_token_count"], ids.len());
                let full = &meta["full_output_detection"];
                assert_eq!(full["is_watermarked"], marked);
                check_result(
                    detector.detect_with_prompt(&ids, &prompt),
                    full,
                    ids.len(),
                    &format!("{label}/full"),
                );
            }
        }
    }

    #[cfg(feature = "hub")]
    #[test]
    #[ignore = "downloads a pinned tokenizer from the Hugging Face Hub"]
    fn pinned_qwen_text_matches_tensorrt_llm() {
        let tokenizer = crustmark::TokenizerSpec {
            repo_id: MODEL.into(),
            commit: REVISION.into(),
        }
        .load()
        .unwrap();
        for (algorithm, json) in FIXTURES {
            let data: Value = serde_json::from_str(json).unwrap();
            for case in data["references"].as_array().unwrap() {
                let input = &case["in"];
                let text = input["text"].as_str().unwrap();
                let prompt = case["generation"]["rendered_prompt"].as_str().unwrap();
                let detector = crustmark::TextDetector::from_profile(
                    &Profile::TensorRtLlm(profile(algorithm, input)),
                    tokenizer.clone(),
                )
                .unwrap();
                let ids = detector.token_ids(text).unwrap();
                assert_eq!(serde_json::json!(ids), input["token_ids"]);
                assert_eq!(
                    serde_json::json!(detector.token_ids(prompt).unwrap()),
                    input["prompt_token_ids"]
                );
                check_result(
                    detector.detect_text_with_prompt(text, prompt).unwrap(),
                    &case["out"],
                    ids.len(),
                    algorithm,
                );
            }
        }
    }
}
