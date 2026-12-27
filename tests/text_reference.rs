use crustmark::{Profile, VllmAlgorithm, VllmPrf, VllmProfile, VllmRelease, WatermarkDetector};

#[cfg(feature = "text")]
use crustmark::{
    BuildError, ConfigError, ConfigParameter, SglangAlgorithm, SglangPrf, SglangProfile,
    SglangRelease, TextDetector,
};

#[cfg(feature = "hub")]
use crustmark::{TextBuildError, TokenizerSpec};

fn profile(key: u64, context_width: usize, threshold: f64) -> VllmProfile {
    VllmProfile {
        release: VllmRelease::V0_35_0,
        algorithm: VllmAlgorithm::Gumbel {
            prf: VllmPrf::Philox,
            key,
            context_width,
            deduplicate_contexts: true,
        },
        threshold,
    }
}

#[cfg(feature = "text")]
#[test]
fn text_detection_uses_content_tokens_without_added_special_tokens() {
    let tokenizer = tokenizers::from_str(include_str!("data/minimal_tokenizer.json")).unwrap();

    let detector =
        TextDetector::from_profile(&Profile::Vllm(profile(42, 2, 0.01)), tokenizer).unwrap();
    let result = detector.detect_text("hello world").unwrap();

    // vLLM 0.35.0 GumbelWatermarkDetector reference for token IDs [7, 11].
    assert_eq!(result.num_scored_tokens, 2);
    assert_eq_rel(result.score, 0.7821685146733814, 1e-12);
    assert_eq_rel(result.p_value, 0.8151870970268346, 1e-12);
    assert!(!result.is_watermarked);

    assert_eq!(detector.token_ids("hello world").unwrap(), [7, 11]);
}

#[cfg(feature = "text")]
fn assert_same_detection(actual: &crustmark::Detection, expected: &crustmark::Detection) {
    assert_eq!(actual.num_scored_tokens, expected.num_scored_tokens);
    assert_eq!(actual.score, expected.score);
    assert_eq!(actual.p_value, expected.p_value);
    assert_eq!(actual.is_watermarked, expected.is_watermarked);
}

#[cfg(feature = "text")]
#[test]
fn text_detector_uses_the_supplied_detector_and_tokenizer() {
    let tokenizer = tokenizers::from_str(include_str!("data/minimal_tokenizer.json")).unwrap();
    let detector = WatermarkDetector::from_profile(&Profile::Vllm(profile(17, 1, 0.5))).unwrap();
    let expected = detector.detect(&[11, 7, 11]);
    let text = TextDetector::new(detector, tokenizer);

    assert_same_detection(&text.detect_text("world hello world").unwrap(), &expected);
}

#[cfg(feature = "text")]
#[test]
fn sglang_tokenizes_prompt_and_completion_separately() {
    let profile = Profile::Sglang(SglangProfile {
        release: SglangRelease::V1_0_1,
        algorithm: SglangAlgorithm::Gumbel {
            prf: SglangPrf::MurmurHash3,
            key: 42,
            context_window: 2,
            max_contexts: 4096,
        },
        threshold: 0.01,
    });
    let tokenizer = tokenizers::from_str(include_str!("data/minimal_tokenizer.json")).unwrap();
    let text = TextDetector::from_profile(&profile, tokenizer).unwrap();
    let tokens = WatermarkDetector::from_profile(&profile).unwrap();

    // Neither sequence should include the tokenizer's automatic BOS token.
    let prompted = text
        .detect_text_with_prompt("hello world", "world")
        .unwrap();
    assert_eq!(prompted.num_scored_tokens, 2);
    assert_same_detection(&prompted, &tokens.detect_with_prompt(&[7, 11], &[11]));

    let unprompted = text.detect_text("hello world").unwrap();
    assert_eq!(unprompted.num_scored_tokens, 0);
    assert_same_detection(
        &text.detect_text_with_prompt("hello world", "").unwrap(),
        &unprompted,
    );
    assert_same_detection(
        &text.detect_text_with_prompt("", "hello world").unwrap(),
        &tokens.detect(&[]),
    );
}

#[cfg(feature = "text")]
#[test]
fn vllm_text_scoring_ignores_prompt() {
    let dual = VllmProfile {
        release: VllmRelease::V0_35_0,
        algorithm: VllmAlgorithm::DualKeyGumbel {
            prf: VllmPrf::Philox,
            key: 42,
            alpha: 0.5,
            context_width: 2,
            deduplicate_contexts: true,
        },
        threshold: 0.01,
    };
    for settings in [profile(42, 2, 0.01), dual] {
        let profile = Profile::Vllm(settings);
        let tokenizer = tokenizers::from_str(include_str!("data/minimal_tokenizer.json")).unwrap();
        let detector = TextDetector::from_profile(&profile, tokenizer).unwrap();
        assert_same_detection(
            &detector
                .detect_text_with_prompt("hello world", "world")
                .unwrap(),
            &detector.detect_text("hello world").unwrap(),
        );
    }
}

const GUMBEL_GENERATED: &str =
    include_str!("fixtures/text/vllm/0.35.0/gumbel_qwen3_0_6b_generated.json");

const DUAL_KEY_GENERATED: &str =
    include_str!("fixtures/text/vllm/0.35.0/dual_key_gumbel_qwen3_0_6b_generated.json");

const SYNTHID_GENERATED: &str =
    include_str!("fixtures/text/vllm/pr-70164-b5e5b3b/synthid_text_qwen3_0_6b_generated.json");

fn reference_profile(fixture: &serde_json::Value, input: &serde_json::Value) -> VllmProfile {
    assert_eq!(input["prf"], "philox");
    assert_eq!(input["deduplicate_contexts"], true);
    let key = input["key"].as_u64().unwrap();
    let context_width = usize::try_from(input["context_width"].as_u64().unwrap()).unwrap();
    let threshold = input["p_value_threshold"].as_f64().unwrap();
    let profile = match fixture["algorithm"].as_str().unwrap() {
        "gumbel" => profile(key, context_width, threshold),
        "dual_key_gumbel" => VllmProfile {
            release: VllmRelease::V0_35_0,
            algorithm: VllmAlgorithm::DualKeyGumbel {
                prf: VllmPrf::Philox,
                key,
                context_width,
                deduplicate_contexts: true,
                alpha: input["alpha"].as_f64().unwrap(),
            },
            threshold,
        },
        "synthid_text" => VllmProfile {
            release: VllmRelease::Pr70164B5e5b3b,
            algorithm: VllmAlgorithm::SynthIdText {
                prf: VllmPrf::Philox,
                key,
                context_width,
                deduplicate_contexts: true,
                depth: serde_json::from_value(input["depth"].clone()).unwrap(),
            },
            threshold,
        },
        name => panic!("Unknown algorithm {name}"),
    };
    assert_eq!(fixture["engine"], "vllm");
    assert_eq!(fixture["version"], profile.release.to_string());
    assert_eq!(fixture["commit"], profile.release.commit());
    profile
}

fn assert_eq_rel(actual: f64, expected: f64, rel_tol: f64) {
    let tolerance = rel_tol * actual.abs().max(expected.abs());
    assert!(
        (actual - expected).abs() <= tolerance,
        "actual={actual}, expected={expected}, tolerance={tolerance}"
    );
}

fn assert_detection(
    result: &crustmark::Detection,
    output: &serde_json::Value,
    profile: &VllmProfile,
) {
    assert_eq!(
        result.num_scored_tokens,
        output["num_scored_tokens"].as_u64().unwrap() as usize
    );
    let score = output["score"].as_f64().unwrap();
    if matches!(profile.algorithm, VllmAlgorithm::SynthIdText { .. }) {
        assert_eq!(result.score, score);
    } else {
        assert_eq_rel(result.score, score, 1e-12);
    }
    let expected = output["p_value"].as_f64().unwrap();
    // Match the numerical tolerances used by the token fixtures.
    let tolerance = match profile.algorithm {
        VllmAlgorithm::DualKeyGumbel { alpha, .. } if !matches!(alpha, 0.0 | 0.5 | 1.0) => 2e-9,
        VllmAlgorithm::SynthIdText { .. } => 1e-10,
        _ => 1e-12,
    };
    assert_eq_rel(result.p_value, expected, tolerance);
    assert_eq!(
        result.is_watermarked,
        output["is_watermarked"].as_bool().unwrap()
    );
}

fn check_generated(fixture: &serde_json::Value, marked: bool) {
    let name = if marked {
        "generated_watermarked_essay"
    } else {
        "generated_unmarked_essay"
    };
    let reference = fixture["references"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["name"] == name)
        .unwrap();
    let input = &reference["in"];
    let generation = &reference["generation"];
    assert_eq!(generation["watermarking"], marked);
    if marked {
        assert_eq!(generation["finish_reason"], "stop");
        assert_eq!(
            generation["terminal_token_ids"],
            serde_json::json!([151645])
        );
    } else {
        assert_eq!(generation["finish_reason"], "length");
        assert_eq!(generation["terminal_token_ids"], serde_json::json!([]));
    }
    assert_eq!(generation["model_commit"], fixture["tokenizer"]["commit"]);
    assert_eq!(input["key"], 42);
    assert_eq!(input["context_width"], 4);
    assert_eq!(input["p_value_threshold"], 0.01);
    let mut ids: Vec<u32> = serde_json::from_value(input["token_ids"].clone()).unwrap();
    assert!(ids.len() >= 200);
    let profile = reference_profile(fixture, input);
    let detector = WatermarkDetector::from_profile(&Profile::Vllm(profile.clone())).unwrap();
    let content = detector.detect(&ids);
    assert_detection(&content, &reference["out"], &profile);
    assert_eq!(content.is_watermarked, marked);

    if marked {
        let alternate = reference["alternate_detections"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["name"] == "wrong_key_43")
            .unwrap();
        assert_eq!(alternate["key"], 43);
        let mut wrong_input = input.clone();
        wrong_input["key"] = alternate["key"].clone();
        let wrong_profile = reference_profile(fixture, &wrong_input);
        let wrong = WatermarkDetector::from_profile(&Profile::Vllm(wrong_profile.clone()))
            .unwrap()
            .detect(&ids);
        assert_detection(&wrong, &alternate["out"], &wrong_profile);
        assert!(!wrong.is_watermarked);
    }

    let terminal: Vec<u32> =
        serde_json::from_value(generation["terminal_token_ids"].clone()).unwrap();
    if terminal.is_empty() {
        assert_eq!(generation["full_output_detection"], reference["out"]);
    }
    ids.extend(terminal);
    assert_eq!(generation["output_token_count"], ids.len());
    let full = detector.detect(&ids);
    assert_detection(&full, &generation["full_output_detection"], &profile);
    assert_eq!(full.is_watermarked, marked);
}

#[test]
fn generated_qwen_output_has_a_long_positive_reference() {
    let fixture: serde_json::Value = serde_json::from_str(GUMBEL_GENERATED).unwrap();
    assert_eq!(fixture["algorithm"], "gumbel");
    check_generated(&fixture, true);
}

#[test]
fn generated_qwen_output_has_a_long_negative_reference() {
    let fixture: serde_json::Value = serde_json::from_str(GUMBEL_GENERATED).unwrap();
    assert_eq!(fixture["algorithm"], "gumbel");
    check_generated(&fixture, false);
}

#[test]
fn dual_key_qwen_detects_only_the_marked_text_with_the_correct_key() {
    let fixture: serde_json::Value = serde_json::from_str(DUAL_KEY_GENERATED).unwrap();
    assert_eq!(fixture["algorithm"], "dual_key_gumbel");
    for reference in fixture["references"].as_array().unwrap() {
        assert_eq!(reference["in"]["alpha"], 0.1);
    }
    check_generated(&fixture, true);
    check_generated(&fixture, false);
}

#[test]
fn synthid_qwen_detects_only_the_marked_text_with_the_correct_key() {
    let fixture: serde_json::Value = serde_json::from_str(SYNTHID_GENERATED).unwrap();
    assert_eq!(fixture["algorithm"], "synthid_text");
    let references = fixture["references"].as_array().unwrap();
    assert_eq!(references.len(), 2);
    for reference in references {
        assert_eq!(reference["in"]["depth"], 30);
    }
    check_generated(&fixture, true);
    check_generated(&fixture, false);
}

#[cfg(feature = "text")]
#[test]
fn test_text_detector_construction_from_profile_fails_on_invalid_profile() {
    let tokenizer = tokenizers::from_str(include_str!("data/minimal_tokenizer.json")).unwrap();
    let invalid_profile = Profile::Vllm(profile(42, 0, 0.01));

    assert!(matches!(
        TextDetector::from_profile(&invalid_profile, tokenizer),
        Err(BuildError::Config(ConfigError::Zero {
            parameter: ConfigParameter::ContextWidth
        }))
    ));
}

#[cfg(feature = "hub")]
#[test]
fn test_text_detector_construction_from_spec_fails_on_invalid_profile() {
    let spec = TokenizerSpec {
        repo_id: "any_repo".to_string(),
        commit: "any_commit".to_string(),
    };
    assert!(matches!(
        TextDetector::from_spec(&Profile::Vllm(profile(42, 0, 0.01)), &spec),
        Err(TextBuildError::Detector(BuildError::Config(
            ConfigError::Zero {
                parameter: ConfigParameter::ContextWidth
            }
        )))
    ));
}

#[cfg(feature = "hub")]
#[test]
#[ignore = "downloads a pinned tokenizer from the Hugging Face Hub"]
fn pinned_qwen_text_matches_vllm() {
    let fixtures: [serde_json::Value; 4] = [
        include_str!("fixtures/text/vllm/0.35.0/gumbel_qwen3_0_6b.json"),
        GUMBEL_GENERATED,
        DUAL_KEY_GENERATED,
        SYNTHID_GENERATED,
    ]
    .map(|json| serde_json::from_str(json).unwrap());

    let spec = TokenizerSpec {
        repo_id: fixtures[0]["tokenizer"]["repo_id"].as_str().unwrap().into(),
        commit: fixtures[0]["tokenizer"]["commit"].as_str().unwrap().into(),
    };
    // Exercise the Hub constructor once, then reuse a loaded tokenizer across profiles.
    let first = &fixtures[0]["references"][0];
    let profile = reference_profile(&fixtures[0], &first["in"]);
    let detector = TextDetector::from_spec(&Profile::Vllm(profile.clone()), &spec).unwrap();
    let result = detector
        .detect_text(first["in"]["text"].as_str().unwrap())
        .unwrap();
    assert_detection(&result, &first["out"], &profile);

    let tokenizer = spec.load().unwrap();

    for fixture in &fixtures {
        assert_eq!(fixture["tokenizer"], fixtures[0]["tokenizer"]);

        for reference in fixture["references"].as_array().unwrap() {
            let input = &reference["in"];
            let profile = reference_profile(fixture, input);
            let detector =
                TextDetector::from_profile(&Profile::Vllm(profile.clone()), tokenizer.clone())
                    .unwrap();

            let text = input["text"].as_str().unwrap();
            let expected_ids: Vec<u32> = input["token_ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|id| u32::try_from(id.as_u64().unwrap()).unwrap())
                .collect();
            let token_ids = detector.token_ids(text).unwrap();
            assert_eq!(token_ids, expected_ids, "{}", reference["name"]);

            let result = detector.detect_text(text).unwrap();
            assert_detection(&result, &reference["out"], &profile);
        }
    }
}

mod sglang_generated {
    use super::assert_eq_rel;
    use crustmark::{
        Detection, Profile, SglangAlgorithm, SglangPrf, SglangProfile, SglangRelease,
        WatermarkDetector,
    };
    use serde_json::Value;

    const FIXTURES: [(&str, &str); 3] = [
        (
            "gumbel",
            include_str!("fixtures/text/sglang/1.0.1/gumbel_qwen3_0_6b_generated.json"),
        ),
        (
            "dual_key_gumbel",
            include_str!("fixtures/text/sglang/1.0.1/dual_key_gumbel_qwen3_0_6b_generated.json"),
        ),
        (
            "synthid",
            include_str!("fixtures/text/sglang/1.0.1/synthid_qwen3_0_6b_generated.json"),
        ),
    ];
    const MODEL: &str = "Qwen/Qwen3-0.6B";
    const REVISION: &str = "c1899de289a04d12100db370d81485cdf75e47ca";

    fn profile(algorithm: &str, input: &Value, keys: &Value) -> Profile {
        let key = |name: &str| {
            u64::from_str_radix(keys[name].as_str().unwrap().trim_start_matches("0x"), 16).unwrap()
        };
        let number = |name: &str| usize::try_from(input[name].as_u64().unwrap()).unwrap();
        let prf = || input["prf"].as_str().unwrap().parse::<SglangPrf>().unwrap();
        let algorithm = match algorithm {
            "gumbel" => SglangAlgorithm::Gumbel {
                prf: prf(),
                key: key("key"),
                context_window: number("context_window"),
                max_contexts: number("max_contexts"),
            },
            "dual_key_gumbel" => SglangAlgorithm::DualKeyGumbel {
                prf: prf(),
                key_a: key("key"),
                key_b: key("key_b"),
                mixing_probability: input["mixing_probability"].as_f64().unwrap(),
                context_window: number("context_window"),
                max_contexts: number("max_contexts"),
            },
            "synthid" => SglangAlgorithm::SynthId {
                keys: serde_json::from_value(keys["keys"].clone()).unwrap(),
                ngram_len: number("ngram_len"),
                context_history_size: number("context_history_size"),
                skip_first_ngram_calls: input["skip_first_ngram_calls"].as_bool().unwrap(),
            },
            _ => panic!("Unknown algorithm {algorithm}"),
        };
        Profile::Sglang(SglangProfile {
            release: SglangRelease::V1_0_1,
            algorithm,
            threshold: input["p_value_threshold"].as_f64().unwrap(),
        })
    }

    fn assert_result(result: Detection, expected: &Value, marked: bool) {
        assert_eq!(expected["num_scored_tokens"], result.num_scored_tokens);
        assert_eq_rel(result.score, expected["score"].as_f64().unwrap(), 1e-12);
        assert_eq_rel(result.p_value, expected["p_value"].as_f64().unwrap(), 1e-12);
        assert_eq!(expected["is_watermarked"], marked);
        assert_eq!(result.is_watermarked, marked);
    }

    #[test]
    fn qwen_tokens_detect_only_marked_outputs_with_matching_keys() {
        for (algorithm, json) in FIXTURES {
            let fixture: Value = serde_json::from_str(json).unwrap();
            assert_eq!(fixture["engine"], "sglang");
            assert_eq!(fixture["version"], "1.0.1");
            assert_eq!(fixture["commit"], SglangRelease::V1_0_1.commit());
            assert_eq!(fixture["algorithm"], algorithm);
            assert_eq!(fixture["tokenizer"]["repo_id"], MODEL);
            assert_eq!(fixture["tokenizer"]["commit"], REVISION);
            let cases = fixture["references"].as_array().unwrap();
            assert_eq!(cases.len(), 2);
            for (name, marked) in [
                ("generated_watermarked_essay", true),
                ("generated_unmarked_essay", false),
            ] {
                let case = cases.iter().find(|c| c["name"] == name).unwrap();
                let input = &case["in"];
                let generation = &case["generation"];
                assert_eq!(generation["model_repo_id"], MODEL);
                assert_eq!(generation["model_commit"], REVISION);
                assert_eq!(generation["watermarking"], marked);
                assert_eq!(input["p_value_threshold"], 0.01);
                let mut ids: Vec<u32> = serde_json::from_value(input["token_ids"].clone()).unwrap();
                let prompt: Vec<u32> =
                    serde_json::from_value(input["prompt_token_ids"].clone()).unwrap();
                assert!(ids.len() >= 200 && !prompt.is_empty());
                let detector =
                    WatermarkDetector::from_profile(&profile(algorithm, input, input)).unwrap();
                assert_result(
                    detector.detect_with_prompt(&ids, &prompt),
                    &case["out"],
                    marked,
                );
                if marked {
                    let wrong = &case["alternate_detections"][0];
                    let other =
                        WatermarkDetector::from_profile(&profile(algorithm, input, wrong)).unwrap();
                    assert_result(
                        other.detect_with_prompt(&ids, &prompt),
                        &wrong["out"],
                        false,
                    );
                }
                let terminal: Vec<u32> =
                    serde_json::from_value(generation["terminal_token_ids"].clone()).unwrap();
                match generation["finish_reason"].as_str().unwrap() {
                    "length" => {
                        assert!(terminal.is_empty());
                        assert_eq!(generation["max_tokens"], ids.len());
                    }
                    "stop" => assert_eq!(terminal, [151645]),
                    reason => panic!("Unexpected finish reason {reason}"),
                }
                ids.extend(terminal);
                assert_eq!(generation["output_token_count"], ids.len());
                assert_result(
                    detector.detect_with_prompt(&ids, &prompt),
                    &generation["full_output_detection"],
                    marked,
                );
            }
        }
    }

    #[cfg(feature = "hub")]
    #[test]
    #[ignore = "downloads a pinned tokenizer from the Hugging Face Hub"]
    fn pinned_qwen_text_matches_sglang_1_0_1() {
        let tokenizer = crustmark::TokenizerSpec {
            repo_id: MODEL.into(),
            commit: REVISION.into(),
        }
        .load()
        .unwrap();
        for (algorithm, json) in FIXTURES {
            let fixture: Value = serde_json::from_str(json).unwrap();
            for case in fixture["references"].as_array().unwrap() {
                let input = &case["in"];
                let text = input["text"].as_str().unwrap();
                let prompt = case["generation"]["rendered_prompt"].as_str().unwrap();
                let detector = crustmark::TextDetector::from_profile(
                    &profile(algorithm, input, input),
                    tokenizer.clone(),
                )
                .unwrap();
                assert_eq!(
                    serde_json::json!(detector.token_ids(text).unwrap()),
                    input["token_ids"]
                );
                assert_eq!(
                    serde_json::json!(detector.token_ids(prompt).unwrap()),
                    input["prompt_token_ids"]
                );
                let marked = case["generation"]["watermarking"].as_bool().unwrap();
                assert_result(
                    detector.detect_text_with_prompt(text, prompt).unwrap(),
                    &case["out"],
                    marked,
                );
                if marked {
                    let wrong = &case["alternate_detections"][0];
                    let other = crustmark::TextDetector::from_profile(
                        &profile(algorithm, input, wrong),
                        tokenizer.clone(),
                    )
                    .unwrap();
                    assert_result(
                        other.detect_text_with_prompt(text, prompt).unwrap(),
                        &wrong["out"],
                        false,
                    );
                }
            }
        }
    }
}
