use crustmark::{
    BuildError, ConfigError, Prf, Profile, ProviderRelease, TextBuildError, TextDetector,
    TokenizerSpec,
    VllmAlgorithm::{self, Gumbel},
    VllmPrf::{self, Philox},
    VllmRelease, WatermarkDetector, WatermarkingAlgorithm,
};

fn profile(key: u64, context_width: usize, threshold: f64) -> Profile {
    Profile {
        release: ProviderRelease::Vllm(VllmRelease::V0_35_0),
        algorithm: WatermarkingAlgorithm::Vllm(VllmAlgorithm::Gumbel),
        prf: Prf::Vllm(VllmPrf::Philox),
        key,
        context_width,
        deduplicate_contexts: true,
        threshold,
    }
}

#[test]
fn text_detection_uses_content_tokens_without_added_special_tokens() {
    let tokenizer = tokenizers::from_str(include_str!("data/minimal_tokenizer.json")).unwrap();

    let detector = TextDetector::from_profile(&profile(42, 2, 0.01), tokenizer).unwrap();
    let result = detector.detect_text("hello world").unwrap();

    // vLLM 0.35.0 GumbelWatermarkDetector reference for token IDs [7, 11].
    assert_eq!(result.num_scored_tokens, 2);
    assert_eq_rel(result.score, 0.7821685146733814, 1e-12);
    assert_eq_rel(result.p_value, 0.8151870970268346, 1e-12);
    assert!(!result.is_watermarked);

    assert_eq!(detector.token_ids("hello world").unwrap(), [7, 11]);
}

const GUMBEL_GENERATED: &str =
    include_str!("text_fixtures/vllm/0.35.0/gumbel_qwen3_0_6b_generated.json");

const DUAL_KEY_GENERATED: &str =
    include_str!("text_fixtures/vllm/0.35.0/dual_key_gumbel_qwen3_0_6b_generated.json");

fn reference_profile(fixture: &serde_json::Value, input: &serde_json::Value) -> Profile {
    let algorithm = match fixture["algorithm"].as_str().unwrap() {
        "gumbel" => Gumbel,
        "dual_key_gumbel" => VllmAlgorithm::DualKeyGumbel {
            alpha: input["alpha"].as_f64().unwrap(),
        },
        name => panic!("Unknown algorithm {name}"),
    };
    assert_eq!(input["prf"], "philox");
    assert_eq!(input["deduplicate_contexts"], true);
    Profile {
        algorithm: WatermarkingAlgorithm::Vllm(algorithm),
        ..profile(
            input["key"].as_u64().unwrap(),
            usize::try_from(input["context_width"].as_u64().unwrap()).unwrap(),
            input["p_value_threshold"].as_f64().unwrap(),
        )
    }
}

fn assert_eq_rel(actual: f64, expected: f64, rel_tol: f64) {
    let tolerance = rel_tol * actual.abs().max(expected.abs());
    assert!(
        (actual - expected).abs() <= tolerance,
        "actual={actual}, expected={expected}, tolerance={tolerance}"
    );
}

fn assert_detection(result: &crustmark::Detection, output: &serde_json::Value, profile: &Profile) {
    assert_eq!(
        result.num_scored_tokens,
        output["num_scored_tokens"].as_u64().unwrap() as usize
    );
    assert_eq_rel(result.score, output["score"].as_f64().unwrap(), 1e-12);
    let expected = output["p_value"].as_f64().unwrap();
    // Match the general Gamma tolerance used by the token fixtures.
    let tolerance = match profile.algorithm {
        WatermarkingAlgorithm::Vllm(VllmAlgorithm::DualKeyGumbel { alpha })
            if !matches!(alpha, 0.0 | 0.5 | 1.0) =>
        {
            2e-9
        }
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
    assert_eq!(fixture["version"], "0.35.0");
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
    let detector = WatermarkDetector::from_profile(&profile).unwrap();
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
        let mut wrong_profile = reference_profile(fixture, input);
        wrong_profile.key = 43;
        let wrong = WatermarkDetector::from_profile(&wrong_profile)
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
fn test_text_detector_construction_from_profile_fails_on_invalid_profile() {
    let tokenizer = tokenizers::from_str(include_str!("data/minimal_tokenizer.json")).unwrap();
    let invalid_profile = Profile {
        release: ProviderRelease::Vllm(VllmRelease::V0_35_0),
        algorithm: WatermarkingAlgorithm::Vllm(Gumbel),
        prf: Prf::Vllm(Philox),
        key: 42,
        context_width: 0,
        deduplicate_contexts: true,
        threshold: 0.01,
    };

    assert!(matches!(
        TextDetector::from_profile(&invalid_profile, tokenizer),
        Err(BuildError::Config(ConfigError::InvalidContextWidth))
    ));
}

#[test]
fn test_text_detector_construction_from_spec_fails_on_invalid_profile() {
    let spec = TokenizerSpec {
        repo_id: "any_repo".to_string(),
        commit: "any_commit".to_string(),
    };
    assert!(matches!(
        TextDetector::from_spec(&profile(42, 0, 0.01), &spec),
        Err(TextBuildError::Detector(BuildError::Config(
            ConfigError::InvalidContextWidth
        )))
    ));
}

#[test]
#[ignore = "downloads a pinned tokenizer from the Hugging Face Hub"]
fn pinned_qwen_text_matches_vllm_0_35_0() {
    let fixtures: [serde_json::Value; 3] = [
        include_str!("text_fixtures/vllm/0.35.0/gumbel_qwen3_0_6b.json"),
        GUMBEL_GENERATED,
        DUAL_KEY_GENERATED,
    ]
    .map(|json| serde_json::from_str(json).unwrap());

    let spec = TokenizerSpec {
        repo_id: fixtures[0]["tokenizer"]["repo_id"].as_str().unwrap().into(),
        commit: fixtures[0]["tokenizer"]["commit"].as_str().unwrap().into(),
    };
    let tokenizer = spec.load().unwrap();

    for fixture in &fixtures {
        assert_eq!(fixture["engine"], "vllm");
        assert_eq!(fixture["version"], "0.35.0");
        assert_eq!(
            fixture["commit"],
            "4cc0dd4cb95e7cbe783e2532778520cfda95b914"
        );
        assert_eq!(fixture["tokenizer"], fixtures[0]["tokenizer"]);

        for reference in fixture["references"].as_array().unwrap() {
            let input = &reference["in"];
            let profile = reference_profile(fixture, input);
            let detector = TextDetector::from_profile(&profile, tokenizer.clone()).unwrap();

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
