use crustmark::{
    BuildError, ConfigError, Prf, Profile, ProviderRelease, TextBuildError, TextDetector,
    TokenizerSpec,
    VllmAlgorithm::{self, Gumbel},
    VllmPrf::{self, Philox},
    VllmRelease, WatermarkDetector, WatermarkingAlgorithm,
};

fn assert_eq_rel(actual: f64, expected: f64) {
    let tolerance = 1e-12 * actual.abs().max(expected.abs());
    assert!(
        (actual - expected).abs() <= tolerance,
        "actual={actual}, expected={expected}, tolerance={tolerance}"
    );
}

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
    assert_eq_rel(result.score, 0.7821685146733814);
    assert_eq_rel(result.p_value, 0.8151870970268346);
    assert!(!result.is_watermarked);

    assert_eq!(detector.token_ids("hello world").unwrap(), [7, 11]);
}

#[test]
fn generated_qwen_output_has_a_long_positive_reference() {
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "text_fixtures/vllm/0.35.0/gumbel_qwen3_0_6b_generated.json"
    ))
    .unwrap();
    let reference = fixture["references"]
        .as_array()
        .unwrap()
        .iter()
        .find(|reference| reference["name"] == "generated_watermarked_essay")
        .unwrap();
    let input = &reference["in"];
    let generation = &reference["generation"];
    let parse_ids = |value: &serde_json::Value| -> Vec<u32> {
        value
            .as_array()
            .unwrap()
            .iter()
            .map(|id| u32::try_from(id.as_u64().unwrap()).unwrap())
            .collect()
    };

    let content_ids = parse_ids(&input["token_ids"]);
    let terminal_ids = parse_ids(&generation["terminal_token_ids"]);
    assert!(content_ids.len() >= 200);
    assert_eq!(generation["finish_reason"], "stop");
    assert_eq!(generation["watermarking"], true);
    assert_eq!(generation["model_commit"], fixture["tokenizer"]["commit"]);
    assert_eq!(
        generation["output_token_count"].as_u64().unwrap() as usize,
        content_ids.len() + terminal_ids.len()
    );

    let detector = WatermarkDetector::from_profile(&profile(42, 4, 0.01)).unwrap();
    let content_result = detector.detect(&content_ids);
    assert_eq!(
        content_result.num_scored_tokens,
        reference["out"]["num_scored_tokens"].as_u64().unwrap() as usize
    );
    assert_eq_rel(
        content_result.score,
        reference["out"]["score"].as_f64().unwrap(),
    );
    assert_eq_rel(
        content_result.p_value,
        reference["out"]["p_value"].as_f64().unwrap(),
    );
    assert_eq!(
        content_result.is_watermarked,
        reference["out"]["is_watermarked"].as_bool().unwrap()
    );
    assert!(content_result.is_watermarked);

    let wrong_key = reference["alternate_detections"]
        .as_array()
        .unwrap()
        .iter()
        .find(|check| check["name"] == "wrong_key_43")
        .unwrap();
    let wrong_key_result =
        WatermarkDetector::from_profile(&profile(wrong_key["key"].as_u64().unwrap(), 4, 0.01))
            .unwrap()
            .detect(&content_ids);
    let wrong_key_expected = &wrong_key["out"];
    assert_eq!(
        wrong_key_result.num_scored_tokens,
        wrong_key_expected["num_scored_tokens"].as_u64().unwrap() as usize
    );
    assert_eq_rel(
        wrong_key_result.score,
        wrong_key_expected["score"].as_f64().unwrap(),
    );
    assert_eq_rel(
        wrong_key_result.p_value,
        wrong_key_expected["p_value"].as_f64().unwrap(),
    );
    assert_eq!(
        wrong_key_result.is_watermarked,
        wrong_key_expected["is_watermarked"].as_bool().unwrap()
    );
    assert!(!wrong_key_result.is_watermarked);

    let full_ids = content_ids
        .into_iter()
        .chain(terminal_ids)
        .collect::<Vec<_>>();
    let full_result = detector.detect(&full_ids);
    let expected_full = &generation["full_output_detection"];
    assert_eq!(
        full_result.num_scored_tokens,
        expected_full["num_scored_tokens"].as_u64().unwrap() as usize
    );
    assert_eq_rel(full_result.score, expected_full["score"].as_f64().unwrap());
    assert_eq_rel(
        full_result.p_value,
        expected_full["p_value"].as_f64().unwrap(),
    );
    assert_eq!(
        full_result.is_watermarked,
        expected_full["is_watermarked"].as_bool().unwrap()
    );
    assert!(full_result.is_watermarked);
}

#[test]
fn generated_qwen_output_has_a_long_negative_reference() {
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "text_fixtures/vllm/0.35.0/gumbel_qwen3_0_6b_generated.json"
    ))
    .unwrap();
    let reference = fixture["references"]
        .as_array()
        .unwrap()
        .iter()
        .find(|reference| reference["name"] == "generated_unmarked_essay")
        .unwrap();
    let generation = &reference["generation"];
    let input = &reference["in"];
    let token_ids: Vec<u32> = input["token_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|id| u32::try_from(id.as_u64().unwrap()).unwrap())
        .collect();

    assert!(token_ids.len() >= 200);
    assert_eq!(generation["watermarking"], false);
    assert_eq!(generation["finish_reason"], "length");
    assert_eq!(generation["model_commit"], fixture["tokenizer"]["commit"]);
    assert_eq!(generation["output_token_count"], token_ids.len());
    assert_eq!(generation["terminal_token_ids"], serde_json::json!([]));

    let result = WatermarkDetector::from_profile(&profile(42, 4, 0.01))
        .unwrap()
        .detect(&token_ids);
    let expected = &reference["out"];
    assert_eq!(
        result.num_scored_tokens,
        expected["num_scored_tokens"].as_u64().unwrap() as usize
    );
    assert_eq_rel(result.score, expected["score"].as_f64().unwrap());
    assert_eq_rel(result.p_value, expected["p_value"].as_f64().unwrap());
    assert_eq!(
        result.is_watermarked,
        expected["is_watermarked"].as_bool().unwrap()
    );
    assert!(!result.is_watermarked);
    assert_eq!(generation["full_output_detection"], *expected);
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
    let fixtures: [serde_json::Value; 2] = [
        include_str!("text_fixtures/vllm/0.35.0/gumbel_qwen3_0_6b.json"),
        include_str!("text_fixtures/vllm/0.35.0/gumbel_qwen3_0_6b_generated.json"),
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
        assert_eq!(fixture["algorithm"], "gumbel");
        assert_eq!(
            fixture["commit"],
            "4cc0dd4cb95e7cbe783e2532778520cfda95b914"
        );
        assert_eq!(fixture["tokenizer"], fixtures[0]["tokenizer"]);

        for reference in fixture["references"].as_array().unwrap() {
            let input = &reference["in"];
            let detector = TextDetector::from_profile(
                &profile(
                    input["key"].as_u64().unwrap(),
                    usize::try_from(input["context_width"].as_u64().unwrap()).unwrap(),
                    input["p_value_threshold"].as_f64().unwrap(),
                ),
                tokenizer.clone(),
            )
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

            assert_eq!(input["prf"], "philox");
            assert!(input["deduplicate_contexts"].as_bool().unwrap());

            let result = detector.detect_text(text).unwrap();
            let output = &reference["out"];
            assert_eq!(
                result.num_scored_tokens,
                usize::try_from(output["num_scored_tokens"].as_u64().unwrap()).unwrap()
            );
            assert_eq_rel(result.score, output["score"].as_f64().unwrap());
            assert_eq_rel(result.p_value, output["p_value"].as_f64().unwrap());
            assert_eq!(
                result.is_watermarked,
                output["is_watermarked"].as_bool().unwrap()
            );
        }
    }
}
