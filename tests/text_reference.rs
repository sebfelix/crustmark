use crustmark::{
    BuildError, ConfigError, Prf, Profile, ProviderRelease, TextBuildError, TextDetector,
    TokenizerSpec,
    VllmAlgorithm::{self, Gumbel},
    VllmPrf::{self, Philox},
    VllmRelease, WatermarkDetector, WatermarkingAlgorithm,
};
use tokenizers::EncodeOptions;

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
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "text_fixtures/vllm/0.35.0/gumbel_qwen3_0_6b.json"
    ))
    .unwrap();
    assert_eq!(fixture["engine"], "vllm");
    assert_eq!(fixture["version"], "0.35.0");
    assert_eq!(fixture["algorithm"], "gumbel");
    assert_eq!(
        fixture["commit"],
        "4cc0dd4cb95e7cbe783e2532778520cfda95b914"
    );

    let spec = TokenizerSpec {
        repo_id: fixture["tokenizer"]["repo_id"].as_str().unwrap().into(),
        commit: fixture["tokenizer"]["commit"].as_str().unwrap().into(),
    };
    let tokenizer = spec.load().unwrap();
    let options = EncodeOptions::default().with_add_special_tokens(false);

    for reference in fixture["references"].as_array().unwrap() {
        let input = &reference["in"];
        let text = input["text"].as_str().unwrap();
        let expected_ids: Vec<u32> = input["token_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|id| u32::try_from(id.as_u64().unwrap()).unwrap())
            .collect();
        let encodings = tokenizer.encode(text, &options).wait().unwrap();
        assert_eq!(encodings[0].ids(), expected_ids, "{}", reference["name"]);

        assert_eq!(input["prf"], "philox");
        assert!(input["deduplicate_contexts"].as_bool().unwrap());
        let detector = WatermarkDetector::from_profile(&profile(
            input["key"].as_u64().unwrap(),
            usize::try_from(input["context_width"].as_u64().unwrap()).unwrap(),
            input["p_value_threshold"].as_f64().unwrap(),
        ))
        .unwrap();
        let result = detector.detect_text(text, &tokenizer).unwrap();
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
