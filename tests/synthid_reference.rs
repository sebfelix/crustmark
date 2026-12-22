use crustmark::{
    Profile, SchemeId, VllmAlgorithm, VllmPrf, VllmProfile, VllmRelease, VllmSchemeId,
    WatermarkDetector, resolve,
};

// vLLM PR #70164, head b5e5b3b: synthid-text-philox-key42-cw4.
const TOKENS: &[u32] = &[
    46, 42, 38, 34, 40, 86, 36, 46, 24, 17, 76, 2, 26, 82, 82, 32, 49, 70, 5, 101, 121, 22, 50, 35,
    116, 69, 40, 69, 118, 36, 103, 72, 55, 98, 62, 97, 61, 25, 10, 81, 119, 119, 115, 51, 124, 120,
    102, 120, 84, 34, 30, 86, 100, 18, 88, 95, 80, 1, 90, 79, 99, 99, 60, 48,
];

fn profile(depth: u8) -> Profile {
    Profile::Vllm(VllmProfile {
        release: VllmRelease::Pr70164B5e5b3b,
        algorithm: VllmAlgorithm::SynthIdText {
            depth,
            prf: VllmPrf::Philox,
            key: 42,
            context_width: 4,
            deduplicate_contexts: true,
        },
        threshold: 0.01,
    })
}

#[test]
fn matches_pinned_vllm_golden() {
    let detector = WatermarkDetector::from_profile(&profile(30)).unwrap();
    let detection = detector.detect(TOKENS);
    assert_eq!(detection.num_scored_tokens, 64);
    assert_eq!(detection.score, 1286.0);
    assert!((detection.p_value / 3.410631298145981e-51 - 1.0).abs() < 1e-10);
    assert!(detection.is_watermarked);
}

#[test]
fn snapshot_resolves_to_vllm_synthid() {
    assert_eq!(
        resolve(&profile(30)),
        Ok(SchemeId::Vllm(VllmSchemeId::SynthIdTextPhiloxV1))
    );
}

#[test]
fn synthid_ignores_prompt_tokens() {
    let detector = WatermarkDetector::from_profile(&profile(30)).unwrap();
    let expected = detector.detect(TOKENS);
    let prompted = detector.detect_with_prompt(TOKENS, &[17, 23, 42]);
    assert_eq!(prompted.num_scored_tokens, expected.num_scored_tokens);
    assert_eq!(prompted.score, expected.score);
    assert_eq!(prompted.p_value, expected.p_value);
    assert_eq!(prompted.is_watermarked, expected.is_watermarked);
}

#[test]
fn maximum_depth_counts_the_high_bit() {
    // With this profile and the initial context, token 10 yields 0x8e4d555b.
    let depth_31 = WatermarkDetector::from_profile(&profile(31)).unwrap();
    let depth_32 = WatermarkDetector::from_profile(&profile(32)).unwrap();
    assert_eq!(depth_31.detect(&[10]).score, 16.0);
    let detection = depth_32.detect(&[10]);
    assert_eq!(detection.score, 17.0);
    // Exact binomial tail for at least 17 successes in 32 fair trials.
    assert!((detection.p_value - 0.4300250329542905).abs() < 1e-14);
}

#[test]
fn rejects_invalid_depth() {
    use crustmark::{BuildError, ConfigError, ConfigParameter};
    for depth in [0, 33] {
        assert!(matches!(
            WatermarkDetector::from_profile(&profile(depth)),
            Err(BuildError::Config(ConfigError::OutOfRange {
                parameter: ConfigParameter::Depth,
                min: 1,
                max: 32
            }))
        ));
    }
}

#[test]
fn empty_and_repeated_contexts() {
    let detector = WatermarkDetector::from_profile(&profile(1)).unwrap();
    let empty = detector.detect(&[]);
    assert_eq!(empty.num_scored_tokens, 0);
    assert_eq!(empty.p_value, 1.0);
    assert!(!empty.is_watermarked);

    let repeated = detector.detect(&[7, 7, 7, 7, 7, 7]);
    assert_eq!(repeated.num_scored_tokens, 5);
    assert!(repeated.score <= 5.0);
    assert!((0.0..=1.0).contains(&repeated.p_value));
}
