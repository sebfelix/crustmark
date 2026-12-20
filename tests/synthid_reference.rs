use crustmark::{
    Prf, Profile, ProviderRelease, VllmAlgorithm, VllmPrf, VllmRelease, WatermarkDetector,
    WatermarkingAlgorithm,
};

// vLLM PR #70164, head b5e5b3b: synthid-text-philox-key42-cw4.
const TOKENS: &[u32] = &[
    46, 42, 38, 34, 40, 86, 36, 46, 24, 17, 76, 2, 26, 82, 82, 32, 49, 70, 5, 101, 121, 22, 50, 35,
    116, 69, 40, 69, 118, 36, 103, 72, 55, 98, 62, 97, 61, 25, 10, 81, 119, 119, 115, 51, 124, 120,
    102, 120, 84, 34, 30, 86, 100, 18, 88, 95, 80, 1, 90, 79, 99, 99, 60, 48,
];

fn profile(depth: u8) -> Profile {
    Profile {
        release: ProviderRelease::Vllm(VllmRelease::Pr70164B5e5b3b),
        algorithm: WatermarkingAlgorithm::Vllm(VllmAlgorithm::SynthidText { depth }),
        prf: Prf::Vllm(VllmPrf::Philox),
        key: 42,
        context_width: 4,
        deduplicate_contexts: true,
        threshold: 0.01,
    }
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
fn rejects_invalid_depth() {
    use crustmark::{BuildError, ConfigError};
    for depth in [0, 33] {
        assert!(matches!(
            WatermarkDetector::from_profile(&profile(depth)),
            Err(BuildError::Config(ConfigError::InvalidDepth))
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
