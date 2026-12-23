use crustmark::{
    Profile, SglangAlgorithm, SglangPrf, SglangProfile, SglangRelease, WatermarkDetector,
};

fn detector(context_window: usize, max_contexts: usize) -> WatermarkDetector {
    WatermarkDetector::from_profile(&Profile::Sglang(SglangProfile {
        release: SglangRelease::V1_0_1,
        algorithm: SglangAlgorithm::Gumbel,
        prf: SglangPrf::MurmurHash3,
        key: 42,
        context_window,
        max_contexts,
        threshold: 0.01,
    }))
    .unwrap()
}

// SGLang v1.0.1, WatermarkDetector.detect_tokens without prompt IDs.
#[test]
fn skips_initial_window_and_repeated_contexts() {
    let result = detector(2, 4096).detect(&[7, 11, 13, 7, 11, 17]);
    assert_eq!(result.num_scored_tokens, 3);
    assert!((result.score - 1.8255205406194663).abs() < 1e-12);
    assert!((result.p_value - 0.7237778455938728).abs() < 1e-12);
    assert!(!result.is_watermarked);
}

#[test]
fn limit_counts_only_distinct_contexts() {
    let result = detector(1, 2).detect(&[1, 1, 2, 3, 4]);
    assert_eq!(result.num_scored_tokens, 2);
    assert!((result.score - 2.368422108016541).abs() < 1e-12);
    assert!((result.p_value - 0.31537978790662663).abs() < 1e-12);
}
