use crustmark::{Profile, VllmAlgorithm, VllmPrf, VllmProfile, VllmRelease, WatermarkDetector};

fn main() {
    let threshold = 0.01;
    let profile = Profile::Vllm(VllmProfile {
        release: VllmRelease::V0_35_0,
        algorithm: VllmAlgorithm::Gumbel {
            prf: VllmPrf::Philox,
            key: 42,
            context_width: 4,
            deduplicate_contexts: true,
        },
        threshold,
    });

    let gumbal_detector = WatermarkDetector::from_profile(&profile).unwrap();
    let token_ids = [1, 42, 5, 69, 3, 9, 71];
    let result = gumbal_detector.detect(&token_ids);
    println!(
        "Detection returned {} (p={}, threshold={})",
        result.is_watermarked, result.p_value, threshold
    );
}
