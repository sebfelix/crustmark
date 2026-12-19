use crustmark::{
    Prf, Profile, ProviderRelease, TokenizerSpec, VllmAlgorithm::Gumbel, VllmPrf::Philox,
    VllmRelease, WatermarkDetector, WatermarkingAlgorithm,
};

fn main() {
    let repo_id = "Qwen/Qwen3-0.6B";
    let commit = "c1899de289a04d12100db370d81485cdf75e47ca";

    let spec = TokenizerSpec {
        repo_id: repo_id.to_string(),
        commit: commit.to_string(),
    };
    let tokenizer = spec.load().unwrap();

    let threshold = 0.01;
    let profile = Profile {
        release: ProviderRelease::Vllm(VllmRelease::V0_35_0),
        algorithm: WatermarkingAlgorithm::Vllm(Gumbel),
        prf: Prf::Vllm(Philox),
        key: 42,
        context_width: 4,
        deduplicate_contexts: true,
        threshold,
    };

    let text = "This is an example text we want to tokenize!";
    let another_text = "And here is another example text!";

    let gumbel_detector = WatermarkDetector::from_profile(&profile).unwrap();
    let result = gumbel_detector.detect_text(text, &tokenizer).unwrap();
    println!(
        "Detection returned {} (p={}, threshold={})",
        result.is_watermarked, result.p_value, threshold
    );
    let result = gumbel_detector
        .detect_text(another_text, &tokenizer)
        .unwrap();
    println!(
        "Detection returned {} (p={}, threshold={})",
        result.is_watermarked, result.p_value, threshold
    );
}
