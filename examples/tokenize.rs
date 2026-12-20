use crustmark::{
    Detection, Prf, Profile, ProviderRelease, TextDetector, TokenizerSpec, VllmAlgorithm::Gumbel,
    VllmPrf::Philox, VllmRelease, WatermarkingAlgorithm,
};

fn print_detection(res: &Detection, thresh: f64) {
    println!(
        "Detection returned {} (p={}, threshold={})",
        res.is_watermarked, res.p_value, thresh
    );
}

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

    let gumbel_detector = TextDetector::from_profile(&profile, tokenizer).unwrap();

    let result = gumbel_detector.detect_text(text).unwrap();
    print_detection(&result, threshold);
    let another_result = gumbel_detector.detect_text(another_text).unwrap();
    print_detection(&another_result, threshold);
}
