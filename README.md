# Crustmark 🦀

A Rust library for detecting text watermarks, starting with vLLM's Gumbel-max. Currently supported: vLLM 0.30.0–0.35.0 with the Philox PRF. See the [compatibility matrix](docs/compatibility.md) for verified releases and reference cases.

```rust
use crustmark::{
    Prf, Profile, ProviderRelease, VllmAlgorithm, VllmPrf, VllmRelease,
    WatermarkDetector, WatermarkingAlgorithm,
};

let profile = Profile {
    release: ProviderRelease::Vllm(VllmRelease::V0_35_0),
    algorithm: WatermarkingAlgorithm::Vllm(VllmAlgorithm::Gumbel),
    prf: Prf::Vllm(VllmPrf::Philox),
    key: 42,
    context_width: 4,
    deduplicate_contexts: true,
    threshold: 0.01,
};

let detector = WatermarkDetector::from_profile(&profile).unwrap();
let result = detector.detect(&[1, 42, 5, 69, 3, 9, 71]);
println!("p-value: {}, watermarked: {}", result.p_value, result.is_watermarked);
```

Crustmark also accepts text through `TextDetector::detect_text`. Create a `TextDetector` with `TextDetector::from_spec` to load a tokenizer from a pinned Hugging Face model repo and commit; see [the text example](examples/tokenize.rs). The tokenizer, key, and watermark settings must match generation.

## License

Crustmark is licensed under the [Mozilla Public License 2.0](LICENSE).
