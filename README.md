# Crustmark 🦀

Crustmark detects Gumbel-max and dual-key Gumbel-max watermarks in token IDs or text.
Both detectors support vLLM 0.30.0–0.35.0 with the Philox PRF.
See the [compatibility matrix](docs/compatibility.md) for verified releases and numerical tolerances.

## Detect a watermark in token IDs

Use the generated tokens and the watermark settings from the deployment.
This example reproduces the [vLLM 0.35.0 dual-key reference](tests/fixtures/vllm/0.35.0/dual_key_gumbel.json) for `basic_alpha_0.1`.

```rust
use crustmark::{
    Prf, Profile, ProviderRelease, VllmAlgorithm, VllmPrf, VllmRelease,
    WatermarkDetector, WatermarkingAlgorithm,
};

let profile = Profile {
    release: ProviderRelease::Vllm(VllmRelease::V0_35_0),
    algorithm: WatermarkingAlgorithm::Vllm(VllmAlgorithm::DualKeyGumbel { alpha: 0.1 }),
    prf: Prf::Vllm(VllmPrf::Philox),
    key: 42,
    context_width: 2,
    deduplicate_contexts: true,
    threshold: 0.01,
};

let detector = WatermarkDetector::from_profile(&profile).unwrap();
let result = detector.detect(&[7, 11, 13, 7, 11, 17]);
assert_eq!(result.num_scored_tokens, 5);
assert!((result.p_value - 0.5110813219010863).abs() < 1e-12);
assert!(!result.is_watermarked);
```

For dual-key Gumbel-max, pass the **master key** as `key`. Crustmark derives both keys internally.

For single-key Gumbel-max, use `WatermarkingAlgorithm::Vllm(VllmAlgorithm::Gumbel)`.
Run `cargo run --example basic` for a [single-key example](examples/basic.rs).

## Detect a watermark in text

Use `TextDetector::detect_text` with the same tokenizer and revision used for generation.
The [text example](examples/tokenize.rs) loads a pinned Hugging Face tokenizer with
`TextDetector::from_spec`. It accepts the same `Profile` as the token detector.
When the original token IDs are available, use them directly. Re-encoding visible
text can omit a terminal token or change token boundaries.

## License

Crustmark is licensed under the [Mozilla Public License 2.0](LICENSE).
