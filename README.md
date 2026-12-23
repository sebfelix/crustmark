# Crustmark 🦀

Crustmark detects watermarks in token IDs or text from two inference engines.

| Engine | Verified releases | Algorithms | PRF |
| --- | --- | --- | --- |
| vLLM | 0.30.0–0.35.0 | Gumbel-max and dual-key Gumbel-max | Philox |
| SGLang | 0.5.22, 0.5.23, 1.0.0, 1.0.1 | Single-key and dual-key Aaronson-Gumbel | MurmurHash3 |

See the [compatibility matrix](docs/compatibility.md) for verified releases and numerical tolerances.

## Cargo features

Choose one dependency declaration for the `[dependencies]` section of your
`Cargo.toml` based on how you obtain token IDs.

| Input | Dependency declaration |
| --- | --- |
| Generated token IDs | `crustmark = { version = "0.2", default-features = false }` |
| Text and a locally loaded tokenizer | `crustmark = { version = "0.2", default-features = false, features = ["text"] }` |
| Text and a tokenizer from the Hugging Face Hub | `crustmark = "0.2"` |

`WatermarkDetector` works in all three configurations. With all features disabled,
Crustmark skips the `tokenizers` dependency entirely.

The `text` feature adds `TextDetector::new` and `TextDetector::from_profile` for
use with an existing `tokenizers::Tokenizer`. The default `hub` feature includes
`text` and enables `TextDetector::from_spec` for loading a pinned tokenizer revision.
Disable default features when selecting `text` alone because Cargo features are additive.

## Detect a watermark in vLLM token IDs

Use the generated tokens and the watermark settings from the deployment.
This example reproduces the [vLLM 0.35.0 dual-key reference](tests/fixtures/vllm/0.35.0/dual_key_gumbel.json) for `basic_alpha_0.1`.

```rust
use crustmark::{
    Profile, VllmAlgorithm, VllmPrf, VllmProfile, VllmRelease, WatermarkDetector,
};

let profile = Profile::Vllm(VllmProfile {
    release: VllmRelease::V0_35_0,
    algorithm: VllmAlgorithm::DualKeyGumbel { alpha: 0.1 },
    prf: VllmPrf::Philox,
    key: 42,
    context_width: 2,
    deduplicate_contexts: true,
    threshold: 0.01,
});

let detector = WatermarkDetector::from_profile(&profile).unwrap();
let result = detector.detect(&[7, 11, 13, 7, 11, 17]);
assert_eq!(result.num_scored_tokens, 5);
assert!((result.p_value - 0.5110813219010863).abs() < 1e-12);
assert!(!result.is_watermarked);
```

For vLLM dual-key Gumbel-max, pass the **master key** as `key`. Crustmark derives both keys internally.

For single-key Gumbel-max, use `VllmAlgorithm::Gumbel`.
Run `cargo run --example basic` for a [single-key example](examples/basic.rs).

## Detect a watermark in SGLang token IDs

Pass the completion first and the original prompt separately. Even a short prompt lets
SGLang score the first completion token. Without a prompt, the first `context_window`
tokens provide context only. Both vLLM algorithms ignore prompt IDs.

This example reproduces the [SGLang 1.0.1 reference](tests/fixtures/sglang/1.0.1/gumbel.json)
for `short_prompt` and compares it with the same completion without a prompt.

```rust
use crustmark::{
    Profile, SglangAlgorithm, SglangPrf, SglangProfile, SglangRelease, WatermarkDetector,
};

let profile = Profile::Sglang(SglangProfile {
    release: SglangRelease::V1_0_1,
    algorithm: SglangAlgorithm::Gumbel,
    prf: SglangPrf::MurmurHash3,
    key: 42,
    context_window: 2,
    max_contexts: 4096,
    threshold: 0.01,
});

let detector = WatermarkDetector::from_profile(&profile).unwrap();
let completion = [7, 11, 13, 7, 11, 17];
let result = detector.detect_with_prompt(&completion, &[8]);
assert_eq!(result.num_scored_tokens, 5);
assert!((result.p_value - 0.08710516218965689).abs() < 1e-12);
assert_eq!(detector.detect(&completion).num_scored_tokens, 3);
```

### SGLang dual-key detection

Supply both keys from the deployment. Set `key` to key A and `key_b` to key B.
For each distinct context, SGLang selects one key. The probability of choosing
key A is controlled by `mixing_probability`, which must be strictly between 0 and 1.

This example reproduces the combined result for
[`short_prompt` with two keys](tests/fixtures/sglang/1.0.1/dual_key_gumbel.json).

```rust
use crustmark::{
    Profile, SglangAlgorithm, SglangPrf, SglangProfile, SglangRelease, WatermarkDetector,
};

let profile = Profile::Sglang(SglangProfile {
    release: SglangRelease::V1_0_1,
    algorithm: SglangAlgorithm::DualKeyGumbel {
        key_b: 0x8000_0000_0000_002B,
        mixing_probability: 0.5,
    },
    prf: SglangPrf::MurmurHash3,
    key: 42,
    context_window: 2,
    max_contexts: 4096,
    threshold: 0.01,
});

let detector = WatermarkDetector::from_profile(&profile).unwrap();
let completion = [7, 11, 13, 7, 11, 17];
let result = detector.detect_with_prompt(&completion, &[8]);
assert_eq!(result.num_scored_tokens, 5);
assert!((result.p_value - 0.012278659659362416).abs() < 1e-12);
```

## Detect a watermark in text

Use `TextDetector::detect_text` with the same tokenizer and revision used for generation.
For SGLang, call `detect_text_with_prompt(completion, prompt)` when the prompt is available.
The [text example](examples/tokenize.rs) loads a pinned Hugging Face tokenizer with
`TextDetector::from_spec`. It accepts the same `Profile` as the token detector.
When the original token IDs are available, use them directly. Re-encoding visible
text can omit a terminal token or change token boundaries.

## License

Crustmark is licensed under the [Mozilla Public License 2.0](LICENSE).
