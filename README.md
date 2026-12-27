# Crustmark 🦀

Crustmark detects watermarks in token IDs or text from three inference engines.

| Engine | Verified releases | Algorithms | PRF |
| --- | --- | --- | --- |
| vLLM | 0.30.0–0.35.0 | Gumbel-max and dual-key Gumbel-max | Philox |
| SGLang | 0.5.22, 0.5.23, 1.0.0, 1.0.1 | Single-key and dual-key Aaronson-Gumbel | MurmurHash3 |
| SGLang | 1.0.1 | SynthID (`synthid`) | SynthID 64-bit hash |
| TensorRT-LLM | 1.4.0rc7 (release candidate) | Gumbel and dual-key Gumbel | Philox |

Experimental [SynthID-Text support](#experimental-synthid-text-support) targets
a pinned snapshot of [vLLM PR #70164](https://github.com/vllm-project/vllm/pull/70164)
at commit `b5e5b3b`.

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
This example reproduces the [vLLM 0.35.0 dual-key reference](tests/fixtures/tokens/vllm/0.35.0/dual_key_gumbel.json) for `basic_alpha_0.1`.

```rust
use crustmark::{
    Profile, VllmAlgorithm, VllmPrf, VllmProfile, VllmRelease, WatermarkDetector,
};

let profile = Profile::Vllm(VllmProfile {
    release: VllmRelease::V0_35_0,
    algorithm: VllmAlgorithm::DualKeyGumbel {
        prf: VllmPrf::Philox,
        key: 42,
        alpha: 0.1,
        context_width: 2,
        deduplicate_contexts: true,
    },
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

### Experimental SynthID-Text support

For the [pinned vLLM reference](tests/fixtures/tokens/vllm/pr-70164-b5e5b3b/synthid_text.json), use the following
profile. Match the tournament depth to the server configuration. The snapshot
accepts depths from 1 through 32 and defaults to 30.

```rust
use crustmark::{Profile, VllmAlgorithm, VllmPrf, VllmProfile, VllmRelease, WatermarkDetector};

let profile = Profile::Vllm(VllmProfile {
    release: VllmRelease::Pr70164B5e5b3b,
    algorithm: VllmAlgorithm::SynthIdText {
        prf: VllmPrf::Philox,
        key: 42,
        depth: 30,
        context_width: 4,
        deduplicate_contexts: true,
    },
    threshold: 0.01,
});

let detector = WatermarkDetector::from_profile(&profile).unwrap();
```

Crustmark derives the SynthID-Text key from the configured key and uses
Philox and a binomial test. This profile is incompatible with the hash-based
SynthID variants in SGLang, Hugging Face and Google implementations.

## Detect a watermark in SGLang token IDs

### SGLang single-key Aaronson-Gumbel

Pass the completion first and the original prompt separately. Even a short prompt lets
SGLang score the first completion token. Without a prompt, the first `context_window`
tokens provide context only. All vLLM algorithms ignore prompt IDs.

This example reproduces the [SGLang 1.0.1 reference](tests/fixtures/tokens/sglang/1.0.1/gumbel.json)
for `short_prompt` and compares it with the same completion without a prompt.

```rust
use crustmark::{
    Profile, SglangAlgorithm, SglangPrf, SglangProfile, SglangRelease, WatermarkDetector,
};

let profile = Profile::Sglang(SglangProfile {
    release: SglangRelease::V1_0_1,
    algorithm: SglangAlgorithm::Gumbel {
        prf: SglangPrf::MurmurHash3,
        key: 42,
        context_window: 2,
        max_contexts: 4096,
    },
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

Supply both keys from the deployment. Set `key_a` to key A and `key_b` to key B.
For each distinct context, SGLang selects one key. The probability of choosing
key A is controlled by `mixing_probability`, which must be strictly between 0 and 1.

This example reproduces the combined result for
[`short_prompt` with two keys](tests/fixtures/tokens/sglang/1.0.1/dual_key_gumbel.json).

```rust
use crustmark::{
    Profile, SglangAlgorithm, SglangPrf, SglangProfile, SglangRelease, WatermarkDetector,
};

let profile = Profile::Sglang(SglangProfile {
    release: SglangRelease::V1_0_1,
    algorithm: SglangAlgorithm::DualKeyGumbel {
        prf: SglangPrf::MurmurHash3,
        key_a: 42,
        key_b: 0x8000_0000_0000_002B,
        mixing_probability: 0.5,
        context_window: 2,
        max_contexts: 4096,
    },
    threshold: 0.01,
});

let detector = WatermarkDetector::from_profile(&profile).unwrap();
let completion = [7, 11, 13, 7, 11, 17];
let result = detector.detect_with_prompt(&completion, &[8]);
assert_eq!(result.num_scored_tokens, 5);
assert!((result.p_value - 0.012278659659362416).abs() < 1e-12);
```

### SGLang SynthID

Pass only generated token IDs. SynthID starts with a zero-filled context and
ignores the prompt. Match the deployment's key order, n-gram length, history
size and initial skip setting. The keys below are public test values from the
[synthetic reference cases](tests/fixtures/tokens/sglang/1.0.1/synthid.json).

```rust
use crustmark::{Profile, SglangAlgorithm, SglangProfile, SglangRelease, WatermarkDetector};

let profile = Profile::Sglang(SglangProfile {
    release: SglangRelease::V1_0_1,
    algorithm: SglangAlgorithm::SynthId {
        keys: vec![1, 2],
        ngram_len: 3,
        context_history_size: 4,
        skip_first_ngram_calls: false,
    },
    threshold: 0.01,
});
let detector = WatermarkDetector::from_profile(&profile).unwrap();
let result = detector.detect(&[2, 1, 7, 8, 7, 8, 9]);
assert_eq!(result.num_scored_tokens, 6);
assert_eq!(result.score, 6.0);
assert!((result.p_value - 2510.0 / 4096.0).abs() < 1e-12);
assert!(!result.is_watermarked);
```

The final token repeats the context `[7, 8]` and is skipped. The score counts
ones across both keys at the six scored positions. Crustmark computes a
one-sided binomial p-value. Each eligible n-gram counts only once per detection,
even when its context has left SGLang's history window. See [SynthID compatibility](docs/compatibility.md#synthid)
for the scope of verification.

## Detect a watermark in TensorRT-LLM token IDs

Use `TensorRtLlmAlgorithm::Gumbel` for `gumbel` or `GumbelDualKey` for
`gumbel_dual_key`. Both variants take the same fields. The dual-key detector
derives the second key and runs two tests without requiring `alpha`.
TensorRT-LLM classifies a result as watermarked when `p_value < threshold`.

```rust
use crustmark::{
    Profile, TensorRtLlmAlgorithm, TensorRtLlmDeduplication, TensorRtLlmPrf,
    TensorRtLlmProfile, TensorRtLlmRelease, WatermarkDetector,
};

let profile = Profile::TensorRtLlm(TensorRtLlmProfile {
    release: TensorRtLlmRelease::V1_4_0Rc7,
    algorithm: TensorRtLlmAlgorithm::GumbelDualKey {
        prf: TensorRtLlmPrf::Philox,
        key: 42,
        context_width: 2,
        deduplicate_contexts: TensorRtLlmDeduplication::SingleTurn,
        deduplicate_contexts_max_history: Some(8192),
    },
    threshold: 0.01,
});
let detector = WatermarkDetector::from_profile(&profile).unwrap();
let ids = [7, 11, 13, 7, 11, 17];
let result = detector.detect(&ids);
assert_eq!(result.num_scored_tokens, 3);
assert!((result.p_value - 0.5738796435271054).abs() < 1e-12);
assert_eq!(detector.detect_with_prompt(&ids, &[]).num_scored_tokens, 5);
```

Use `detect` when the prompt is unknown. An explicitly empty prompt passed to
`detect_with_prompt` enables padding. The `All` policy always skips the first
`context_width` completion positions. See [TensorRT-LLM compatibility](docs/compatibility.md#tensorrt-llm).

## Detect a watermark in text

Use `TextDetector::detect_text` with the same tokenizer and revision used for generation.
For SGLang Gumbel and TensorRT-LLM, call `detect_text_with_prompt(completion, prompt)` when the prompt is available.
The [text example](examples/tokenize.rs) loads a pinned Hugging Face tokenizer with
`TextDetector::from_spec`. It accepts the same `Profile` as the token detector.
When the original token IDs are available, use them directly. Re-encoding visible
text can omit a terminal token or change token boundaries.

## Benchmarks

Run all 56 [Criterion benchmarks](benches/detection.rs) from the repository root.
The suite uses stored token IDs and requires no tokenizer or model download.

```sh
cargo bench --locked --no-default-features --bench detection
```

To run only the Qwen cases, append `-- qwen` to the command.
To run only the seven vLLM SynthID-Text cases, append `-- vllm_synthid_text`.
Open `target/criterion/report/index.html` to explore the results.

| Scenario | Input tokens | Input sequence |
| --- | --- | --- |
| `unique` | 100, 1,000, 4,096 | Consecutive IDs starting at zero |
| `repeated` | 100, 1,000, 4,096 | IDs 0 through 15 repeated cyclically to exercise context deduplication |
| `qwen` | 400 | The unmarked essay from the [Qwen3-0.6B fixture](tests/fixtures/text/vllm/0.35.0/gumbel_qwen3_0_6b_generated.json) |

Each scenario runs on eight profiles. The six Gumbel profiles cover single-key
and dual-key detection for vLLM 0.35.0, SGLang 1.0.1 and TensorRT-LLM 1.4.0rc7.
SGLang 1.0.1 SynthID uses eight keys. Experimental vLLM SynthID-Text uses
the [pinned snapshot](#experimental-synthid-text-support) with a tournament depth of 30.

Criterion times one `WatermarkDetector::detect` call without a
prompt. Detector construction, JSON parsing and input preparation happen
outside the timed loop.

Throughput counts all input tokens, including those skipped during scoring.
All profiles use four-token contexts. Gumbel scores each distinct context once.
For `repeated`, vLLM scores 20 positions including four with padding.
SGLang Gumbel and TensorRT-LLM use the first four tokens as context only and score 16 positions.
SGLang SynthID starts with four zeros and retains 1,024 context hashes. The first
input token is zero, so the first two positions share the same context.

CI compiles the benchmarks without running them. For performance comparisons,
run both revisions on the same machine under similar load.

## License

Crustmark is licensed under the [Mozilla Public License 2.0](LICENSE).
