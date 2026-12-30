# Detector profiles by engine

Choose the engine that generated the completion.
Each example uses public test keys and runs on the CPU with the [token-only configuration](detection.md#cargo-features).
Use the exact settings from your deployment for real detections.

- [vLLM](#vllm)
- [SGLang](#sglang) including [SynthID](#sglang-synthid)
- [TensorRT-LLM](#tensorrt-llm)
- [Transformers](#transformers) including [CUDA generation](#tokens-generated-with-pytorch-cuda)

## vLLM

Both vLLM algorithms score the completion alone and ignore prompt IDs.
This example reproduces the [vLLM 0.35.0 dual-key reference](../tests/fixtures/tokens/vllm/0.35.0/dual_key_gumbel.json) for `basic_alpha_0.1`.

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

For both vLLM algorithms, match the generation `context_width`.
See the [vLLM limits](compatibility.md#vllm) for supported widths.

For vLLM dual-key Gumbel-max, pass the **master key** as `key`.
Crustmark derives both keys internally.

For single-key Gumbel-max, use `VllmAlgorithm::Gumbel`.
Run `cargo run --example basic` for a [single-key example](../examples/basic.rs).

## SGLang

### SGLang single-key Aaronson-Gumbel

Pass the completion first and the original prompt separately.
Even a short prompt lets SGLang score the first completion token.
Without a prompt, the first `context_window` tokens provide context only.

This example reproduces the [SGLang 1.0.1 reference](../tests/fixtures/tokens/sglang/1.0.1/gumbel.json) for `short_prompt`.
It also scores the same completion without a prompt.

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

Supply both keys from the deployment.
Set `key_a` to key A and `key_b` to key B.
For each distinct context, SGLang selects one key.
The probability of choosing key A is controlled by `mixing_probability`, which must be strictly between 0 and 1.

This example reproduces the combined result for [`short_prompt` with two keys](../tests/fixtures/tokens/sglang/1.0.1/dual_key_gumbel.json).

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

Pass only generated token IDs.
SynthID starts with a zero-filled context and ignores the prompt.
Match the deployment's key order, n-gram length, history size and initial skip setting.
The keys below are public test values from the [synthetic reference cases](../tests/fixtures/tokens/sglang/1.0.1/synthid.json).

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

The final token repeats the context `[7, 8]` and is skipped.
The score counts ones across both keys at the six scored positions.
Crustmark computes a one-sided binomial p-value.
Each eligible n-gram counts only once per detection, even when its context has left SGLang's history window.
See [SynthID compatibility](compatibility.md#synthid) for the scope of verification.

## TensorRT-LLM

**Work in progress.**
Check the [verified release](compatibility.md#verified-tensorrt-llm-release) before using this profile.

Use `TensorRtLlmAlgorithm::Gumbel` for `gumbel` or `GumbelDualKey` for `gumbel_dual_key`.
Both variants take the same fields.
The dual-key detector derives the second key and runs two tests without requiring `alpha`.
TensorRT-LLM classifies a result as watermarked when `p_value < threshold`.

```rust
use crustmark::{
    Profile, TensorRtLlmAlgorithm, TensorRtLlmDeduplication, TensorRtLlmPrf,
    TensorRtLlmProfile, TensorRtLlmRelease, WatermarkDetector,
};

let profile = Profile::TensorRtLlm(TensorRtLlmProfile {
    release: TensorRtLlmRelease::V1_4_0_RC7,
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

Use `detect` when the prompt is unknown.
An explicitly empty prompt passed to `detect_with_prompt` enables padding.
The `All` policy always skips the first `context_width` completion positions.
See [TensorRT-LLM compatibility](compatibility.md#tensorrt-llm).

## Transformers

Use the model's `vocab_size` and the generation key.
Match the seeding scheme, context width and greenlist ratio used during generation.
Match the PRF to the device used by the watermark processor.
Detection runs on the CPU for both PRFs and requires no PyTorch or CUDA installation.
Pass only the completion.
The detector ignores separately supplied prompts.

This example reproduces the [leading BOS reference](../tests/fixtures/tokens/transformers/5.27.1/red_green.json) with a small test vocabulary.
Convert the Transformers z-threshold once with `p_value_from_z_score`.
The detector uses a strict `p_value < threshold` comparison.

```rust
use crustmark::{
    DetectionDetails, Profile, TransformersAlgorithm, TransformersPrf, TransformersProfile,
    TransformersRelease, TransformersSeedingScheme, WatermarkDetector, p_value_from_z_score,
};

let profile = Profile::Transformers(TransformersProfile {
    release: TransformersRelease::V5_27_1,
    algorithm: TransformersAlgorithm::RedGreen {
        prf: TransformersPrf::TorchCpuMt19937,
        seeding_scheme: TransformersSeedingScheme::LeftHash,
        hashing_key: 15_485_863,
        vocab_size: 128,
        greenlist_ratio: 0.25,
        context_width: 1,
        ignore_repeated_ngrams: false,
        bos_token_id: Some(1),
    },
    threshold: p_value_from_z_score(3.0),
});

let detector = WatermarkDetector::from_profile(&profile).unwrap();
let result = detector.detect(&[1, 7, 11, 13, 7, 11, 17, 0, 127]);
assert_eq!(result.num_scored_tokens, 7);
assert!(!result.is_watermarked);
assert!(matches!(result.details, Some(DetectionDetails::RedGreen {
    num_green_tokens: 2, green_fraction: Some(fraction), ..
}) if fraction == 2.0 / 7.0));
```

`result.score` is the z-score.
For `TransformersSeedingScheme::SelfHash`, reuse the detector across completions to build its lookup table only once.
See [Transformers compatibility](compatibility.md#transformers) for window sizes, repeated n-grams and short inputs.

### Tokens generated with PyTorch CUDA

Set `prf` to `TransformersPrf::TorchCudaPhilox { thread_capacity: 30_720 }` for a GPU with that capacity.
Record the value at generation time on the GPU running the watermark processor.
Use this snippet with PyTorch 2.13.0.

```python
import torch

props = torch.cuda.get_device_properties(torch.cuda.current_device())
thread_capacity = props.multi_processor_count * (props.max_threads_per_multi_processor // 256) * 256
print(thread_capacity)
```

A different capacity can change detection even for a small vocabulary with SelfHash.
See [CUDA hardware and release coverage](compatibility.md#cuda-hardware-and-release-coverage) for measured capacities.
