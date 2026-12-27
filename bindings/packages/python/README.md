# Crustmark for Python

Build and install a local wheel using the [workspace instructions](../../README.md).
Pass completion token IDs in generation order. Match the engine release,
algorithm, keys and context settings used for generation.

## vLLM

```python
import crustmark as cm

algorithm = cm.VllmAlgorithm.gumbel(
    prf=cm.VllmPrf.PHILOX, key=42, context_width=2, deduplicate_contexts=True
)
profile = cm.VllmProfile(cm.VllmRelease.V0_35_0, algorithm, threshold=0.01)
detector = cm.WatermarkDetector.from_owned_profile(cm.Profile.from_vllm(profile))
assert detector.detect([7, 11, 13, 7, 11, 17]).num_scored_tokens == 5
```

For dual-key Gumbel, use `cm.VllmAlgorithm.dual_key_gumbel` and supply
`alpha` between zero and one, including both endpoints. vLLM derives a
second key from the master key and ignores prompt IDs during detection.

## SGLang

```python
import crustmark as cm

algorithm = cm.SglangAlgorithm.dual_key_gumbel(
    prf=cm.SglangPrf.MURMUR_HASH3,
    key_a=42,
    key_b=0x800000000000002B,
    mixing_probability=0.5,
    context_window=2,
    max_contexts=4096,
)
profile = cm.SglangProfile(cm.SglangRelease.V1_0_1, algorithm, threshold=0.01)
detector = cm.WatermarkDetector.from_owned_profile(cm.Profile.from_sglang(profile))
result = detector.detect_with_prompt([7, 11, 13, 7, 11, 17], prompt_token_ids=[8])
assert result.num_scored_tokens == 5
assert abs(result.p_value - 0.012278659659362416) < 1e-12
assert not result.is_watermarked
```

SGLang Gumbel uses the optional prompt as initial context. For single-key
Gumbel use `cm.SglangAlgorithm.gumbel` with `key`. SynthID uses
`cm.SglangAlgorithm.synth_id` with signed 64-bit layer keys, `ngram_len`,
`context_history_size` and `skip_first_ngram_calls`. It ignores prompt IDs.

## TensorRT-LLM

```python
import crustmark as cm

algorithm = cm.TensorRtLlmAlgorithm.gumbel(
    prf=cm.TensorRtLlmPrf.PHILOX,
    key=42,
    context_width=2,
    deduplicate_contexts=cm.TensorRtLlmDeduplication.SINGLE_TURN,
    deduplicate_contexts_max_history=8192,
)
profile = cm.TensorRtLlmProfile(cm.TensorRtLlmRelease.V1_4_0_RC7, algorithm, threshold=0.01)
detector = cm.WatermarkDetector.from_owned_profile(cm.Profile.from_tensor_rt_llm(profile))
tokens = [7, 11, 13, 7, 11, 17]
assert detector.detect(tokens).num_scored_tokens == 3
assert detector.detect_with_prompt(tokens, []).num_scored_tokens == 5
```

Use `detect` when the prompt is unknown. Use `detect_with_prompt` when
the prompt is known, including an explicitly empty prompt. Dual-key
detection uses `gumbel_dual_key` with the same arguments.

## Results and validation

Reuse a detector across completions. Each call returns a read-only
`Detection` with `score`, `p_value`, `num_scored_tokens` and `is_watermarked`.
The decision is true when the p-value is at or below the threshold.

Invalid detector settings currently raise `RuntimeError` during construction
([Alef #1291](https://github.com/xberg-io/alef/issues/1291)).
Gumbel keys must fit in unsigned 64-bit integers and token IDs in unsigned
32-bit integers. Out-of-range integers raise `OverflowError`. PyO3 accepts
Python booleans as integers. Algorithm representations redact keys, but
explicit serialization with `to_json()` includes them.
