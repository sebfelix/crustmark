# Crustmark for Python

To build and install a local wheel, follow `bindings/README.md` in the [Crustmark repository](https://github.com/sebfelix/crustmark).
Pass completion token IDs in generation order.
Match the engine release, algorithm, keys and context settings used for generation.

Use `parse()` with the exact upstream version.
A compatible patch may have no recorded commit, as in this hypothetical example.

```python
import crustmark as cm

release = cm.VllmRelease.parse("0.36.42")
assert release.version.patch == 42
assert release.commit() is None
```

Use `cm.resolve(profile)` to check compatibility.
The detector checks compatibility and numeric settings during construction.

## vLLM

```python
import crustmark as cm

algorithm = cm.VllmAlgorithm.gumbel(
    prf=cm.VllmPrf.PHILOX, key=42, context_width=2, deduplicate_contexts=True
)
profile = cm.VllmProfile(cm.VllmRelease.parse("0.36.0"), algorithm, threshold=0.01)
detector = cm.WatermarkDetector.from_profile(cm.Profile.from_vllm(profile))
assert detector.detect([7, 11, 13, 7, 11, 17]).num_scored_tokens == 5
```

Set `context_width` between 1 and 256 inclusive.
For dual-key Gumbel, use `cm.VllmAlgorithm.dual_key_gumbel` and supply `alpha` between zero and one, including both endpoints.
vLLM derives a second key from the master key and ignores prompt IDs during detection.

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
profile = cm.SglangProfile(cm.SglangRelease.parse("1.0.1"), algorithm, threshold=0.01)
detector = cm.WatermarkDetector.from_profile(cm.Profile.from_sglang(profile))
result = detector.detect_with_prompt([7, 11, 13, 7, 11, 17], prompt_token_ids=[8])
assert result.num_scored_tokens == 5
assert abs(result.p_value - 0.012278659659362416) < 1e-12
assert not result.is_watermarked
```

SGLang Gumbel uses the optional prompt as initial context.
For single-key Gumbel use `cm.SglangAlgorithm.gumbel` with `key`.
SynthID uses `cm.SglangAlgorithm.synth_id` with signed 64-bit layer keys, `ngram_len`, `context_history_size` and `skip_first_ngram_calls`.
It ignores prompt IDs.

## Transformers Red-Green

Match the permutation and seeding scheme used for generation.
This example uses CPU.
Convert a Transformers z-score threshold to a p-value before building the profile.

```python
import crustmark as cm

algorithm = cm.TransformersAlgorithm.red_green(
    prf=cm.TransformersPrf.TORCH_CPU_MT19937,
    seeding_scheme=cm.TransformersSeedingScheme.LEFT_HASH,
    hashing_key=15485863,
    vocab_size=128,
    greenlist_ratio=0.25,
    context_width=1,
    ignore_repeated_ngrams=False,
    bos_token_id=1,
)
profile = cm.TransformersProfile(
    cm.TransformersRelease.parse("5.27.1"), algorithm, cm.p_value_from_z_score(3.0)
)
detector = cm.WatermarkDetector.from_profile(cm.Profile.from_transformers(profile))
result = detector.detect([7, 11, 13, 7, 11, 17, 0, 127])
assert result.num_scored_tokens == 7
assert result.details.red_green["num_green_tokens"] == 2
assert result.details.red_green["green_fraction"] == 2 / 7
```

For PyTorch 2.13 CUDA generation, replace the CPU constant with `cm.TransformersPrf.torch_cuda_philox(thread_capacity=30_720)`, using the generating GPU's actual capacity.
Round the maximum resident threads per streaming multiprocessor down to a multiple of 256, then multiply by the number of streaming multiprocessors.
Replay runs on CPU without CUDA.
The CPU constant is available at runtime even though the generated type stub currently omits it.

## TensorRT-LLM (WIP)

Only the exact release candidate `1.4.0rc7` is supported.

```python
import crustmark as cm

algorithm = cm.TensorRtLlmAlgorithm.gumbel(
    prf=cm.TensorRtLlmPrf.PHILOX,
    key=42,
    context_width=2,
    deduplicate_contexts=cm.TensorRtLlmDeduplication.SINGLE_TURN,
    deduplicate_contexts_max_history=8192,
)
profile = cm.TensorRtLlmProfile(cm.TensorRtLlmRelease.parse("1.4.0rc7"), algorithm, threshold=0.01)
detector = cm.WatermarkDetector.from_profile(cm.Profile.from_tensor_rt_llm(profile))
tokens = [7, 11, 13, 7, 11, 17]
assert detector.detect(tokens).num_scored_tokens == 3
assert detector.detect_with_prompt(tokens, []).num_scored_tokens == 5
```

Use `detect` when the prompt is unknown.
Use `detect_with_prompt` when the prompt is known, including an explicitly empty prompt.
Dual-key detection uses `gumbel_dual_key` with the same arguments.

## Results and validation

Reuse a detector across completions.
Each call returns a read-only `Detection` with `score`, `p_value`, `num_scored_tokens` and `is_watermarked`.
vLLM and SGLang accept a p-value equal to the threshold.
TensorRT-LLM and Transformers require a strictly smaller p-value.

- Invalid version syntax raises `cm.VersionParseError`.
- `cm.resolve(profile)` raises `cm.UnsupportedReleaseError` for unsupported releases.
- It raises `cm.UnsupportedAlgorithmError` when the release lacks the requested algorithm.
- `cm.WatermarkDetector.from_profile(profile)` reports both cases as `cm.ResolveError` with the same message.
- Invalid detector settings raise `cm.BuildConfigError` during construction.

Gumbel keys must fit in unsigned 64-bit integers and token IDs in unsigned 32-bit integers.
Out-of-range integers raise `OverflowError`.
PyO3 accepts Python booleans as integers.
Algorithm representations show only the variant name.
Payload dictionaries can contain keys, so keep them out of logs.
