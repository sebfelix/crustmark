# Crustmark for Python

Build and install a local wheel using the [workspace instructions](../../README.md).
Pass completion token IDs in generation order. Use the same release, key,
algorithm and context settings as the inference engine.

## vLLM

```python
from crustmark import VllmProfile, WatermarkDetector

profile = VllmProfile(
    release="0.35.0",
    algorithm="gumbel",
    key=42,
    context_width=2,
    deduplicate_contexts=True,
    threshold=0.01,
)
detector = WatermarkDetector(profile)
assert detector.detect([7, 11, 13, 7, 11, 17]).num_scored_tokens == 5
```

For dual-key Gumbel, use `algorithm="dual_key_gumbel"` and supply `alpha`
between zero and one, including both endpoints. vLLM ignores prompt IDs.
The engine derives the second key from the master key.

## SGLang

```python
from crustmark import SglangProfile, WatermarkDetector

profile = SglangProfile(
    release="1.0.1",
    algorithm="dual_key_gumbel",
    key=42,
    key_b=0x800000000000002B,
    mixing_probability=0.5,
    context_window=2,
    max_contexts=4096,
    threshold=0.01,
)
detector = WatermarkDetector(profile)
result = detector.detect([7, 11, 13, 7, 11, 17], prompt_token_ids=[8])
assert result.num_scored_tokens == 5
assert abs(result.p_value - 0.012278659659362416) < 1e-12
assert not result.is_watermarked
```

SGLang uses the optional prompt as initial context. The context window
ranges from 1 to 64 and the context count limit from 1 to 4096. The mixing
probability must be strictly between zero and one. For single-key Gumbel,
use `algorithm="gumbel"` and omit `key_b` and `mixing_probability`.

Reuse a detector across completions. Each call returns a frozen `Detection`
dataclass with `score`, `p_value`, `num_scored_tokens` and `is_watermarked`.
The decision is true when the p-value is at or below the threshold.

The detector validates profiles at construction. Invalid algorithm options,
context limits and thresholds raise `ValueError`. Incorrect types raise
`TypeError`. Keys must fit in an unsigned 64-bit integer and token IDs in
an unsigned 32-bit integer. Out-of-range keys and token IDs raise `OverflowError`.
