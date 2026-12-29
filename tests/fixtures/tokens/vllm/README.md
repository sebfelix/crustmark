Each fixture records the vLLM release and commit used for its reference values. See the [compatibility matrix](../../../../docs/compatibility.md) for all verified releases.

For example, the `basic` case can be reproduced with vLLM [`v0.35.0`](https://github.com/vllm-project/vllm/releases/tag/v0.35.0) (commit `4cc0dd4cb95e7cbe783e2532778520cfda95b914`), Python `3.12.14`, and PyTorch `2.13.0+cpu`:

```bash
uv run --no-project --python 3.12 --with 'vllm==0.35.0' -- python - <<'PY'
from vllm.v1.watermarking import GumbelWatermarkDetector

detector = GumbelWatermarkDetector(
    key=42,
    context_width=2,
    prf="philox",
    deduplicate_contexts=True,
    p_value_threshold=0.01,
)
print(detector.detect([7, 11, 13, 7, 11, 17]))
PY
```

## Generate both token fixtures

Run the [generator](../../../reference_generators/vllm/generate_gumbel.py)
from the repository root with the matching vLLM version installed.

```bash
python tests/reference_generators/vllm/generate_gumbel.py 0.36.0
```

The generator builds the inputs from scratch and writes both JSON files under
the selected release. The recorded values use Python 3.12.14 and PyTorch
2.13.0+cpu with the pinned vLLM detector and PRF sources. The GPU serving
stack is unnecessary for detection.

Each release contains 14 single-key cases and 90 dual-key cases. The dual-key
suite runs the same 14 inputs plus one alternating-key control with explicit
`alpha` values of 0, 0.1, 0.2, 0.5, 0.8 and 1. This covers both historical
defaults, each individual key, equal weights and a mixture favoring key B.

- `gumbel_like_positive` chooses the largest Philox uniform among 64 candidates
  for 40 steps. `wrong_key` reuses these tokens with key 43 instead of 42.
  `alternating_keys_positive` alternates the two dual-key streams. These names
  describe the inputs. The expected decision depends on the detector and weight.
- `relaxed_threshold` uses the same inputs as `basic` with a cutoff of 0.75.
- `max_context_width` crosses the 256-token padding boundary with key `2**63`.
  vLLM warns about edit robustness for widths above 16.
- `sequence_1024` and `sequence_4096` exercise long sums with deduplication
  enabled and disabled, respectively. For consecutive IDs, `token_ids_range_end`
  encodes the half-open range from zero to the given end in place of `token_ids`.

The [compatibility matrix](../../../../docs/compatibility.md#vllm) documents
the p-value tolerances. Token counts and decisions must match exactly.
