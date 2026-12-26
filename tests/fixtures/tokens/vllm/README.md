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

## Dual-key Gumbel

Each `dual_key_gumbel.json` contains 60 CPU detector results. The nine inputs
from the same release's `gumbel.json` are reused, including the original
single-key positive example. Its name describes the input, not the expected
dual-key decision. A tenth input, `alternating_keys_positive`, takes the
highest Philox uniform among 64 candidates, alternating keys A and B for
40 tokens. This is a synthetic token sequence.

Every input is scored with explicit `alpha` values of 0, 0.1, 0.2, 0.5, 0.8
and 1. This covers both historical defaults, both individual keys, equal
weights and a mixture favoring key B.

The recorded outputs come from the pinned vLLM Python detector and PRF
sources with Python 3.12.3 and PyTorch 2.13.0+cpu. Only the CPU detection
code was loaded, without the GPU serving stack. To regenerate with an
installed matching vLLM release, run from the repository root, for example:

```bash
python tests/reference_generators/vllm/generate_dual_key.py tests/fixtures/tokens/vllm/0.35.0/gumbel.json
```

The generator checks the original Gumbel results before writing the sibling
`dual_key_gumbel.json`. The Rust integration tests check alpha coverage and compare
each detection with the recorded outputs using the tolerances in the
[compatibility matrix](../../../../docs/compatibility.md).
