Each fixture records the vLLM release and commit used for its reference values. See the [compatibility matrix](../../../docs/compatibility.md) for all verified releases.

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
