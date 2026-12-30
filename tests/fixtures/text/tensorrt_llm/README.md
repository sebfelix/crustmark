# TensorRT-LLM text references

The [generator](../../../reference_generators/tensorrt_llm/generate_text.py) runs Qwen3-0.6B at revision `c1899de289a04d12100db370d81485cdf75e47ca` through TensorRT-LLM 1.4.0rc7.
Each algorithm uses the same rendered chat prompt and seed for a marked completion and an unmarked control.
NVIDIA's `GumbelWatermarkDetector` also evaluates the marked text with key 43 in place of 42.
Every detection includes the original prompt token IDs.

The `in` and `out` fields cover the visible completion.
The generator verifies that re-encoding the text preserves the token IDs.
It records any trailing special tokens and the detector result for the full sequence under `generation`.
GPU sampling can vary across environments.

## Reproduce

Run from the repository root with TensorRT-LLM 1.4.0rc7 installed on a CUDA host.
Optionally pass `--model-path` pointing to the pinned local snapshot.

```sh
export TLLM_WORKER_USE_SINGLE_PROCESS=1
for algorithm in gumbel gumbel_dual_key; do
  python tests/reference_generators/tensorrt_llm/generate_text.py \
    --algorithm "$algorithm" \
    --output "target/tensorrt-text/${algorithm}_qwen3_0_6b_generated.json"
done
```

The token checks run offline with `cargo test --test tensorrt_llm_reference`.
Run `cargo test --test tensorrt_llm_reference -- --include-ignored` to include the tokenizer check.
This verifies the rendered prompt and completion with the pinned Hugging Face tokenizer.
