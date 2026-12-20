# vLLM text references

Generate deployment references with [the vLLM generator](../../reference_generators/vllm/generate_text.py).
Run it in a Python environment with vLLM, Transformers, and the Qwen3-0.6B model available.
Point `--vllm-source` at a checkout or archive of the release commit (for vLLM 0.35.0, that is `4cc0dd4cb95e7cbe783e2532778520cfda95b914`).

From the repository root:

```bash
python tests/reference_generators/vllm/generate_text.py \
  --vllm-source /path/to/pinned-vllm --watermarking on \
  --output /tmp/vllm-watermarked.json
python tests/reference_generators/vllm/generate_text.py \
  --vllm-source /path/to/pinned-vllm --watermarking off \
  --output /tmp/vllm-unmarked.json
```

The defaults use the pinned Qwen3-0.6B model revision and the generation settings recorded in [`0.35.0/gumbel_qwen3_0_6b_generated.json`](0.35.0/gumbel_qwen3_0_6b_generated.json).
Use `--model-path` for a local model snapshot.
Each output file contains one `references` entry; review it and add it to the release fixture with the correct vLLM commit.
Then run `cargo test --locked --test text_reference -- --ignored` to check text tokenization against the pinned model tokenizer.
