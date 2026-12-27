# vLLM text references

Generate deployment references with [the vLLM generator](../../../reference_generators/vllm/generate_text.py).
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

## Dual-key Gumbel

The [dual-key fixture](0.35.0/dual_key_gumbel_qwen3_0_6b_generated.json)
uses the same model revision, prompt, seed and sampling settings as the
single-key fixture. It was generated with the official vLLM 0.35.0+cpu wheel,
Python 3.12.3, PyTorch 2.14.0+cpu and Transformers 5.25.1.

To reproduce both entries with the installed wheel, run the following from
the repository root. The CPU backend used six OpenMP threads on the reference host.

```bash
export TRITON_DEFAULT_BACKEND=cpu VLLM_CPU_OMP_THREADS_BIND=nobind OMP_NUM_THREADS=6
for mode in on off; do
  python tests/reference_generators/vllm/generate_text.py \
    --algorithm dual_key_gumbel --alpha 0.1 --watermarking "$mode" \
    --output "/tmp/dual-key-$mode.json"
done
```

With watermarking off, the generator still evaluates the output with the
selected detector. The marked run also records detection with key 43.
The text tests compare the visible content and the full output including
terminal tokens separately. The optional tokenizer test re-encodes the
visible text and checks the resulting IDs before detection.

## Experimental SynthID-Text

The [SynthID-Text fixture](pr-70164-b5e5b3b/synthid_text_qwen3_0_6b_generated.json)
uses the Python sources from [vLLM PR #70164 at b5e5b3b](https://github.com/vllm-project/vllm/commit/b5e5b3bde122d857a444c9841206c96e9bbc8a51)
for sampling and detection. Native CPU extensions and the generated
`_version.py` came from the official vLLM 0.35.0+cpu wheel. The Python,
PyTorch and Transformers versions match the dual-key setup above.

The reference host used two CPU compatibility adjustments. The 0.35.0
attention scheduler accepts one head dimension, so the wrapper checked
that Qwen's key and value head dimensions matched and passed that dimension
once. The exact top-p operator was compiled separately from the snapshot's
`csrc/cpu/topk_topp_exact.cpp` with its corresponding PyTorch registration.
The watermark sampler, key derivation and detector were unchanged.

For regeneration, use a CPU build of the pinned PR commit with its matching
native extensions. Run from the Crustmark repository root. Generation may
vary with the CPU kernels and runtime.

```bash
export TRITON_DEFAULT_BACKEND=cpu VLLM_CPU_OMP_THREADS_BIND=nobind OMP_NUM_THREADS=6
for mode in on off; do
  python tests/reference_generators/vllm/generate_text.py \
    --algorithm synthid_text --depth 30 \
    --watermarking "$mode" --output "/tmp/synthid-$mode.json"
done
```

The two files correspond to the marked and unmarked entries in `references`.
Both use the same Qwen snapshot and sampling settings. The marked entry
also records detection with key 43. The detector uses Philox internally.
