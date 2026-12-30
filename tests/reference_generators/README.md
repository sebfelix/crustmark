# Reference generators

Use the token generators to check the detector on fixed inputs and edge cases.
Use the text generators to check the full path from model inference to detection.
The Rust test suite reads the checked-in JSON files without running Python.

- [Token fixtures](../fixtures/tokens/) contain fixed token IDs and expected results or intermediate values.
  The [vLLM](../vllm_reference.rs), [SGLang](../sglang_reference.rs), [TensorRT-LLM](../tensorrt_llm_reference.rs) and [Transformers](../transformers_reference.rs) tests check them against the Rust detectors.
- [Text fixtures](../fixtures/text/) contain generated completions, token IDs, tokenizer revisions and generation settings.
  The [text tests](../text_reference.rs) cover vLLM and SGLang.
  TensorRT-LLM and Transformers use their respective reference tests.
  All four suites score recorded IDs offline and use separate Hub tests to check re-encoding with the pinned tokenizer.

When adding a fixture, register its reference test and update the [inventory](../fixture_inventory.rs).
The vLLM and SGLang Gumbel suites share [release lists](../common/fixtures.rs) with the inventory.
Update the [required case names](../common/cases.rs) when changing a suite's controls.
Run `cargo test --locked --no-default-features --test fixture_inventory` to check paths, release metadata and case coverage without a tokenizer.

| Generator | Inputs and outputs | Runtime |
| --- | --- | --- |
| [Transformers Red-Green](transformers/README.md) | Generate CPU token and Qwen references or replay both across releases | CPU, Transformers, PyTorch, model weights only for text generation |
| [Transformers CUDA](transformers/cuda_probe.md) | Record CUDA permutations, greenlists and detector outputs, replay both GPU configurations across releases | NVIDIA GPU to record, CPU for replay |
| [vLLM Gumbel](vllm/generate_gumbel.py) | Generates single-key and dual-key fixtures for a pinned release across six dual-key weights | CPU, vLLM detector |
| [SGLang Gumbel](sglang/generate_gumbel.py) | Creates both Gumbel token fixtures for each pinned release | CPU, msgspec |
| [SGLang SynthID](sglang/generate_synthid.py) | Records per-token hashes, g-values and the scoring mask | CPU, PyTorch |
| [TensorRT-LLM Gumbel](tensorrt_llm/generate_gumbel.py) | Records Philox intermediates and both Gumbel detector outputs | CPU, NumPy, Pydantic, PyTorch |
| [TensorRT-LLM text](tensorrt_llm/generate_text.py) | Generates marked and unmarked Qwen completions and checks the wrong key | TensorRT-LLM, CUDA, model weights |
| [vLLM text](vllm/generate_text.py) | Generates one marked or unmarked Qwen reference per invocation | vLLM, model weights |
| [SGLang text](sglang/generate_text.py) | Generates a marked and an unmarked Qwen reference per algorithm, with a wrong-key check | SGLang, CUDA, model weights |

The [vLLM token notes](../fixtures/tokens/vllm/README.md) show how to reproduce both fixtures or an individual result.
For SGLang, follow the [token fixture instructions](#reproduce-the-sglang-token-fixtures).

For model revisions, prompts and reproduction commands see the [vLLM text notes](../fixtures/text/vllm/README.md), [TensorRT-LLM text notes](../fixtures/text/tensorrt_llm/README.md) and [SGLang text notes](../fixtures/text/sglang/README.md).

## Reproduce the SGLang token fixtures

Run the [Gumbel generator](sglang/generate_gumbel.py) from the repository root, then run the [SynthID generator](sglang/generate_synthid.py).
Both download and execute the pinned upstream Python modules.
No GPU or model weights are required.

```sh
uv run --python 3.12 --with msgspec==0.23.0 tests/reference_generators/sglang/generate_gumbel.py --output target/sglang-check
uv run --python 3.12 --with torch==2.11.0 tests/reference_generators/sglang/generate_synthid.py --output target/sglang-check
diff -qr tests/fixtures/tokens/sglang target/sglang-check
```

Omit `--output` to update the checked-in fixtures.
SynthID keys are signed integers in generation order.
Gumbel keys are hexadecimal strings.
The synthetic positive case selects the highest-scoring candidate from 128 token IDs at each step.
The wrong-key case reuses those IDs.
Dual-key fixtures include positive and wrong-key controls at probabilities 0.1, 0.5 and 0.9.

## Reproduce the TensorRT-LLM token fixtures

The generator uses the [NVIDIA watermark sources](https://github.com/NVIDIA/TensorRT-LLM/tree/d420e3d96405f6ed673a17a50030a7f0f5aca593/tensorrt_llm/watermark) from the v1.4.0rc7 release candidate.
It checks the SHA-256 digests of `config.py`, `prf.py` and `detector.py` before importing them.
The generator supplies a standard Python logger and a Pydantic base class to avoid initializing the GPU runtime.
The base class uses the same extra-field policy as NVIDIA's `StrictBaseModel`.
The detector and PRF run unmodified on CPU.

Run from the repository root with Python 3.12.
The latest reference run used NumPy 2.3.5, Pydantic 2.14.4 and PyTorch 2.13.0+cpu.
The command below disables optional NumPy CPU instructions on x86-64 to reproduce the original rounding of the dual-key wrong-key control.
The width-64 cases intentionally trigger NVIDIA's warning about wide contexts.

```sh
NPY_DISABLE_CPU_FEATURES=AVX512F,AVX2,FMA3 \
  python tests/reference_generators/tensorrt_llm/generate_gumbel.py \
  --cache target/tensorrt-source --output target/tensorrt-check
diff -qr tests/fixtures/tokens/tensorrt_llm target/tensorrt-check
```

Omit `--output` to update the checked-in fixtures.

- [Philox](../fixtures/tokens/tensorrt_llm/1.4.0rc7/philox.json) records the derived secondary key, context seeds and uniform values for both keys.
  Read the keys and seeds as unsigned 64-bit integers.
- [Gumbel](../fixtures/tokens/tensorrt_llm/1.4.0rc7/gumbel.json) and [dual-key Gumbel](../fixtures/tokens/tensorrt_llm/1.4.0rc7/gumbel_dual_key.json) preserve NVIDIA's field names.
  In particular, `num_scored` counts the positions used for detection.
  A null prompt skips the first `context_width` positions.
  An empty prompt allows padding from position zero.
  The `all` policy always excludes the first `context_width` positions.
- As in the vLLM fixtures, `token_ids_range_end` represents consecutive IDs starting at zero and excluding the end.
  An empty prompt ensures that all 1024 or 4096 tokens count.
  The `relaxed_threshold` control changes only the cutoff from 0.01 to 0.75, reversing both decisions for the basic input.
- Synthetic positive controls select the largest upstream uniform among 128 candidate tokens at each step.
  A fixed schedule assigns the specified fraction `alpha` of draws to the secondary key.
  Each wrong-key control reuses its paired token sequence.
  These cases exercise the detector without running model inference.
  For fixed token IDs the dual-key detector ignores `alpha`, as illustrated by the three `basic` variants.

## Statistical references

Run `uv run tests/reference_generators/generate_statistics.py` from the repository root to regenerate the [distribution tails](../data/statistics.rs).
These engine-independent unit tests use Rust literals to preserve the exact floating-point inputs near decision thresholds.
Run them with `cargo test --locked --no-default-features --lib statistics::`.

The generator checks that 80 and 120 decimal digits of precision yield the same rounded Gamma and normal probabilities.
For the fair binomial distribution it sums exact integer counts before dividing by the number of possible outcomes.
