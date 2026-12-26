# Reference generators

Use the token generators to check the detector on fixed inputs and edge cases.
Use the text generators to check the full path from model inference to detection.
The Rust test suite reads the checked-in JSON files without running Python.

| Generator | Inputs and outputs | Runtime |
| --- | --- | --- |
| [vLLM dual-key](vllm/generate_dual_key.py) | Checks an existing `gumbel.json` and writes `dual_key_gumbel.json` for six alpha values | CPU, vLLM detector |
| [SGLang Gumbel](sglang/generate_gumbel.py) | Creates both Gumbel token fixtures for each pinned release | CPU, msgspec |
| [SGLang SynthID](sglang/generate_synthid.py) | Records per-token hashes, g-values and the scoring mask | CPU, PyTorch |
| [vLLM text](vllm/generate_text.py) | Generates one marked or unmarked Qwen reference per invocation | vLLM, model weights |
| [SGLang text](sglang/generate_text.py) | Generates a marked and an unmarked Qwen reference per algorithm, with a wrong-key check | SGLang, CUDA, model weights |

The original vLLM single-key token fixtures are inputs to the dual-key generator.
The [vLLM token notes](../fixtures/vllm/README.md) show how to reproduce an
individual result. For SGLang token fixtures see the
[compatibility matrix](../../docs/compatibility.md#reproduce-the-sglang-fixtures).

For model revisions, prompts and reproduction commands see the
[vLLM text notes](../text_fixtures/vllm/README.md) and
[SGLang text notes](../text_fixtures/sglang/README.md).
