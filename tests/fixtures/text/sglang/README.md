# SGLang text references

These fixtures use SGLang 1.0.1 and the same Qwen3-0.6B revision, library essay
prompt and chat template settings as the [vLLM fixtures](../vllm/README.md).
The [generator](../../../reference_generators/sglang/generate_text.py) sends the
rendered prompt IDs to a local SGLang engine. Each run generates a marked
completion followed by an unmarked completion, then scores the marked text
again with different keys. All keys in these fixtures are public test values.

| Fixture | SGLang server algorithm | Keys |
| --- | --- | --- |
| [Gumbel](1.0.1/gumbel_qwen3_0_6b_generated.json) | `gumbel` | `0x2a` |
| [Dual-key Gumbel](1.0.1/dual_key_gumbel_qwen3_0_6b_generated.json) | `gumbel` with `mixing_probability = 0.5` | `0x2a`, `0x800000000000002b` |
| [SynthID](1.0.1/synthid_qwen3_0_6b_generated.json) | `synthid` | `[654, 400, 836, 123]` |

## Reading the results

- `in.token_ids` contains the original IDs for the visible completion. The
  generator checks that the visible text encodes to exactly those IDs.
  `generation.terminal_token_ids` holds any remaining special tokens.
  `generation.full_output_detection` includes those tokens.
- `in.prompt_token_ids` encodes `generation.rendered_prompt`, including the
  chat template. Gumbel uses the prompt to initialize its context. SynthID
  starts with zeros and ignores the prompt.
- Gumbel scores and p-values come from the SGLang detector's `combined` result.
  For SynthID the generator uses SGLang's CPU state and g-value functions,
  counts each eligible n-gram once per completion, and evaluates the one-sided binomial tail with SciPy. All three decisions
  use the Crustmark threshold of 0.01.
- These examples test agreement on specific outputs. They do not measure a
  false-positive rate or establish detection power for other deployments.

## Reproduction

The recorded runs used an NVIDIA RTX PRO 1000 Blackwell Generation Laptop GPU,
Python 3.12.3, PyTorch 2.15.0+cu132, Transformers 5.19.0 and SciPy 1.18.1.
SGLang used FP16, Triton attention and the PyTorch sampling backend. The seed
is the engine seed, set once per marked/unmarked pair.

Use a CUDA host with a C++ compiler and matching Python development headers.
From the repository root, run the following commands
in an isolated Python environment. The generator accepts `--model-path` for
a local copy of the pinned model revision.

```sh
uv venv --python 3.12 target/sglang-text
uv pip install --python target/sglang-text/bin/python sglang==1.0.1 scipy==1.18.1
for algorithm in gumbel dual_key_gumbel synthid; do
  target/sglang-text/bin/python tests/reference_generators/sglang/generate_text.py \
    --algorithm "$algorithm" \
    --output "target/sglang-text/${algorithm}_qwen3_0_6b_generated.json"
done
```

Sampling can vary across hardware and library versions. Review generated
outputs before replacing the fixtures. The Rust token tests run offline
without model weights. The ignored tests use the pinned Hugging Face tokenizer
to re-encode both the rendered prompt and the visible completion.

```sh
cargo test --locked --no-default-features --test text_reference sglang_generated
cargo test --locked --test text_reference sglang_generated -- --ignored
```
