# Transformers Red-Green CPU references

[red_green.py](red_green.py) runs the upstream [WatermarkDetector](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/generation/watermarking.py#L71)
and [WatermarkLogitsProcessor](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/generation/logits_process.py#L2441).
These fixtures characterize the Python implementation on CPU. The Rust compatibility
matrix tracks which releases the library supports.

See [CUDA references](cuda_probe.md) for GPU measurements and cross-release
detector replay. The steps below reproduce the CPU fixtures.

- [Token references](../../fixtures/tokens/transformers/5.27.1/red_green.json) cover 15 cases each for
  `lefthash` and `selfhash`. The two long cases repeat IDs 0 through 127
  32 times. Deduplicating complete windows leaves 128 scored windows for
  either scheme, compared with 4093 for LeftHash and 4094 for SelfHash
  when counting every occurrence. Six additional vectors record the seed and ordered greenlist
  for a single window. For `selfhash` that window includes the candidate token.
- [Text references](../../fixtures/text/transformers/5.27.1/red_green_qwen3_0_6b_generated.json)
  contain three greedy 96-token completions from [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca).
  Each scheme scores its marked completion with the generation key and a wrong key,
  then shares the same unmarked control. Only completion tokens enter detection.
  Generation checks that each decoded completion re-encodes to its original token IDs.

## Run the Rust checks

The default test suite checks the seeds, ordered greenlists and membership of
every vocabulary entry in the six small vectors. It also scores all 36 token
sequences, including the saved Qwen completions, without downloading a model.
The separate Hub test re-encodes each completion with the pinned tokenizer
and checks the text detector against the same reference values.

```sh
cargo test --locked --no-default-features --lib seeds_and_ordered_greenlists
cargo test --locked --no-default-features --test transformers_reference
cargo test --locked --test transformers_reference -- --ignored
```

## Reproduce

Run from the repository root with Python 3.12 and the CPU build of PyTorch.
The reference run used Python 3.12.3 on Linux x86-64. All keys are public test values.

```sh
uv venv --python 3.12 target/transformers-env
source target/transformers-env/bin/activate
uv pip install --torch-backend=cpu 'torch==2.13.0+cpu' 'transformers==5.27.1'
generator=tests/reference_generators/transformers/red_green.py
python "$generator" --check
python "$generator" --output target/transformers-check
python "$generator" --text --output target/transformers-check
diff -r tests/fixtures/tokens/transformers target/transformers-check/tokens/transformers
diff -r tests/fixtures/text/transformers target/transformers-check/text/transformers
```

Only `--text` requires model weights. Greedy generation may vary across machines.
Omitting `--output` during generation writes to the fixture directories.
For a release comparison, install the desired Transformers version in the same
environment and rerun `--check`. This replays the stored token IDs without generating text.

## Release comparison

All eight releases below produced exactly the same six greenlist vectors and
36 detector outputs on the recorded inputs with PyTorch 2.13.0+cpu. The fixtures
record the generation release, 5.27.1. CUDA uses a different permutation algorithm.

| Transformers | Source commit |
| --- | --- |
| 5.23.0 | [`52b080b`](https://github.com/huggingface/transformers/commit/52b080b6416a7897e2af90febeb4dfad22b84d19) |
| 5.24.0 | [`eeee110`](https://github.com/huggingface/transformers/commit/eeee11099135592f1d03c2871fbd3d8132e5a4d7) |
| 5.24.1 | [`e68083b`](https://github.com/huggingface/transformers/commit/e68083bdf4035ba6d75976a3b7ce15c98a61f278) |
| 5.25.0 | [`100a003`](https://github.com/huggingface/transformers/commit/100a003cfc8854ef2d743c259304ae05d4b97b1e) |
| 5.25.1 | [`377606c`](https://github.com/huggingface/transformers/commit/377606c5730cb01c00c9e45b2a64849c94caac4e) |
| 5.26.0 | [`29794f6`](https://github.com/huggingface/transformers/commit/29794f6f32e02c53c7ef47e0435fe51e5dd569cb) |
| 5.27.0 | [`dbe0f75`](https://github.com/huggingface/transformers/commit/dbe0f7546e32e2dc3fdc19123b303289908d2e90) |
| 5.27.1 | [`7c10499`](https://github.com/huggingface/transformers/commit/7c10499824af65dad91c0f7e0122ab6282d5994c) |

Earlier versions differ in ways that affect compatibility.

- [5.19.0](https://github.com/huggingface/transformers/pull/49315) counts identical
  n-grams by token values. With default settings and `ignore_repeated_ngrams=True`,
  the input `[3, 3, 3, 3]` scores once in 5.19.0 and three times in 5.18.0.
- [5.20.0](https://github.com/huggingface/transformers/pull/49496) rejects batches
  mixing sequences with and without a leading BOS token. The fixtures score one sequence at a time.
- [5.23.0](https://github.com/huggingface/transformers/pull/50123) switched to the
  normal survival function via `erfc`. For the same deduplicated example with BOS ID 1,
  the p-value changed from about 0.07405061 in 5.22.2 to 0.04163226 in 5.23.0.

## Comparing results

Use exact counts and decisions. Compare green fraction, z-score and p-value with
relative tolerance `1e-12`. The two `at_threshold` controls have exactly three green
hits out of three scored tokens. Their z-score equals 3 and the upstream decision
is false. For a p-based API, apply the same conversion to both z values and use
a strict comparison. Rounding the threshold to 0.00135 changes this decision.

All references use an explicit BOS ID. Transformers 5.27.1 raises a TypeError
for a missing BOS ID and rejects sequences no longer than the context width
after BOS stripping. Test the library's neutral result for short inputs separately.
