# Compatibility

Choose the profile for the engine and release that generated the tokens.
Releases share a scheme ID when their algorithm and PRF semantics match.
The tables list the inner variants of each provider’s `SchemeId`.

**Compatible** means that `resolve(&profile)` can select a scheme for the given
release, algorithm and PRF. The [supported ranges](../README.md) include
stable patches up to the exclusive upper bound. For example, SGLang `1.0.0`
supports both Gumbel algorithms. SynthID starts at `1.0.1`. A later patch
in the same minor series inherits support unless an explicit exception applies.
The gap between SGLang `0.5.x` and `1.0.x` remains unsupported.

**Verified** means that Crustmark matches reference cases evaluated with the linked
upstream commit. Token counts and decisions must match exactly. Scores and p-values
use a relative tolerance of `1e-12` unless specified below.
Use `profile.commit()` to retrieve the recorded commit. A patch with no recorded
commit returns `None` and retains its exact version. It never inherits another
patch's commit.

All Gumbel detectors use `spec_math::cephes64::igamc` to compute Gamma
upper-tail probabilities for both integer and fractional shapes. This avoids
summing a series of log terms for long sequences. Rounding can differ from
upstream and affect decisions extremely close to a threshold.

## vLLM

The [vLLM tests](../tests/vllm_reference.rs) compare the detector output with the
recorded token count, score, p-value and decision. Both algorithms ignore prompt IDs.

Crustmark limits `context_width` to `1..=256` for both vLLM algorithms. This
bounds the initial padding to 2 KiB and limits the work per scored token.
The upper bound is specific to Crustmark. Detector construction rejects
larger widths with `ConfigError::OutOfRange` before allocating the padding.

For integer Gamma shapes, vLLM accumulates log terms. On the 4096-token
inputs the largest relative p-value difference was about `3.26e-11`.
The [token tests](../tests/fixtures/tokens/vllm/README.md) allow `5e-11` for
integer-shape p-values with at least 1024 scored tokens.

For `dual_key_gumbel` with `alpha` outside the set {0, 0.5, 1}, vLLM uses
PyTorch’s `gammaincc`. On the recorded inputs the largest relative p-value
difference was about `1.08e-9`. The test allows `2e-9` for these p-values only.

This matrix covers stable vLLM releases.
For each algorithm, all seven releases agree on the recorded inputs and share a scheme ID. Supply `alpha` explicitly for dual-key Gumbel. The vLLM detector default was `0.2` in 0.30.0 and 0.31.0 and changed to `0.1` in 0.32.0.

| Release | Algorithm | PRF | Scheme ID | vLLM commit | Reference fixture | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 0.30.0 | `gumbel` | `philox` | `VllmSchemeId::GumbelPhiloxV1` | [`ced6857`](https://github.com/vllm-project/vllm/commit/ced6857afa0ea7b2e3f0846a62e1394e90f15607) | [14 cases](../tests/fixtures/tokens/vllm/0.30.0/gumbel.json) | Verified |
| 0.31.0 | `gumbel` | `philox` | `VllmSchemeId::GumbelPhiloxV1` | [`db9527a`](https://github.com/vllm-project/vllm/commit/db9527a46873454610df6dbedf79a36d6bf1a7f6) | [14 cases](../tests/fixtures/tokens/vllm/0.31.0/gumbel.json) | Verified |
| 0.32.0 | `gumbel` | `philox` | `VllmSchemeId::GumbelPhiloxV1` | [`5df63a7`](https://github.com/vllm-project/vllm/commit/5df63a7203cdb9328d824a27b682e77c7b9928be) | [14 cases](../tests/fixtures/tokens/vllm/0.32.0/gumbel.json) | Verified |
| 0.33.0 | `gumbel` | `philox` | `VllmSchemeId::GumbelPhiloxV1` | [`4ba787e`](https://github.com/vllm-project/vllm/commit/4ba787ec9959e566d3b587a796dff07673324da5) | [14 cases](../tests/fixtures/tokens/vllm/0.33.0/gumbel.json) | Verified |
| 0.34.0 | `gumbel` | `philox` | `VllmSchemeId::GumbelPhiloxV1` | [`62d4bc3`](https://github.com/vllm-project/vllm/commit/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca) | [14 cases](../tests/fixtures/tokens/vllm/0.34.0/gumbel.json) | Verified |
| 0.35.0 | `gumbel` | `philox` | `VllmSchemeId::GumbelPhiloxV1` | [`4cc0dd4`](https://github.com/vllm-project/vllm/commit/4cc0dd4cb95e7cbe783e2532778520cfda95b914) | [14 cases](../tests/fixtures/tokens/vllm/0.35.0/gumbel.json) | Verified |
| 0.36.0 | `gumbel` | `philox` | `VllmSchemeId::GumbelPhiloxV1` | [`770a0d5`](https://github.com/vllm-project/vllm/commit/770a0d5eab903ce8c34f7fd24334cb190dabae94) | [14 cases](../tests/fixtures/tokens/vllm/0.36.0/gumbel.json) | Verified |
| 0.30.0 | `dual_key_gumbel` | `philox` | `VllmSchemeId::DualKeyGumbelPhiloxV1` | [`ced6857`](https://github.com/vllm-project/vllm/commit/ced6857afa0ea7b2e3f0846a62e1394e90f15607) | [90 cases](../tests/fixtures/tokens/vllm/0.30.0/dual_key_gumbel.json) | Verified |
| 0.31.0 | `dual_key_gumbel` | `philox` | `VllmSchemeId::DualKeyGumbelPhiloxV1` | [`db9527a`](https://github.com/vllm-project/vllm/commit/db9527a46873454610df6dbedf79a36d6bf1a7f6) | [90 cases](../tests/fixtures/tokens/vllm/0.31.0/dual_key_gumbel.json) | Verified |
| 0.32.0 | `dual_key_gumbel` | `philox` | `VllmSchemeId::DualKeyGumbelPhiloxV1` | [`5df63a7`](https://github.com/vllm-project/vllm/commit/5df63a7203cdb9328d824a27b682e77c7b9928be) | [90 cases](../tests/fixtures/tokens/vllm/0.32.0/dual_key_gumbel.json) | Verified |
| 0.33.0 | `dual_key_gumbel` | `philox` | `VllmSchemeId::DualKeyGumbelPhiloxV1` | [`4ba787e`](https://github.com/vllm-project/vllm/commit/4ba787ec9959e566d3b587a796dff07673324da5) | [90 cases](../tests/fixtures/tokens/vllm/0.33.0/dual_key_gumbel.json) | Verified |
| 0.34.0 | `dual_key_gumbel` | `philox` | `VllmSchemeId::DualKeyGumbelPhiloxV1` | [`62d4bc3`](https://github.com/vllm-project/vllm/commit/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca) | [90 cases](../tests/fixtures/tokens/vllm/0.34.0/dual_key_gumbel.json) | Verified |
| 0.35.0 | `dual_key_gumbel` | `philox` | `VllmSchemeId::DualKeyGumbelPhiloxV1` | [`4cc0dd4`](https://github.com/vllm-project/vllm/commit/4cc0dd4cb95e7cbe783e2532778520cfda95b914) | [90 cases](../tests/fixtures/tokens/vllm/0.35.0/dual_key_gumbel.json) | Verified |
| 0.36.0 | `dual_key_gumbel` | `philox` | `VllmSchemeId::DualKeyGumbelPhiloxV1` | [`770a0d5`](https://github.com/vllm-project/vllm/commit/770a0d5eab903ce8c34f7fd24334cb190dabae94) | [90 cases](../tests/fixtures/tokens/vllm/0.36.0/dual_key_gumbel.json) | Verified |

## SGLang

Both Aaronson-Gumbel variants use up to the last `context_window` prompt tokens as
initial context. Any nonempty prompt enables scoring from the first completion token.
Without a prompt, scoring starts after a full window. The detector scores only the
first occurrence of each context and stops after `max_contexts` distinct contexts.

For dual-key detection, supply two explicit keys and a `mixing_probability` strictly
between 0 and 1. SGLang hashes both keys and the context hash to obtain a 32-bit
value. It selects key A for values below `floor(mixing_probability * 2^32)` and
key B otherwise. Crustmark exposes the combined statistics. The fixtures also
retain SGLang's per-key statistics for reference.

The [SGLang Gumbel tests](../tests/sglang_reference.rs) compare the count, score and p-value
with the `combined` result of SGLang's `detect_tokens`. SGLang reports no threshold
decision, so the tests derive it from the reference p-value using `p <= 0.01`.
For `default_limit` (4096 contexts), the measured relative p-value differences
were about `3.52e-12` for single-key and `2.88e-12` for dual-key across all four
releases. Only the p-value in this case allows a relative tolerance of `1e-11`.

| Release | Algorithm | PRF | Scheme ID | SGLang commit | Reference fixture | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 0.5.22 | `gumbel` | `MurmurHash3` | `SglangSchemeId::GumbelMurmurHash3V1` | [`baa9bef`](https://github.com/sgl-project/sglang/commit/baa9befa381511cd4d56f83980951e5a45fffc6d) | [16 cases](../tests/fixtures/tokens/sglang/0.5.22/gumbel.json) | Verified |
| 0.5.23 | `gumbel` | `MurmurHash3` | `SglangSchemeId::GumbelMurmurHash3V1` | [`297e54f`](https://github.com/sgl-project/sglang/commit/297e54fd105e974cdf401e5b4d20253a22c16f90) | [16 cases](../tests/fixtures/tokens/sglang/0.5.23/gumbel.json) | Verified |
| 1.0.0 | `gumbel` | `MurmurHash3` | `SglangSchemeId::GumbelMurmurHash3V1` | [`168f85b`](https://github.com/sgl-project/sglang/commit/168f85b3a1d85935da845cef2dd7fdd777329db1) | [16 cases](../tests/fixtures/tokens/sglang/1.0.0/gumbel.json) | Verified |
| 1.0.1 | `gumbel` | `MurmurHash3` | `SglangSchemeId::GumbelMurmurHash3V1` | [`48602b7`](https://github.com/sgl-project/sglang/commit/48602b700b00aab999a28a1925c8012bec4c604a) | [16 cases](../tests/fixtures/tokens/sglang/1.0.1/gumbel.json) | Verified |
| 0.5.22 | `dual_key_gumbel` | `MurmurHash3` | `SglangSchemeId::DualKeyGumbelMurmurHash3V1` | [`baa9bef`](https://github.com/sgl-project/sglang/commit/baa9befa381511cd4d56f83980951e5a45fffc6d) | [20 cases](../tests/fixtures/tokens/sglang/0.5.22/dual_key_gumbel.json) | Verified |
| 0.5.23 | `dual_key_gumbel` | `MurmurHash3` | `SglangSchemeId::DualKeyGumbelMurmurHash3V1` | [`297e54f`](https://github.com/sgl-project/sglang/commit/297e54fd105e974cdf401e5b4d20253a22c16f90) | [20 cases](../tests/fixtures/tokens/sglang/0.5.23/dual_key_gumbel.json) | Verified |
| 1.0.0 | `dual_key_gumbel` | `MurmurHash3` | `SglangSchemeId::DualKeyGumbelMurmurHash3V1` | [`168f85b`](https://github.com/sgl-project/sglang/commit/168f85b3a1d85935da845cef2dd7fdd777329db1) | [20 cases](../tests/fixtures/tokens/sglang/1.0.0/dual_key_gumbel.json) | Verified |
| 1.0.1 | `dual_key_gumbel` | `MurmurHash3` | `SglangSchemeId::DualKeyGumbelMurmurHash3V1` | [`48602b7`](https://github.com/sgl-project/sglang/commit/48602b700b00aab999a28a1925c8012bec4c604a) | [20 cases](../tests/fixtures/tokens/sglang/1.0.1/dual_key_gumbel.json) | Verified |
| 1.0.1 | `synthid` | SynthID 64-bit hash | `SglangSchemeId::SynthIdV1` | [`48602b7`](https://github.com/sgl-project/sglang/commit/48602b700b00aab999a28a1925c8012bec4c604a) | [11 cases](../tests/fixtures/tokens/sglang/1.0.1/synthid.json) | Hashes, g-values and mask verified |

### SynthID

The [reference generator](../tests/reference_generators/sglang/generate_synthid.py)
runs SGLang's CPU implementation. Tests compare initialization vectors, context
hashes, per-key bits and the scoring mask exactly. The mask excludes recent
repeated contexts. Repeats still refresh the history. With
`skip_first_ngram_calls`, the first `ngram_len - 1` positions contribute
neither scores nor history entries.

After applying SGLang's mask, Crustmark counts each eligible pair of context
hash and token ID once per completion. A repeated n-gram yields the same bits
even after its context leaves the history. Counting it again would inflate the
number of independent trials. A masked occurrence never prevents a later
eligible occurrence from scoring.

Crustmark computes the p-value and decision locally. For `k` observed ones
among `n = num_scored_tokens * keys.len()` bits, it uses the upper tail
`P(X >= k)` for `X ~ Binomial(n, 0.5)`. With no scored tokens the p-value is 1.
The model assumes independent fair bits under the null hypothesis.
Check the false-positive rate on representative unwatermarked outputs,
especially for long or repetitive completions.

### Generated text

The [SGLang text references](../tests/fixtures/text/sglang/README.md) cover
Qwen3-0.6B completions with watermarking enabled and disabled for all three
algorithms. The [text tests](../tests/text_reference.rs) check original token IDs,
wrong keys and, with the pinned tokenizer, re-encoded text. The SynthID
reference p-values are computed separately with SciPy.

### Reproduce the SGLang fixtures

Run the [Gumbel generator](../tests/reference_generators/sglang/generate_gumbel.py) from
the repository root, then run the SynthID generator. Both download and execute
the pinned upstream Python modules. No GPU or model weights are required.

```sh
uv run --python 3.12 --with msgspec==0.23.0 tests/reference_generators/sglang/generate_gumbel.py --output target/sglang-check
uv run --python 3.12 --with torch==2.11.0 tests/reference_generators/sglang/generate_synthid.py --output target/sglang-check
diff -qr tests/fixtures/tokens/sglang target/sglang-check
```

Omit `--output` to update the checked-in fixtures. SynthID keys are signed integers in generation order. Gumbel keys are
hexadecimal strings. The synthetic positive case selects the highest-scoring
candidate from 128 token IDs at each step. The wrong-key case reuses those IDs. Dual-key
fixtures include positive and wrong-key controls at probabilities 0.1, 0.5 and 0.9.

## TensorRT-LLM

**Work in progress.** Only `1.4.0rc7` is enabled. Other candidates and the stable
`1.4.0` release require separate verification before they can be enabled.

The [integration tests](../tests/tensorrt_llm_reference.rs) compare token counts,
scores, p-values and decisions with NVIDIA's [CPU detector](https://github.com/NVIDIA/TensorRT-LLM/blob/d420e3d96405f6ed673a17a50030a7f0f5aca593/tensorrt_llm/watermark/detector.py).
Verification covers synthetic token controls and [Qwen3-0.6B completions](../tests/fixtures/text/tensorrt_llm/README.md)
generated by the pinned release candidate. Both algorithms include a marked
completion, a wrong-key check on the same tokens and an unmarked completion.
The [generator notes](../tests/reference_generators/README.md#reproduce-the-tensorrt-llm-token-fixtures)
describe reproduction and the seven additional Philox reference cases.

| Release | Algorithm | PRF | Scheme ID | Reference fixture | Status |
| --- | --- | --- | --- | --- | --- |
| 1.4.0rc7 | `gumbel` | `philox` | `TensorRtLlmSchemeId::GumbelPhiloxV1` | [25 cases](../tests/fixtures/tokens/tensorrt_llm/1.4.0rc7/gumbel.json) | Verified |
| 1.4.0rc7 | `gumbel_dual_key` | `philox` | `TensorRtLlmSchemeId::GumbelDualKeyPhiloxV1` | [35 cases](../tests/fixtures/tokens/tensorrt_llm/1.4.0rc7/gumbel_dual_key.json) | Verified |

Without a prompt, scoring starts after `context_width` completion tokens.
With a known prompt, the detector pads missing positions with `u32::MAX`.
`None` permits repeated contexts, `SingleTurn` checks the current completion,
and `All` also searches the prompt and skips the first `context_width`
completion tokens. Skipped positions refresh the history. A history limit of
`None` retains all positions.

For `n` scored tokens, the single-key test uses the upper tail of a unit-scale
Gamma distribution with shape `n` at the primary score. Dual-key detection
also tests the sum of both scores at shape `2n`. The corrected p-value is
`min(1, 2 * min(p_primary, p_both))`. The reported score is the primary
score if its p-value is smaller or tied, otherwise the mean of both scores.
The generation parameter `alpha` is unnecessary. The decision uses a strict
threshold comparison. With no scored tokens the score is zero and the p-value is one.

## Transformers

Crustmark reproduces PyTorch CPU and CUDA Red-Green permutations on the CPU.
Select `TransformersPrf::TorchCpuMt19937` or
`TransformersPrf::TorchCudaPhilox { thread_capacity }` to match generation.
Transformers SynthID and Bayesian detection are outside this compatibility matrix.

| Seeding scheme | CPU scheme ID | CUDA scheme ID | Window at width 3 | Seed input |
| --- | --- | --- | --- | --- |
| `lefthash` | `RedGreenLeftHashTorchCpuV1` | `RedGreenLeftHashTorchCudaV1` | `[a, b, c, target]` | `c` |
| `selfhash` | `RedGreenSelfHashTorchCpuV1` | `RedGreenSelfHashTorchCudaV1` | `[a, b, target]` | `[a, b, target]` |

### CUDA hardware and release coverage

Hardware tests used Transformers 5.27.1 and PyTorch 2.13.0+cu130.
All 12 permutations and 12 processor windows matched on each device,
including three nontrivial tie shuffles and two SelfHash lookup tables.

| GPU report | Devices checked for permutations and windows | SMs | Threads per SM | Thread capacity |
| --- | ---: | ---: | ---: | ---: |
| [RTX PRO 1000 Blackwell laptop](../tests/reference_generators/transformers/cuda.rtx-pro-1000.json) | 1 | 20 | 1,536 | 30,720 |
| [Quadro RTX 6000](../tests/reference_generators/transformers/cuda.quadro-rtx-6000.json) | 3 | 72 | 1,024 | 73,728 |

We also ran the full Transformers detector on one device of each type.
Rust matched all ten cases on each GPU. Four inputs produced different
green token counts across devices. For `selfhash_positive`, six copies of
token 14 at vocabulary size 32 yielded six green hits on the laptop and
none on the Quadro. At a z-score threshold of 3 the laptop classified
the sequence as watermarked and the Quadro did not.

Other PyTorch versions and GPU geometries have no direct hardware verification.
The Transformers release range alone cannot establish PyTorch RNG compatibility.

For PyTorch 2.13, the [distribution kernel](https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/aten/src/ATen/native/cuda/DistributionTemplates.h#L50-L87)
uses complete blocks of 256 threads. Compute `thread_capacity` as
`SM count × floor(maximum resident threads per SM / 256) × 256` for the
device used during generation. The [Python snippet](../README.md#tokens-generated-with-pytorch-cuda)
reads both values. A positive but incorrect capacity can silently change the
permutation. SelfHash also permutes 1,000,003 entries before scoring any tokens.

For each release listed below we ran the upstream processor and detector
on CPU with both recorded thread capacities. We replaced only `torch.randperm` with
the [CUDA model](../tests/reference_generators/transformers/cuda_probe.md).
For each capacity, all 12 processor windows and ten detector outputs matched
the corresponding GPU measurements across releases. The original
[laptop CPU replay](../tests/fixtures/tokens/transformers/5.27.1/red_green_cuda.json)
also matches the laptop measurements exactly.

### PyTorch CPU reference results

With PyTorch 2.13.0+cpu, both schemes produced identical results across the eight releases below for
their respective [token cases](../tests/fixtures/tokens/transformers/5.27.1/red_green.json)
and [Qwen completions](../tests/fixtures/text/transformers/5.27.1/red_green_qwen3_0_6b_generated.json).
The [Rust tests](../tests/transformers_reference.rs) use the shared 5.27.1
fixtures. The [Python generator](../tests/reference_generators/transformers/README.md)
replays all 36 detection cases and six seed and greenlist vectors against each release.

| Release | Transformers commit | LeftHash | SelfHash |
| --- | --- | --- | --- |
| 5.23.0 | [`52b080b`](https://github.com/huggingface/transformers/commit/52b080b6416a7897e2af90febeb4dfad22b84d19) | Verified | Verified |
| 5.24.0 | [`eeee110`](https://github.com/huggingface/transformers/commit/eeee11099135592f1d03c2871fbd3d8132e5a4d7) | Verified | Verified |
| 5.24.1 | [`e68083b`](https://github.com/huggingface/transformers/commit/e68083bdf4035ba6d75976a3b7ce15c98a61f278) | Verified | Verified |
| 5.25.0 | [`100a003`](https://github.com/huggingface/transformers/commit/100a003cfc8854ef2d743c259304ae05d4b97b1e) | Verified | Verified |
| 5.25.1 | [`377606c`](https://github.com/huggingface/transformers/commit/377606c5730cb01c00c9e45b2a64849c94caac4e) | Verified | Verified |
| 5.26.0 | [`29794f6`](https://github.com/huggingface/transformers/commit/29794f6f32e02c53c7ef47e0435fe51e5dd569cb) | Verified | Verified |
| 5.27.0 | [`dbe0f75`](https://github.com/huggingface/transformers/commit/dbe0f7546e32e2dc3fdc19123b303289908d2e90) | Verified | Verified |
| 5.27.1 | [`7c10499`](https://github.com/huggingface/transformers/commit/7c10499824af65dad91c0f7e0122ab6282d5994c) | Verified | Verified |

### Inputs and scoring

- Use the model's vocabulary size. Both profiles currently require
  `0 < vocab_size < u32::MAX / 20`. The greenlist contains the first
  `floor(vocab_size * greenlist_ratio)` entries of the seeded permutation.
  The z-score uses the original ratio, even when the size rounds down.
- Pass the completion alone. Both schemes ignore separately supplied prompts.
  Crustmark removes one matching initial BOS token. For encoder-decoder
  models, configure the decoder start ID. With `bos_token_id: None`,
  Crustmark keeps all tokens. The upstream references use an explicit BOS ID.
- Both schemes require more than `context_width` tokens after BOS removal.
  For shorter inputs, including exactly one full SelfHash window, upstream
  rejects the input. Crustmark returns zero scored tokens, score 0, p-value 1
  and `green_fraction: None`.
- With `ignore_repeated_ngrams` enabled, only the first occurrence of each
  complete window counts. Two targets following the same context can both
  contribute. With the option disabled, every occurrence counts.

For `n` scored tokens, `g` green hits and greenlist ratio `r`, the reported
score is `z = (g - n*r) / sqrt(n*r*(1-r))`. The p-value is the standard normal
upper tail. `DetectionDetails::RedGreen` reports `g` and the fraction `g/n`.
Counts and decisions match exactly on the fixtures. Green fractions, z-scores
and p-values use a relative tolerance of `1e-12`.

Transformers tests `z > z_threshold`. Crustmark tests `p_value < threshold`.
Use `p_value_from_z_score(3.0)` to reproduce the upstream default. Rounding
that cutoff to `0.00135` would change the decision at exactly `z = 3`.
Extreme z-thresholds can round to 0 or 1, which fall outside the accepted
open probability interval.
