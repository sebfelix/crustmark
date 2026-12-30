# Compatibility

| Engine | Compatible releases | Algorithms | PRF |
| --- | --- | --- | --- |
| [vLLM](#vllm) | `>=0.30.0, <0.37.0` | Gumbel-max and dual-key Gumbel-max | Philox |
| [SGLang](#sglang) | `>=0.5.22, <0.6.0` or `>=1.0.0, <1.1.0` | Single-key and dual-key Aaronson-Gumbel | MurmurHash3 |
| [SGLang](#sglang) | `>=1.0.1, <1.1.0` | SynthID (`synthid`) | SynthID 64-bit hash |
| [TensorRT-LLM](#tensorrt-llm) (WIP) | `1.4.0rc7` only | Gumbel and dual-key Gumbel | Philox |
| [Transformers](#transformers) | `>=5.23.0, <5.28.0` | Red-Green (`lefthash`, `selfhash`) | PyTorch CPU MT19937 or [CUDA Philox](#transformers) |

Release candidates require explicit support.
See the [engine examples](engines.md) for profile construction and the [detection guide](detection.md) for interpreting results.

## How to read the tables

Crustmark aims for semantic compatibility with upstream detectors.
It follows each engine’s watermarking algorithm, statistical model and decision rules.
For mathematically equivalent operations, Crustmark may use a more accurate or efficient numerical method.
Small floating-point differences can affect a decision when the p-value is extremely close to the threshold.

Choose the profile for the engine and release that generated the tokens.
Releases share a scheme ID when their algorithm and PRF semantics match.
The tables list the inner variants of each provider’s `SchemeId`.
Linked case counts open the token fixtures for that release and algorithm.

**Compatible** means that `resolve(&profile)` can select a scheme for the given release, algorithm and PRF.
The ranges above include stable patches up to the exclusive upper bound.
For example, SGLang `1.0.0` supports both Gumbel algorithms.
SynthID starts at `1.0.1`.
A later patch in the same minor series inherits support unless an explicit exception applies.
The gap between SGLang `0.5.x` and `1.0.x` remains unsupported.

**Verified** means that Crustmark matches reference cases evaluated with the linked upstream commit.
Token counts and decisions must match exactly.
Scores and p-values use a relative tolerance of `1e-12` unless specified below.
Use `profile.commit()` to retrieve the recorded commit.
A patch with no recorded commit returns `None` and retains its exact version.
It never inherits another patch's commit.

## Measuring numerical differences

The tables below report the largest observed **relative p-value difference** for each algorithm, rounded to three significant figures.
We compute `abs(p_crustmark - p_engine) / p_engine` for positive reference values and require an exact match for zero.
These observations describe the fixtures.
The test tolerances are separate acceptance limits.

- **Function** uses the engine's score and count, or its z-score, as inputs to [Crustmark's statistical functions](../src/statistics.rs).
  For TensorRT-LLM dual-key detection we replay both upstream key totals before combining the tests.
- **Detector** starts from the same token IDs and prompt as the engine.
  This includes rounding during score accumulation.
  The maxima in the two columns can occur on different inputs.

The comparison covers 1,011 cases from the [token](../tests/fixtures/tokens/) and [text](../tests/fixtures/text/) fixtures, including alternate keys and both CUDA hardware reports.
Each recorded engine release counts separately.
We count the laptop measurements once and exclude the duplicate CPU replay.
SGLang SynthID supplies no upstream p-value.
Its bit and mask checks are described [below](#synthid).

All Gumbel profiles call `gamma_survival`.
It evaluates the regularized upper incomplete gamma function with `spec_math::cephes64::igamc`.

## vLLM

The [vLLM tests](../tests/vllm_reference.rs) compare the detector output with the recorded token count, score, p-value and decision.
Both algorithms ignore prompt IDs.

Crustmark limits `context_width` to `1..=256` for both vLLM algorithms.
This bounds the initial padding to 2 KiB and limits the work per scored token.
The upper bound is specific to Crustmark.
Detector construction rejects larger widths with `ConfigError::OutOfRange` before allocating the padding.

### vLLM numerical comparison

| Algorithm | Engine implementation | Crustmark function | Max relative Δp (function) | Max relative Δp (detector) |
| --- | --- | --- | ---: | ---: |
| Gumbel | Accumulates log terms for integer Gamma shapes and sums the rescaled terms | `gamma_survival(score, n)` | `2.01e-12` | `1.95e-12` |
| Dual-key, `alpha` in {0, 0.5, 1} | Uses the same integer sum after scaling the score and shape | `gamma_survival(score / v, n / v)` | `3.27e-11` | `3.25e-11` |
| Dual-key, other weights | Evaluates the moment-matched Gamma tail with `torch.special.gammaincc` | `gamma_survival(score / v, n / v)` | `1.08e-9` | `1.08e-9` |

Here `n` is the scored token count and `v = (1 - alpha)² + alpha²`.
The [token tests](../tests/fixtures/tokens/vllm/README.md) allow `5e-11` for the first two rows at 1,024 or more scored tokens and `2e-9` for the last row.
All other p-values use the default tolerance.

### Verified vLLM releases

The verified releases agree on the recorded inputs.
Supply `alpha` explicitly.
The upstream detector defaults to `0.2` for 0.30.0 and 0.31.0 and `0.1` for the remaining verified releases.

| Algorithm | Scheme ID |
| --- | --- |
| `gumbel` | `VllmSchemeId::GumbelPhiloxV1` |
| `dual_key_gumbel` | `VllmSchemeId::DualKeyGumbelPhiloxV1` |

| Release | Commit | Gumbel | Dual-key Gumbel |
| --- | --- | --- | --- |
| 0.30.0 | [`ced6857`](https://github.com/vllm-project/vllm/commit/ced6857afa0ea7b2e3f0846a62e1394e90f15607) | [14 cases](../tests/fixtures/tokens/vllm/0.30.0/gumbel.json) | [90 cases](../tests/fixtures/tokens/vllm/0.30.0/dual_key_gumbel.json) |
| 0.31.0 | [`db9527a`](https://github.com/vllm-project/vllm/commit/db9527a46873454610df6dbedf79a36d6bf1a7f6) | [14 cases](../tests/fixtures/tokens/vllm/0.31.0/gumbel.json) | [90 cases](../tests/fixtures/tokens/vllm/0.31.0/dual_key_gumbel.json) |
| 0.32.0 | [`5df63a7`](https://github.com/vllm-project/vllm/commit/5df63a7203cdb9328d824a27b682e77c7b9928be) | [14 cases](../tests/fixtures/tokens/vllm/0.32.0/gumbel.json) | [90 cases](../tests/fixtures/tokens/vllm/0.32.0/dual_key_gumbel.json) |
| 0.33.0 | [`4ba787e`](https://github.com/vllm-project/vllm/commit/4ba787ec9959e566d3b587a796dff07673324da5) | [14 cases](../tests/fixtures/tokens/vllm/0.33.0/gumbel.json) | [90 cases](../tests/fixtures/tokens/vllm/0.33.0/dual_key_gumbel.json) |
| 0.34.0 | [`62d4bc3`](https://github.com/vllm-project/vllm/commit/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca) | [14 cases](../tests/fixtures/tokens/vllm/0.34.0/gumbel.json) | [90 cases](../tests/fixtures/tokens/vllm/0.34.0/dual_key_gumbel.json) |
| 0.35.0 | [`4cc0dd4`](https://github.com/vllm-project/vllm/commit/4cc0dd4cb95e7cbe783e2532778520cfda95b914) | [14 cases](../tests/fixtures/tokens/vllm/0.35.0/gumbel.json) | [90 cases](../tests/fixtures/tokens/vllm/0.35.0/dual_key_gumbel.json) |
| 0.36.0 | [`770a0d5`](https://github.com/vllm-project/vllm/commit/770a0d5eab903ce8c34f7fd24334cb190dabae94) | [14 cases](../tests/fixtures/tokens/vllm/0.36.0/gumbel.json) | [90 cases](../tests/fixtures/tokens/vllm/0.36.0/dual_key_gumbel.json) |

## SGLang

Both Aaronson-Gumbel variants use up to the last `context_window` prompt tokens as initial context.
Any nonempty prompt enables scoring from the first completion token.
Without a prompt, scoring starts after a full window.
The detector scores only the first occurrence of each context and stops after `max_contexts` distinct contexts.

For dual-key detection, supply two explicit keys and a `mixing_probability` strictly between 0 and 1.
SGLang hashes both keys and the context hash to obtain a 32-bit value.
It selects key A for values below `floor(mixing_probability * 2^32)` and key B otherwise.
Crustmark exposes the combined statistics.
The fixtures also retain SGLang's per-key statistics for reference.

The [SGLang Gumbel tests](../tests/sglang_reference.rs) compare the count, score and p-value with the `combined` result of SGLang's `detect_tokens`.
SGLang reports no threshold decision, so the tests derive it from the reference p-value using `p <= 0.01`.

### SGLang numerical comparison

| Algorithm | Engine implementation | Crustmark function | Max relative Δp (function) | Max relative Δp (detector) |
| --- | --- | --- | ---: | ---: |
| Gumbel | Computes log terms with `lgamma` and sums them in log space | `gamma_survival(score, n)` | `3.52e-12` | `3.52e-12` |
| Dual-key Gumbel | Applies the same Gamma tail to the combined score | `gamma_survival(combined_score, n)` | `2.83e-12` | `2.88e-12` |
| SynthID | Supplies per-key bits and an eligibility mask | `binomial_survival(ones, trials)` using `bdtrc` | N/A | N/A |

Both Gumbel maxima occur in `default_limit` with `n = 4096` scored contexts.
Only the p-value in this case allows a relative tolerance of `1e-11`.

### Verified SGLang releases

| Algorithm | Scheme ID |
| --- | --- |
| `gumbel` | `SglangSchemeId::GumbelMurmurHash3V1` |
| `dual_key_gumbel` | `SglangSchemeId::DualKeyGumbelMurmurHash3V1` |
| `synthid` | `SglangSchemeId::SynthIdV1` |

| Release | Commit | Gumbel | Dual-key Gumbel | [SynthID](#synthid) |
| --- | --- | --- | --- | --- |
| 0.5.22 | [`baa9bef`](https://github.com/sgl-project/sglang/commit/baa9befa381511cd4d56f83980951e5a45fffc6d) | [16 cases](../tests/fixtures/tokens/sglang/0.5.22/gumbel.json) | [20 cases](../tests/fixtures/tokens/sglang/0.5.22/dual_key_gumbel.json) | — |
| 0.5.23 | [`297e54f`](https://github.com/sgl-project/sglang/commit/297e54fd105e974cdf401e5b4d20253a22c16f90) | [16 cases](../tests/fixtures/tokens/sglang/0.5.23/gumbel.json) | [20 cases](../tests/fixtures/tokens/sglang/0.5.23/dual_key_gumbel.json) | — |
| 1.0.0 | [`168f85b`](https://github.com/sgl-project/sglang/commit/168f85b3a1d85935da845cef2dd7fdd777329db1) | [16 cases](../tests/fixtures/tokens/sglang/1.0.0/gumbel.json) | [20 cases](../tests/fixtures/tokens/sglang/1.0.0/dual_key_gumbel.json) | — |
| 1.0.1 | [`48602b7`](https://github.com/sgl-project/sglang/commit/48602b700b00aab999a28a1925c8012bec4c604a) | [16 cases](../tests/fixtures/tokens/sglang/1.0.1/gumbel.json) | [20 cases](../tests/fixtures/tokens/sglang/1.0.1/dual_key_gumbel.json) | [11 cases](../tests/fixtures/tokens/sglang/1.0.1/synthid.json) |

A dash marks an unsupported algorithm.
SynthID cases verify hashes, g-values and the scoring mask.

See the [generator notes](../tests/reference_generators/README.md#reproduce-the-sglang-token-fixtures) to reproduce the token fixtures.

### SynthID

The reference generator runs SGLang's CPU implementation.
Tests compare initialization vectors, context hashes, per-key bits and the scoring mask exactly.
The mask excludes recent repeated contexts.
Repeats still refresh the history.
With `skip_first_ngram_calls`, the first `ngram_len - 1` positions contribute neither scores nor history entries.

After applying SGLang's mask, Crustmark counts each eligible pair of context hash and token ID once per completion.
A repeated n-gram yields the same bits even after its context leaves the history.
Counting it again would inflate the number of independent trials.
A masked occurrence never prevents a later eligible occurrence from scoring.

Crustmark computes the p-value and decision locally.
For `k` observed ones among `n = num_scored_tokens * keys.len()` bits, it uses the upper tail `P(X >= k)` for `X ~ Binomial(n, 0.5)`.
With no scored tokens the p-value is 1.
The model assumes independent fair bits under the null hypothesis.
Check the false-positive rate on representative unwatermarked outputs, especially for long or repetitive completions.

### Generated text

The [SGLang text references](../tests/fixtures/text/sglang/README.md) cover Qwen3-0.6B completions with watermarking enabled and disabled for all three algorithms.
The [text tests](../tests/text_reference.rs) check original token IDs, wrong keys and, with the pinned tokenizer, re-encoded text.
The SynthID reference p-values are computed separately with SciPy.

## TensorRT-LLM

**Work in progress.**
Support is limited to the release candidate in the [compatibility table](#compatibility).

The [integration tests](../tests/tensorrt_llm_reference.rs) compare token counts, scores, p-values and decisions with NVIDIA's [CPU detector](https://github.com/NVIDIA/TensorRT-LLM/blob/d420e3d96405f6ed673a17a50030a7f0f5aca593/tensorrt_llm/watermark/detector.py).
Verification covers synthetic token controls and [Qwen3-0.6B completions](../tests/fixtures/text/tensorrt_llm/README.md) generated by the pinned release candidate.
Both algorithms include a marked completion, a wrong-key check on the same tokens and an unmarked completion.
The [generator notes](../tests/reference_generators/README.md#reproduce-the-tensorrt-llm-token-fixtures) describe reproduction and the seven additional Philox reference cases.

### Verified TensorRT-LLM release

| Algorithm | Scheme ID |
| --- | --- |
| `gumbel` | `TensorRtLlmSchemeId::GumbelPhiloxV1` |
| `gumbel_dual_key` | `TensorRtLlmSchemeId::GumbelDualKeyPhiloxV1` |

| Release | Commit | Gumbel | Dual-key Gumbel |
| --- | --- | --- | --- |
| 1.4.0rc7 | [`d420e3d`](https://github.com/NVIDIA/TensorRT-LLM/commit/d420e3d96405f6ed673a17a50030a7f0f5aca593) | [25 cases](../tests/fixtures/tokens/tensorrt_llm/1.4.0rc7/gumbel.json) | [35 cases](../tests/fixtures/tokens/tensorrt_llm/1.4.0rc7/gumbel_dual_key.json) |

### Scoring

Without a prompt, scoring starts after `context_width` completion tokens.
With a known prompt, the detector pads missing positions with `u32::MAX`.
The `None` policy permits repeated contexts.
`SingleTurn` checks the current completion.
`All` also searches the prompt and skips the first `context_width` completion tokens.
Skipped positions refresh the history.
A history limit of `None` retains all positions.

For `n` scored tokens, the single-key test uses the upper tail of a unit-scale Gamma distribution with shape `n` at the primary score.
Dual-key detection also tests the sum of both scores at shape `2n`.
The corrected p-value is `min(1, 2 * min(p_primary, p_both))`.
The reported score is the primary score if its p-value is smaller or tied, otherwise the mean of both scores.
The generation parameter `alpha` is unnecessary.
The decision uses a strict threshold comparison.
With no scored tokens the score is zero and the p-value is one.

### TensorRT-LLM numerical comparison

| Algorithm | Engine implementation | Crustmark function | Max relative Δp (function) | Max relative Δp (detector) |
| --- | --- | --- | ---: | ---: |
| Gumbel | Computes the Gamma tail using a series or a continued fraction with an `lgamma` prefactor | `gamma_survival(primary, n)` | `2.98e-13` | `4.55e-13` |
| Dual-key Gumbel | Applies the same routine to the primary and combined scores, then corrects for two tests | `gamma_survival` at shapes `n` and `2n` with the same correction | `8.76e-13` | `8.76e-13` |

## Transformers

Crustmark reproduces PyTorch CPU and CUDA Red-Green permutations on the CPU.
Select `TransformersPrf::TorchCpuMt19937` or `TransformersPrf::TorchCudaPhilox { thread_capacity }` to match generation.
Transformers SynthID and Bayesian detection are outside this compatibility matrix.

| Seeding scheme | CPU scheme ID | CUDA scheme ID | Window at width 3 | Seed input |
| --- | --- | --- | --- | --- |
| `lefthash` | `RedGreenLeftHashTorchCpuV1` | `RedGreenLeftHashTorchCudaV1` | `[a, b, c, target]` | `c` |
| `selfhash` | `RedGreenSelfHashTorchCpuV1` | `RedGreenSelfHashTorchCudaV1` | `[a, b, target]` | `[a, b, target]` |

### Transformers numerical comparison

| Algorithm | Engine implementation | Crustmark function | Max relative Δp (function) | Max relative Δp (detector) |
| --- | --- | --- | ---: | ---: |
| Red-Green, CPU | Converts the z-score with `0.5 * torch.special.erfc(z / sqrt(2))` | `p_value_from_z_score` using `spec_math::cephes64::erfc` | `3.31e-15` | `3.31e-15` |
| Red-Green, CUDA | Uses the same normal tail after GPU greenlist generation | `p_value_from_z_score` using the same Rust implementation | `3.68e-15` | `3.68e-15` |

Each comparison uses the generating device's thread capacity for CUDA.
Differences between GPU configurations are covered separately below.

### CUDA hardware and release coverage

Hardware tests used Transformers 5.27.1 and PyTorch 2.13.0+cu130.
All 12 permutations and 12 processor windows matched on each device.
The checks included three nontrivial tie shuffles and two SelfHash lookup tables.

| GPU report | Devices checked for permutations and windows | SMs | Threads per SM | Thread capacity |
| --- | ---: | ---: | ---: | ---: |
| [RTX PRO 1000 Blackwell laptop](../tests/reference_generators/transformers/cuda.rtx-pro-1000.json) | 1 | 20 | 1,536 | 30,720 |
| [Quadro RTX 6000](../tests/reference_generators/transformers/cuda.quadro-rtx-6000.json) | 3 | 72 | 1,024 | 73,728 |

We also ran the full Transformers detector on one device of each type.
Rust matched all ten cases on each GPU.
Four inputs produced different green token counts across devices.
For `selfhash_positive`, six copies of token 14 at vocabulary size 32 yielded six green hits on the laptop and none on the Quadro.
At a z-score threshold of 3 the laptop classified the sequence as watermarked and the Quadro did not.

Other PyTorch versions and GPU geometries have no direct hardware verification.
The Transformers release range alone cannot establish PyTorch RNG compatibility.

For PyTorch 2.13, the [distribution kernel](https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/aten/src/ATen/native/cuda/DistributionTemplates.h#L50-L87) uses complete blocks of 256 threads.
Compute `thread_capacity` as `SM count × floor(maximum resident threads per SM / 256) × 256` for the device used during generation.
The [Python snippet](engines.md#tokens-generated-with-pytorch-cuda) reads both values.
A positive but incorrect capacity can silently change the permutation.
SelfHash also permutes 1,000,003 entries before scoring any tokens.

For each [verified release](#verified-transformers-releases) we ran the upstream processor and detector on CPU with both recorded thread capacities.
We replaced only `torch.randperm` with the [CUDA model](../tests/reference_generators/transformers/cuda_probe.md).
For each capacity, all 12 processor windows and ten detector outputs matched the corresponding GPU measurements across releases.
The original [laptop CPU replay](../tests/fixtures/tokens/transformers/5.27.1/red_green_cuda.json) also matches the laptop measurements exactly.

### Verified Transformers releases

We tested LeftHash and SelfHash on every release below with PyTorch 2.13.0+cpu.
Results matched across releases for the [token cases](../tests/fixtures/tokens/transformers/5.27.1/red_green.json) and [Qwen completions](../tests/fixtures/text/transformers/5.27.1/red_green_qwen3_0_6b_generated.json).
The [Rust tests](../tests/transformers_reference.rs) use the shared 5.27.1 fixtures.
The [Python generator](../tests/reference_generators/transformers/README.md) replays all 36 detection cases and six seed and greenlist vectors against each release.

| Release | Transformers commit |
| --- | --- |
| 5.23.0 | [`52b080b`](https://github.com/huggingface/transformers/commit/52b080b6416a7897e2af90febeb4dfad22b84d19) |
| 5.24.0 | [`eeee110`](https://github.com/huggingface/transformers/commit/eeee11099135592f1d03c2871fbd3d8132e5a4d7) |
| 5.24.1 | [`e68083b`](https://github.com/huggingface/transformers/commit/e68083bdf4035ba6d75976a3b7ce15c98a61f278) |
| 5.25.0 | [`100a003`](https://github.com/huggingface/transformers/commit/100a003cfc8854ef2d743c259304ae05d4b97b1e) |
| 5.25.1 | [`377606c`](https://github.com/huggingface/transformers/commit/377606c5730cb01c00c9e45b2a64849c94caac4e) |
| 5.26.0 | [`29794f6`](https://github.com/huggingface/transformers/commit/29794f6f32e02c53c7ef47e0435fe51e5dd569cb) |
| 5.27.0 | [`dbe0f75`](https://github.com/huggingface/transformers/commit/dbe0f7546e32e2dc3fdc19123b303289908d2e90) |
| 5.27.1 | [`7c10499`](https://github.com/huggingface/transformers/commit/7c10499824af65dad91c0f7e0122ab6282d5994c) |

### Inputs and scoring

- Use the model's vocabulary size.
  Both profiles currently require `0 < vocab_size < u32::MAX / 20`.
  The greenlist contains the first `floor(vocab_size * greenlist_ratio)` entries of the seeded permutation.
  The z-score uses the original ratio, even when the size rounds down.
- Pass the completion alone.
  Both schemes ignore separately supplied prompts.
  Crustmark removes one matching initial BOS token.
  For encoder-decoder models, configure the decoder start ID.
  With `bos_token_id: None`, Crustmark keeps all tokens.
  The upstream references use an explicit BOS ID.
- Both schemes require more than `context_width` tokens after BOS removal.
  For shorter inputs, including exactly one full SelfHash window, upstream rejects the input.
  Crustmark returns zero scored tokens, score 0, p-value 1 and `green_fraction: None`.
- With `ignore_repeated_ngrams` enabled, only the first occurrence of each complete window counts.
  Two targets following the same context can both contribute.
  With the option disabled, every occurrence counts.

For `n` scored tokens, `g` green hits and greenlist ratio `r`, the reported score is `z = (g - n*r) / sqrt(n*r*(1-r))`.
The p-value is the standard normal upper tail.
`DetectionDetails::RedGreen` reports `g` and the fraction `g/n`.
Counts and decisions match exactly on the fixtures.
Green fractions, z-scores and p-values use a relative tolerance of `1e-12`.

Transformers tests `z > z_threshold`.
Crustmark tests `p_value < threshold`.
Use `p_value_from_z_score(3.0)` to reproduce the upstream default.
Rounding that cutoff to `0.00135` would change the decision at exactly `z = 3`.
Extreme z-thresholds can round to 0 or 1, which fall outside the accepted open probability interval.
