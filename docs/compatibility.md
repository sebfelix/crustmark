# Compatibility

Choose the profile for the engine and release that generated the tokens.
Releases share a scheme ID when their algorithm and PRF semantics match.
The tables list the inner variants of `SchemeId::Vllm` and `SchemeId::Sglang`.

**Verified** means that Crustmark matches reference cases evaluated with the linked
upstream commit. Token counts and decisions must match exactly. Scores and p-values
use a relative tolerance of `1e-12` unless specified below.

## vLLM

The [vLLM tests](../tests/test_fixtures.rs) compare the detector output with the
recorded token count, score, p-value and decision. Both Gumbel variants ignore prompt IDs.

For `dual_key_gumbel` with `alpha` outside the set {0, 0.5, 1}, vLLM uses PyTorch’s `gammaincc` and Crustmark uses `spec_math::cephes64::igamc`. On the recorded inputs the largest relative p-value difference was about `1.08e-9`. The test allows `2e-9` for these p-values only. A deployment threshold extremely close to a p-value may lead to different decisions.

This matrix covers stable vLLM releases.
For each algorithm, all six releases agree on the recorded inputs and share a scheme ID. Supply `alpha` explicitly for dual-key Gumbel. The vLLM detector default was `0.2` in 0.30.0 and 0.31.0 and changed to `0.1` in 0.32.0.

| Release | Algorithm | PRF | Scheme ID | vLLM commit | Reference fixture | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 0.30.0 | `gumbel` | `philox` | `VllmSchemeId::GumbelPhiloxV1` | [`ced6857`](https://github.com/vllm-project/vllm/commit/ced6857afa0ea7b2e3f0846a62e1394e90f15607) | [9 cases](../tests/fixtures/vllm/0.30.0/gumbel.json) | Verified |
| 0.31.0 | `gumbel` | `philox` | `VllmSchemeId::GumbelPhiloxV1` | [`db9527a`](https://github.com/vllm-project/vllm/commit/db9527a46873454610df6dbedf79a36d6bf1a7f6) | [9 cases](../tests/fixtures/vllm/0.31.0/gumbel.json) | Verified |
| 0.32.0 | `gumbel` | `philox` | `VllmSchemeId::GumbelPhiloxV1` | [`5df63a7`](https://github.com/vllm-project/vllm/commit/5df63a7203cdb9328d824a27b682e77c7b9928be) | [9 cases](../tests/fixtures/vllm/0.32.0/gumbel.json) | Verified |
| 0.33.0 | `gumbel` | `philox` | `VllmSchemeId::GumbelPhiloxV1` | [`4ba787e`](https://github.com/vllm-project/vllm/commit/4ba787ec9959e566d3b587a796dff07673324da5) | [9 cases](../tests/fixtures/vllm/0.33.0/gumbel.json) | Verified |
| 0.34.0 | `gumbel` | `philox` | `VllmSchemeId::GumbelPhiloxV1` | [`62d4bc3`](https://github.com/vllm-project/vllm/commit/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca) | [9 cases](../tests/fixtures/vllm/0.34.0/gumbel.json) | Verified |
| 0.35.0 | `gumbel` | `philox` | `VllmSchemeId::GumbelPhiloxV1` | [`4cc0dd4`](https://github.com/vllm-project/vllm/commit/4cc0dd4cb95e7cbe783e2532778520cfda95b914) | [9 cases](../tests/fixtures/vllm/0.35.0/gumbel.json) | Verified |
| 0.30.0 | `dual_key_gumbel` | `philox` | `VllmSchemeId::DualKeyGumbelPhiloxV1` | [`ced6857`](https://github.com/vllm-project/vllm/commit/ced6857afa0ea7b2e3f0846a62e1394e90f15607) | [60 cases](../tests/fixtures/vllm/0.30.0/dual_key_gumbel.json) | Verified |
| 0.31.0 | `dual_key_gumbel` | `philox` | `VllmSchemeId::DualKeyGumbelPhiloxV1` | [`db9527a`](https://github.com/vllm-project/vllm/commit/db9527a46873454610df6dbedf79a36d6bf1a7f6) | [60 cases](../tests/fixtures/vllm/0.31.0/dual_key_gumbel.json) | Verified |
| 0.32.0 | `dual_key_gumbel` | `philox` | `VllmSchemeId::DualKeyGumbelPhiloxV1` | [`5df63a7`](https://github.com/vllm-project/vllm/commit/5df63a7203cdb9328d824a27b682e77c7b9928be) | [60 cases](../tests/fixtures/vllm/0.32.0/dual_key_gumbel.json) | Verified |
| 0.33.0 | `dual_key_gumbel` | `philox` | `VllmSchemeId::DualKeyGumbelPhiloxV1` | [`4ba787e`](https://github.com/vllm-project/vllm/commit/4ba787ec9959e566d3b587a796dff07673324da5) | [60 cases](../tests/fixtures/vllm/0.33.0/dual_key_gumbel.json) | Verified |
| 0.34.0 | `dual_key_gumbel` | `philox` | `VllmSchemeId::DualKeyGumbelPhiloxV1` | [`62d4bc3`](https://github.com/vllm-project/vllm/commit/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca) | [60 cases](../tests/fixtures/vllm/0.34.0/dual_key_gumbel.json) | Verified |
| 0.35.0 | `dual_key_gumbel` | `philox` | `VllmSchemeId::DualKeyGumbelPhiloxV1` | [`4cc0dd4`](https://github.com/vllm-project/vllm/commit/4cc0dd4cb95e7cbe783e2532778520cfda95b914) | [60 cases](../tests/fixtures/vllm/0.35.0/dual_key_gumbel.json) | Verified |

### Experimental SynthID-Text

| Source | Algorithm | PRF | Scheme ID | Reference | Status |
| --- | --- | --- | --- | --- | --- |
| [PR #70164](https://github.com/vllm-project/vllm/pull/70164) at [`b5e5b3b`](https://github.com/vllm-project/vllm/pull/70164/commits/b5e5b3bde122d857a444c9841206c96e9bbc8a51) | `synthid_text` | `philox` | `VllmSchemeId::SynthidTextPhiloxV1` | [Pinned golden case](../tests/synthid_reference.rs) | Verified for this snapshot only |

The reference test requires an exact match for the token count, score and detection decision, and a relative tolerance of `1e-10` for the p-value.
vLLM derives a Philox key from SHA-256 of `b"synthid_text"` followed by the configured key as eight big-endian bytes.
The detector counts the set bits among the low `depth` bits of each Philox word and calculates the upper tail of a binomial distribution with `depth × scored tokens` trials.
Release compatibility must be checked against the merged code and the first released version before adding it to the stable matrix.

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

The [SGLang tests](../tests/sglang_reference.rs) compare the count, score and p-value
with the `combined` result of SGLang's `detect_tokens`. SGLang reports no threshold
decision, so the tests derive it from the reference p-value using `p <= 0.01`.
For `default_limit` (4096 contexts), the measured relative p-value differences
were about `4.7e-12` for single-key and `7.4e-12` for dual-key across all four
releases. Only the p-value in this case allows a relative tolerance of `1e-11`.

| Release | Algorithm | PRF | Scheme ID | SGLang commit | Reference fixture | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 0.5.22 | `gumbel` | `MurmurHash3` | `SglangSchemeId::GumbelMurmurHash3V1` | [`baa9bef`](https://github.com/sgl-project/sglang/commit/baa9befa381511cd4d56f83980951e5a45fffc6d) | [16 cases](../tests/fixtures/sglang/0.5.22/gumbel.json) | Verified |
| 0.5.23 | `gumbel` | `MurmurHash3` | `SglangSchemeId::GumbelMurmurHash3V1` | [`297e54f`](https://github.com/sgl-project/sglang/commit/297e54fd105e974cdf401e5b4d20253a22c16f90) | [16 cases](../tests/fixtures/sglang/0.5.23/gumbel.json) | Verified |
| 1.0.0 | `gumbel` | `MurmurHash3` | `SglangSchemeId::GumbelMurmurHash3V1` | [`168f85b`](https://github.com/sgl-project/sglang/commit/168f85b3a1d85935da845cef2dd7fdd777329db1) | [16 cases](../tests/fixtures/sglang/1.0.0/gumbel.json) | Verified |
| 1.0.1 | `gumbel` | `MurmurHash3` | `SglangSchemeId::GumbelMurmurHash3V1` | [`48602b7`](https://github.com/sgl-project/sglang/commit/48602b700b00aab999a28a1925c8012bec4c604a) | [16 cases](../tests/fixtures/sglang/1.0.1/gumbel.json) | Verified |
| 0.5.22 | `dual_key_gumbel` | `MurmurHash3` | `SglangSchemeId::DualKeyGumbelMurmurHash3V1` | [`baa9bef`](https://github.com/sgl-project/sglang/commit/baa9befa381511cd4d56f83980951e5a45fffc6d) | [20 cases](../tests/fixtures/sglang/0.5.22/dual_key_gumbel.json) | Verified |
| 0.5.23 | `dual_key_gumbel` | `MurmurHash3` | `SglangSchemeId::DualKeyGumbelMurmurHash3V1` | [`297e54f`](https://github.com/sgl-project/sglang/commit/297e54fd105e974cdf401e5b4d20253a22c16f90) | [20 cases](../tests/fixtures/sglang/0.5.23/dual_key_gumbel.json) | Verified |
| 1.0.0 | `dual_key_gumbel` | `MurmurHash3` | `SglangSchemeId::DualKeyGumbelMurmurHash3V1` | [`168f85b`](https://github.com/sgl-project/sglang/commit/168f85b3a1d85935da845cef2dd7fdd777329db1) | [20 cases](../tests/fixtures/sglang/1.0.0/dual_key_gumbel.json) | Verified |
| 1.0.1 | `dual_key_gumbel` | `MurmurHash3` | `SglangSchemeId::DualKeyGumbelMurmurHash3V1` | [`48602b7`](https://github.com/sgl-project/sglang/commit/48602b700b00aab999a28a1925c8012bec4c604a) | [20 cases](../tests/fixtures/sglang/1.0.1/dual_key_gumbel.json) | Verified |

### Reproduce the SGLang fixtures

Run the [generator](../tests/reference_generators/sglang/generate_gumbel.py) from
the repository root. It downloads and executes the Python config and detector
modules at the four commits above. No GPU or model weights are required.

```sh
uv run --python 3.12 --with msgspec==0.23.0 tests/reference_generators/sglang/generate_gumbel.py --output target/sglang-check
diff -qr tests/fixtures/sglang target/sglang-check
```

Omit `--output` to update the checked-in fixtures. Keys in the JSON inputs are
hexadecimal strings. The synthetic positive case selects the highest-scoring
candidate from 128 token IDs at each step. The wrong-key case reuses those IDs. Dual-key
fixtures include positive and wrong-key controls at probabilities 0.1, 0.5 and 0.9.
