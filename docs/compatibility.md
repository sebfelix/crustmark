# Compatibility

We list here all inference engines and watermarking algorithms that Crustmark is able to detect.
Crustmark currently supports vLLM (since version `v0.30.0`), but other open source engines will be added once relevant.

Naming of algorithms and PRFs follows the internal conventions of the respective inference engine.
We differentiate changes in the underlying semantics of the watermarking algorithm (or PRFs) in the inference engines by scheme IDs. 

**Verified** means that the inputs were evaluated with the pinned vLLM code and that [the integration test](../tests/test_fixtures.rs) compares Crustmark's token count, score, p-value, and watermark decision against the recorded outputs. Token counts and decisions must match exactly. Scores and p-values use a relative tolerance of `1e-12`, with one exception.

For `dual_key_gumbel` with `alpha` outside the set {0, 0.5, 1}, vLLM uses PyTorch’s `gammaincc` and Crustmark uses `spec_math::cephes64::igamc`. On the recorded inputs the largest relative p-value difference was about `1.08e-9`. The test allows `2e-9` for these p-values only. A deployment threshold extremely close to a p-value may lead to different decisions.

## vLLM

This matrix covers stable vLLM releases.
For each algorithm, all six releases agree on the recorded inputs and share a scheme ID. Supply `alpha` explicitly for dual-key Gumbel. The vLLM detector default was `0.2` in 0.30.0 and 0.31.0 and changed to `0.1` in 0.32.0.

| Release | Algorithm | PRF | Scheme ID | vLLM commit | Reference fixture | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 0.30.0 | `gumbel` | `philox` | `VllmGumbelPhiloxV1` | [`ced6857`](https://github.com/vllm-project/vllm/commit/ced6857afa0ea7b2e3f0846a62e1394e90f15607) | [9 cases](../tests/fixtures/vllm/0.30.0/gumbel.json) | Verified |
| 0.31.0 | `gumbel` | `philox` | `VllmGumbelPhiloxV1` | [`db9527a`](https://github.com/vllm-project/vllm/commit/db9527a46873454610df6dbedf79a36d6bf1a7f6) | [9 cases](../tests/fixtures/vllm/0.31.0/gumbel.json) | Verified |
| 0.32.0 | `gumbel` | `philox` | `VllmGumbelPhiloxV1` | [`5df63a7`](https://github.com/vllm-project/vllm/commit/5df63a7203cdb9328d824a27b682e77c7b9928be) | [9 cases](../tests/fixtures/vllm/0.32.0/gumbel.json) | Verified |
| 0.33.0 | `gumbel` | `philox` | `VllmGumbelPhiloxV1` | [`4ba787e`](https://github.com/vllm-project/vllm/commit/4ba787ec9959e566d3b587a796dff07673324da5) | [9 cases](../tests/fixtures/vllm/0.33.0/gumbel.json) | Verified |
| 0.34.0 | `gumbel` | `philox` | `VllmGumbelPhiloxV1` | [`62d4bc3`](https://github.com/vllm-project/vllm/commit/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca) | [9 cases](../tests/fixtures/vllm/0.34.0/gumbel.json) | Verified |
| 0.35.0 | `gumbel` | `philox` | `VllmGumbelPhiloxV1` | [`4cc0dd4`](https://github.com/vllm-project/vllm/commit/4cc0dd4cb95e7cbe783e2532778520cfda95b914) | [9 cases](../tests/fixtures/vllm/0.35.0/gumbel.json) | Verified |
| 0.30.0 | `dual_key_gumbel` | `philox` | `VllmDualKeyGumbelPhiloxV1` | [`ced6857`](https://github.com/vllm-project/vllm/commit/ced6857afa0ea7b2e3f0846a62e1394e90f15607) | [60 cases](../tests/fixtures/vllm/0.30.0/dual_key_gumbel.json) | Verified |
| 0.31.0 | `dual_key_gumbel` | `philox` | `VllmDualKeyGumbelPhiloxV1` | [`db9527a`](https://github.com/vllm-project/vllm/commit/db9527a46873454610df6dbedf79a36d6bf1a7f6) | [60 cases](../tests/fixtures/vllm/0.31.0/dual_key_gumbel.json) | Verified |
| 0.32.0 | `dual_key_gumbel` | `philox` | `VllmDualKeyGumbelPhiloxV1` | [`5df63a7`](https://github.com/vllm-project/vllm/commit/5df63a7203cdb9328d824a27b682e77c7b9928be) | [60 cases](../tests/fixtures/vllm/0.32.0/dual_key_gumbel.json) | Verified |
| 0.33.0 | `dual_key_gumbel` | `philox` | `VllmDualKeyGumbelPhiloxV1` | [`4ba787e`](https://github.com/vllm-project/vllm/commit/4ba787ec9959e566d3b587a796dff07673324da5) | [60 cases](../tests/fixtures/vllm/0.33.0/dual_key_gumbel.json) | Verified |
| 0.34.0 | `dual_key_gumbel` | `philox` | `VllmDualKeyGumbelPhiloxV1` | [`62d4bc3`](https://github.com/vllm-project/vllm/commit/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca) | [60 cases](../tests/fixtures/vllm/0.34.0/dual_key_gumbel.json) | Verified |
| 0.35.0 | `dual_key_gumbel` | `philox` | `VllmDualKeyGumbelPhiloxV1` | [`4cc0dd4`](https://github.com/vllm-project/vllm/commit/4cc0dd4cb95e7cbe783e2532778520cfda95b914) | [60 cases](../tests/fixtures/vllm/0.35.0/dual_key_gumbel.json) | Verified |
