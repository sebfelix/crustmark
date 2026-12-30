# Benchmarks

Run all 77 [Criterion benchmarks](../benches/detection.rs) from the repository root.
The suite uses stored token IDs and requires no tokenizer or model download.

```sh
cargo bench --locked --no-default-features --bench detection
```

Append `-- qwen` to run the eleven Qwen cases.
Use `-- transformers` for all four Red-Green profiles or `-- transformers_cuda` for CUDA permutations only.
Open `target/criterion/report/index.html` to explore the results.

| Scenario | Input tokens | Input sequence |
| --- | --- | --- |
| `unique` | 100, 1,000, 4,096 | Consecutive IDs starting at zero |
| `repeated` | 100, 1,000, 4,096 | IDs 0 through 15 repeated cyclically to exercise context deduplication |
| `qwen` | 400 | The unmarked essay from the [Qwen3-0.6B fixture](../tests/fixtures/text/vllm/0.35.0/gumbel_qwen3_0_6b_generated.json) |

Each scenario tests single-key and dual-key Gumbel profiles for vLLM 0.35.0, SGLang 1.0.1 and TensorRT-LLM 1.4.0rc7.
The SGLang SynthID profile uses eight keys.
Transformers 5.27.1 covers LeftHash and SelfHash with both CPU and CUDA permutations.
The CUDA profiles use a thread capacity of 30,720.
Criterion times one `WatermarkDetector::detect` call without a prompt.
Detector construction (including the SelfHash table), JSON parsing and input generation happen outside the timed loop.

Throughput counts all input tokens, including those skipped during scoring.
All profiles use four-token contexts.
Gumbel scores each distinct context once.
For `repeated`, vLLM scores 20 positions including four with padding.
SGLang Gumbel and TensorRT-LLM use the first four tokens as context only and score 16 positions.
SynthID starts with four zeros and retains 1,024 context hashes.
The first input token is zero, so the first two positions share the same context.
Transformers uses a vocabulary of 151,936 entries and a greenlist ratio of 0.25.
It scores each distinct n-gram once.
With a context width of four, LeftHash deduplicates five-token windows and SelfHash four-token windows.

CI compiles the benchmarks without running them.
For performance comparisons, run both revisions on the same machine under similar load.
