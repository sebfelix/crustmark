# Crustmark 🦀

Crustmark is a Rust library for detecting watermarks in LLM-generated token IDs or text.
Detection runs on the CPU without model weights, Python or a GPU.

You need the engine version, watermark key and settings used during generation.
Use the original completion token IDs when available.
Re-encoding text with the tokenizer may change token boundaries.

## Quickstart

Run the [token example](examples/basic.rs) from a checkout without downloading a tokenizer.

```sh
cargo run --locked --no-default-features --example basic
```

To use Crustmark in your own project, follow the [installation guide](docs/detection.md#cargo-features).
This example checks a vLLM completion using a public test key.

```rust
use crustmark::{Profile, VllmAlgorithm, VllmPrf, VllmProfile, VllmRelease, WatermarkDetector};

fn main() -> Result<(), crustmark::BuildError> {
    let profile = Profile::Vllm(VllmProfile {
        release: VllmRelease::V0_35_0,
        algorithm: VllmAlgorithm::Gumbel {
            prf: VllmPrf::Philox,
            key: 42,
            context_width: 4,
            deduplicate_contexts: true,
        },
        threshold: 0.01,
    });

    let detector = WatermarkDetector::from_profile(&profile)?;
    let result = detector.detect(&[1, 42, 5, 69, 3, 9, 71]);
    println!("Watermarked? {} (p = {})", result.is_watermarked, result.p_value);
    Ok(())
}
```

## Choose your engine

| Engine | Watermark algorithms |
| --- | --- |
| [vLLM](docs/engines.md#vllm) | Single-key and dual-key Gumbel-max |
| [SGLang](docs/engines.md#sglang) | Single-key and dual-key Aaronson-Gumbel, SynthID |
| [Transformers](docs/engines.md#transformers) | Red-Green with LeftHash or SelfHash, generated on CPU or CUDA |
| [TensorRT-LLM](docs/engines.md#tensorrt-llm) | Single-key and dual-key Gumbel, [WIP](docs/compatibility.md#tensorrt-llm) |

## Documentation

- [Detection guide](docs/detection.md) covers Cargo features, prompts, tokenizers and results.
- [Compatibility](docs/compatibility.md) lists supported releases, verified hardware and numerical differences.
- [Benchmark guide](docs/benchmarks.md) describes the workloads and how to run them.
- [Reference generators](tests/reference_generators/README.md) explain how to reproduce the test data.

## License

Crustmark is licensed under the [Mozilla Public License 2.0](LICENSE).
