# Crustmark bindings

The [Python package](packages/python/README.md) scores token IDs for vLLM,
SGLang, TensorRT-LLM (WIP) and Transformers (CPU). Detection requires no
model weights, Python tokenizer or network access.

## Build and test a wheel

Run these commands from `bindings/` in a checkout of the full repository.
Use stable Rust, a native linker and CPython 3.11 or later. The generated
sources are checked in, so building a wheel does not require Alef.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install maturin==1.17.0
(cd packages/python && maturin build --locked --release --out ../../target/wheels)
python -m pip install --force-reinstall --no-index --no-deps --find-links target/wheels crustmark
python tests/python/check.py
```

The [test script](tests/python/check.py) runs against the installed package.
It checks 718 token cases and six Qwen completions using recorded token IDs.
It also tests release compatibility, integer limits, profile validation,
optional prompts and concurrent calls on a shared detector.

## Where to make changes

| Path | Purpose |
| --- | --- |
| [Rust API](../src/lib.rs) | Source types and detector implementation |
| [alef.toml](alef.toml) | Alef version, generation targets and ownership rules |
| [crates/crustmark-py](crates/crustmark-py/src/lib.rs) | Generated PyO3 wrapper |
| [packages/python/crustmark](packages/python/crustmark/__init__.py) | Generated Python API and type declarations |

The bindings workspace builds the root crate with default features disabled.
Alef delegates `WatermarkDetector.from_profile` directly to the Rust constructor.
PyO3 converts token sequences into owned Rust vectors and releases the GIL
during scoring.

Use the release types' `parse()` methods in Python. The generator excludes the
Rust `FromStr` trait methods and the static `Version.rc` constructor so that
`version.rc` remains a readable property. The Python `Version` constructor
accepts an optional `rc` argument. Two methods on `Detection` expose Red-Green
statistics because the generated enum wrapper has no field accessors.
Alef also generates a constructor for `DetectionDetails::RedGreen`. The enum
remains `#[non_exhaustive]`, but the variant must be constructible from the
separate PyO3 crate. Adding fields to this variant would break Rust callers.

## Regenerate after changing the Rust API

Install [Alef 1.4.0](https://github.com/xberg-io/alef/releases/tag/v1.4.0)
on PATH. Run the entire sequence from `bindings/` to keep scaffolding inside
this Cargo workspace. Include Alef metadata and the workspace lockfile in reviews.

```bash
alef generate
alef scaffold
alef stubs
alef docs
alef verify
cargo fmt --all --check
cargo clippy --locked --workspace --all-targets -- -D warnings
```

Review the diff, rebuild the wheel and run the Python checks. The GitHub
workflow verifies the generated files, tests native wheels and uploads
them as CI artifacts. It has no registry publishing step.
