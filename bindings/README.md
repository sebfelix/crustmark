# Crustmark bindings

The [Python package](packages/python/README.md) scores token IDs for vLLM
and SGLang. The Rust core builds with its default features disabled. Detection
requires no model weights, Python tokenizer or network access.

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
It checks all 558 upstream reference cases, integer limits, profile validation,
optional prompts and concurrent calls on a shared detector.

## Where to make changes

| Path | Purpose |
| --- | --- |
| [crates/crustmark-bridge](crates/crustmark-bridge/src/lib.rs) | Handwritten conversion from a flat configuration to Rust engine profiles |
| [alef.toml](alef.toml) | Alef version, generation targets and ownership rules |
| [crates/crustmark-bridge-py](crates/crustmark-bridge-py/src/lib.rs) | Generated PyO3 wrapper |
| [packages/python/crustmark](packages/python/crustmark/__init__.py) | Handwritten public API in `__init__.py` and generated native stubs |
| [docs/reference](docs/reference/api-python.md) | Generated reference for the low-level bridge |
| [tests/python](tests/python/check.py) | Public API and fixture checks |

The Python profiles accept unsigned 64-bit integers. The bridge takes decimal
strings so future bindings can preserve every key bit across runtimes with
limited integer precision. See [Alef #1228](https://github.com/xberg-io/alef/issues/1228).
Conversion happens once per detector. PyO3 converts token sequences into
owned Rust vectors on each call and releases the GIL for scoring.

## Regenerate after changing the bridge

Install [Alef 1.0.0](https://github.com/xberg-io/alef/releases/tag/v1.0.0)
on PATH. Run the entire sequence from `bindings/` to keep scaffolding inside
this Cargo workspace. Alef writes its own metadata alongside the generated
files. Include those records and the workspace lockfile in reviews.

```bash
cargo fmt -p crustmark-bridge
alef generate
alef scaffold
alef stubs
alef docs
alef verify
cargo fmt --all --check
cargo clippy --locked --workspace --all-targets -- -D warnings
```

Review the diff, rebuild the wheel and run the Python checks. The ownership
rules protect the public Python API during regeneration. Alef regenerates
the native wrapper and its type declarations. The GitHub workflow verifies
the generated files, tests native wheels and uploads them as CI artifacts.
It has no registry publishing step.
