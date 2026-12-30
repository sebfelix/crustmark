# Transformers CUDA references

The [laptop report](cuda.rtx-pro-1000.json) and [Quadro report](cuda.quadro-rtx-6000.json) record Transformers 5.27.1 and PyTorch 2.13.0+cu130 at thread capacities 30,720 and 73,728.
The original permutation and processor measurements matched across three Quadros.
The full detector ran on one Quadro and one laptop GPU, with ten cases per device.
Rust tests read both reports and the [laptop detector replay fixture](../../fixtures/tokens/transformers/5.27.1/red_green_cuda.json) directly.
The tests require no CUDA runtime, Python, weights or tokenizer.

## Run on a separate NVIDIA machine

Copy just [cuda_probe.py](cuda_probe.py).
To match the detector references, use Python 3.12, PyTorch 2.13.0+cu130 and Transformers 5.27.1.
Use a separate environment.
For example, on a machine with a CUDA 13-compatible driver and GPU, run the following commands in the directory containing the script.

```sh
uv venv --python 3.12
uv pip install --torch-backend=cu130 "torch==2.13.0" "transformers==5.27.1" "numpy==2.5.5"
.venv/bin/python cuda_probe.py --all-gpus
```

In an existing environment, run `python cuda_probe.py --all-gpus`.
This also works on a single GPU.
Each visible CUDA device runs in its own process, one at a time.
The script updates **cuda-results-all.json** after each device.
It respects `CUDA_VISIBLE_DEVICES` and uses local device indices.
For a single-device report, `--gpu 1` selects the second visible GPU and writes `cuda-results.json`.
Use `--output` to keep multiple runs.

Keep the JSON even if the script exits with status 1.
It records mismatches for diagnosis.
If a device fails before producing measurements, its entry contains the process exit code.
The report includes GPU model, SM count, threads per SM and software versions.
It contains no device UUID or local paths.
Seeds and token IDs are public test values.

## What the checks isolate

1. Recreate the random sort keys and compare all bits used by the radix sort with a freshly seeded CUDA `random_` call.
   Check its generator offset.
2. Reseed and compare every position of the permutation with CUDA `torch.randperm`.
   Sizes 30,083 and 30,084 straddle the 32/64-bit key boundary.
   Three cases specifically exercise tie breaking.
3. Run the upstream `WatermarkLogitsProcessor` for both seeding schemes.
   Compare the full fixed table for SelfHash, the exact generator seed, the complete ordered greenlist and repeatability for the same input.
   The input window ends with the candidate for SelfHash and with the preceding token for LeftHash.
4. Run the public Transformers `WatermarkDetector` with CUDA input tensors and a CUDA logits processor.
   Record the scored and green token counts, green fraction, z-score, p-value and decision for each of ten fixed inputs.
   These cases need no model weights or text generation.

The device-level `ok` flag covers the permutation and processor comparisons and requires the detector run to finish.
Verify the recorded detector values separately on the CPU with the [replay environment](README.md#reproduce).

```sh
python -B tests/reference_generators/transformers/cuda_replay.py --report cuda-results-all.json
```

This checks each device against a replay using its own thread capacity.
Use the NumPy check below to verify just the permutation and processor data.

The JSON stores fingerprints of the full arrays as little-endian signed 64-bit integers, mismatch counts and the first differences.

## CPU simulation

To replay both recorded GPU configurations from the repository root, install NumPy and run the following commands.

```sh
python tests/reference_generators/transformers/cuda_probe.py --check tests/reference_generators/transformers/cuda.rtx-pro-1000.json
python tests/reference_generators/transformers/cuda_probe.py --check tests/reference_generators/transformers/cuda.quadro-rtx-6000.json
```

For a multi-device run, pass `--check cuda-results-all.json` instead.

The check uses the reported device geometry to regenerate the sort keys, permutations, SelfHash tables, seeds and ordered greenlists.
It compares them with the recorded GPU measurements independently of the saved pass flags.
This tests the CPU model against an existing run.
It does not execute CUDA.

`python cuda_probe.py --simulate` compares two hypothetical thread capacities (40 × 1,024 and 108 × 2,048) and writes `simulation.json`.
It reports the intersection of the green token sets for the same key and window.
It never records a CUDA pass.
The model assumes a fresh generator for each permutation.

The [distribution kernel](https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/aten/src/ATen/native/cuda/DistributionTemplates.h#L50-L87) caps the grid using device properties.
Different caps can assign different Philox words to the same token when the input exceeds the smaller grid.
SelfHash also uses a permutation of 1,000,003 entries, so even a small vocabulary can be affected.
See the upstream [permutation](https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/aten/src/ATen/native/cuda/Randperm.cu) and [duplicate handling](https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/aten/src/ATen/native/cuda/Randperm.cuh).

## Replay the upstream detector across releases

Use the [CPU environment](README.md#reproduce) with NumPy 2.5.5.
Run [cuda_replay.py](cuda_replay.py) from the repository root.

```sh
python -B tests/reference_generators/transformers/cuda_replay.py
```

The script verifies both GPU reports and temporarily replaces `torch.randperm` with the CUDA model.
Both upstream call sites reseed the generator before each permutation.
The replay uses the generator's initial seed and does not model arbitrary sequences of PyTorch RNG calls.

The installed Transformers processor must reproduce the 12 recorded window seeds and complete ordered greenlists.
The upstream detector then scores five inputs per seeding scheme.
They cover BOS removal, deduplication, wide keys, a large vocabulary and a laptop positive control.
The script compares all outputs with the corresponding GPU measurements.
The `selfhash_positive` input scores six green tokens on the laptop and zero on the Quadro.

Repeat the command with each [listed release](README.md#release-comparison).
Run these commands to regenerate the laptop replay fixture with Transformers 5.27.1.

```sh
python -B tests/reference_generators/transformers/cuda_replay.py --output target/red_green_cuda.json
diff tests/fixtures/tokens/transformers/5.27.1/red_green_cuda.json target/red_green_cuda.json
```
