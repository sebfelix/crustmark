"""Run Transformers on CPU with the CUDA permutation model from cuda_probe.py."""

import argparse
import json
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import torch
import transformers

import cuda_probe as probe
import red_green as cpu

RTX_PRO_1000 = Path(__file__).with_name("cuda.rtx-pro-1000.json")
QUADRO_RTX_6000 = Path(__file__).with_name("cuda.quadro-rtx-6000.json")
FIXTURE = cpu.ROOT / "tokens" / "transformers" / cpu.VERSION / "red_green_cuda.json"


def replay(report):
    capacity = report["capacity"]

    @lru_cache(maxsize=32)
    def permutation(n, seed):
        keys, blocks = probe.random_keys(n, seed, capacity, probe.key_bits(n))
        order, _ = probe.permute(keys, seed, blocks)
        return torch.from_numpy(order)

    def randperm(n, *, generator, device):
        # Both upstream call sites reseed immediately before randperm.
        return permutation(n, generator.initial_seed())

    with patch.object(torch, "randperm", randperm):
        for row in report["windows"]:
            processor = transformers.WatermarkLogitsProcessor(
                vocab_size=row["n"], device="cpu", seeding_scheme=row["scheme"],
                hashing_key=int(row["key"]), greenlist_ratio=0.25, context_width=len(row["ids"]),
            )
            green = processor._get_greenlist_ids(torch.tensor(row["ids"]))
            if (str(processor.rng.initial_seed()) != row["actual_seed"]
                    or probe.fingerprint(green.numpy()) != row["greenlist"]["sha256"]):
                raise ValueError(f"GPU window mismatch: {row['scheme']} {row['ids']} n={row['n']}")

        cases = list(probe.detector_cases("cpu"))
    return dict(engine="transformers", version=cpu.VERSION, commit=cpu.COMMIT,
                algorithm="red_green", device="cuda_replay", torch=cpu.TORCH,
                thread_capacity=capacity, references=cases)


def check_measurements(path):
    """Compare every device with its own geometry, including all detector outputs."""
    probe.check(path)
    report = json.loads(path.read_text(encoding="utf-8"))
    devices = report["devices"] if report["mode"] == "cuda_all" else [report]
    results = []
    for index, device in enumerate(devices):
        if device["transformers"] != cpu.VERSION or device["torch"] != "2.13.0+cu130":
            raise ValueError(f"GPU {index}: unexpected Transformers or CUDA PyTorch version")
        if not device.get("references"):
            raise ValueError(f"GPU {index}: missing detector cases, rerun the updated probe")
        data = replay(device)
        expected = data["references"]
        for actual, model in zip(device["references"], expected, strict=True):
            if actual != model:
                raise ValueError(f"GPU {index}: {model['name']} mismatch: {actual} != {model}")
        results.append(data)
        print(f"{transformers.__version__} {device['gpu']}: "
              f"{len(expected)} detector cases matched CPU replay")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--report", type=Path, help="Check fresh single- or multi-GPU measurements")
    mode.add_argument("--output", type=Path, help="Write a new fixture instead of comparing")
    args = parser.parse_args()
    if torch.__version__ != cpu.TORCH:
        parser.error(f"Install torch {cpu.TORCH}")
    torch.set_num_threads(4)
    if args.report:
        check_measurements(args.report)
        return
    if args.output and transformers.__version__ != cpu.VERSION:
        parser.error(f"Generate with transformers {cpu.VERSION}")
    (data,) = check_measurements(RTX_PRO_1000)
    check_measurements(QUADRO_RTX_6000)
    if args.output:
        args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    elif data != json.loads(FIXTURE.read_text(encoding="utf-8")):
        raise ValueError("CUDA replay differs from the recorded laptop fixture")


if __name__ == "__main__":
    main()
