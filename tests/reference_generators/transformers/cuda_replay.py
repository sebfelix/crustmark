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

REPORT = Path(__file__).with_name("cuda.rtx-pro-1000.json")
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

        cases = []
        for scheme in cpu.SCHEMES:
            for label, ids, options in [
                ("leading_bos", [1, 7, 11, 13, 7, 11, 17, 0, 127], {}),
                ("unique", [4, 5, 6, 7] * 3, dict(context_width=3, ignore_repeated_ngrams=True)),
                ("wide_key", [0, 31, 13, 2, 5, 7], dict(hashing_key=probe.WIDE, context_width=3)),
                ("large_vocab", [2, 151935, 42, 0, 100000, 9367], dict(vocab_size=151936)),
                ("positive", [14] * 6, dict(vocab_size=32)),
            ]:
                cases.append(cpu.reference(f"{scheme}_{label}", scheme, ids, **options))
    return dict(engine="transformers", version=cpu.VERSION, commit=cpu.COMMIT,
                algorithm="red_green", device="cuda_replay", torch=cpu.TORCH,
                thread_capacity=capacity, references=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write a new fixture instead of comparing")
    args = parser.parse_args()
    if torch.__version__ != cpu.TORCH:
        parser.error(f"Install torch {cpu.TORCH}")
    torch.set_num_threads(4)
    probe.check(REPORT)
    data = replay(json.loads(REPORT.read_text(encoding="utf-8")))
    if args.output:
        if transformers.__version__ != cpu.VERSION:
            parser.error(f"Generate with transformers {cpu.VERSION}")
        args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    elif data != json.loads(FIXTURE.read_text(encoding="utf-8")):
        raise ValueError("CUDA replay differs from the recorded fixture")
    print(transformers.__version__, len(data["references"]), "detector cases matched" if not args.output else "detector cases written")


if __name__ == "__main__":
    main()
