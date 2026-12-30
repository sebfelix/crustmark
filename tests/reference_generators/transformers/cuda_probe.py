"""Compare CUDA randperm and Transformers Red-Green with a CPU model of PyTorch 2.13.

Run with Python 3.12, NumPy, CUDA PyTorch 2.13.0 and Transformers 5.27.1.
No repository, model or network is needed after installing dependencies.
Run "python cuda_probe.py --all-gpus" and keep cuda-results-all.json even if
comparisons fail. The --check and --simulate modes only require NumPy.
"""

import argparse
import hashlib
import json
import math
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

KEY = 15485863
WIDE = 2**40 + 3
TABLE_SIZE = 1_000_003
MASK32 = 2**32 - 1
MASK64 = 2**64 - 1


def philox(seed, thread, block):
    """cuRAND subsequence = thread ID. One block contains four 32-bit words."""
    x = np.asarray(block, dtype=np.uint64)
    y = np.uint64(0)
    z = np.asarray(thread, dtype=np.uint64)
    w = np.uint64(0)
    a, b = seed & MASK32, seed >> 32
    for _ in range(10):
        p, q = x * 0xD2511F53, z * 0xCD9E8D57
        x, y = (q >> 32) ^ y ^ a, q & MASK32
        z, w = (p >> 32) ^ w ^ b, p & MASK32
        a, b = (a + 0x9E3779B9) & MASK32, (b + 0xBB67AE85) & MASK32
    return x, y, z, w


def key_bits(n):
    # PyTorch 2.13, aten/src/ATen/native/cuda/Randperm.cu.
    return min(64, math.ceil(math.log2(n - (6 * n * n + 1) / (12 * math.log(0.9)))))


def random_keys(n, seed, capacity, bits):
    """Model the public CUDA distribution kernel for a freshly seeded generator."""
    stride = min(capacity, (n + 255) // 256 * 256)
    # Both signed random_ ranges take the >= 2**28 path (two uint64s per curand4).
    index = np.arange(n, dtype=np.uint64)
    lane = index // stride
    x, y, z, w = philox(seed, index % stride, lane // 2)
    raw = np.where(lane % 2 == 0, (x << 32) | y, (z << 32) | w)
    width = 32 if bits <= 32 else 64
    # random_(signed_min, signed_max) excludes signed_max. Undo the sign-bit
    # bias here because CUB flips it again before extracting the low bits.
    keys = (raw % ((1 << width) - 1)) & ((1 << bits) - 1)
    return keys, (n + 2 * stride - 1) // (2 * stride)


def permute(keys, seed, blocks):
    """Stable radix order followed by the CUDA duplicate-key island shuffle."""
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    equal = np.flatnonzero(sorted_keys[:-1] == sorted_keys[1:])
    for start in equal.tolist():
        if start and sorted_keys[start] == sorted_keys[start - 1]:
            continue
        end = start + 1
        while end + 1 < len(keys) and sorted_keys[end + 1] == sorted_keys[start]:
            end += 1
        for draw, i in enumerate(range(end - start, 0, -1)):
            if draw % 4 == 0:
                words = philox(seed, start, blocks + draw // 4)
            j = int(words[draw % 4]) % (i + 1)
            order[start + i], order[start + j] = order[start + j], order[start + i]
    return order, len(equal)


def fingerprint(values):
    return hashlib.sha256(np.asarray(values, dtype="<i8").tobytes()).hexdigest()


def compare(observed, expected):
    different = np.flatnonzero(observed != expected)
    result = {"sha256": fingerprint(observed), "mismatches": len(different)}
    if len(different):
        result["expected_sha256"] = fingerprint(expected)
        result["first"] = [
            {"index": i, "actual": int(observed[i]), "expected": int(expected[i])}
            for i in different[:4].tolist()
        ]
    return result


def probe_permutation(n, seed, capacity, device):
    bits = key_bits(n)
    keys, blocks = random_keys(n, seed, capacity, bits)
    order, ties = permute(keys, seed, blocks)
    row = dict(n=n, seed=str(seed), bits=bits, ties=ties, blocks=blocks)
    if ties:
        stable = np.argsort(keys, kind="stable")
        row["reshuffled_positions"] = int(np.count_nonzero(stable != order))
    if device is None:
        row["key_sha256"] = fingerprint(keys)
        row["simulated_sha256"] = fingerprint(order)
        return row, order
    import torch

    generator = torch.Generator(device=device).manual_seed(seed)
    dtype = torch.int32 if bits <= 32 else torch.int64
    limits = torch.iinfo(dtype)
    raw = torch.empty(n, device=device, dtype=dtype).random_(
        limits.min, limits.max, generator=generator
    )
    row["key_offset"] = generator.get_offset()
    width = limits.bits
    observed_keys = raw.cpu().numpy().astype(np.uint64)
    observed_keys = (observed_keys ^ (1 << (width - 1))) & ((1 << bits) - 1)
    row["keys"] = compare(observed_keys, keys)
    generator.manual_seed(seed)
    observed = torch.randperm(n, device=device, generator=generator).cpu().numpy()
    row["permutation"] = compare(observed, order)
    row["prefix"] = observed[:12].tolist()
    row["ok"] = (row["key_offset"] == blocks * 4 and not row["keys"]["mismatches"]
                 and not row["permutation"]["mismatches"])
    return row, order


def seed_for(scheme, key, ids, table):
    if scheme == "lefthash":
        return key * ids[-1] % MASK64
    values = [int(table[token % TABLE_SIZE]) + 1 for token in ids]
    # The upstream signed int64 products can overflow before the minimum.
    def signed(value):
        return (value + 2**63) % 2**64 - 2**63
    return min(signed(key * a * values[-1]) for a in values) % MASK64


def probe_processor(scheme, key, ids, n, table, capacity, device):
    seed = seed_for(scheme, key, ids, table)
    keys, blocks = random_keys(n, seed, capacity, key_bits(n))
    green = permute(keys, seed, blocks)[0][:n // 4]
    row = dict(scheme=scheme, key=str(key), ids=ids, n=n, predicted_seed=str(seed))
    if device is None:
        row["simulated_sha256"] = fingerprint(green)
        return row, green
    import torch
    from transformers import WatermarkLogitsProcessor

    processor = WatermarkLogitsProcessor(
        vocab_size=n, device=device, seeding_scheme=scheme, hashing_key=key,
        greenlist_ratio=0.25, context_width=len(ids),
    )
    tokens = torch.tensor(ids, dtype=torch.long, device=device)
    actual = processor._get_greenlist_ids(tokens)
    row["actual_seed"] = str(processor.rng.initial_seed())
    row["greenlist"] = compare(actual.cpu().numpy(), green)
    row["prefix"] = actual[:12].tolist()
    row["repeatable"] = torch.equal(actual, processor._get_greenlist_ids(tokens))
    row["ok"] = (row["actual_seed"] == str(seed) and row["repeatable"]
                 and not row["greenlist"]["mismatches"])
    if scheme == "selfhash":
        row["table"] = compare(processor.fixed_table.cpu().numpy(), table)
        row["ok"] &= not row["table"]["mismatches"]
    return row, green


def run(capacity, device):
    rows, tables, lists = [], {}, {}
    for n, seed in [
        # Seeds 58, 16 and 13 force a nontrivial tie break for these sizes
        # when the grid can cover the entire input in one pass.
        (32, 0), (32, 58), (128, KEY), (129, WIDE), (30083, 16), (30084, 13),
        (32000, KEY), (50257, KEY), (128256, WIDE), (151936, KEY),
        (TABLE_SIZE, KEY), (TABLE_SIZE, WIDE),
    ]:
        row, order = probe_permutation(n, seed, capacity, device)
        rows.append(row)
        if n == TABLE_SIZE:
            tables[seed] = order
    windows = []
    for scheme in ("lefthash", "selfhash"):
        for n, key, ids in [
            (32, KEY, [3]), (32, KEY, [7, 11, 3]), (32, WIDE, [0, 31, 13]),
            (32000, KEY, [7, 11, 3]), (151936, KEY, [7, 11, 3]),
            (151936, WIDE, [0, 151935, 13]),
        ]:
            row, green = probe_processor(scheme, key, ids, n, tables[key], capacity, device)
            windows.append(row)
            if key == KEY and len(ids) == 3:
                lists[scheme, n] = green
    return dict(capacity=capacity, permutations=rows, windows=windows), lists


def detector_cases(device):
    """Run the public detector on fixed completions with both seeding schemes."""
    import torch
    from transformers import PreTrainedConfig, WatermarkDetector, WatermarkingConfig

    for scheme in ("lefthash", "selfhash"):
        for label, ids, changes in [
            ("leading_bos", [1, 7, 11, 13, 7, 11, 17, 0, 127], {}),
            ("unique", [4, 5, 6, 7] * 3, dict(context_width=3, ignore_repeated_ngrams=True)),
            ("wide_key", [0, 31, 13, 2, 5, 7], dict(hashing_key=WIDE, context_width=3)),
            ("large_vocab", [2, 151935, 42, 0, 100000, 9367], dict(vocab_size=151936)),
            ("positive", [14] * 6, dict(vocab_size=32)),
        ]:
            options = dict(
                seeding_scheme=scheme, vocab_size=128, bos_token_id=1, hashing_key=KEY,
                context_width=1, greenlist_ratio=0.25, ignore_repeated_ngrams=False,
                z_threshold=3.0, token_ids=ids,
            )
            options.update(changes)
            config = PreTrainedConfig(
                vocab_size=options["vocab_size"], bos_token_id=options["bos_token_id"]
            )
            watermark = WatermarkingConfig(
                seeding_scheme=scheme, context_width=options["context_width"],
                hashing_key=options["hashing_key"], greenlist_ratio=options["greenlist_ratio"],
            )
            detector = WatermarkDetector(
                config, device, watermark, ignore_repeated_ngrams=options["ignore_repeated_ngrams"]
            )
            result = detector(
                torch.tensor([ids], device=device),
                z_threshold=options["z_threshold"], return_dict=True,
            )
            yield {
                "name": f"{scheme}_{label}",
                "in": options,
                "out": dict(
                    num_scored_tokens=int(result.num_tokens_scored[0]),
                    num_green_tokens=int(result.num_green_tokens[0]),
                    green_fraction=float(result.green_fraction[0]),
                    z_score=float(result.z_score[0]),
                    p_value=float(result.p_value[0]),
                    is_watermarked=bool(result.prediction[0]),
                ),
            }


def check(path):
    """Recompute the probe suite from the GPU geometry, without trusting saved pass flags."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["mode"] != "cuda_all":
        check_device(data)
        return
    devices = data["devices"]
    if not devices or len(devices) != data["device_count"]:
        raise ValueError(f"Incomplete GPU report: {len(devices)}/{data['device_count']}")
    failures = []
    for index, result in enumerate(devices):
        print(f"GPU {index}: {result.get('gpu', 'no measurements')}")
        if result["index"] != index or "exit_code" in result:
            failures.append(f"GPU {index}: missing measurements")
            continue
        try:
            check_device(result)
        except ValueError as error:
            failures.append(f"GPU {index}: {error}")
    if failures:
        raise ValueError("\n".join(failures))


def check_device(data):
    capacity = data["sm_count"] * (data["threads_per_sm"] // 256) * 256
    if data["mode"] != "cuda" or capacity <= 0 or capacity != data["capacity"]:
        raise ValueError("Expected a CUDA report with consistent device geometry")
    expected, _ = run(capacity, None)
    tables = {}
    for group in ("permutations", "windows"):
        for i, (actual, model) in enumerate(zip(data[group], expected[group], strict=True)):
            def compare_field(field, value):
                observed = actual[field]
                if observed != value:
                    raise ValueError(f"{group}[{i}].{field}: GPU {observed}, model {value}")

            def compare_digest(field, digest):
                if actual[field]["sha256"] != digest:
                    raise ValueError(f"{group}[{i}].{field}: SHA-256 mismatch")

            compare_field("n", model["n"])
            if group == "permutations":
                compare_field("seed", model["seed"])
                compare_field("bits", model["bits"])
                compare_field("key_offset", 4 * model["blocks"])
                compare_digest("keys", model["key_sha256"])
                compare_digest("permutation", model["simulated_sha256"])
                if model["n"] == TABLE_SIZE:
                    tables[model["seed"]] = model["simulated_sha256"]
            else:
                for field in ("scheme", "key", "ids"):
                    compare_field(field, model[field])
                compare_field("actual_seed", model["predicted_seed"])
                compare_field("repeatable", True)
                compare_digest("greenlist", model["simulated_sha256"])
                if model["scheme"] == "selfhash":
                    compare_digest("table", tables[model["key"]])
        print(f"{group}: {len(expected[group])} replayed on CPU")


def save(report, output):
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {output}", flush=True)


def all_gpus(count, output):
    """Isolate CUDA contexts and preserve earlier measurements if a device fails."""
    report = dict(mode="cuda_all", device_count=count, devices=[], ok=False)
    with tempfile.TemporaryDirectory() as directory:
        for index in range(count):
            print(f"Testing GPU {index} ({index + 1}/{count})", flush=True)
            path = Path(directory) / f"gpu-{index}.json"
            process = subprocess.run([
                sys.executable, str(Path(__file__).resolve()), "--gpu", str(index),
                "--output", str(path),
            ])
            # A mismatch exits with status 1 but still produces a full report.
            if path.exists():
                result = json.loads(path.read_text(encoding="utf-8"))
            else:
                result = dict(exit_code=process.returncode, ok=False)
            result["index"] = index
            report["devices"].append(result)
            report["ok"] = index + 1 == count and all(d["ok"] for d in report["devices"])
            save(report, output)
    return 0 if report["ok"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--simulate", action="store_true", help="CPU model only, no GPU validation")
    mode.add_argument("--check", type=Path, help="Replay a saved NVIDIA report on CPU")
    parser.add_argument("--output", type=Path, help="JSON file for the results")
    mode.add_argument("--gpu", type=int, default=0, help="Visible CUDA device index (default 0)")
    mode.add_argument("--all-gpus", action="store_true", help="Test all visible GPUs sequentially")
    args = parser.parse_args()
    if args.check:
        check(args.check)
        return 0
    report = dict(numpy=np.__version__, python=platform.python_version())
    if args.simulate:
        report["mode"] = "simulation"
        first, a = run(40 * 1024, None)
        second, b = run(108 * 2048, None)
        report["runs"] = [first, second]
        for (scheme, n), green in a.items():
            overlap = len(np.intersect1d(green, b[scheme, n]))
            print(f"{scheme:8} n={n:6} common green tokens: {overlap}/{len(green)}")
    else:
        import torch
        if not torch.version.cuda or not torch.cuda.is_available():
            parser.error("CUDA unavailable. Use an NVIDIA GPU with CUDA PyTorch, or --simulate.")
        if args.all_gpus:
            return all_gpus(torch.cuda.device_count(), args.output or Path("cuda-results-all.json"))
        import transformers

        report.update(torch=str(torch.__version__), torch_commit=torch.version.git_version,
                      transformers=transformers.__version__, cuda=torch.version.cuda)
        device = torch.device("cuda", args.gpu)
        torch.cuda.set_device(device)
        props = torch.cuda.get_device_properties(device)
        threads = props.max_threads_per_multi_processor
        capacity = props.multi_processor_count * (threads // 256) * 256
        report.update(mode="cuda", gpu=props.name, capability=[props.major, props.minor],
                      sm_count=props.multi_processor_count, threads_per_sm=threads)
        print(report, flush=True)
        result, _ = run(capacity, device)
        report.update(result)
        for group in ("permutations", "windows"):
            passed = sum(row["ok"] for row in result[group])
            print(f"{group}: {passed}/{len(result[group])} exact matches")
        # Preserve the low-level measurements if the public detector fails.
        report["ok"] = False
        output = args.output or Path("cuda-results.json")
        save(report, output)
        report["references"] = list(detector_cases(device))
        print(f"Recorded {len(report['references'])} detector cases for CPU replay")
        report["ok"] = all(row["ok"] for row in result["permutations"] + result["windows"])
    output = args.output or Path("simulation.json" if args.simulate else "cuda-results.json")
    save(report, output)
    return 0 if report.get("ok", True) else 1


if __name__ == "__main__":
    sys.exit(main())
