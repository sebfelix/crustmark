"""Generate per-token SynthID references with SGLang's CPU path. Requires PyTorch."""

import argparse
import json
import sys
import tempfile
from pathlib import Path
from urllib.request import urlopen

import torch

VERSION = "1.0.1"
COMMIT = "48602b700b00aab999a28a1925c8012bec4c604a"
OUTPUT = Path(__file__).resolve().parents[2] / "fixtures" / "tokens" / "sglang"
BASE = "sglang/srt/sampling/watermarking/synthid"


def load_upstream(cache):
    # Use namespace packages to avoid importing the full serving stack.
    for name in ("sglang/kernels/ops/sampling/synthid.py", f"{BASE}/algorithm.py", f"{BASE}/state.py"):
        path = cache / COMMIT / name
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://raw.githubusercontent.com/sgl-project/sglang/{COMMIT}/python/{name}"
            with urlopen(url, timeout=30) as response:
                path.write_bytes(response.read())
    sys.path.insert(0, str(cache / COMMIT))
    from sglang.srt.sampling.watermarking.synthid import algorithm, state

    for module in (algorithm, state, sys.modules["sglang.kernels.ops.sampling.synthid"]):
        if not Path(module.__file__).resolve().is_relative_to((cache / COMMIT).resolve()):
            raise RuntimeError("Run in an environment without an installed sglang package.")
    return algorithm, state


def cases():
    defaults = dict(keys=[1, 2], ngram_len=3, context_history_size=4,
                    skip_first_ngram_calls=False, token_ids=[2, 1, 7, 8, 7, 8, 9])
    for name, changes in [
        ("basic", {}),
        ("empty", dict(token_ids=[])),
        ("reversed_keys", dict(keys=[2, 1])),
        ("signed_keys", dict(keys=[-(2**63), -1, 0, 2**63 - 1])),
        ("zero_padding", dict(token_ids=[0, 0, 1, 2])),
        ("skip_first", dict(skip_first_ngram_calls=True, token_ids=[0, 0, 1, 2])),
        ("short", dict(skip_first_ngram_calls=True, token_ids=[7])),
        ("repeat_refresh", dict(ngram_len=2, context_history_size=2, token_ids=[7, 7, 8, 7, 9])),
        ("eviction", dict(ngram_len=2, context_history_size=2, token_ids=[7, 8, 9, 7, 1])),
        ("minimum", dict(keys=[0], ngram_len=2, context_history_size=1)),
        ("maximum", dict(keys=list(range(64)), ngram_len=17, context_history_size=2048,
                         token_ids=list(range(1, 19)))),
    ]:
        yield name, defaults | changes


def evaluate(algorithm, state, keys, token_ids, **options):
    config = algorithm.SynthIDConfig(keys=tuple(keys), **options)
    pool = state.SynthIDStatePool(config, 1, "cpu")
    slots = torch.tensor([0])
    pool.seed(slots, [()])
    result = dict(hash_iv=config.hash_iv, context_hashes=[], apply_mask=[], g_values=[])
    for token in token_ids:
        hashes, mask = pool.current(slots)
        bits = algorithm.compute_g_values_torch(hashes, torch.tensor([[token]]), torch.tensor(keys))
        result["context_hashes"].append(hashes.item())
        result["apply_mask"].append(mask.item())
        # Keep raw bits even for masked positions to test hashing independently.
        result["g_values"].append("".join(map(str, bits[0, 0].tolist())))
        pool.commit(slots, torch.tensor([token]))
    return result


def generate(cache, output):
    algorithm, state = load_upstream(cache)
    references = [
        {"name": name, "in": params, "out": evaluate(algorithm, state, **params)}
        for name, params in cases()
    ]
    data = dict(engine="sglang", version=VERSION, commit=COMMIT,
                algorithm="synthid", references=references)
    path = output / VERSION / "synthid.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        generate((args.cache or Path(tmp)).resolve(), args.output)
