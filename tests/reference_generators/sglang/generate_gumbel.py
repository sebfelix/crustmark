"""Generate token fixtures with upstream SGLang detectors. Requires msgspec."""
import argparse
import importlib
import json
import re
import sys
import tempfile
from pathlib import Path
from urllib.request import urlopen

import msgspec

PINS = {
    "0.5.22": "baa9befa381511cd4d56f83980951e5a45fffc6d",
    "0.5.23": "297e54fd105e974cdf401e5b4d20253a22c16f90",
    "1.0.0": "168f85b3a1d85935da845cef2dd7fdd777329db1",
    "1.0.1": "48602b700b00aab999a28a1925c8012bec4c604a"
}
DEFAULT_OUTPUT = Path(__file__).resolve().parents[2] / "fixtures" / "tokens" / "sglang"
BASE = "python/sglang/srt/sampling/watermarking"


def load_detector(version, cache):
    # Unique namespaces keep config and detector imports isolated by release.
    package = "sg_" + version.replace(".", "_")
    directory = cache / package
    detector = "gumbel/detector.py" if version == "1.0.1" else "detector.py"
    for name in ("config.py", detector):
        path = directory / name
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://raw.githubusercontent.com/sgl-project/sglang/{PINS[version]}/{BASE}/{name}"
            with urlopen(url, timeout=30) as response:
                path.write_bytes(response.read())
    return importlib.import_module(package + "." + detector[:-3].replace("/", "."))


def cases(det, dual):
    default = dict(key="0x2a", context_window=2, max_contexts=4096,
                   token_ids=[7, 11, 13, 7, 11, 17], prompt_token_ids=[])
    if dual:
        default.update(key_b="0x800000000000002b", mixing_probability=0.5)
    for name, changes in [
        ("basic", {}),
        ("empty", dict(token_ids=[])),
        ("shorter_than_window", dict(token_ids=[1])),
        ("exact_window", dict(token_ids=[1, 2])),
        ("short_prompt", dict(prompt_token_ids=[8])),
        ("full_prompt", dict(prompt_token_ids=[2, 3])),
        ("long_prompt", dict(prompt_token_ids=[0, 1, 2, 3])),
        ("repeated", dict(token_ids=[1] * 10)),
        ("limit_after_repeat", dict(max_contexts=2, context_window=1, token_ids=[1, 1, 2, 3, 4])),
        ("exact_limit", dict(max_contexts=1, token_ids=[1, 2, 3])),
        ("zero_key", dict(key="0", context_window=1)),
        ("max_key_token", dict(key="ffffffffffffffff", token_ids=[0, 1, 4294967295, 0, 1])),
        ("max_window", dict(context_window=64, token_ids=list(range(70)))),
        ("default_limit", dict(context_window=1, token_ids=list(range(4098)))),
    ]:
        yield name, default | changes

    # Synthetic positive controls using upstream hashing and key selection.
    key_a = det.parse_watermark_key(default["key"])
    key_b = det.parse_watermark_key(default["key_b"]) if dual else None
    for probability in ([0.1, 0.5, 0.9] if dual else [None]):
        params = default | dict(prompt_token_ids=[7, 11])
        wrong_keys = dict(key="0x2b")
        suffix = ""
        if dual:
            params["mixing_probability"] = probability
            wrong_keys["key_b"] = "0x2c"
            suffix = f"_mix_{probability}"
            threshold = int(probability * 2**32)
        history = params["prompt_token_ids"].copy()
        for _ in range(40):
            h = det.hash_context(history[-params["context_window"]:])
            key = key_a
            if dual and det.position_coin(key_a, key_b, h) >= threshold:
                key = key_b
            history.append(max(range(128), key=lambda t: det.watermark_hash(key, h, t)))
        params["token_ids"] = history[len(params["prompt_token_ids"]):]
        yield "synthetic_positive" + suffix, params
        yield "wrong_key" + suffix, params | wrong_keys


def generate(version, det, output, dual):
    algorithm = "dual_key_gumbel" if dual else "gumbel"
    references = []
    for name, params in cases(det, dual):
        options = params.copy()
        ids = options.pop("token_ids")
        prompt = options.pop("prompt_token_ids")
        result = det.WatermarkDetector(**options).detect_tokens(ids, prompt_token_ids=prompt)
        references.append({"name": name, "in": params, "out": msgspec.to_builtins(result)})
    data = dict(engine="sglang", version=version, commit=PINS[version],
                algorithm=algorithm, references=references)
    text = json.dumps(data, indent=2, allow_nan=False)
    text = re.sub(r'("(?:prompt_)?token_ids": )\[([\d,\s]+)\]',
                  lambda m: m[1] + "[" + " ".join(m[2].split()) + "]", text)
    path = output / version / f"{algorithm}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        cache = (args.cache or Path(tmp)).resolve()
        sys.path.insert(0, str(cache))
        for version in PINS:
            detector = load_detector(version, cache)
            for dual in (False, True):
                generate(version, detector, args.output, dual)
