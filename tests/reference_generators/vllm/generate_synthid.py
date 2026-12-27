"""Generate CPU SynthID-Text references from the pinned vLLM PR #70164."""

import argparse
import hashlib
import json
import math
import re
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from urllib.request import urlopen

COMMIT = "b5e5b3bde122d857a444c9841206c96e9bbc8a51"
VERSION = "pr-70164-b5e5b3b"
SOURCE = f"https://raw.githubusercontent.com/vllm-project/vllm/{COMMIT}"
GOLDENS = "tests/watermarking/watermarking_goldens.json"
CANDIDATE = "synthid-text-philox-key42-cw4"
OUTPUT = Path(__file__).resolve().parents[2] / "fixtures" / "tokens" / "vllm" / VERSION
DIGESTS = {
    "vllm/config/watermarking.py": "7a4b78eb7363c2eb2701cefd4cefcd85e74ef92b787dc93e45058a5d0ddadaee",
    "vllm/v1/watermarking/detector.py": "85946d3d2de2c9314dfcb875a86eaa57a3b5607e0bc2281332370b4815b7f714",
    "vllm/v1/watermarking/prfs/base.py": "1228cc2d7245c4df4e0ef13b922655f5c22d659f6839f29c02fc43ed909c2072",
    "vllm/v1/watermarking/prfs/philox.py": "7e40acb46ce5bd8db1ac150d5f3f175fc46962686776188850e0ec793aaa9034",
    "vllm/v1/watermarking/synthid_text.py": "60bf230a514f4b2e1b3d68c4fdda97e28158a816dabd9e22fa8929cf0b8a31ed",
    GOLDENS: "f1c20fd574b3c4212bba508a434a0a152c0aa6cf928b9ea34cc9174ba906b2cc",
}


def load_upstream(cache, root):
    for name, digest in DIGESTS.items():
        path = cache / COMMIT / name
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with urlopen(f"{SOURCE}/{name}", timeout=30) as response:
                path.write_bytes(response.read())
        source = path.read_bytes()
        if hashlib.sha256(source).hexdigest() != digest:
            raise ValueError(f"Unexpected SHA-256 for {path}")
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source)

    # Isolate vLLM from installed releases. Only generation and server setup
    # need the CUDA sampler, logging and vLLM's configuration decorator.
    package = root / "vllm"
    (package / "__init__.py").touch()
    (package / "logger.py").write_text("from logging import getLogger as init_logger\n")
    (package / "config/utils.py").write_text(
        "from pydantic.dataclasses import dataclass as config\n"
    )
    wm = package / "v1/watermarking"
    (wm / "prfs/__init__.py").write_text("from .philox import PhiloxPRF\n")
    (wm / "gumbel.py").write_text("_validate_context_width = None\n")
    (wm / "watermarker.py").write_text(
        "RandomSampler = Watermarker = WatermarkSample = object\n"
    )
    sys.path.insert(0, str(root))
    from vllm.v1.watermarking.synthid_text import SynthIDTextWatermarkDetector

    golden = json.loads((root / GOLDENS).read_text())["candidates"][CANDIDATE]
    return SynthIDTextWatermarkDetector, golden


def generate(detector_type, golden):
    references = []

    def add(name, token_ids, **overrides):
        settings = {
            "key": 42,
            "depth": 30,
            "deduplicate_contexts": True,
            "context_width": 4,
            "p_value_threshold": 0.01,
            **overrides,
        }
        result = asdict(detector_type(**settings).detect(token_ids))
        references.append(
            {
                "name": name,
                "in": {"prf": "philox", **settings, "token_ids": token_ids},
                "out": result,
            }
        )
        return result

    tokens = golden["generation"]
    actual = add(CANDIDATE, tokens)
    for field, value in actual.items():
        expected = golden["detection"][field]
        if field == "p_value" and math.isclose(value, expected, rel_tol=1e-10):
            continue
        if value != expected:
            raise ValueError(
                f"Upstream golden mismatch for {field}: {value} vs {expected}"
            )

    add("wrong_key_43", tokens, key=43)
    add("wrong_key_44", tokens, key=44)
    add("empty", [])
    add("repeated_deduplicated", [7] * 7, depth=1)
    add("repeated_all_scored", [7] * 7, depth=1, deduplicate_contexts=False)
    add("width_one_zero_key", [0, 1, 0, 2, 0, 3], key=0, context_width=1, depth=8)
    add(
        "max_key_width_five",
        [7, 11, 13, 17, 19, 23, 29],
        key=2**64 - 1,
        context_width=5,
    )
    for depth in (1, 16, 31, 32):
        add(f"depth_{depth}", [10], depth=depth)
    return {
        "engine": "vllm",
        "version": VERSION,
        "commit": COMMIT,
        "algorithm": "synthid_text",
        "references": references,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--output", type=Path, default=OUTPUT / "synthid_text.json")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        fixture = generate(*load_upstream(args.cache or root / "cache", root))
    text = json.dumps(fixture, indent=2, allow_nan=False)
    text = re.sub(
        r'("token_ids": )\[([\d,\s]+)\]',
        lambda m: m[1] + "[" + " ".join(m[2].split()) + "]",
        text,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text + "\n")


if __name__ == "__main__":
    main()
