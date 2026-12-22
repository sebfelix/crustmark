"""Generate dual_key_gumbel.json beside a matching vLLM gumbel.json."""

import argparse
import json
import math
import re
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import torch
from vllm.v1.watermarking.gumbel import (
    DualKeyGumbelWatermarkDetector,
    GumbelWatermarkDetector,
)

ALPHAS = (0.0, 0.1, 0.2, 0.5, 0.8, 1.0)


def detect(detector_type, *, token_ids, **options):
    return asdict(detector_type(**options).detect(token_ids))


def positive_tokens():
    """Alternate key streams over 64 equally likely candidates, without a model."""
    detector = DualKeyGumbelWatermarkDetector(key=42, context_width=4, alpha=0.5)
    prefix = [-1] * 4
    candidates = torch.arange(64)
    for _ in range(20):
        for prf in (detector.prf, detector.key_b_prf):
            context = torch.tensor([prefix[-4:]])
            prefix.append(prf.uniform(context, candidates).argmax().item())
    return prefix[4:]


def generate(source):
    inputs = {}
    for case in source["references"]:
        # Check the environment against the existing single-key results first.
        actual = detect(GumbelWatermarkDetector, **case["in"])
        for field, expected in case["out"].items():
            if not math.isclose(actual[field], expected, rel_tol=1e-12):
                raise ValueError(f"Gumbel mismatch in {case['name']}: {field}")
        inputs[case["name"]] = case["in"]

    inputs["alternating_keys_positive"] = {
        **inputs["gumbel_like_positive"],
        "token_ids": positive_tokens(),
    }
    references = []
    for name, options in inputs.items():
        for alpha in ALPHAS:
            params = {**options, "alpha": alpha}
            references.append({
                "name": f"{name}_alpha_{alpha}",
                "in": params,
                "out": detect(DualKeyGumbelWatermarkDetector, **params),
            })
    return {**source, "algorithm": "dual_key_gumbel", "references": references}


def write_fixture(path):
    fixture = generate(json.loads(path.read_text()))
    text = json.dumps(fixture, indent=2, allow_nan=False)
    # Keep token arrays on one line like the single-key fixtures.
    text = re.sub(
        r'("token_ids": )\[([\d,\s]+)\]',
        lambda m: m[1] + "[" + " ".join(m[2].split()) + "]",
        text
    )
    path.with_name("dual_key_gumbel.json").write_text(text + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gumbel", type=Path)
    path = parser.parse_args().gumbel
    release = json.loads(path.read_text())["version"]
    if version("vllm").split("+")[0] != release:
        parser.error(f"Install vLLM {release} to reproduce this fixture")
    write_fixture(path)
