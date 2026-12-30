"""Generate both vLLM Gumbel token fixtures with the installed release."""

import argparse
import json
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
COMMITS = {
    "0.30.0": "ced6857afa0ea7b2e3f0846a62e1394e90f15607",
    "0.31.0": "db9527a46873454610df6dbedf79a36d6bf1a7f6",
    "0.32.0": "5df63a7203cdb9328d824a27b682e77c7b9928be",
    "0.33.0": "4ba787ec9959e566d3b587a796dff07673324da5",
    "0.34.0": "62d4bc3c7e33b1b6c906e233e6af2d3506c482ca",
    "0.35.0": "4cc0dd4cb95e7cbe783e2532778520cfda95b914",
    "0.36.0": "770a0d5eab903ce8c34f7fd24334cb190dabae94",
}
ROOT = Path(__file__).resolve().parents[2] / "fixtures" / "tokens" / "vllm"


def positive_tokens(*prfs):
    """Choose the largest uniform among 64 candidates, cycling through the keys."""
    prefix = [-1] * 4
    candidates = torch.arange(64)
    for i in range(40):
        context = torch.tensor([prefix[-4:]])
        prf = prfs[i % len(prfs)]
        prefix.append(prf.uniform(context, candidates).argmax().item())
    return prefix[4:]


def case(tokens, *, key=42, width=4, deduplicate=True, threshold=0.01):
    return {
        "prf": "philox",
        "key": key,
        "deduplicate_contexts": deduplicate,
        "context_width": width,
        "token_ids": tokens,
        "p_value_threshold": threshold,
    }


def inputs():
    repeated = [7, 11, 13, 17, 19, 23, 29, 31] * 10
    high = 2**32 - 1
    varied = [0, high, 2**31, 65535]
    varied.extend((2654435761 * i + 12345) & high for i in range(92))
    positive = positive_tokens(GumbelWatermarkDetector(key=42, context_width=4).prf)
    return {
        "basic": case([7, 11, 13, 7, 11, 17], width=2),
        "empty": case([]),
        "single_high_token": case([high], key=2**32 + 1),
        "long_repeated_deduplicated": case(repeated),
        "long_repeated_all_scored": case(repeated, deduplicate=False),
        "long_varied_high_key": case(
            varied, key=0xFEDCBA9876543210, width=7, threshold=0.05
        ),
        "gumbel_like_positive": case(positive),
        "width_one_zero_key": case([0, 1, 0, 2, 0, 3, high, 0, high, 2], key=0, width=1),
        "max_key_width_five": case(
            [0, high, 2**31, 1, 2, 3, 4, 5, high - 1, 0, 7, 9], key=2**64 - 1, width=5
        ),
        "wrong_key": case(positive, key=43),
        "relaxed_threshold": case([7, 11, 13, 7, 11, 17], width=2, threshold=0.75),
        "max_context_width": case(range(260), key=2**63, width=256),
        "sequence_1024": case(range(1024), width=2),
        "sequence_4096": case(range(4096), width=2, deduplicate=False),
    }


def reference(name, detector, options):
    params = options.copy()
    tokens = params.pop("token_ids")
    result = detector(**params).detect(list(tokens))
    # Keep consecutive IDs compact across all releases and alpha values.
    if isinstance(tokens, range):
        if tokens.start != 0 or tokens.step != 1:
            raise ValueError(f"{name} requires consecutive token IDs starting at zero")
        options = {**params, "token_ids_range_end": tokens.stop}
    return {"name": name, "in": options, "out": asdict(result)}


def generate(release):
    metadata = {"engine": "vllm", "version": release, "commit": COMMITS[release]}
    cases = inputs()
    single = [
        reference(name, GumbelWatermarkDetector, options)
        for name, options in cases.items()
    ]
    detector = DualKeyGumbelWatermarkDetector(key=42, context_width=4, alpha=0.5)
    cases["alternating_keys_positive"] = case(
        positive_tokens(detector.prf, detector.key_b_prf)
    )
    dual = [
        reference(
            f"{name}_alpha_{alpha}",
            DualKeyGumbelWatermarkDetector,
            {**options, "alpha": alpha},
        )
        for name, options in cases.items()
        for alpha in ALPHAS
    ]
    return [
        {**metadata, "algorithm": "gumbel", "references": single},
        {**metadata, "algorithm": "dual_key_gumbel", "references": dual},
    ]


def write_fixture(directory, fixture):
    text = json.dumps(fixture, indent=2, allow_nan=False)
    text = re.sub(
        r'("token_ids": )\[([\d,\s]+)\]',
        lambda m: m[1] + "[" + " ".join(m[2].split()) + "]",
        text,
    )
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{fixture['algorithm']}.json").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", choices=COMMITS)
    release = parser.parse_args().release
    if version("vllm").split("+")[0] != release:
        parser.error(f"Install vLLM {release} to reproduce these fixtures")
    for fixture in generate(release):
        write_fixture(ROOT / release, fixture)
