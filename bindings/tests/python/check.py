"""Run against the installed Alef wheel. No network or tokenizer required."""

import json
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from unittest import TestCase

import crustmark as cm
from crustmark import Detection, SglangProfile, VllmProfile, WatermarkDetector

ROOT = Path(__file__).resolve().parents[3]
CHECK = TestCase()


def profile_for(fixture, options):
    args = {"release": fixture["version"], "algorithm": fixture["algorithm"]}
    if fixture["engine"] == "vllm":
        return VllmProfile(
            **args,
            key=options["key"],
            context_width=options["context_width"],
            deduplicate_contexts=options["deduplicate_contexts"],
            threshold=options["p_value_threshold"],
            alpha=options.get("alpha"),
        )
    return SglangProfile(
        **args,
        key=int(options["key"], 16),
        context_window=options["context_window"],
        max_contexts=options["max_contexts"],
        threshold=0.01,
        key_b=int(options["key_b"], 16) if "key_b" in options else None,
        mixing_probability=options.get("mixing_probability"),
    )


def compare(detector, case, profile, label):
    options = case["in"]
    tokens = options["token_ids"]
    prompt = options.get("prompt_token_ids", [])
    result = detector.detect(tokens, prompt_token_ids=prompt)
    CHECK.assertIsInstance(result, Detection)
    if isinstance(profile, VllmProfile):
        expected = case["out"]
        count = expected["num_scored_tokens"]
        decision = expected["is_watermarked"]
        tolerance = 1e-12 if profile.alpha in (None, 0, 0.5, 1) else 2e-9
    else:
        expected = case["out"]["combined"]
        count = expected["num_contexts"]
        decision = expected["p_value"] <= profile.threshold
        tolerance = 1e-11 if case["name"] == "default_limit" else 1e-12
    CHECK.assertEqual(result.num_scored_tokens, count, label)
    CHECK.assertIs(result.is_watermarked, decision, label)
    for field, tol in [("score", 1e-12), ("p_value", tolerance)]:
        actual = getattr(result, field)
        CHECK.assertTrue(
            math.isclose(actual, expected[field], rel_tol=tol),
            f"{label} {field}: {actual} vs {expected[field]}",
        )


def check_backend():
    CHECK.assertEqual(
        set(cm.__all__), {"Detection", "SglangProfile", "VllmProfile", "WatermarkDetector"}
    )
    counts = Counter()
    for path in sorted((ROOT / "tests/fixtures").glob("*/*/*.json")):
        fixture = json.loads(path.read_text())
        for case in fixture["references"]:
            profile = profile_for(fixture, case["in"])
            compare(WatermarkDetector(profile), case, profile, f"{path} {case['name']}")
            counts[fixture["engine"], fixture["algorithm"]] += 1
    CHECK.assertEqual(
        dict(counts),
        {
            ("vllm", "gumbel"): 54,
            ("vllm", "dual_key_gumbel"): 360,
            ("sglang", "gumbel"): 64,
            ("sglang", "dual_key_gumbel"): 80,
        },
    )
    check_boundaries()
    print(f"{cm.__name__}: {sum(counts.values())} reference cases and boundary checks passed")


def check_boundaries():
    base = SglangProfile(
        release="1.0.1",
        algorithm="dual_key_gumbel",
        key=42,
        key_b=2**64 - 1,
        threshold=0.01,
        context_window=2,
        max_contexts=4096,
        mixing_probability=0.5,
    )
    for kwargs in (
        {"release": "unknown"},
        {"key_b": None},
        {"algorithm": "gumbel"},
        {"context_window": 0},
        {"context_window": -1},
        {"context_window": 65},
        {"max_contexts": -1},
        {"max_contexts": 4097},
        {"threshold": math.nan},
        {"mixing_probability": 1.0},
        {"mixing_probability": 0.0},
    ):
        with CHECK.assertRaises(ValueError):
            WatermarkDetector(replace(base, **kwargs))
    for field in ("context_window", "max_contexts"):
        with CHECK.assertRaises(TypeError):
            WatermarkDetector(replace(base, **{field: True}))
    CHECK.assertNotIn("key=", repr(base))
    CHECK.assertNotIn("key_b=", repr(base))
    for field in ("key", "key_b"):
        for key in (0, 2**53 + 1, 2**63, 2**64 - 1):
            WatermarkDetector(replace(base, **{field: key}))
        for key in (-1, 2**64):
            with CHECK.assertRaises(OverflowError):
                WatermarkDetector(replace(base, **{field: key}))
        for key in (True, 1.5, "42"):
            with CHECK.assertRaises(TypeError):
                WatermarkDetector(replace(base, **{field: key}))
    detector = WatermarkDetector(base)
    for token in (-1, 2**32):
        with CHECK.assertRaises(OverflowError):
            detector.detect([token], prompt_token_ids=[])
        with CHECK.assertRaises(OverflowError):
            detector.detect([], prompt_token_ids=[token])
    CHECK.assertEqual(detector.detect([], prompt_token_ids=[8]).p_value, 1.0)
    for _ in range(2):
        result = detector.detect([2**32 - 1], prompt_token_ids=[8])
        CHECK.assertEqual(result.num_scored_tokens, 1)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(
            pool.map(
                lambda _: detector.detect([1, 2, 3], prompt_token_ids=[]).score,
                range(20),
            )
        )
    CHECK.assertEqual(len(set(results)), 1)
    profile = VllmProfile(
        release="0.35.0",
        algorithm="gumbel",
        key=42,
        threshold=0.01,
        context_width=2,
        deduplicate_contexts=True,
    )
    detector = WatermarkDetector(profile)
    result = detector.detect((7, 11))
    CHECK.assertEqual(result, detector.detect([7, 11], prompt_token_ids=[8]))
    CHECK.assertIn("p_value=", repr(result))
    with CHECK.assertRaises(FrozenInstanceError):
        result.score = 0.0
    with CHECK.assertRaises(TypeError):
        WatermarkDetector(replace(profile, context_width=True))
    with CHECK.assertRaises(ValueError):
        WatermarkDetector(replace(profile, context_width=-1))
    CHECK.assertNotIn("key=", repr(profile))
    with CHECK.assertRaises(ValueError):
        WatermarkDetector(replace(profile, algorithm="dual_key_gumbel"))


if __name__ == "__main__":
    check_backend()
