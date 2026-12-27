"""Run against the installed Alef wheel. No network or tokenizer required."""

import json
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import TestCase

import crustmark as cm

FIXTURES = Path(__file__).resolve().parents[3] / "tests/fixtures/tokens"
CHECK = TestCase()


def profile_for(fixture, options):
    engine = fixture["engine"]
    name = fixture["algorithm"]
    args = options.copy()
    args.pop("token_ids")
    args.pop("prompt_token_ids", None)
    threshold = args.pop("p_value_threshold", 0.01)
    version = "V" + fixture["version"].replace(".", "_").replace("rc", "_RC")
    if engine == "vllm":
        release = getattr(cm.VllmRelease, version)
        args["prf"] = getattr(cm.VllmPrf, args["prf"].upper())
        algorithm = getattr(cm.VllmAlgorithm, name)(**args)
        profile = cm.Profile.from_vllm(cm.VllmProfile(release, algorithm, threshold))
    elif engine == "sglang":
        release = getattr(cm.SglangRelease, version)
        if name == "synthid":
            algorithm = cm.SglangAlgorithm.synth_id(**args)
        else:
            args["key"] = int(args["key"], 16)
            if name == "dual_key_gumbel":
                args["key_a"] = args.pop("key")
                args["key_b"] = int(args["key_b"], 16)
            algorithm = getattr(cm.SglangAlgorithm, name)(cm.SglangPrf.MURMUR_HASH3, **args)
        profile = cm.Profile.from_sglang(cm.SglangProfile(release, algorithm, threshold))
    elif engine == "tensorrt_llm":
        release = getattr(cm.TensorRtLlmRelease, version)
        args.pop("alpha", None)  # TensorRT-LLM uses alpha only for generation.
        args["prf"] = getattr(cm.TensorRtLlmPrf, args["prf"].upper())
        args["deduplicate_contexts"] = getattr(
            cm.TensorRtLlmDeduplication, args["deduplicate_contexts"].upper()
        )
        algorithm = getattr(cm.TensorRtLlmAlgorithm, name)(**args)
        profile = cm.Profile.from_tensor_rt_llm(cm.TensorRtLlmProfile(release, algorithm, threshold))
    else:
        raise AssertionError(engine)
    for display in (str, repr):
        CHECK.assertIn("<redacted>", display(algorithm))
    return profile


def synthid_expected(options, output):
    # SGLang supplies bits and a mask. Count each eligible padded n-gram once.
    n = options["ngram_len"]
    tokens = [0] * (n - 1) + options["token_ids"]
    seen = set()
    ones = 0
    for i, (apply, bits) in enumerate(zip(output["apply_mask"], output["g_values"], strict=True)):
        window = tuple(tokens[i : i + n])
        if apply and window not in seen:
            seen.add(window)
            ones += bits.count("1")
    trials = len(seen) * len(options["keys"])
    tail = sum(math.comb(trials, k) for k in range(ones, trials + 1))
    return {"num_scored_tokens": len(seen), "score": ones, "p_value": tail / 2**trials}


def compare(detector, case, label):
    options, output = case["in"], case["out"]
    tokens = options["token_ids"]
    prompt = options.get("prompt_token_ids")
    # TensorRT-LLM distinguishes unknown prompts from explicitly empty ones.
    result = detector.detect(tokens) if prompt is None else detector.detect_with_prompt(tokens, prompt)
    CHECK.assertIsInstance(result, cm.Detection)
    if "apply_mask" in output:
        expected = synthid_expected(options, output)
    else:
        expected = output.get("combined", output)
    count = next(expected[k] for k in ("num_scored_tokens", "num_contexts", "num_scored") if k in expected)
    CHECK.assertEqual(result.num_scored_tokens, count, label)
    decision = expected.get("is_watermarked", expected["p_value"] <= 0.01)
    CHECK.assertIs(result.is_watermarked, decision, label)
    tolerance = 1e-11 if case["name"] == "default_limit" else 1e-12
    if "num_scored_tokens" in output and options.get("alpha") not in (None, 0, 0.5, 1):
        tolerance = 2e-9
    for field, tol in [("score", 1e-12), ("p_value", tolerance)]:
        actual = getattr(result, field)
        CHECK.assertTrue(
            math.isclose(actual, expected[field], rel_tol=tol),
            f"{label} {field}: {actual} vs {expected[field]}",
        )


def check_backend():
    counts = Counter()
    for path in sorted(FIXTURES.glob("*/*/*.json")):
        fixture = json.loads(path.read_text())
        if fixture["algorithm"] == "philox":
            continue  # Internal PRF vectors have no detector output.
        for case in fixture["references"]:
            profile = profile_for(fixture, case["in"])
            CHECK.assertIsInstance(cm.resolve(profile), cm.SchemeId)
            detector = cm.WatermarkDetector.from_owned_profile(profile)
            compare(detector, case, f"{path} {case['name']}")
            counts[fixture["engine"], fixture["algorithm"]] += 1
    CHECK.assertEqual(
        dict(counts),
        {
            ("vllm", "gumbel"): 54,
            ("vllm", "dual_key_gumbel"): 360,
            ("sglang", "gumbel"): 64,
            ("sglang", "dual_key_gumbel"): 80,
            ("sglang", "synthid"): 11,
            ("tensorrt_llm", "gumbel"): 22,
            ("tensorrt_llm", "gumbel_dual_key"): 32,
        },
    )
    check_boundaries()
    print(f"{cm.__name__}: {sum(counts.values())} reference cases and boundary checks passed")


def dual_detector(threshold=0.01, **overrides):
    args = dict(
        prf=cm.SglangPrf.MURMUR_HASH3,
        key_a=42,
        key_b=2**64 - 1,
        context_window=2,
        max_contexts=4096,
        mixing_probability=0.5,
    )
    algorithm = cm.SglangAlgorithm.dual_key_gumbel(**(args | overrides))
    profile = cm.SglangProfile(cm.SglangRelease.V1_0_1, algorithm, threshold)
    return cm.WatermarkDetector.from_owned_profile(cm.Profile.from_sglang(profile))


def check_boundaries():
    for kwargs in (
        {"context_window": 0}, {"context_window": 65}, {"max_contexts": 4097},
        {"threshold": math.nan}, {"mixing_probability": 1.0}, {"mixing_probability": 0.0},
    ):
        # Alef 1.3.1 maps constructor errors to RuntimeError (xberg-io/alef#1291).
        with CHECK.assertRaises(RuntimeError):
            dual_detector(**kwargs)
    for field in ("context_window", "max_contexts"):
        with CHECK.assertRaises(OverflowError):
            dual_detector(**{field: -1})
    for field in ("key_a", "key_b"):
        for key in (0, 2**53 + 1, 2**63, 2**64 - 1):
            dual_detector(**{field: key})
        for key in (-1, 2**64):
            with CHECK.assertRaises(OverflowError):
                dual_detector(**{field: key})
        for key in (None, 1.5, "42"):
            with CHECK.assertRaises(TypeError):
                dual_detector(**{field: key})
    detector = dual_detector()
    for token in (-1, 2**32):
        with CHECK.assertRaises(OverflowError):
            detector.detect([token])
        with CHECK.assertRaises(OverflowError):
            detector.detect_with_prompt([], [token])
    CHECK.assertEqual(detector.detect_with_prompt([], [8]).p_value, 1.0)
    CHECK.assertEqual(detector.detect_with_prompt([2**32 - 1], [8]).num_scored_tokens, 1)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: detector.detect([1, 2, 3]).score, range(20)))
    CHECK.assertEqual(len(set(results)), 1)

    algorithm = cm.VllmAlgorithm.gumbel(cm.VllmPrf.PHILOX, 42, 2, True)
    with CHECK.assertRaises(TypeError):
        cm.VllmProfile("unknown", algorithm, 0.01)
    profile = cm.VllmProfile(cm.VllmRelease.V0_35_0, algorithm, 0.01)
    with CHECK.assertRaises(TypeError):
        cm.Profile.from_sglang(profile)
    detector = cm.WatermarkDetector.from_owned_profile(cm.Profile.from_vllm(profile))
    result = detector.detect((7, 11))
    prompted = detector.detect_with_prompt([7, 11], [8])
    for field in ("num_scored_tokens", "score", "p_value", "is_watermarked"):
        CHECK.assertEqual(getattr(result, field), getattr(prompted, field))
    with CHECK.assertRaises(AttributeError):
        result.score = 0.0


if __name__ == "__main__":
    check_backend()
