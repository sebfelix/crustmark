"""Run against the installed Alef wheel. No network or tokenizer required."""

import json
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import metadata
from pathlib import Path
from unittest import TestCase

import crustmark as cm

FIXTURES = Path(__file__).resolve().parents[3] / "tests/fixtures/tokens"
CHECK = TestCase()


def check_wheel_metadata():
    package = metadata("crustmark")
    readme = Path(__file__).resolve().parents[2] / "packages/python/README.md"
    CHECK.assertEqual(package["Description-Content-Type"].split(";")[0], "text/markdown")
    CHECK.assertEqual(package["Description"].strip(), readme.read_text(encoding="utf-8").strip())


def profile_for(fixture, options):
    engine = fixture["engine"]
    name = fixture["algorithm"]
    args = options.copy()
    args.pop("token_ids")
    args.pop("prompt_token_ids", None)
    threshold = args.pop("p_value_threshold", 0.01)
    version = fixture["version"]
    if engine == "vllm":
        release = cm.VllmRelease.parse(version)
        args["prf"] = getattr(cm.VllmPrf, args["prf"].upper())
        algorithm = getattr(cm.VllmAlgorithm, name)(**args)
        profile = cm.Profile.from_vllm(cm.VllmProfile(release, algorithm, threshold))
    elif engine == "sglang":
        release = cm.SglangRelease.parse(version)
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
        release = cm.TensorRtLlmRelease.parse(version)
        args.pop("alpha", None)  # TensorRT-LLM uses alpha only for generation.
        args["prf"] = getattr(cm.TensorRtLlmPrf, args["prf"].upper())
        args["deduplicate_contexts"] = getattr(
            cm.TensorRtLlmDeduplication, args["deduplicate_contexts"].upper()
        )
        algorithm = getattr(cm.TensorRtLlmAlgorithm, name)(**args)
        profile = cm.Profile.from_tensor_rt_llm(cm.TensorRtLlmProfile(release, algorithm, threshold))
    elif engine == "transformers":
        release = cm.TransformersRelease.parse(version)
        threshold = cm.p_value_from_z_score(args.pop("z_threshold"))
        if fixture["device"] == "cuda_replay":
            args["prf"] = cm.TransformersPrf.torch_cuda_philox(fixture["thread_capacity"])
        else:
            CHECK.assertEqual(fixture["device"], "cpu")
            args["prf"] = cm.TransformersPrf.TORCH_CPU_MT19937
        args["seeding_scheme"] = {
            "lefthash": cm.TransformersSeedingScheme.LEFT_HASH,
            "selfhash": cm.TransformersSeedingScheme.SELF_HASH,
        }[args["seeding_scheme"]]
        algorithm = cm.TransformersAlgorithm.red_green(**args)
        profile = cm.Profile.from_transformers(cm.TransformersProfile(release, algorithm, threshold))
    else:
        raise AssertionError(engine)
    CHECK.assertEqual(release.commit(), fixture["commit"])
    # The generated wrapper prints only the variant name, never key material.
    variant = "SynthId" if name == "synthid" else name.title().replace("_", "")
    for display in (str, repr):
        CHECK.assertEqual(display(algorithm), variant)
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
    if "z_score" in output:
        expected = dict(output, score=output["z_score"])
        CHECK.assertIsInstance(result.details, cm.DetectionDetails)
        details = result.details.red_green
        CHECK.assertIsInstance(details, dict)
        CHECK.assertEqual(details["num_green_tokens"], output["num_green_tokens"], label)
        CHECK.assertTrue(
            math.isclose(details["green_fraction"], output["green_fraction"], rel_tol=1e-12), label
        )
    elif "apply_mask" in output:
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
    elif "num_scored_tokens" in output and "z_score" not in output and count >= 1024:
        tolerance = 5e-11
    for field, tol in [("score", 1e-12), ("p_value", tolerance)]:
        actual = getattr(result, field)
        CHECK.assertTrue(
            math.isclose(actual, expected[field], rel_tol=tol),
            f"{label} {field}: {actual} vs {expected[field]}",
        )


def check_backend():
    counts = Counter()
    checked = set()
    for path in sorted(FIXTURES.glob("*/*/*.json")):
        fixture = json.loads(path.read_text())
        if fixture["algorithm"] == "philox":
            continue  # Internal PRF vectors have no detector output.
        pair = fixture["engine"], fixture["algorithm"]
        if pair not in checked:
            check_release_range(fixture)
            checked.add(pair)
        for case in fixture["references"]:
            if "token_ids_range_end" in case["in"]:
                case["in"]["token_ids"] = list(range(case["in"].pop("token_ids_range_end")))
            profile = profile_for(fixture, case["in"])
            CHECK.assertIsInstance(cm.resolve(profile), cm.SchemeId)
            detector = cm.WatermarkDetector.from_profile(profile)
            compare(detector, case, f"{path} {case['name']}")
            counts[fixture["engine"], fixture["algorithm"]] += 1
    CHECK.assertEqual(
        dict(counts),
        {
            ("vllm", "gumbel"): 98,
            ("vllm", "dual_key_gumbel"): 630,
            ("transformers", "red_green"): 40,
            ("sglang", "gumbel"): 64,
            ("sglang", "dual_key_gumbel"): 80,
            ("sglang", "synthid"): 11,
            ("tensorrt_llm", "gumbel"): 25,
            ("tensorrt_llm", "gumbel_dual_key"): 35,
        },
    )
    qwen_count = check_qwen_tokens()
    check_boundaries()
    check_parsing()
    cuda_count = check_cuda_capacity()
    total = sum(counts.values()) + qwen_count + cuda_count
    print(f"{cm.__name__}: {total} reference cases and boundary checks passed")


def check_qwen_tokens():
    path = FIXTURES.parent / "text/transformers/5.27.1/red_green_qwen3_0_6b_generated.json"
    fixture = json.loads(path.read_text())
    CHECK.assertEqual(len(fixture["references"]), 6)
    for case in fixture["references"]:
        tokens = fixture["samples"][case["sample"]]["token_ids"]
        options = dict(case["in"], token_ids=tokens)
        detector = cm.WatermarkDetector.from_profile(profile_for(fixture, options))
        compare(detector, {**case, "in": options}, case["name"])
    return len(fixture["references"])


def check_cuda_capacity():
    CHECK.assertIsNone(cm.TransformersPrf.TORCH_CPU_MT19937.torch_cuda_philox_payload)
    fixture = json.loads((FIXTURES / "transformers/5.27.1/red_green_cuda.json").read_text())
    options = dict(fixture["references"][0]["in"], vocab_size=151_936)
    recordings = FIXTURES.parents[1] / "reference_generators/transformers"
    count = 0
    for name, capacity in [("rtx-pro-1000", 30_720), ("quadro-rtx-6000", 73_728)]:
        recording = json.loads((recordings / f"cuda.{name}.json").read_text())
        CHECK.assertEqual(recording["transformers"], fixture["version"])
        CHECK.assertEqual(recording["capacity"], capacity)
        CHECK.assertEqual(len(recording["references"]), 10)
        for case in recording["references"]:
            profile = profile_for(dict(fixture, thread_capacity=capacity), case["in"])
            compare(cm.WatermarkDetector.from_profile(profile), case, f"{name} {case['name']}")
            count += 1

    # The same two targets swap membership between the recorded GPUs.
    for capacity, green, red in [(30_720, 151_437, 138_616), (73_728, 138_616, 151_437)]:
        prf = cm.TransformersPrf.torch_cuda_philox(capacity)
        CHECK.assertEqual(prf.torch_cuda_philox_payload, {"thread_capacity": capacity})
        profile = profile_for(dict(fixture, thread_capacity=capacity), options)
        detector = cm.WatermarkDetector.from_profile(profile)
        for token, expected_green in [(green, 1), (red, 0)]:
            result = detector.detect([3, token])
            CHECK.assertEqual(result.num_scored_tokens, 1)
            CHECK.assertEqual(result.details.red_green["num_green_tokens"], expected_green)
    profile = profile_for(dict(fixture, thread_capacity=0), options)
    with CHECK.assertRaises(cm.BuildConfigError):
        cm.WatermarkDetector.from_profile(profile)
    return count


def check_parsing():
    CHECK.assertEqual(cm.Version.from_rc(1, 2, 42, 3).rc, 3)
    CHECK.assertFalse(hasattr(cm.Version, "from_str"))
    for cls in (cm.VllmRelease, cm.SglangRelease, cm.TensorRtLlmRelease, cm.TransformersRelease):
        CHECK.assertFalse(hasattr(cls, "from_str"))
        for value, error in (
            ("1.2", cm.InvalidFormatError),
            ("1.x.0", cm.InvalidNumberError),
            ("1.0.0rc", cm.InvalidReleaseCandidateError),
        ):
            with CHECK.assertRaises(error):
                cls.parse(value)
        CHECK.assertIsNone(cls.parse("1.2.42").version.rc)
        version = cls.parse("1.2.42rc3").version
        CHECK.assertEqual((version.major, version.minor, version.patch, version.rc), (1, 2, 42, 3))


def check_release_range(fixture):
    # Reuse a valid configuration, changing only the version. None of these
    # releases has a verified commit, including the compatible patches.
    engine = fixture["engine"]
    if engine == "sglang" and fixture["algorithm"] == "synthid":
        accepted, rejected = ["1.0.2"], ["1.0.1rc1", "1.1.0"]
    else:
        accepted, rejected = {
            "vllm": (["0.36.42"], ["0.29.99", "0.37.0rc1", "0.37.0"]),
            "sglang": (["0.5.24", "1.0.2"], ["0.5.21", "0.6.0", "1.1.0rc1", "1.1.0"]),
            "transformers": (["5.27.42"], ["5.22.9", "5.28.0rc1", "5.28.0"]),
            "tensorrt_llm": ([], ["1.4.0rc6", "1.4.0rc8", "1.4.0"]),
        }[engine]
    options = fixture["references"][0]["in"]
    for version in accepted + rejected:
        profile = profile_for(dict(fixture, version=version, commit=None), options)
        if version in accepted:
            CHECK.assertIsInstance(cm.resolve(profile), cm.SchemeId)
            cm.WatermarkDetector.from_profile(profile).detect(options["token_ids"])
        else:
            with CHECK.assertRaises(cm.UnsupportedReleaseError) as direct:
                cm.resolve(profile)
            with CHECK.assertRaises(cm.ResolveError) as wrapped:
                cm.WatermarkDetector.from_profile(profile)
            CHECK.assertIn(version, str(direct.exception))
            CHECK.assertEqual(str(wrapped.exception), str(direct.exception))
    if fixture["algorithm"] == "synthid":
        release = cm.SglangRelease.parse("1.0.0")
        profile = profile_for(dict(fixture, version="1.0.0", commit=release.commit()), options)
        with CHECK.assertRaises(cm.UnsupportedAlgorithmError) as direct:
            cm.resolve(profile)
        CHECK.assertEqual(direct.exception.algorithm, "synthid")
        with CHECK.assertRaises(cm.ResolveError) as wrapped:
            cm.WatermarkDetector.from_profile(profile)
        CHECK.assertEqual(str(wrapped.exception), str(direct.exception))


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
    profile = cm.SglangProfile(cm.SglangRelease.parse("1.0.1"), algorithm, threshold)
    return cm.WatermarkDetector.from_profile(cm.Profile.from_sglang(profile))


def check_boundaries():
    for kwargs in (
        {"context_window": 0}, {"context_window": 65}, {"max_contexts": 4097},
        {"threshold": math.nan}, {"mixing_probability": 1.0}, {"mixing_probability": 0.0},
    ):
        with CHECK.assertRaises(cm.BuildConfigError):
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

    release = cm.VllmRelease.parse("0.36.0")
    for width in (0, 1, 256, 257):
        algorithm = cm.VllmAlgorithm.gumbel(cm.VllmPrf.PHILOX, 42, width, True)
        profile = cm.Profile.from_vllm(cm.VllmProfile(release, algorithm, 0.01))
        if width in (1, 256):
            cm.WatermarkDetector.from_profile(profile)
        else:
            with CHECK.assertRaises(cm.BuildConfigError):
                cm.WatermarkDetector.from_profile(profile)

    algorithm = cm.VllmAlgorithm.gumbel(cm.VllmPrf.PHILOX, 42, 2, True)
    with CHECK.assertRaises(TypeError):
        cm.VllmProfile("unknown", algorithm, 0.01)
    profile = cm.VllmProfile(cm.VllmRelease.parse("0.35.0"), algorithm, 0.01)
    with CHECK.assertRaises(TypeError):
        cm.Profile.from_sglang(profile)
    detector = cm.WatermarkDetector.from_profile(cm.Profile.from_vllm(profile))
    result = detector.detect((7, 11))
    CHECK.assertIsNone(result.details)
    prompted = detector.detect_with_prompt([7, 11], [8])
    for field in ("num_scored_tokens", "score", "p_value", "is_watermarked"):
        CHECK.assertEqual(getattr(result, field), getattr(prompted, field))
    with CHECK.assertRaises(AttributeError):
        result.score = 0.0


if __name__ == "__main__":
    check_wheel_metadata()
    check_backend()
