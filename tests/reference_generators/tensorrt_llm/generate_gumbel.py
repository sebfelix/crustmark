"""Generate TensorRT-LLM token and Philox fixtures with the upstream CPU detector."""

import argparse
import hashlib
import importlib
import json
import logging
import re
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from types import ModuleType
from urllib.request import urlopen

import numpy as np
from pydantic import BaseModel

VERSION = "1.4.0rc7"
COMMIT = "d420e3d96405f6ed673a17a50030a7f0f5aca593"
SOURCE = f"https://raw.githubusercontent.com/NVIDIA/TensorRT-LLM/{COMMIT}/tensorrt_llm/watermark"
DIGESTS = {
    "config.py": "29391ed1fe91e815ab3ab084a764115c7ed9d79f33cdca77544051bcf4074c3d",
    "detector.py": "7e7ef113407a2ec677864756655645762a681640847bbe57c7039d0547a7f362",
    "prf.py": "a990cce376a2f382748aa09f6dbd2161539ff030fa415c0a4260aa6a99d25cbd",
}
OUTPUT = Path(__file__).resolve().parents[2] / "fixtures" / "tokens" / "tensorrt_llm"


def load_upstream(cache, tmp):
    # Import only the three watermark files, without initializing the GPU runtime.
    package = tmp / "trt_watermark"
    package.mkdir()
    for name, digest in DIGESTS.items():
        path = cache / COMMIT / name
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with urlopen(f"{SOURCE}/{name}", timeout=30) as response:
                path.write_bytes(response.read())
        source = path.read_bytes()
        if hashlib.sha256(source).hexdigest() != digest:
            raise ValueError(f"Unexpected SHA-256 for {path}")
        (package / name).write_bytes(source)

    # Match llmapi.utils.StrictBaseModel's extra-field policy and supply a CPU logger.
    class StrictBaseModel(BaseModel, extra="forbid"):
        pass

    utils = ModuleType("tensorrt_llm.llmapi.utils")
    utils.StrictBaseModel = StrictBaseModel
    logger = ModuleType("tensorrt_llm.logger")
    logger.logger = logging.getLogger("tensorrt_llm")
    sys.modules[utils.__name__] = utils
    sys.modules[logger.__name__] = logger
    sys.path.insert(0, str(tmp))
    return importlib.import_module("trt_watermark.detector"), importlib.import_module(
        "trt_watermark.prf"
    )


def write_fixture(output, algorithm, references):
    data = {
        "engine": "tensorrt_llm",
        "version": VERSION,
        "commit": COMMIT,
        "algorithm": algorithm,
        "references": references,
    }
    text = json.dumps(data, indent=2, allow_nan=False)
    text = re.sub(r"\[([\d,\s]+)\]", lambda m: "[" + " ".join(m[1].split()) + "]", text)
    path = output / VERSION / f"{algorithm}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")


def philox_cases(prf):
    for name, key, context, token in [
        ("basic", 42, [7, 11], 13),
        ("zero", 0, [0], 0),
        ("short_prompt", 42, [prf.PAD_TOKEN, 8], 7),
        ("empty_prompt", 42, [prf.PAD_TOKEN] * 2, 7),
        ("high_key_bit", 1 << 63, [7, 11], 13),
        ("max_key_token", 2**64 - 1, [0, 2**32 - 1], 2**32 - 1),
        ("max_width", 42, list(range(64)), 64),
    ]:
        secondary = prf.secondary_key(key)
        result = {"secondary_key": secondary}
        for label, k in [("primary", key), ("secondary", secondary)]:
            seed = prf.context_seed(k, context)
            uniform = prf.philox_uniform(seed, np.array([token])).item()
            result[label] = {"context_seed": seed, "uniform": uniform}
        yield {
            "name": name,
            "in": {"key": key, "context": context, "token_id": token},
            "out": result,
        }


def cases(prf, dual):
    default = {
        "prf": "philox",
        "key": 42,
        "context_width": 2,
        "deduplicate_contexts": "single_turn",
        "deduplicate_contexts_max_history": 8192,
        "token_ids": [7, 11, 13, 7, 11, 17],
        "prompt_token_ids": None,
        "p_value_threshold": 0.01,
    }
    if dual:
        default["alpha"] = 0.1
    repeat = {"context_width": 1, "token_ids": [1, 2, 1, 3, 1, 4]}
    prompt = {"deduplicate_contexts": "all", "prompt_token_ids": [7, 11, 99]}
    for name, changes in [
        ("basic", {}),
        ("relaxed_threshold", {"p_value_threshold": 0.75}),
        ("empty", {"token_ids": []}),
        ("shorter_than_window", {"token_ids": [1]}),
        ("exact_window", {"token_ids": [1, 2]}),
        ("empty_prompt", {"prompt_token_ids": []}),
        ("short_prompt", {"prompt_token_ids": [8]}),
        ("full_prompt", {"prompt_token_ids": [2, 3]}),
        ("long_prompt", {"prompt_token_ids": [0, 1, 2, 3]}),
        ("no_deduplication", {"deduplicate_contexts": "none"}),
        ("unbounded_history", repeat | {"deduplicate_contexts_max_history": None}),
        ("history_boundary", repeat | {"deduplicate_contexts_max_history": 2}),
        ("history_eviction", repeat | {"deduplicate_contexts_max_history": 1}),
        ("all_without_prompt", {"deduplicate_contexts": "all"}),
        ("all_short_completion", prompt | {"token_ids": [7]}),
        ("all_prompt_repeat", prompt),
        ("all_prompt_evicted", prompt | {"deduplicate_contexts_max_history": 2}),
        ("single_turn_prompt_repeat", {"prompt_token_ids": [7, 11, 99]}),
        ("zero_key", {"key": 0, "context_width": 1}),
        ("max_key_token", {"key": 2**64 - 1, "token_ids": [0, 1, 2**32 - 1, 0, 1]}),
        ("max_width", {"context_width": 64, "token_ids": list(range(70))}),
    ]:
        yield name, default | changes

    # An empty prompt scores the entire sequence, including the first two positions.
    sequence = default.copy()
    del sequence["token_ids"]
    for length, policy in [(1024, "single_turn"), (4096, "none")]:
        yield f"sequence_{length}", sequence | {
            "token_ids_range_end": length,
            "prompt_token_ids": [],
            "deduplicate_contexts": policy,
        }

    # For identical tokens, alpha affects generation only.
    if dual:
        for alpha in (0.0, 1.0):
            yield f"basic_alpha_{alpha}", default | {"alpha": alpha}

    # Synthetic controls: use a fixed schedule of primary/secondary draws.
    # This exercises both detection tests without requiring a model or CUDA.
    for alpha in [0.0, 0.1, 0.5, 0.9, 1.0] if dual else [0.0]:
        history = [7, 11]
        secondary = prf.secondary_key(default["key"])
        for i in range(40):
            key = secondary if i % 10 < round(10 * alpha) else default["key"]
            seed = prf.context_seed(key, history[-2:])
            history.append(int(prf.philox_uniform(seed, np.arange(128)).argmax()))
        params = default | {"prompt_token_ids": history[:2], "token_ids": history[2:]}
        suffix = ""
        if dual:
            params["alpha"] = alpha
            suffix = f"_alpha_{alpha}"
        yield "synthetic_positive" + suffix, params
        yield "wrong_key" + suffix, params | {"key": 43}


def references(det, prf, algorithm):
    for name, params in cases(prf, algorithm == "gumbel_dual_key"):
        options = params.copy()
        if "token_ids_range_end" in options:
            ids = list(range(options.pop("token_ids_range_end")))
        else:
            ids = options.pop("token_ids")
        prompt = options.pop("prompt_token_ids")
        threshold = options.pop("p_value_threshold")
        config = det.WatermarkConfig(algorithm=algorithm, **options)
        detector = det.GumbelWatermarkDetector(config, p_value_threshold=threshold)
        result = detector.detect(ids, prompt_token_ids=prompt)
        if name.startswith(("synthetic_positive", "wrong_key")):
            assert result.is_watermarked == name.startswith("synthetic_positive"), name
        yield {"name": name, "in": params, "out": asdict(result)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        det, prf = load_upstream(args.cache or Path(tmp), Path(tmp))
        write_fixture(args.output, "philox", list(philox_cases(prf)))
        for algorithm in ("gumbel", "gumbel_dual_key"):
            write_fixture(args.output, algorithm, list(references(det, prf, algorithm)))
