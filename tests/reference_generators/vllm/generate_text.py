"""Generate one vLLM Gumbel, dual-key Gumbel or SynthID-Text reference.

Run with a Python environment containing vLLM, Transformers, and the model weights.
For example:

    python tests/reference_generators/vllm/generate_text.py \
        --vllm-source /path/to/pinned-vllm --watermarking on \
        --output /tmp/vllm-reference.json

The output is one fixture reference; review it before adding it to a release JSON.
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path

PROMPT = (
    "Write an informative, self-contained essay about how public libraries help "
    "people learn new skills. Use plain English, several paragraphs, and concrete "
    "examples. Do not stop before explaining at least three different benefits."
)
MODEL = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vllm-source", type=Path, help="Pinned vLLM source checkout or archive")
    parser.add_argument("--model-repo-id", default=MODEL, help="Hugging Face model repo ID")
    parser.add_argument("--model-path", type=Path, help="Use a local snapshot of that repo")
    parser.add_argument("--revision", default=REVISION, help="Pinned model/tokenizer commit")
    parser.add_argument("--watermarking", choices=("on", "off"), required=True)
    parser.add_argument(
        "--algorithm", choices=("gumbel", "dual_key_gumbel", "synthid_text"), default="gumbel"
    )
    parser.add_argument("--depth", type=int, help="Tournament depth for synthid_text (default 30)")
    parser.add_argument("--alpha", type=float, help="Weight of key B for dual_key_gumbel")
    parser.add_argument("--output", type=Path, required=True, help="Write one reference JSON here")
    parser.add_argument("--min-tokens", type=int, default=220)
    parser.add_argument("--max-tokens", type=int, default=400)
    args = parser.parse_args()
    if args.algorithm == "dual_key_gumbel":
        if args.alpha is None or not 0 <= args.alpha <= 1:
            parser.error("dual_key_gumbel requires --alpha in [0, 1]")
    elif args.alpha is not None:
        parser.error("--alpha requires --algorithm dual_key_gumbel")
    if args.algorithm == "synthid_text":
        if args.depth is None:
            args.depth = 30
        if not 1 <= args.depth <= 32:
            parser.error("synthid_text requires --depth in [1, 32]")
    elif args.depth is not None:
        parser.error("--depth requires --algorithm synthid_text")
    return args


def detection_json(detection):
    return {
        "num_scored_tokens": detection.num_scored_tokens,
        "score": detection.score,
        "p_value": detection.p_value,
        "is_watermarked": detection.is_watermarked,
    }


def main():
    args = arguments()
    if args.min_tokens < 0 or args.max_tokens < 1 or args.min_tokens > args.max_tokens:
        raise ValueError("Require 0 <= min-tokens <= max-tokens and max-tokens > 0")

    # These settings must be in place before importing vLLM.
    os.environ.setdefault("VLLM_TARGET_DEVICE", "cpu")
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    if args.vllm_source:
        source = args.vllm_source.resolve()
        if not (source / "vllm" / "__init__.py").is_file():
            raise ValueError(f"Not a vLLM source tree: {source}")
        sys.path.insert(0, str(source))

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.v1.watermarking.gumbel import (
        DualKeyGumbelWatermarkDetector,
        GumbelWatermarkDetector,
    )

    model = str(args.model_path.resolve()) if args.model_path else args.model_repo_id
    tokenizer = AutoTokenizer.from_pretrained(model, revision=args.revision)
    rendered_prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": PROMPT}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    watermarking = args.watermarking == "on"
    detector_type = GumbelWatermarkDetector
    options = {"context_width": 4, "prf": "philox"}
    if args.algorithm == "dual_key_gumbel":
        detector_type = DualKeyGumbelWatermarkDetector
        options["alpha"] = args.alpha
    elif args.algorithm == "synthid_text":
        from vllm.v1.watermarking.synthid_text import SynthIDTextWatermarkDetector

        detector_type = SynthIDTextWatermarkDetector
        options["depth"] = args.depth
    detection_options = {
        **options,
        "deduplicate_contexts": True,
        "p_value_threshold": 0.01,
    }
    llm_options = {
        "model": model,
        "tokenizer": model,
        "revision": args.revision,
        "tokenizer_revision": args.revision,
        "dtype": "float32",
        "runner": "generate",
        "max_model_len": 512,
        "max_num_seqs": 1,
        "kv_cache_memory_bytes": 512 * 1024 * 1024,
        "enforce_eager": True,
        "seed": 123,
    }
    if watermarking:
        llm_options["watermark_config"] = {
            "algorithm": args.algorithm,
            "key": 42,
            **options,
        }
    llm = LLM(**llm_options)
    output = llm.generate(
        [rendered_prompt],
        SamplingParams(
            temperature=0.8,
            top_p=0.95,
            min_tokens=args.min_tokens,
            max_tokens=args.max_tokens,
            seed=123,
            watermarking=watermarking,
        ),
    )[0].outputs[0]

    full_ids = list(output.token_ids)
    content_ids = tokenizer.encode(output.text, add_special_tokens=False)
    if full_ids[: len(content_ids)] != content_ids:
        raise ValueError("Visible text does not re-encode to the generated token IDs")
    terminal_ids = full_ids[len(content_ids) :]
    # SynthID-Text uses Philox internally and has no prf constructor argument.
    detector_args = detection_options.copy()
    if args.algorithm == "synthid_text":
        del detector_args["prf"]
    detector = detector_type(key=42, **detector_args)
    reference = {
        "name": f"generated_{'watermarked' if watermarking else 'unmarked'}_essay",
        "generation": {
            "model_repo_id": args.model_repo_id,
            "model_commit": args.revision,
            "backend": "cpu",
            "dtype": "float32",
            "prompt": PROMPT,
            "seed": 123,
            "watermarking": watermarking,
            "temperature": 0.8,
            "top_p": 0.95,
            "min_tokens": args.min_tokens,
            "max_tokens": args.max_tokens,
            "chat_template_enable_thinking": False,
            "finish_reason": output.finish_reason,
            "output_token_count": len(full_ids),
            "terminal_token_ids": terminal_ids,
            "full_output_detection": detection_json(detector.detect(full_ids)),
        },
        "in": {
            "text": output.text,
            "token_ids": content_ids,
            "key": 42,
            **detection_options,
        },
        "out": detection_json(detector.detect(content_ids)),
    }
    if watermarking:
        wrong_key_detector = detector_type(key=43, **detector_args)
        reference["alternate_detections"] = [
            {
                "name": "wrong_key_43",
                "key": 43,
                "out": detection_json(wrong_key_detector.detect(content_ids)),
            }
        ]

    serialized = json.dumps(reference, ensure_ascii=False, indent=2)
    serialized = re.sub(
        r'("token_ids": )\[\n((?:\s*\d+,?\n)+)\s*\]',
        lambda match: match.group(1)
        + json.dumps([int(value) for value in re.findall(r"\d+", match.group(2))]),
        serialized,
    )
    args.output.write_text(serialized + "\n")


if __name__ == "__main__":
    main()
