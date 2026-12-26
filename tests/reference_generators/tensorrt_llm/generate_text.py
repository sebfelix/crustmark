"""Generate paired Qwen text references using TensorRT-LLM and its own detector."""

import argparse
import hashlib
import json
import re
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

from generate_gumbel import COMMIT, DIGESTS, VERSION

MODEL = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
PROMPT = (
    "Write an informative, self-contained essay about how public libraries help "
    "people learn new skills. Use plain English, several paragraphs, and concrete "
    "examples. Do not stop before explaining at least three different benefits."
)
THRESHOLD = 0.01
CONFIG = {
    "key": 42,
    "context_width": 4,
    "prf": "philox",
    "deduplicate_contexts": "single_turn",
    "deduplicate_contexts_max_history": 8192,
}
SAMPLING = {
    "temperature": 0.8,
    "top_p": 0.95,
    "top_k": 0,
    "min_tokens": 220,
    "max_tokens": 400,
}


def generate(llm, tokenizer, rendered, prompt, config, marked, seed):
    from tensorrt_llm import SamplingParams
    from tensorrt_llm.watermark import GumbelWatermarkDetector

    params = SamplingParams(**SAMPLING, seed=seed, watermarking=marked)
    result = llm.generate(prompt, sampling_params=params, use_tqdm=False)
    if list(result.prompt_token_ids) != prompt:
        raise ValueError("The engine changed the input tokens")
    output = result.outputs[0]
    ids = list(output.token_ids)
    text = output.text
    visible = tokenizer.encode(text, add_special_tokens=False)
    terminal = ids[len(visible) :]
    if visible != ids[: len(visible)] or any(
        t not in tokenizer.all_special_ids for t in terminal
    ):
        raise ValueError(
            "Completion text does not round-trip to the original token IDs"
        )

    def detect(tokens, settings):
        detector = GumbelWatermarkDetector(settings, p_value_threshold=THRESHOLD)
        return asdict(detector.detect(tokens, prompt_token_ids=prompt))

    generation = {
        "model_repo_id": MODEL,
        "model_commit": REVISION,
        "backend": "cuda",
        "dtype": "float16",
        "prompt": PROMPT,
        "rendered_prompt": rendered,
        "seed": seed,
        "watermarking": marked,
        **SAMPLING,
        "chat_template_enable_thinking": False,
        "finish_reason": output.finish_reason,
        "output_token_count": len(ids),
        "terminal_token_ids": terminal,
        "full_output_detection": detect(ids, config),
    }
    if config.algorithm == "gumbel_dual_key":
        generation["alpha"] = config.alpha
    case = {
        "name": f"generated_{'watermarked' if marked else 'unmarked'}_essay",
        "generation": generation,
        "in": {
            "text": text,
            "token_ids": visible,
            "prompt_token_ids": prompt,
            **CONFIG,
            "p_value_threshold": THRESHOLD,
        },
        "out": detect(visible, config),
    }
    if marked:
        wrong = config.model_copy(update={"key": 43})
        case["alternate_detections"] = [
            {"name": "wrong_key_43", "key": 43, "out": detect(visible, wrong)}
        ]
    return case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--algorithm", choices=["gumbel", "gumbel_dual_key"], required=True
    )
    parser.add_argument(
        "--model-path", type=Path, help="Local snapshot of the pinned revision"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()
    if version("tensorrt-llm") != VERSION:
        parser.error(f"Install tensorrt-llm=={VERSION}")

    from tensorrt_llm import LLM, watermark
    from tensorrt_llm.llmapi import KvCacheConfig
    from tensorrt_llm.watermark import WatermarkConfig
    from transformers import AutoTokenizer

    for filename, digest in DIGESTS.items():
        path = Path(watermark.__file__).with_name(filename)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            parser.error(f"{path} does not match TensorRT-LLM commit {COMMIT}")

    model = str(args.model_path.resolve()) if args.model_path else MODEL
    tokenizer = AutoTokenizer.from_pretrained(model, revision=REVISION)
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": PROMPT}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    prompt = tokenizer.encode(rendered, add_special_tokens=False)
    config = WatermarkConfig(algorithm=args.algorithm, **CONFIG)
    with LLM(
        model=model,
        revision=REVISION,
        tokenizer_revision=REVISION,
        dtype="float16",
        max_batch_size=1,
        max_seq_len=512,
        max_num_tokens=512,
        enable_autotuner=False,
        cuda_graph_config=None,
        kv_cache_config=KvCacheConfig(
            free_gpu_memory_fraction=0.25, enable_block_reuse=False
        ),
        watermark_config=config,
    ) as llm:
        cases = [
            generate(llm, tokenizer, rendered, prompt, config, marked, args.seed)
            for marked in (True, False)
        ]
    data = {
        "engine": "tensorrt_llm",
        "version": VERSION,
        "commit": COMMIT,
        "algorithm": args.algorithm,
        "tokenizer": {"repo_id": MODEL, "commit": REVISION},
        "references": cases,
    }
    text = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)
    text = re.sub(
        r'("(?:prompt_)?token_ids": )\[([\d,\s]+)\]',
        lambda m: m[1] + "[" + " ".join(m[2].split()) + "]",
        text,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text + "\n")
    for case in cases:
        print(case["name"], case["out"], case.get("alternate_detections", []))


if __name__ == "__main__":
    main()
