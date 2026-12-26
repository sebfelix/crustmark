"""Generate marked and unmarked Qwen text references with SGLang 1.0.1 on CUDA."""

import argparse
import json
import re
import tempfile
from importlib.metadata import version
from pathlib import Path

MODEL = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
VERSION = "1.0.1"
COMMIT = "48602b700b00aab999a28a1925c8012bec4c604a"
PROMPT = (
    "Write an informative, self-contained essay about how public libraries help "
    "people learn new skills. Use plain English, several paragraphs, and concrete "
    "examples. Do not stop before explaining at least three different benefits."
)
THRESHOLD = 0.01
CONFIGS = {
    "gumbel": {"key": "0x2a", "context_window": 4},
    "dual_key_gumbel": {
        "key": "0x2a",
        "key_b": "0x800000000000002b",
        "context_window": 4,
        "mixing_probability": 0.5,
    },
    "synthid": {
        "keys": [654, 400, 836, 123],
        "ngram_len": 5,
        "context_history_size": 1024,
        "skip_first_ngram_calls": False,
        "num_candidates": 1024,
    },
}
WRONG_KEYS = {
    "gumbel": {"key": "0x2b"},
    "dual_key_gumbel": {"key": "0x2b", "key_b": "0x800000000000002c"},
    "synthid": {"keys": [655, 401, 837, 124]},
}
SAMPLING = {
    "temperature": 0.8,
    "top_p": 0.95,
    "top_k": -1,
    "min_new_tokens": 220,
    "max_new_tokens": 400,
}


def detect(algorithm, config, ids, prompt_ids):
    if algorithm == "synthid":
        import torch
        from scipy.stats import binom
        from sglang.srt.sampling.watermarking.synthid.algorithm import (
            SynthIDConfig,
            compute_g_values_torch,
        )
        from sglang.srt.sampling.watermarking.synthid.state import SynthIDStatePool

        params = SynthIDConfig(**dict(config, keys=tuple(config["keys"])))
        state = SynthIDStatePool(params, 1, "cpu")
        # project ignores column zero, then advances using the preceding tokens.
        hashes, mask = state.project(torch.tensor([0]), torch.tensor([[0] + ids[:-1]]))
        bits = compute_g_values_torch(
            hashes, torch.tensor(ids)[:, None], torch.tensor(params.keys)
        )
        # SGLang can reuse a context after eviction. Count an eligible
        # n-gram only once per completion for Crustmark's statistical test.
        seen = set()
        score = 0
        for i in mask.nonzero().flatten().tolist():
            ngram = (int(hashes[i].item()), ids[i])
            if ngram not in seen:
                seen.add(ngram)
                score += int(bits[i].sum())
        count = len(seen)
        # SGLang provides the bits and mask. Evaluate the binomial tail independently.
        p_value = float(binom.sf(score - 1, count * len(params.keys), 0.5))
    else:
        from sglang.srt.sampling.watermarking.gumbel.detector import WatermarkDetector

        stats = (
            WatermarkDetector(**config)
            .detect_tokens(ids, prompt_token_ids=prompt_ids)
            .combined
        )
        count, score, p_value = stats.num_contexts, stats.score, stats.p_value
    return {
        "num_scored_tokens": count,
        "score": score,
        "p_value": p_value,
        "is_watermarked": p_value <= THRESHOLD,
    }


def generate(engine, tokenizer, rendered, prompt_ids, algorithm, marked, seed):
    config = CONFIGS[algorithm]
    output = engine.generate(
        input_ids=prompt_ids,
        sampling_params=dict(
            SAMPLING, watermark={"enabled": marked}, no_stop_trim=True
        ),
    )
    meta = output["meta_info"]
    ids = output["output_ids"]
    text = output["text"]
    visible = tokenizer.encode(text, add_special_tokens=False)
    terminal = ids[len(visible) :]
    if visible != ids[: len(visible)] or any(
        t not in tokenizer.all_special_ids for t in terminal
    ):
        raise ValueError("Visible text does not round-trip to the original token IDs")
    if (
        len(ids) != meta["completion_tokens"]
        or len(prompt_ids) != meta["prompt_tokens"]
    ):
        raise ValueError("SGLang token counts differ from recorded IDs")
    settings = dict(config)
    generation = {
        "model_repo_id": MODEL,
        "model_commit": REVISION,
        "backend": "cuda",
        "dtype": "float16",
        "prompt": PROMPT,
        "rendered_prompt": rendered,
        "seed": seed,
        "watermarking": marked,
        "temperature": SAMPLING["temperature"],
        "top_p": SAMPLING["top_p"],
        "top_k": SAMPLING["top_k"],
        "min_tokens": SAMPLING["min_new_tokens"],
        "max_tokens": SAMPLING["max_new_tokens"],
        "chat_template_enable_thinking": False,
        "finish_reason": meta["finish_reason"]["type"],
        "output_token_count": len(ids),
        "terminal_token_ids": terminal,
        "full_output_detection": detect(algorithm, config, ids, prompt_ids),
    }
    if algorithm == "synthid":
        generation["num_candidates"] = settings.pop("num_candidates")
    else:
        settings.update(prf="murmur3", max_contexts=4096)
    reference = {
        "name": f"generated_{'watermarked' if marked else 'unmarked'}_essay",
        "generation": generation,
        "in": dict(
            text=text,
            token_ids=visible,
            prompt_token_ids=prompt_ids,
            **settings,
            p_value_threshold=THRESHOLD,
        ),
        "out": detect(algorithm, config, visible, prompt_ids),
    }
    if marked:
        wrong = WRONG_KEYS[algorithm]
        reference["alternate_detections"] = [
            dict(
                name="wrong_key_43" if algorithm == "gumbel" else "wrong_keys",
                **wrong,
                out=detect(algorithm, config | wrong, visible, prompt_ids),
            )
        ]
    return reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=CONFIGS, required=True)
    parser.add_argument(
        "--model-path", type=Path, help="Local snapshot of the pinned revision"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()
    if version("sglang") != VERSION:
        parser.error(f"Install sglang=={VERSION}")
    import sglang as sgl
    from transformers import AutoTokenizer

    model = str(args.model_path.resolve()) if args.model_path else MODEL
    tokenizer = AutoTokenizer.from_pretrained(model, revision=REVISION)
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": PROMPT}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    prompt_ids = tokenizer.encode(rendered, add_special_tokens=False)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "watermark.json"
        path.write_text(json.dumps(CONFIGS[args.algorithm]))
        path.chmod(0o600)
        engine = sgl.Engine(
            model_path=model,
            revision=REVISION,
            dtype="float16",
            random_seed=args.seed,
            context_length=512,
            max_running_requests=1,
            max_total_tokens=2048,
            mem_fraction_static=0.65,
            attention_backend="triton",
            sampling_backend="pytorch",
            disable_cuda_graph=True,
            disable_radix_cache=True,
            enable_watermark=True,
            watermark_config=str(path),
            watermark_algorithm="synthid" if args.algorithm == "synthid" else "gumbel",
        )
        try:
            references = [
                generate(
                    engine,
                    tokenizer,
                    rendered,
                    prompt_ids,
                    args.algorithm,
                    marked,
                    args.seed,
                )
                for marked in (True, False)
            ]
        finally:
            engine.shutdown()
    data = {
        "engine": "sglang",
        "version": VERSION,
        "commit": COMMIT,
        "algorithm": args.algorithm,
        "tokenizer": {"repo_id": MODEL, "commit": REVISION},
        "references": references,
    }
    text = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)
    text = re.sub(
        r'("(?:prompt_)?token_ids": )\[([\d,\s]+)\]',
        lambda m: m[1] + "[" + " ".join(m[2].split()) + "]",
        text,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text + "\n")
    for item in references:
        print(item["name"], item["out"], item.get("alternate_detections", []))


if __name__ == "__main__":
    main()
