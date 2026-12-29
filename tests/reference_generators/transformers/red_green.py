"""Generate CPU Red-Green fixtures or replay them with another Transformers wheel."""

import argparse
import json
import re
from pathlib import Path

import torch
import transformers
from transformers import PreTrainedConfig, WatermarkDetector, WatermarkingConfig, WatermarkLogitsProcessor

VERSION = "5.27.1"
COMMIT = "7c10499824af65dad91c0f7e0122ab6282d5994c"
TORCH = "2.13.0+cpu"
ROOT = Path(__file__).resolve().parents[2] / "fixtures"
SCHEMES = ("lefthash", "selfhash")
KEY = 15485863
MODEL = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
PROMPT = (
    "Write an informative, self-contained essay about how public libraries help people "
    "learn new skills. Use plain English, several paragraphs, and concrete examples. "
    "Do not stop before explaining at least three different benefits."
)


def detect(options, token_ids):
    model = PreTrainedConfig(vocab_size=options["vocab_size"], bos_token_id=options["bos_token_id"])
    config = WatermarkingConfig(**{
        key: options[key]
        for key in ("seeding_scheme", "context_width", "greenlist_ratio", "hashing_key")
    })
    detector = WatermarkDetector(
        model, "cpu", config, ignore_repeated_ngrams=options["ignore_repeated_ngrams"]
    )
    result = detector(torch.tensor([token_ids]), z_threshold=options["z_threshold"], return_dict=True)
    return dict(
        num_scored_tokens=int(result.num_tokens_scored[0]),
        num_green_tokens=int(result.num_green_tokens[0]),
        green_fraction=float(result.green_fraction[0]),
        z_score=float(result.z_score[0]),
        p_value=float(result.p_value[0]),
        is_watermarked=bool(result.prediction[0]),
    )


def reference(name, scheme, token_ids, **changes):
    options = dict(
        seeding_scheme=scheme, vocab_size=128, bos_token_id=1, hashing_key=KEY,
        context_width=1, greenlist_ratio=0.25, ignore_repeated_ngrams=False,
        z_threshold=3.0, token_ids=token_ids,
    )
    options.update(changes)
    return {"name": name, "in": options, "out": detect(options, token_ids)}


def greenlists():
    """Isolate seed derivation and CPU randperm from windowing and statistics."""
    for scheme in SCHEMES:
        for key, ids in [(KEY, [3]), (KEY, [7, 11, 3]), (2**40 + 3, [0, 31, 13])]:
            options = dict(
                vocab_size=32, seeding_scheme=scheme, hashing_key=key,
                context_width=len(ids), greenlist_ratio=0.25,
            )
            processor = WatermarkLogitsProcessor(device="cpu", **options)
            green = processor._get_greenlist_ids(torch.tensor(ids))
            yield dict(**options, token_ids=ids, seed=processor.rng.initial_seed(),
                       greenlist_ids=green.tolist())


def token_cases():
    basic = [7, 11, 13, 7, 11, 17, 0, 127]
    repeated = [4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 8]
    for scheme in SCHEMES:
        for name, ids, changes in [
            ("basic", basic, {}),
            ("leading_bos", [1] + basic, {}),
            ("interior_bos", [7, 1, 7, 1, 3], {}),
            ("minimum_width_four", [3, 5, 7, 11, 13], dict(context_width=4)),
            ("repeated", repeated, dict(context_width=3)),
            ("unique", repeated, dict(context_width=3, ignore_repeated_ngrams=True)),
            ("long_repeated", list(range(128)) * 32, dict(context_width=3)),
            ("long_unique", list(range(128)) * 32, dict(context_width=3, ignore_repeated_ngrams=True)),
            ("zero_key", basic, dict(hashing_key=0)),
            ("wide_key", basic, dict(hashing_key=2**40 + 3, context_width=4)),
            ("fractional_size", basic, dict(vocab_size=129, greenlist_ratio=0.3)),
            ("empty_greenlist", basic, dict(greenlist_ratio=0.001)),
            ("large_vocab", [2, 151935, 42, 0, 100000, 9367], dict(vocab_size=151936)),
            ("at_threshold", [3] * (4 if scheme == "lefthash" else 3), {}),
            ("above_threshold", [3] * 5, {}),
        ]:
            yield reference(f"{scheme}_{name}", scheme, ids, **changes)


@torch.inference_mode()
def text_cases():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32).eval()
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": PROMPT}], tokenize=False,
        enable_thinking=False, add_generation_prompt=True,
    )
    inputs = tokenizer(rendered, return_tensors="pt", add_special_tokens=False)
    settings = dict(do_sample=False, min_new_tokens=96, max_new_tokens=96)
    samples = {}
    references = []
    for mode in ("unmarked", *SCHEMES):
        config = None if mode == "unmarked" else WatermarkingConfig(
            seeding_scheme=mode, context_width=3, hashing_key=KEY, greenlist_ratio=0.25, bias=3.0
        )
        output = model.generate(**inputs, watermarking_config=config, **settings)
        ids = output[0, inputs.input_ids.shape[1]:].tolist()
        text = tokenizer.decode(ids, skip_special_tokens=False)
        if tokenizer.encode(text, add_special_tokens=False) != ids:
            raise ValueError(f"{mode}: tokenizer round trip failed")
        samples[mode] = dict(text=text, token_ids=ids)
        for scheme in SCHEMES if config is None else [mode]:
            for key in [KEY] if config is None else [KEY, 42]:
                label = "unmarked" if config is None else "marked" if key == KEY else "wrong_key"
                case = reference(
                    f"{scheme}_{label}", scheme, ids, context_width=3, hashing_key=key,
                    vocab_size=model.config.vocab_size, bos_token_id=model.config.bos_token_id,
                )
                if case["out"]["is_watermarked"] != (label == "marked"):
                    raise ValueError(f"Unexpected control result: {case['name']}")
                case["in"].pop("token_ids")
                case["sample"] = mode
                references.append(case)
    return dict(
        tokenizer=dict(repo_id=MODEL, commit=REVISION),
        generation=dict(prompt=PROMPT, rendered_prompt=rendered, dtype="float32", bias=3.0, **settings),
        samples=samples, references=references,
    )


def write(path, **data):
    fixture = dict(engine="transformers", version=VERSION, commit=COMMIT,
                   algorithm="red_green", device="cpu", torch=TORCH, **data)
    text = json.dumps(fixture, indent=2, allow_nan=False, ensure_ascii=False)
    text = re.sub(r'("token_ids": )\[([\d,\s]+)\]',
                  lambda m: m[1] + "[" + " ".join(m[2].split()) + "]", text)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")


def check(path):
    fixture = json.loads(path.read_text(encoding="utf-8"))
    if "greenlists" in fixture and fixture["greenlists"] != list(greenlists()):
        raise ValueError(f"{path}: seed or greenlist mismatch")
    for case in fixture["references"]:
        options = case["in"]
        ids = fixture["samples"][case["sample"]]["token_ids"] if "sample" in case else options["token_ids"]
        actual = detect(options, ids)
        if actual != case["out"]:
            raise ValueError(f"{case['name']}: {actual} != {case['out']}")
    print(transformers.__version__, path.name, len(fixture["references"]), "passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--text", action="store_true", help="Generate Qwen completions instead of token cases")
    parser.add_argument("--check", action="store_true", help="Replay both files without model weights")
    args = parser.parse_args()
    torch.set_num_threads(4)
    tokens = args.output / "tokens" / "transformers" / VERSION / "red_green.json"
    text = args.output / "text" / "transformers" / VERSION / "red_green_qwen3_0_6b_generated.json"
    if torch.__version__ != TORCH:
        parser.error(f"Install torch {TORCH}")
    if args.check:
        check(tokens)
        check(text)
    elif transformers.__version__ != VERSION:
        parser.error(f"Generate with transformers {VERSION}")
    elif args.text:
        write(text, **text_cases())
    else:
        write(tokens, greenlists=list(greenlists()), references=list(token_cases()))
