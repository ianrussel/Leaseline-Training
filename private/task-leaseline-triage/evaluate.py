"""Objective, judge-free scoring for the extraction task: category+urgency field accuracy on
gold.jsonl. No LLM judge anywhere in this file - `draft_response` is never scored, only the two
closed-set fields, compared by exact (normalized) string match.

Importable: evaluate(cfg, adapter=None, batch=8, max_new=256) -> result dict. Also runnable
directly to eval one model (base or an adapter) and print the score.

API note: this mirrors a proven-working pattern (transformers 5.x + trl 1.10+, dtype= not
torch_dtype=, tok.apply_chat_template + left padding for batched generation) - see this repo's
own README for where that pattern came from. Not yet run end-to-end here (needs a GPU this
machine doesn't have) - verify on the first real RunPod run before trusting it blindly.
"""

import argparse
import json
import re

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer


def normalize(s):
    return " ".join(str(s).lower().split())


def extract_json_obj(text):
    """First {...} block in raw model output, parsed as JSON, or None. Models often wrap the
    answer in prose or a code fence; this tolerates that without executing anything."""
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except (json.JSONDecodeError, ValueError):
        return None


def field_accuracy(pred, target, fields):
    """Fraction of `fields` where pred[f] == target[f] (normalized string compare). A
    non-dict pred, or one missing a field, scores that field wrong rather than raising."""
    per_field = {}
    for f in fields:
        pv = normalize(pred[f]) if isinstance(pred, dict) and f in pred else None
        tv = normalize(target[f])
        per_field[f] = (pv == tv)
    mean = sum(per_field.values()) / len(fields) if fields else 0.0
    return mean, per_field


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def pick_dtype():
    if not torch.cuda.is_available():
        return torch.float32
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def load_model(base_model, adapter=None):
    tok = AutoTokenizer.from_pretrained(base_model)
    tok.padding_side = "left"   # required for correct batched generation
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_model, dtype=pick_dtype(),
        device_map={"": 0} if torch.cuda.is_available() else None,
    )
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    if not torch.cuda.is_available():
        model.to("cpu")
    return model.eval(), tok


def generate(model, tok, message_lists, max_new=256, batch=8):
    outs = []
    for i in range(0, len(message_lists), batch):
        chunk = message_lists[i:i + batch]
        texts = [tok.apply_chat_template(m, add_generation_prompt=True, tokenize=False) for m in chunk]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        for j in range(len(chunk)):
            outs.append(tok.decode(g[j][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip())
        print(f"  eval {min(i + batch, len(message_lists))}/{len(message_lists)}", end="\r")
    print()
    return outs


def evaluate(cfg, adapter=None, batch=8, max_new=256, gold_path=None, model=None, tok=None):
    """Runs generation + scoring on gold.jsonl. Pass an already-loaded model/tok to avoid
    reloading the base model when scoring base and fine-tuned back to back isn't needed."""
    gold_path = gold_path or f"{cfg['data_dir']}/gold.jsonl"
    gold = read_jsonl(gold_path)
    if model is None:
        model, tok = load_model(cfg["base_model"], adapter)

    raw = generate(model, tok, [r["messages"] for r in gold], max_new=max_new, batch=batch)

    fields = gold[0]["fields"] if gold else cfg.get("fields", [])
    per_row = []
    for r, o in zip(gold, raw):
        pred = extract_json_obj(o)
        mean, per_field = field_accuracy(pred, r["target_record"], fields)
        per_row.append({"input": r["messages"][1]["content"], "raw_output": o,
                        "predicted": pred, "target": r["target_record"],
                        "mean_accuracy": mean, "per_field": per_field})

    n = len(gold)
    result = {
        "adapter": adapter,
        "base_model": cfg["base_model"],
        "n": n,
        "fields": fields,
        "mean_field_accuracy": sum(r["mean_accuracy"] for r in per_row) / n if n else 0.0,
        "parse_rate": sum(1 for r in per_row if r["predicted"] is not None) / n if n else 0.0,
        "per_row": per_row,
    }
    return result, model, tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--adapter", default=None, help="path to a saved LoRA adapter; omit to eval the base model")
    ap.add_argument("--out", default=None, help="write the full result JSON here")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    result, _, _ = evaluate(cfg, adapter=args.adapter)
    summary = {k: v for k, v in result.items() if k != "per_row"}
    print(json.dumps(summary, indent=2))

    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)
        print(f"[evaluate] full result (incl. per-row) -> {args.out}")


if __name__ == "__main__":
    main()
