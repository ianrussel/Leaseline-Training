"""Standalone QLoRA fine-tune for Leaseline's maintenance-triage extraction task. Trains one
adapter, then evaluates base vs. fine-tuned on gold.jsonl and writes an ACCEPT/REJECT report -
no LLM judge anywhere, just objective field accuracy (see evaluate.py).

API note: the model-loading/SFTTrainer call shapes here mirror a proven-working pattern from a
separate project's fine-tuning pipeline (transformers 5.x + trl 1.10+: `dtype=` not
`torch_dtype=`, `peft_config=` passed straight to SFTTrainer rather than manually wrapping the
model with get_peft_model() first). This exact file has NOT been run end-to-end yet - no GPU on
this machine. Verify on the first real RunPod run (see README.md) before trusting it blindly;
if the run fails on an API mismatch, it's almost certainly a trl/transformers version drift
against requirements.txt's pins, not a logic error in this file.

Usage (run from this folder, on a GPU):
    python train.py --config config.yaml [--seed 0] [--run-name my-run]
"""

import argparse
import json
import os

# Long context can fragment VRAM on a small GPU; opt into expandable segments before CUDA init.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import yaml
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

import evaluate as ev


def pick_dtype():
    if not torch.cuda.is_available():
        return torch.float32
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def count_truncated(tok, path, max_len):
    rows = ev.read_jsonl(path)
    over = 0
    for r in rows:
        text = tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=False)
        if len(tok(text, add_special_tokens=False)["input_ids"]) > max_len:
            over += 1
    return len(rows), over


def train_one(cfg, run_dir, seed):
    base = cfg["base_model"]
    lora = cfg["lora"]
    tr = cfg["train"]
    max_len = tr["max_seq_len"]
    on_gpu = torch.cuda.is_available()
    dtype = pick_dtype()
    data_path = os.path.join(cfg["data_dir"], "train.jsonl")

    tok = AutoTokenizer.from_pretrained(base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    n_rows, over = count_truncated(tok, data_path, max_len)
    print(f"[train] rows={n_rows} epochs={tr['epochs']} lr={tr['learning_rate']} "
         f"max_len={max_len} rows_over_max_len={over}")
    if over:
        print(f"  WARNING: {over} row(s) exceed max_len and would lose the label - "
             f"consider raising max_seq_len in config.yaml.")

    quant = None
    if on_gpu and tr.get("use_qlora", True):
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True)
    elif tr.get("use_qlora", True) and not on_gpu:
        raise SystemExit("[train] use_qlora: true but no CUDA GPU is available - this needs a "
                         "rented GPU (see README.md), not this machine.")

    # Pinned to GPU-0: a tight VRAM fit should error cleanly, never silently offload layers to
    # CPU/disk (offloaded quantized training fails anyway, later and more confusingly).
    model = AutoModelForCausalLM.from_pretrained(
        base, quantization_config=quant, dtype=dtype,
        device_map={"": 0} if on_gpu else None)
    model.config.use_cache = False

    lora_cfg = LoraConfig(r=lora["rank"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
                          bias="none", task_type="CAUSAL_LM", target_modules=lora["target_modules"])

    dataset = load_dataset("json", data_files=data_path, split="train")

    sft_args = SFTConfig(
        output_dir=run_dir,
        num_train_epochs=tr["epochs"],
        per_device_train_batch_size=tr["batch_size"],
        gradient_accumulation_steps=tr["grad_accum"],
        learning_rate=tr["learning_rate"],
        lr_scheduler_type="cosine",
        logging_steps=10,
        save_strategy="no",   # keep only the final adapter (saved explicitly below) - no
                              # intermediate checkpoints piling up for a run this short
        bf16=(dtype == torch.bfloat16), fp16=(dtype == torch.float16),
        gradient_checkpointing=on_gpu,
        gradient_checkpointing_kwargs={"use_reentrant": False} if on_gpu else None,
        max_length=max_len,
        packing=False,
        seed=seed,
        report_to=[],
    )

    trainer = SFTTrainer(model=model, args=sft_args, train_dataset=dataset,
                         peft_config=lora_cfg, processing_class=tok)
    result = trainer.train()

    adapter_dir = os.path.join(run_dir, "adapter")
    trainer.save_model(adapter_dir)
    tok.save_pretrained(adapter_dir)
    print(f"[train] final_train_loss={result.training_loss:.4f} -> {adapter_dir}")

    del model, trainer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return adapter_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-name", default=None, help="subfolder under output_dir; defaults to seed<N>")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    run_name = args.run_name or f"seed{args.seed}"
    run_dir = os.path.join(cfg["output_dir"], run_name)
    os.makedirs(run_dir, exist_ok=True)
    torch.manual_seed(args.seed)

    print("[train] evaluating base model first (for the before/after comparison)...")
    base_result, base_model, base_tok = ev.evaluate(cfg, adapter=None)
    base_score = base_result["mean_field_accuracy"]
    print(f"[train] base mean_field_accuracy = {base_score:.3f} (parse_rate={base_result['parse_rate']:.3f})")

    # Free the base model before loading it again for training - QLoRA needs its own
    # freshly-quantized copy, can't reuse the bf16 eval copy in place.
    del base_model, base_tok
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    adapter_dir = train_one(cfg, run_dir, args.seed)

    print("[train] evaluating the fine-tuned adapter...")
    tuned_result, _, _ = ev.evaluate(cfg, adapter=adapter_dir)
    tuned_score = tuned_result["mean_field_accuracy"]
    gain = tuned_score - base_score
    min_gain = cfg.get("min_task_gain", 0.05)
    verdict = "ACCEPT" if gain >= min_gain else "REJECT"

    print(f"[train] tuned mean_field_accuracy = {tuned_score:.3f} "
         f"(parse_rate={tuned_result['parse_rate']:.3f})")
    print(f"[train] gain = {gain:+.3f} (bar: >= {min_gain}) -> {verdict}")

    report = {
        "run_name": run_name, "seed": args.seed, "base_model": cfg["base_model"],
        "adapter_dir": adapter_dir,
        "base_mean_field_accuracy": base_score, "base_parse_rate": base_result["parse_rate"],
        "tuned_mean_field_accuracy": tuned_score, "tuned_parse_rate": tuned_result["parse_rate"],
        "gain": gain, "min_task_gain": min_gain, "verdict": verdict,
    }
    with open(os.path.join(run_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=2)
    with open(os.path.join(run_dir, "eval_base.json"), "w") as f:
        json.dump(base_result, f, indent=2)
    with open(os.path.join(run_dir, "eval_tuned.json"), "w") as f:
        json.dump(tuned_result, f, indent=2)

    print(f"[train] report -> {os.path.join(run_dir, 'report.json')}")


if __name__ == "__main__":
    main()
