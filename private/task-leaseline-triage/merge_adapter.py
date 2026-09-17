"""Merge a LoRA adapter into its base model, producing a standalone model directory ready to
push to the Hugging Face Hub - this is step 2 of deploy-inference-endpoint.md's deploy flow.

Reads the base model name from the adapter's own adapter_config.json rather than taking it as a
separate argument - peft already records base_model_name_or_path there when the adapter is saved,
so asking for it again here would just be one more place for it to drift out of sync.

Usage (from this folder):
    python merge_adapter.py --adapter-dir ../../runs/seed0/adapter
Writes the merged model to ../../runs/seed0/merged by default (sibling of the adapter dir).
"""

import argparse
import json
import os

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter-dir", required=True,
                    help="a run's adapter/ folder, e.g. ../../runs/seed0/adapter")
    ap.add_argument("--out-dir", default=None,
                    help="defaults to <adapter-dir's parent>/merged")
    args = ap.parse_args()

    adapter_dir = args.adapter_dir
    out_dir = args.out_dir or os.path.join(os.path.dirname(os.path.normpath(adapter_dir)), "merged")

    config_path = os.path.join(adapter_dir, "adapter_config.json")
    with open(config_path) as f:
        base_model = json.load(f)["base_model_name_or_path"]
    print(f"[merge] base model (from {config_path}): {base_model}")

    base = AutoModelForCausalLM.from_pretrained(base_model, dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(base, adapter_dir)
    merged = model.merge_and_unload()
    merged.save_pretrained(out_dir)

    tok = AutoTokenizer.from_pretrained(adapter_dir)
    tok.save_pretrained(out_dir)

    print(f"[merge] merged model -> {out_dir}")


if __name__ == "__main__":
    main()
