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
import shutil

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM

# Copied byte-for-byte from the adapter dir rather than reloaded via AutoTokenizer.from_pretrained
# + save_pretrained() - re-serializing rewrites tokenizer_config.json using whatever transformers
# version is installed *locally*, which can silently produce a format an older/different
# transformers version (e.g. inside a deployed Inference Endpoint container) can't parse. Copying
# the exact files train.py already produced sidesteps that version-drift risk entirely.
TOKENIZER_FILES = ["tokenizer.json", "chat_template.jinja"]

# Qwen's base tokenizer_config.json ships an "extra_special_tokens" list of Qwen2.5-VL
# (vision-language) tokens - <|image_pad|>, <|video_pad|>, <|box_start|>, etc. - bundled in even
# though this is a plain text model that never uses them. Some transformers versions expect that
# field as a dict, not a list, and crash loading the tokenizer at all if it's a list (exactly the
# 'list' object has no attribute 'keys' error this caused on deploy). Dropping the key entirely is
# safe: eos_token is already its own separate field, and <|im_start|>/<|im_end|> still tokenize
# correctly as ordinary registered tokens in tokenizer.json regardless of this list's presence.
DROP_TOKENIZER_CONFIG_KEYS = ["extra_special_tokens"]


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

    for name in TOKENIZER_FILES:
        src = os.path.join(adapter_dir, name)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(out_dir, name))
        else:
            print(f"[merge] WARNING: {src} not found - skipping (unusual, double check the adapter dir)")

    tok_config_src = os.path.join(adapter_dir, "tokenizer_config.json")
    with open(tok_config_src) as f:
        tok_config = json.load(f)
    dropped = [k for k in DROP_TOKENIZER_CONFIG_KEYS if tok_config.pop(k, None) is not None]
    if dropped:
        print(f"[merge] dropped {dropped} from tokenizer_config.json (see DROP_TOKENIZER_CONFIG_KEYS comment)")
    with open(os.path.join(out_dir, "tokenizer_config.json"), "w") as f:
        json.dump(tok_config, f, indent=2)

    # save_pretrained() writes no README/model card, so the Hub has no `pipeline_tag` to auto-
    # detect this as a standard text-generation model - without it, Inference Endpoints' task
    # detection can fall back to "Custom" and wrongly demand a handler.py this model doesn't need.
    readme_path = os.path.join(out_dir, "README.md")
    with open(readme_path, "w") as f:
        f.write(f"""---
base_model: {base_model}
library_name: transformers
pipeline_tag: text-generation
tags:
- lora
- peft
- merged
---

# leaseline-triage

`{base_model}` fine-tuned (QLoRA, then merged) on Leaseline's maintenance-triage task - extracts
category and urgency from a tenant's maintenance message and drafts a reply. See the
`leaseline-training` repo for the full training/eval pipeline. Private - proprietary triage
taxonomy and reply tone, not for public use.
""")

    print(f"[merge] merged model -> {out_dir}")


if __name__ == "__main__":
    main()
