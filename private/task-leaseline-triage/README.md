# Leaseline maintenance-triage fine-tune

Standalone QLoRA fine-tune of `Qwen/Qwen2.5-1.5B-Instruct` on Leaseline's own maintenance-triage
data. Extracts `category` (8 values) and `urgency` (4 values) from a tenant's raw message, and
drafts a reply. No dependency on any other repo's training pipeline - see this repo's top-level
README for why.

## Scoring: judge-free, objective

`category` and `urgency` are both closed-set and 100%-filled by construction, so they're graded
by exact (normalized) string match against `gold.jsonl` - no LLM judge anywhere, no execution,
nothing subjective. `draft_response` rides along in every training example (the model should
still learn to produce it) but is never scored - it's open-ended text, and exact-match field
scoring would just call it wrong nearly every time, which would corrupt the metric rather than
inform it.

~12% of source messages report more than one issue (the product's "multi-issue splitting"
feature). This task grades only the primary (first) issue; any others ride along under
`additional_issues` in the training target so the model keeps seeing the full shape, just not as
part of the accept/reject decision. A cleaner multi-label treatment is a real follow-up, not
required for a first useful adapter.

## Files

- `prepare_data.py` - reads `../../../leaseline/dataset/{train.diverse,eval.diverse,real_examples}.jsonl`
  (a sibling repo checkout - the only cross-repo reference here) and writes `../../data/gold.jsonl`
  + `../../data/train.jsonl`.
- `train.py` - QLoRA fine-tune (transformers + peft + trl + bitsandbytes). Evaluates the base
  model, trains, evaluates the fine-tuned adapter, and writes `report.json` with the gain and an
  ACCEPT/REJECT verdict against `config.yaml`'s `min_task_gain`.
- `evaluate.py` - the scoring logic (`field_accuracy`, `extract_json_obj`) plus generation code,
  importable from `train.py` or runnable standalone against any adapter (or the bare base model).
- `config.yaml` - the one config this repo has (base model, LoRA hyperparameters, training
  hyperparameters, acceptance bar).
- `module_colab_leaseline.ipynb` - notebook for running the GPU step on a rented RunPod pod.

## GPU sizing

`Qwen2.5-1.5B-Instruct` QLoRA (4-bit) is small - the **cheapest 16GB+ card RunPod offers**
(community-cloud RTX A4000/A5000 tier, roughly $0.20-0.40/hr at time of writing) is comfortably
enough; no need for anything in the 24GB+ tier. With ~2,000 train rows, 3 epochs, expect well
under an hour of GPU time - a few dollars total. A rented GPU is needed at all only because the
local machine's card (RTX 3050, 4GB) doesn't clear the ~16-24GB QLoRA needs for a 1.5B model, not
because the model itself is large.

## How to run it

Locally (CPU, no GPU needed for this step):

```bash
python prepare_data.py
#   review data/gold.jsonl by hand - real product data, not a throwaway benchmark
```

On a rented GPU (see `module_colab_leaseline.ipynb` for the full RunPod workflow - scp this
whole repo up, no separate pipeline bundle needed since there's no external dependency anymore):

```bash
python train.py --config config.yaml --seed 0
```

Read the result:

```bash
cat ../../runs/seed0/report.json   # {"gain": ..., "verdict": "ACCEPT" | "REJECT", ...}
```

## What a result here would mean

`mean_field_accuracy` (category+urgency) is computed directly against known-correct values - no
LLM opinion involved, so an ACCEPT means the adapter reliably out-classifies the base model on
the two fields that actually drive the product's triage decision. It says nothing objective
about `draft_response` quality (never graded) - that still wants a human read-through before
shipping, same caveat the source dataset's own README carries.

## Status: not yet run end-to-end

This code has not executed against a real model - no GPU on the machine it was written on. The
pure scoring logic (`field_accuracy`/`extract_json_obj` in `evaluate.py`) is unit-tested and
confirmed correct. The model-loading/`SFTTrainer` calls in `train.py`/`evaluate.py` follow a
verified-working pattern from a separate project's fine-tuning code (same transformers/trl
version family, same base-model family), but that's evidence the *pattern* works, not that
*this file* has been executed. Treat the first real RunPod run as also validating this code, not
just producing a result from already-trusted code - if it fails on an API mismatch, that's most
likely `requirements.txt`'s pins drifting from what actually installs, not a logic bug.
