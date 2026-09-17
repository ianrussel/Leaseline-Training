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
- `review_gold.py` - heuristic pre-filter for the manual `gold.jsonl` review below (a human, or
  an AI agent such as Claude Code, can run this - see "Reviewing gold.jsonl").
- `config.yaml` - the one config this repo has (base model, LoRA hyperparameters, training
  hyperparameters, acceptance bar).
- `module_colab_leaseline.ipynb` - notebook for running the GPU step on a rented RunPod pod.
- `deploy-inference-endpoint.md` - step by step for turning an ACCEPTed adapter into a live
  Hugging Face Inference Endpoint `leaseline`'s dashboard can call - the Phase 3 next step once
  `report.json` says ACCEPT and you're ready to actually use the adapter, not just read its score.
- `merge_adapter.py` - merges a run's LoRA adapter into its base model, producing a standalone
  model directory ready to push to the Hugging Face Hub (step 2 of `deploy-inference-endpoint.md`).

## Reviewing gold.jsonl

`gold.jsonl` is the fixed benchmark every run is scored against (see "Scoring" above) - a bad
label here corrupts the metric for every future run, not just one training example, so it gets a
manual pass that `train.jsonl` doesn't. Do this once, before the first real training run (report
comparability across `runs/*` depends on gold.jsonl staying fixed after that).

**Run the scanner first** (works for a human reviewer or an AI agent like Claude Code - it's
plain stdlib Python, no model calls):

```bash
python review_gold.py             # prints only heuristically-flagged rows
python review_gold.py --dump      # prints all 150 rows, for a full read-through
python review_gold.py --json flagged.json   # also dumps the flagged list as JSON
```

It flags two cheap, objective things: `category`/`urgency` outside the closed set (should be
impossible post `prepare_data.py`'s own check, but free to re-verify), and urgency-vs-wording
mismatches (e.g. "ASAP"/"emergency" language on a Low/Medium row, or "no rush" language on a
High/Emergency row).

**Read every flagged row before touching anything - most flags are not bugs.** Tenants say
"ASAP"/"pronto" as filler for objectively minor issues (ants near a window, a stuck mailbox
lock, a car alarm) - a Low/Medium label there is *correct* despite the dramatic wording, and is
actually the behavior you want the model to learn: don't be swayed by tone, judge the real
issue. Only these categories of flagged row are worth actually changing:

1. **Wrong closed-set value** - fix immediately, no judgment call needed.
2. **Urgency doesn't match the issue's real severity**, independent of tenant tone - e.g. an
   appliance that's actively tripping a breaker repeatedly (fire-risk pattern) labeled Medium, or
   a safety device (fire alarm, smoke detector) malfunctioning repeatedly/overnight labeled
   Medium instead of High. Bump these.
3. **Category is genuinely ambiguous** between two reasonable buckets (not just "flagged by the
   urgency scanner" - this scanner can't detect category issues at all, only a reader can). A
   model that picks the other reasonable bucket gets scored wrong with zero partial credit
   (`field_accuracy` is exact match, see `evaluate.py`), so an ambiguous gold row silently caps
   the achievable score regardless of model quality.

The scanner can't judge (2) or (3) itself - it has no notion of "actual severity" or "the other
reasonable category," only keyword matches. That judgment call is exactly why this step is
manual (human or AI-read) rather than scripted end to end.

**What to do once you've found a real problem:**

- **Never hand-edit `data/gold.jsonl` (or `train.jsonl`) directly** - both are generated output.
  `prepare_data.py` reads from `../../../leaseline/dataset/{train.diverse,eval.diverse}.jsonl`
  and overwrites both files on every run, so a direct edit silently disappears the next time
  someone (re)builds the data.
- Fix the label in the **source** file instead - `eval.diverse.jsonl` for a `gold.jsonl` problem,
  `train.diverse.jsonl` for a `train.jsonl` problem - in the sibling `leaseline` repo's
  `dataset/` folder.
- Re-run `python prepare_data.py` to regenerate `data/gold.jsonl` + `data/train.jsonl` from the
  corrected source.
- Re-run the scanner (`python review_gold.py`) to confirm the fix landed and nothing else broke.
- Commit the regenerated `data/*.jsonl` together with the source fix, so the diff shows exactly
  which labels changed and why.
- If a run already exists under `runs/*` before you make a fix, note in the commit message that
  `gold.jsonl` changed after that run - its `report.json` is no longer comparable to later runs.

## Why `Qwen2.5-1.5B-Instruct` and not a 24B/32B model

Not written down anywhere else, so: this task is narrow, closed-set extraction (1 of 8
categories x 1 of 4 urgencies) from a short, single-domain message - not open-ended reasoning or
broad world knowledge. That's exactly the shape of task where a small model fine-tuned on a few
thousand examples closes most of the gap to a much larger one, because it only has to learn one
fixed, narrow input->output mapping, not general capability. A 24B/32B model would be paying for
reasoning depth and world knowledge this task doesn't exercise - likely overkill relative to what
actually limits accuracy here.

What actually limits accuracy right now is data quality, not model capacity - see "Reviewing
gold.jsonl" above; a bigger base model fine-tuned on inconsistently-labeled data still learns the
inconsistency, just more expensively. That's the concrete reason to prove out the pipeline on the
cheapest viable model before spending more on a bigger one, not caution for its own sake:

- **Training cost/speed**: 1.5B QLoRA fits the cheapest 16GB+ RunPod tier (~$0.20-0.40/hr, well
  under an hour total - see "GPU sizing" below). A 24B/32B model needs a completely different,
  much pricier tier (roughly 40-80GB+ even at 4-bit) and a longer run, turning a few-dollar
  experiment into a real expense - for a v0 whose entire purpose is cheaply testing whether
  fine-tuning clears the ACCEPT bar (`min_task_gain` in `config.yaml`) at all.
- **Iteration risk**: this repo's own training code hasn't been run end-to-end yet (see "Status"
  below) and gold.jsonl just needed a real fix earlier in review - mistakes like that are a
  non-event to re-run at 1.5B's cost, and a real cost at 32B's.
- **Production cost**: the eventual deploy target is a scale-to-zero HF Inference Endpoint
  triaging live tenant messages cheaply (per the product's own "~2 seconds" claim) - 1.5B is far
  cheaper to host and faster to respond than 32B, which matters continuously, not just once.

This is a "start small, escalate if needed" call, not a belief that 1.5B is the right size
forever: if `report.json`'s verdict is REJECT and the per-field breakdown rules out data/LR/epoch
issues, bumping to a bigger base model (7B, say, before jumping straight to 24B+) is the
reasonable next lever - just not the first one to pull.

## GPU sizing

`Qwen2.5-1.5B-Instruct` QLoRA (4-bit) is small - the **cheapest 16GB+ card RunPod offers**
(community-cloud RTX A4000/A5000 tier, roughly $0.20-0.40/hr at time of writing) is comfortably
enough; no need for anything in the 24GB+ tier. With ~2,000 train rows, 3 epochs, expect well
under an hour of GPU time - a few dollars total. A rented GPU is needed at all only because the
local machine's card (RTX 3050, 4GB) doesn't clear the ~16-24GB QLoRA needs for a 1.5B model, not
because the model itself is large.

For the actual ssh/scp mechanics of getting this repo onto a rented pod and pulling results back,
see [`../../remote-compute/runpod.md`](../../remote-compute/runpod.md) - gitignored (pod IP/port/
keys are session-specific, never meant to be committed), so that file only exists locally once
you've filled it in.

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
