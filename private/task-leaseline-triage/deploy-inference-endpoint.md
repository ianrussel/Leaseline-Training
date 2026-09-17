# Deploying the adapter: Hugging Face upload + Inference Endpoint

Step by step for turning an ACCEPTed adapter (`runs/<run_name>/adapter/`) into something
`leaseline`'s dashboard can actually call over HTTP. This is Phase 3 in the product repo's
`progress.md` - do this once there's an adapter you trust (see "Reviewing gold.jsonl" and the
run's `report.json` in this folder's README), not before.

Why this is needed at all, not just "put it in the project folder": `leaseline`'s product code
runs on Vercel serverless functions - short-lived, no GPU, tight memory limits. A ~1.5B-parameter
model needs a persistent process with the weights loaded in memory. Some separate host is
required regardless of provider; this guide uses Hugging Face Inference Endpoints because it's
the least DevOps effort and speaks the PEFT adapter format `train.py` already produces natively -
not because it's the only option (a cheap always-on VPS running the model on CPU is a real
alternative if HF's per-request pricing ever stops making sense at your volume).

Placeholders below (`<...>`) are per-account/per-run values - never commit a real HF token
anywhere in this repo. Same spirit as `remote-compute/runpod.md`: fill in, use, don't leave real
secrets sitting in a tracked file.

## 0. Prerequisites

- A Hugging Face account (huggingface.co) - free.
- `pip install -U huggingface_hub` (already in this repo's `requirements.txt`'s transitive deps
  via `transformers`, but install explicitly if running this step somewhere else, e.g. locally
  rather than on the training pod). Get `hf`, the current CLI - `huggingface-cli` was renamed and
  no longer works at all (not just deprecated-with-a-warning) as of mid-2025.

**Two separate fine-grained tokens, not one broad token for everything** - HF's own guidance is
to use fine-grained tokens for production and one token per usage, so a leak in one place doesn't
expose the other. Create both now at
[huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) -> **New token** ->
**Fine-grained**:

1. **Local token, for this guide's steps 2-3** (create repo + upload). Name it something like
   `leaseline-deploy-local`. Under repo permissions, check **Write** access to
   **specific repositories** - you can scope it to `<your-username>/leaseline-triage-v0` even
   before the repo exists (fine-grained tokens accept a repo name that doesn't exist yet; it just
   applies once you create it). Copy the token value (`hf_...`) - HF only shows it once.
2. **Production token, for step 6** (the deployed backend calling the endpoint). Name it something
   like `leaseline-inference-prod`. Check **Read** access only, scoped to the same repo, plus
   whatever permission that Hub's UI lists for calling Inference Endpoints/Providers (labeled
   under "Inference" in the permission list). Never write access - the backend only ever calls
   inference, it doesn't need to touch the repo.

Store the **local** one as an environment variable now (you'll use it in the next step):

```bash
export HF_TOKEN=hf_...   # the local/write token from #1 above
```

Never paste either token into any file in this repo or `leaseline` - environment variables and
Vercel's dashboard (for the production one, later) only.

### Log in with the local token

```bash
hf auth login
```

Paste the `HF_TOKEN` value when prompted (or it picks up the `HF_TOKEN` env var automatically if
already exported, as above). Confirm it worked:

```bash
hf auth whoami
```

This prints your username - you'll need it for the repo id in the next step.

## 1. Decide: merge the adapter into the base model, or deploy it separately

Two ways to serve this. **This guide uses the merge path** - simpler serving (a standard model
repo, no custom inference code needed), at the cost of a bigger upload (~3GB instead of ~37MB)
and losing the ability to hot-swap adapters without re-merging. If you expect to iterate on
adapters frequently once real tenant data comes in (see `leaseline/dataset/README.md`'s
`real_examples.jsonl` note), the alternative - deploying the small adapter directly with a custom
`handler.py` that loads base+adapter via `peft` at request time - avoids re-uploading gigabytes
per iteration. Worth switching to that once iteration speed actually matters; not needed for a
first deploy.

## 2. Merge the adapter into a standalone model

Use `merge_adapter.py` (in this folder, alongside `train.py`/`evaluate.py`) - run it wherever
`transformers`/`peft`/`torch` are available; the training pod (has everything already installed)
is the easiest place, right after a run completes and before you tear the pod down:

```bash
python merge_adapter.py --adapter-dir ../../runs/seed0/adapter
```

It reads which base model to merge against from the adapter's own `adapter_config.json`
(`base_model_name_or_path`) rather than needing it typed in again, and writes the merged model to
`../../runs/seed0/merged` by default (pass `--out-dir` to override).

Small enough (1.5B, bf16) to also run on a normal CPU machine if you'd rather do this step
locally after pulling the adapter down via `remote-compute/runpod.md` - just slower, no GPU
required for a merge (it's just matrix addition, not training).

## 3. Push the merged model to the Hugging Face Hub

Keep it **private** - this is a proprietary triage taxonomy and reply tone, not something to
publish by default (same reasoning as `leaseline/dataset/README.md`'s note on the dataset repo).

**Create the repo:**

```bash
hf repos create <your-username>/leaseline-triage-v0 --private
```

Uses whichever token `hf auth login` set up (the local/write one from step 0). If this errors
with a permissions/403-type message, double check the token was actually scoped to **write**, not
read - a read-only token can't create repos.

**Upload the merged model to it:**

```bash
hf upload <your-username>/leaseline-triage-v0 runs/seed0/merged .
```

This uploads the *contents* of `runs/seed0/merged` (the model weights, config, tokenizer files
from step 2) to the root of the repo - the trailing `.` matters, it's the destination path inside
the repo, not a typo. For a ~3GB folder this takes a few minutes depending on your connection;
`hf upload` shows a progress bar and resumes cleanly if interrupted.

**Verify it landed**: open `https://huggingface.co/<your-username>/leaseline-triage-v0` in a
browser (you'll need to be logged in there too, since it's private) and confirm the files list
matches what's in `runs/seed0/merged` locally - at minimum `config.json`, `model.safetensors` (or
sharded `model-*.safetensors` files for a model this size), and the tokenizer files.

Re-running the upload command later (a new adapter after more training) just re-uploads to the
same repo path - Hugging Face versions it automatically via commit history, so nothing is lost.

## 4. Create the Inference Endpoint

Via the UI (simplest for a first deploy) at
[huggingface.co/inference-endpoints](https://huggingface.co/inference-endpoints):

1. **New Endpoint** -> select `<your-username>/leaseline-triage-v0`.
2. **Cloud provider/region** - whichever is cheapest/closest; doesn't matter much at this scale.
3. **Instance type** - start with a **CPU instance (2-4 vCPU)**, not GPU. The model is small
   enough that CPU inference is viable, and it's roughly an order of magnitude cheaper than even
   the smallest GPU tier (T4). Only move to GPU if real-world latency turns out to matter more
   than the "~2 seconds" landing-page claim can tolerate on CPU - measure first, don't assume.
4. **Autoscaling** - min replicas **0** (scale-to-zero: $0 while idle, adds cold-start latency on
   the first request after an idle period) for a low-traffic beta. Set min replicas to **1** only
   if cold-start latency turns out to be a real problem worth paying for (roughly $47/mo for an
   always-on 2-vCPU CPU endpoint at time of writing - see the cost breakdown in prior discussion,
   or [huggingface.co/docs/inference-providers/pricing](https://huggingface.co/docs/inference-providers/pricing)
   for current rates).
5. **Deploy**. Note the endpoint URL it gives you (`https://<hash>.endpoints.huggingface.cloud`) -
   this is what `leaseline`'s backend will call.

## 5. Test it directly before wiring up the product

The model was trained on a specific prompt shape - the exact system instruction from
`prepare_data.py`'s `INSTRUCTION` constant, plus the tenant message as the user turn. Skipping
this and sending arbitrary text will get arbitrary (likely non-JSON) output.

```bash
curl https://<your-endpoint-url>.endpoints.huggingface.cloud \
  -X POST \
  -H "Authorization: Bearer <HF_TOKEN>" \
  -H "Content-Type: application/json" \
  -d '{
    "inputs": "<|im_start|>system\nYou are Leaseline, an AI maintenance-triage assistant for property managers. Read the tenant'"'"'s message and identify the primary issue'"'"'s category and urgency, and draft a short reply. Categories: Plumbing, Electrical, HVAC, Appliance, Pest, Structural, Noise, General. Urgency: Emergency, High, Medium, Low. Reply with ONLY a single JSON object, no prose, no markdown fences.<|im_end|>\n<|im_start|>user\nthe kitchen sink has been leaking for 2 days<|im_end|>\n<|im_start|>assistant\n"
  }'
```

(That `<|im_start|>`/`<|im_end|>` shape is Qwen2.5's chat template - easier and less error-prone
to build it with `tokenizer.apply_chat_template(...)` in actual code than to hand-write it, as
shown next.)

Expect back a single JSON object like `{"category": "Plumbing", "urgency": "High",
"draft_response": "..."}` per the training format in `prepare_data.py`. If it's wrapped in prose
or a code fence, that's expected occasionally - `evaluate.py`'s `extract_json_obj` already handles
that tolerantly; the product code should do the same rather than assuming a clean parse.

## 6. Wire it into `leaseline`

New Vercel serverless function, same shape as the existing `api/chat.js` but calling this
endpoint instead of Anthropic's API - e.g. `leaseline/api/triage.js`:

```js
const HF_ENDPOINT_URL = process.env.HF_ENDPOINT_URL;   // the endpoints.huggingface.cloud URL
const HF_TOKEN = process.env.HF_TOKEN;

// Build the same system prompt as prepare_data.py's INSTRUCTION and the same chat-template
// shape the model was trained on - a mismatch here silently degrades output quality even
// though nothing errors.
```

Set `HF_ENDPOINT_URL` and `HF_TOKEN` in Vercel's dashboard (Project -> Settings -> Environment
Variables), same pattern as `ANTHROPIC_API_KEY` already documented in `leaseline/.env.example` -
never commit either. This `HF_TOKEN` is the **read-only** production token from step 0, not the
write-scoped one used locally to create/upload the repo - they're deliberately different tokens.

Before returning the parsed result to the dashboard, apply the keyword safety-net floor discussed
in `leaseline/progress.md`'s Phase 2 notes (force a minimum urgency on hard trigger phrases like
"gas smell", "sparking", "won't lock") - cheap insurance against the specific under-triage failure
mode found in `runs/seed0`'s eval results, independent of model accuracy.

## 7. Updating later (a new adapter after more training)

Repeat steps 2-3 (merge + upload to the same repo path). The existing Inference Endpoint can
either be pointed at the new commit/revision, or redeployed - check the endpoint's settings page
for "update repository revision" rather than deleting and recreating it, to avoid a URL change
that would require updating `HF_ENDPOINT_URL` in Vercel again.
