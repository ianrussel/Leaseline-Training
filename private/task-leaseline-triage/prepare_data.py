"""Build the Leaseline maintenance-triage training data - fully standalone, no dependency on
any other repo's pipeline code. Reads the product repo's own dataset (a sibling checkout - the
only cross-repo reference in this file) and writes gold.jsonl + train.jsonl into ../../data/.

Fields extracted per message: `category` (8 values) and `urgency` (4 values) - both closed-set
and 100%-filled by construction (the source generator assigns them). `draft_response` rides
along in the training target (the model should still learn to produce it) but is deliberately
NOT graded - it's open-ended text, and exact-match field scoring would just call it wrong nearly
every time. ~12% of source rows report more than one issue - this task grades only the PRIMARY
(first) issue; any others ride along under `additional_issues` so the model keeps seeing the
full shape, just not as part of the accept/reject metric.

Usage (run from this folder):
    python prepare_data.py
Writes gold.jsonl (150 rows, held out) and train.jsonl (however many rows exist across the
diversified base set + any real examples) to ../../data/.
"""

import argparse
import json
import os

DEFAULT_SOURCE_DIR = os.path.expanduser("~/projects/personal/passiveincome/leaseline/dataset")
DEFAULT_OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data")

CATEGORIES = ["Plumbing", "Electrical", "HVAC", "Appliance", "Pest", "Structural", "Noise", "General"]
URGENCIES = ["Emergency", "High", "Medium", "Low"]
FIELDS = ["category", "urgency"]

N_GOLD = 150   # all of eval.diverse.jsonl - already held out by the source project, never re-split here

INSTRUCTION = (
    "You are Leaseline, an AI maintenance-triage assistant for property managers. Read the "
    "tenant's message and identify the primary issue's category and urgency, and draft a short "
    "reply. Categories: Plumbing, Electrical, HVAC, Appliance, Pest, Structural, Noise, General. "
    "Urgency: Emergency, High, Medium, Low. Reply with ONLY a single JSON object, no prose, no "
    "markdown fences - e.g. {\"category\": \"Plumbing\", \"urgency\": \"High\", "
    "\"draft_response\": \"...\"}."
)


def to_messages(text, target=None):
    msgs = [{"role": "system", "content": INSTRUCTION}, {"role": "user", "content": text}]
    if target is not None:
        msgs.append({"role": "assistant", "content": json.dumps(target)})
    return msgs


def build_target(row):
    issues = row["issues"]
    primary, rest = issues[0], issues[1:]
    target = {
        "category": primary["category"],
        "urgency": primary["urgency"],
        "draft_response": row["draft_response"],
    }
    if rest:
        target["additional_issues"] = rest
    return target


def load_rows(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-dir", default=DEFAULT_SOURCE_DIR,
                    help="leaseline product repo's dataset/ folder (a sibling checkout)")
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    args = ap.parse_args()

    train_src = os.path.join(args.source_dir, "train.diverse.jsonl")
    gold_src = os.path.join(args.source_dir, "eval.diverse.jsonl")
    real_src = os.path.join(args.source_dir, "real_examples.jsonl")
    for p in (train_src, gold_src):
        if not os.path.exists(p):
            raise SystemExit(f"[prepare] missing source file: {p} - is --source-dir correct? "
                             f"(expects a sibling checkout of the leaseline product repo)")

    train_source_rows = load_rows(train_src)
    gold_source_rows = load_rows(gold_src)
    print(f"[prepare] loaded {len(train_source_rows)} train rows from {train_src}")
    print(f"[prepare] loaded {len(gold_source_rows)} gold rows from {gold_src}")

    # Real tenant examples, when there are any - train-only, never gold. gold.jsonl stays a
    # fixed benchmark for comparing runs; a real example is better spent teaching the model than
    # burned as one more held-out row.
    real_rows = load_rows(real_src) if os.path.exists(real_src) else []
    if real_rows:
        print(f"[prepare] loaded {len(real_rows)} REAL tenant example(s) from {real_src} "
             f"(train-only, folded in below)")
        train_source_rows = train_source_rows + real_rows

    # sanity: every row's fields are in the known closed sets before anything gets written
    bad = 0
    for r in train_source_rows + gold_source_rows:
        for issue in r["issues"]:
            if issue["category"] not in CATEGORIES or issue["urgency"] not in URGENCIES:
                bad += 1
    if bad:
        raise SystemExit(f"[prepare] {bad} issue(s) outside the known category/urgency sets - "
                         f"fix the source data before training on it, don't silently drop them")

    gold_rows = gold_source_rows[:N_GOLD]
    gold = []
    for r in gold_rows:
        target = build_target(r)
        record = {k: target[k] for k in FIELDS}
        gold.append({
            "messages": to_messages(r["input"]),
            "target_record": record,
            "fields": FIELDS,
            "full_target": target,   # kept for human review; not read by scoring
        })

    train = [{"messages": to_messages(r["input"], build_target(r))} for r in train_source_rows]

    write_jsonl(os.path.join(args.out_dir, "gold.jsonl"), gold)
    write_jsonl(os.path.join(args.out_dir, "train.jsonl"), train)

    print(f"[prepare] wrote gold={len(gold)}, train={len(train)} -> {args.out_dir}")
    print("[prepare] next: python review_gold.py to shortlist gold.jsonl rows worth a manual "
          "look (see this folder's README, 'Reviewing gold.jsonl'), then run train.py")


if __name__ == "__main__":
    main()
