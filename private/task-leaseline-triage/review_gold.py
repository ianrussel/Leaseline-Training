"""Heuristic pre-filter for reviewing data/gold.jsonl by hand (or by an AI reading agent).

This does NOT replace human/AI judgment - it's a keyword-based shortlist so a reviewer doesn't
have to read all 150 rows closely to find the ones worth a second look. It flags two cheap,
objective signals:

  - urgency-tone mismatch: the tenant's own wording implies a different urgency than the label
    (e.g. "ASAP"/"emergency" language on a row labeled Low/Medium, or "no rush" language on a
    row labeled High/Emergency).
  - category is not in the closed set (should be impossible post prepare_data.py's own sanity
    check, but cheap to re-check here since gold.jsonl is hand-editable).

It does NOT and CANNOT check whether `category` is the semantically right bucket for the
message (e.g. "water heater banging" -> Plumbing vs Noise) - that needs a reader (human or an
LLM) who understands the message, not string matching. Use `--dump` to print every row in a
compact, readable form for that pass instead.

Usage:
    python review_gold.py                 # print only heuristic-flagged rows
    python review_gold.py --dump          # print every row (for a full manual/AI read-through)
    python review_gold.py --json out.json # also write the flagged list as JSON
"""

import argparse
import json
import os

DEFAULT_GOLD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "gold.jsonl")

CATEGORIES = ["Plumbing", "Electrical", "HVAC", "Appliance", "Pest", "Structural", "Noise", "General"]
URGENCIES = ["Emergency", "High", "Medium", "Low"]

# Wording that suggests the tenant thinks this is more urgent than a Low/Medium label says.
HIGH_SIGNALS = [
    "asap", "as soon as possible", "immediately", "right away", "right now", "pronto",
    "emergency", "urgent", "can't wait", "cant wait", "please hurry", "hurry",
    "flooding", "flooded", "on fire", "smoke", "sparking", "gas smell", "smell gas",
    "no power", "no heat", "no ac", "no a/c", "no hot water", "leaking everywhere",
]

# Wording that suggests the tenant thinks this is less urgent than a High/Emergency label says.
LOW_SIGNALS = [
    "no rush", "no hurry", "whenever", "not urgent", "when you get a chance",
    "low priority", "not a big deal", "no big deal", "eventually", "sometime",
    "not an emergency", "just fyi", "just a heads up",
]


def load_rows(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def user_text(row):
    return next(m["content"] for m in row["messages"] if m["role"] == "user")


def find_signals(text_lower, signals):
    return [s for s in signals if s in text_lower]


def check_row(i, row):
    issues = []
    text = user_text(row)
    text_lower = text.lower()
    target = row["target_record"]
    category, urgency = target.get("category"), target.get("urgency")

    if category not in CATEGORIES:
        issues.append(f"category {category!r} not in closed set {CATEGORIES}")
    if urgency not in URGENCIES:
        issues.append(f"urgency {urgency!r} not in closed set {URGENCIES}")

    if urgency in ("Low", "Medium"):
        hits = find_signals(text_lower, HIGH_SIGNALS)
        if hits:
            issues.append(f"labeled {urgency} but message reads urgent (matched: {hits})")

    if urgency in ("High", "Emergency"):
        hits = find_signals(text_lower, LOW_SIGNALS)
        if hits:
            issues.append(f"labeled {urgency} but message reads low-urgency (matched: {hits})")

    return issues


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default=DEFAULT_GOLD)
    ap.add_argument("--dump", action="store_true", help="print every row, not just flagged ones")
    ap.add_argument("--json", default=None, help="also write flagged rows as JSON to this path")
    args = ap.parse_args()

    rows = load_rows(args.gold)
    flagged = []

    for i, row in enumerate(rows):
        issues = check_row(i, row)
        text = user_text(row)
        target = row["target_record"]
        if issues:
            flagged.append({"index": i, "input": text, "target": target, "issues": issues})
        if args.dump or issues:
            marker = "FLAG" if issues else "    "
            print(f"[{marker} {i:3d}] ({target['category']}/{target['urgency']}) {text}")
            for issue in issues:
                print(f"           -> {issue}")

    print(f"\n{len(flagged)}/{len(rows)} rows heuristically flagged for review "
          f"(this is a shortlist, not a verdict - read each one before changing anything)")

    if args.json:
        with open(args.json, "w") as f:
            json.dump(flagged, f, indent=2)
        print(f"[review_gold] wrote {len(flagged)} flagged rows -> {args.json}")


if __name__ == "__main__":
    main()
