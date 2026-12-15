"""Build results/report.md from the before and after scores: accuracy table, confusion matrix, error analysis.

    python make_report.py
"""
import json
from collections import Counter
from pathlib import Path

from build_qa import CLASSES, LOCATIONS

before = json.loads(Path("results/before.json").read_text())
after = json.loads(Path("results/after.json").read_text())
preds = [json.loads(line) for line in Path("results/after_predictions.jsonl").read_text().splitlines() if line.strip()]
NAMES = {"type": "Defect type", "count": "How many regions", "where": "Where is the largest", "overall": "Overall"}

out = ["## Accuracy on 270 held-out test images (810 questions)", "",
       "| Question | Before | After | Always the most common answer |", "|---|---|---|---|"]
for kind in ("type", "count", "where", "overall"):
    base = f"{after['majority_baseline'][kind]:.1%}" if kind != "overall" else ""
    out.append(f"| {NAMES[kind]} | {before['accuracy'][kind]:.1%} | {after['accuracy'][kind]:.1%} | {base} |")

out += ["", "## Defect type after fine-tuning: rows are the truth, columns are the model's answer", "",
        "| | " + " | ".join(CLASSES + ["other"]) + " | correct |", "|---|" + "---|" * (len(CLASSES) + 2)]
for truth in CLASSES:
    row = after["confusion_type"].get(truth, {})
    total = sum(row.values())
    out.append(f"| **{truth}** | " + " | ".join(str(row.get(c, 0)) for c in CLASSES + ["other"])
               + f" | {row.get(truth, 0)}/{total} |")

where = [p for p in preds if p["kind"] == "where"]
out += ["", "## Location after fine-tuning", "", "| Answer | Times it was true | Times the model said it | Correct when true |", "|---|---|---|---|"]
for loc in LOCATIONS:
    true = [p for p in where if p["answer"] == loc]
    said = sum(p["pred"] == loc for p in where)
    out.append(f"| {loc} | {len(true)} | {said} | {sum(p['ok'] for p in true)}/{len(true)} |")
share = Counter(p["answer"] for p in where)
matching = sum((n / len(where)) ** 2 for n in share.values())
out += ["", f"Guessing locations at random in the same proportions as the truth would score {matching:.1%}."]

count = [p for p in preds if p["kind"] == "count" and p["pred"].isdigit()]
all_count = [p for p in preds if p["kind"] == "count"]
near = sum(abs(int(p["pred"]) - int(p["answer"])) <= 1 for p in count)
mae = sum(abs(int(p["pred"]) - int(p["answer"])) for p in count) / max(1, len(count))
out += ["", "## Counting after fine-tuning", "",
        f"- Exactly right: {sum(p['ok'] for p in all_count)}/{len(all_count)}",
        f"- Within one of the true count: {near}/{len(all_count)}",
        f"- Average miss: {mae:.2f} regions",
        "", "| True count | Images | Exactly right | Model's most common answer |", "|---|---|---|---|"]
for n in sorted({p["answer"] for p in all_count}, key=int):
    rows = [p for p in all_count if p["answer"] == n]
    common = Counter(p["pred"] for p in rows).most_common(1)[0]
    out.append(f"| {n} | {len(rows)} | {sum(p['ok'] for p in rows)} | {common[0]} ({common[1]} times) |")

Path("results/report.md").write_text("\n".join(out) + "\n")
print("\n".join(out))
