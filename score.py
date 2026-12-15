"""Score a model on the held-out test questions, with the exact same prompts before and after fine-tuning.

    python score.py --out results/before.json
    python score.py --adapter out/smolvlm-neu-lora --out results/after.json
    python score.py --limit 30 --out results/smoke.json      # quick check on 30 questions
"""
import argparse
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

from build_qa import CLASSES, LOCATIONS

NUMBER_WORDS = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve".split())}
CLASS_HINTS = {"crazing": ["crazing", "craze"], "inclusion": ["inclusion"], "patches": ["patch"],
               "pitted surface": ["pitted", "pitting"], "rolled-in scale": ["rolled", "scale"], "scratches": ["scratch"]}


def normalize(kind, text):
    """Reduce a free-text answer to one of the allowed answers, or 'other' if it can't be read as one."""
    t = text.lower().strip().strip(".").replace("_", " ")
    if kind == "count":
        digits = re.search(r"\d+", t)
        if digits:
            return digits.group()
        words = [NUMBER_WORDS[w] for w in re.findall(r"[a-z]+", t) if w in NUMBER_WORDS]
        return words[0] if words else "other"
    if kind == "type":
        if t in CLASSES:
            return t
        found = [c for c, hints in CLASS_HINTS.items() if any(h in t for h in hints)]
        return found[0] if len(found) == 1 else "other"  # naming several classes is not an answer
    t = re.sub(r"[\s_]+", "-", t)
    found = [loc for loc in LOCATIONS if loc in t]
    return found[0] if len(found) == 1 else "other"


def majority_baseline(train_rows, test_rows):
    """Accuracy from always giving the most common training answer: the bar any real model must clear."""
    out = {}
    for kind in ("type", "count", "where"):
        guess = Counter(r["answer"] for r in train_rows if r["kind"] == kind).most_common(1)[0][0]
        kind_rows = [r for r in test_rows if r["kind"] == kind]
        out[kind] = round(sum(r["answer"] == guess for r in kind_rows) / len(kind_rows), 3)
    return out


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=None, help="folder or Hub id of a LoRA adapter; omit for the base model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="score only the first N questions")
    args = ap.parse_args()

    import vlm

    test = read_jsonl("data/qa_test.jsonl")
    rows = test[: args.limit] if args.limit else test
    device = vlm.pick_device()
    processor, model = vlm.load(args.adapter, device)
    print(f"Scoring {len(rows)} questions on {device}" + (f" with adapter {args.adapter}" if args.adapter else " (base model)"))

    correct, total = Counter(), Counter()
    confusion = defaultdict(Counter)
    predictions, cache, start = [], {}, time.perf_counter()
    for i, r in enumerate(rows, 1):
        if r["image"] not in cache:
            cache = {r["image"]: vlm.open_image(r["image"])}
        raw = vlm.generate(processor, model, cache[r["image"]], r["question"])
        pred = normalize(r["kind"], raw)
        total[r["kind"]] += 1
        correct[r["kind"]] += pred == r["answer"]
        if r["kind"] == "type":
            confusion[r["answer"]][pred] += 1
        predictions.append({**r, "raw": raw, "pred": pred, "ok": pred == r["answer"]})
        if i % 50 == 0 or i == len(rows):
            rate = i / (time.perf_counter() - start)
            print(f"  {i}/{len(rows)}  {rate:.1f} questions/s  about {(len(rows) - i) / rate / 60:.1f} min left")

    accuracy = {k: round(correct[k] / total[k], 3) for k in total}
    accuracy["overall"] = round(sum(correct.values()) / sum(total.values()), 3)
    result = {
        "model": vlm.MODEL_ID, "adapter": args.adapter, "images": len({r["image"] for r in rows}),
        "questions": len(rows), "accuracy": accuracy,
        "majority_baseline": majority_baseline(read_jsonl("data/qa_train.jsonl"), test),
        "confusion_type": {truth: dict(preds) for truth, preds in confusion.items()},
        "minutes": round((time.perf_counter() - start) / 60, 1),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    out.with_name(out.stem + "_predictions.jsonl").write_text("".join(json.dumps(p) + "\n" for p in predictions))
    print(json.dumps({"accuracy": accuracy, "majority_baseline": result["majority_baseline"]}, indent=2))
    print("Five wrong answers:")
    for p in [p for p in predictions if not p["ok"]][:5]:
        print(f"  [{p['kind']}] expected {p['answer']!r}, model said {p['raw']!r}")
