"""Build question-answer pairs from NEU-DET's boxes: three questions per image.

    python build_qa.py

Reads the train/val/test split made in the edge-defect-inspect project and keeps it,
so every question about an image stays in that image's split (no leakage), and the
test images are ones the detector never trained on either.
"""
import json
from collections import Counter
from pathlib import Path

from vlm import DATA_ROOT

CLASSES = ["crazing", "inclusion", "patches", "pitted surface", "rolled-in scale", "scratches"]
LOCATIONS = ["top-left", "top-right", "bottom-left", "bottom-right", "center"]

QUESTIONS = {
    "type": "What type of defect is on this steel surface? Answer with one of: " + ", ".join(CLASSES) + ".",
    "count": "How many separate defect regions are on this steel surface? Answer with a number.",
    "where": "Where is the largest defect? Answer with one of: " + ", ".join(LOCATIONS) + ".",
}


def location(cx, cy):
    """Center if the box's middle is in the central third of the image, otherwise its quadrant."""
    if 1 / 3 <= cx <= 2 / 3 and 1 / 3 <= cy <= 2 / 3:
        return "center"
    return ("top" if cy < 0.5 else "bottom") + "-" + ("left" if cx < 0.5 else "right")


def rows_for(split):
    rows = []
    for label_file in sorted((DATA_ROOT / "labels" / split).glob("*.txt")):
        boxes = [[float(v) for v in line.split()] for line in label_file.read_text().splitlines() if line.strip()]
        if not boxes:
            continue
        image = f"images/{split}/{label_file.stem}.jpg"
        defect = CLASSES[Counter(int(b[0]) for b in boxes).most_common(1)[0][0]]
        _, cx, cy, _, _ = max(boxes, key=lambda b: b[3] * b[4])  # the box with the largest area
        answers = {"type": defect, "count": str(len(boxes)), "where": location(cx, cy)}
        rows += [{"image": image, "kind": kind, "question": QUESTIONS[kind], "answer": answers[kind]} for kind in QUESTIONS]
    return rows


if __name__ == "__main__":
    Path("data").mkdir(exist_ok=True)
    for split in ("train", "val", "test"):
        rows = rows_for(split)
        Path(f"data/qa_{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(f"{split}: {len(rows) // 3} images, {len(rows)} questions")
        for kind in QUESTIONS:
            top = Counter(r["answer"] for r in rows if r["kind"] == kind).most_common(3)
            print(f"   {kind:5s} most common answers: {top}")
