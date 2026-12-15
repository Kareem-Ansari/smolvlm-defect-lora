---
base_model: HuggingFaceTB/SmolVLM-256M-Instruct
library_name: peft
license: apache-2.0
pipeline_tag: image-text-to-text
tags:
  - lora
  - steel-defects
  - neu-det
---

# SmolVLM-256M LoRA for steel surface defects (NEU-DET)

A LoRA adapter (5.5 MB) that teaches SmolVLM-256M-Instruct to name the defect type in a steel surface image.

Code, method and full results: https://github.com/Kareem-Ansari/smolvlm-defect-lora

## Results on 270 held-out test images

| Question | Base model | With this adapter | Always the most common answer |
|---|---|---|---|
| What type of defect | 18.5% | 97.0% | 13.3% |
| How many defect regions | 13.0% | 49.6% | 41.9% |
| Where is the largest defect | 14.8% | 27.0% | 38.5% |

Use it for the defect-type question. It did not learn to locate defects (it scores below the always-answer-"center" baseline) and it barely learned to count them.

## Prompt it was trained on

```
What type of defect is on this steel surface? Answer with one of: crazing, inclusion, patches, pitted surface, rolled-in scale, scratches.
```

## Use

```python
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

processor = AutoProcessor.from_pretrained("HuggingFaceTB/SmolVLM-256M-Instruct", size={"longest_edge": 512})
base = AutoModelForImageTextToText.from_pretrained("HuggingFaceTB/SmolVLM-256M-Instruct")
model = PeftModel.from_pretrained(base, "kareem-ansari/smolvlm-256m-neu-det-lora").merge_and_unload()
```

## Training

LoRA rank 8, alpha 16, dropout 0.05 on `q_proj`, `k_proj`, `v_proj`, `o_proj` (1.36M trainable parameters, 0.53%). 3,780 question-answer pairs from 1,260 NEU-DET images, 2 epochs, AdamW at 1e-4, 66 minutes on an Apple M4.

## Limitations

Trained and tested on one dataset (NEU-DET, 200 x 200 grayscale images) with fixed question wordings. Not tested on images from other cameras or plants. Not for safety-critical inspection decisions.
