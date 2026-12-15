# SmolVLM steel-defect LoRA

Fine-tuning a small vision-language model (SmolVLM-256M) with LoRA to answer questions about steel surface defects, scored before and after on images it never saw. The fine-tune taught it to name the defect type (18.5% to 97.0%) and did not teach it to locate or count defects, and this README covers both.

**Adapter:** https://huggingface.co/kareem-ansari/smolvlm-256m-neu-det-lora (5.5 MB)
**Live service using it:** https://huggingface.co/spaces/kareem-ansari/inspect-vlm-service

## Results on 270 held-out test images (810 questions)

| Question | Before | After | Always the most common answer |
|---|---|---|---|
| What type of defect | 18.5% | **97.0%** | 13.3% |
| How many defect regions | 13.0% | 49.6% | 41.9% |
| Where is the largest defect | 14.8% | 27.0% | 38.5% |
| Overall | 15.4% | 57.9% | |

The last column is the score from always giving the most common training answer. A model has to beat that number, not just the base model, before the result means anything.

- **Defect type: learned.** The base model answered "crazing" (the first option in the prompt) for every image, which scored 18.5% only because 50 of the 270 test images are crazing. After fine-tuning it is right on 262 of 270.
- **Counting: barely learned.** 49.6% is 8 points above always answering "2". It is within one of the true count on 240 of 270 images (average miss 0.67 regions), but it only ever answers 1, 2 or 3 and is never right when there are four or more regions.
- **Location: not learned.** 27.0% is below the 38.5% from always answering "center". The model answered "top-left" or "top-right" twice in 270 images, although 79 images have that answer. It collapsed onto the more common answers instead of looking at where the defect is.

### Defect type after fine-tuning (rows are the truth, columns are the model's answer)

| | crazing | inclusion | patches | pitted surface | rolled-in scale | scratches | correct |
|---|---|---|---|---|---|---|---|
| **crazing** | 48 | 0 | 2 | 0 | 0 | 0 | 48/50 |
| **inclusion** | 0 | 45 | 0 | 1 | 0 | 0 | 45/46 |
| **patches** | 0 | 0 | 39 | 0 | 0 | 0 | 39/39 |
| **pitted surface** | 0 | 3 | 0 | 38 | 0 | 0 | 38/41 |
| **rolled-in scale** | 0 | 0 | 0 | 0 | 36 | 0 | 36/36 |
| **scratches** | 0 | 0 | 1 | 1 | 0 | 56 | 56/58 |

The most common mistake is pitted surface read as inclusion (3 images); both are small dark marks. The full breakdown for location and counting is in `results/report.md`.

## Why location and counting failed, and what I would try next

These are hypotheses, not findings; I have not tested them yet.

1. **The loss covers the whole prompt.** `train_lora.py` computes the loss on every text token, including the long question, so the one-to-three answer tokens are a small share of the training signal. Masking the prompt and training only on the answer is the first thing to try.
2. **The image is heavily compressed.** Each image is fed as a single 512-pixel tile, which the model turns into a short sequence of image tokens. That is enough to recognize a texture and may be too coarse to say which quarter of the image a region is in.
3. **The targets are fuzzy.** "Count" is the number of boxes an annotator drew, and "largest" is the box with the largest area. For defects like crazing that cover the whole image, both are close to arbitrary.
4. **Two epochs may be too few** for the harder questions.

For a real inspection system I would get location and count from the detector in [edge-defect-inspect](https://github.com/Kareem-Ansari/edge-defect-inspect), which is built for it, and use the language model only for what it is good at here: naming and describing.

## Method

- **Data** (`build_qa.py`): three questions per image, built from NEU-DET's bounding boxes. It reuses the 70/15/15 split by image from the detector project, so all three questions about an image are in the same split and no test image was seen in training. 3,780 training questions, 810 validation, 810 test.
- **Scoring** (`score.py`): the same prompts, word for word, before and after. Each answer is reduced to one of the allowed answers (for example "There are two" becomes 2); an answer that names several classes or none counts as wrong. Greedy decoding, at most 12 new tokens.
- **Training** (`train_lora.py`): a plain PyTorch loop. LoRA rank 8, alpha 16, dropout 0.05 on the attention projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`): 1.36 million trainable parameters, 0.53% of the model. AdamW, learning rate 1e-4 with 5% warm-up then linear decay, batch 4 with gradient accumulation 4, gradient clipping at 1.0, 2 epochs (1,890 steps), seed 0.
- **Cost:** 66 minutes on an Apple M4 (MPS), no cloud GPU. Validation loss 0.45 after epoch 2.

## Run it yourself

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# needs the NEU-DET split from edge-defect-inspect; set DATA_ROOT if it lives elsewhere
python build_qa.py
python score.py --out results/before.json
python train_lora.py --limit 48 --epochs 1 --out out/smoke   # 1-minute check
python train_lora.py
python score.py --adapter out/smolvlm-neu-lora --out results/after.json
python make_report.py
```

Use the adapter:

```python
from peft import PeftModel
from transformers import AutoModelForImageTextToText

base = AutoModelForImageTextToText.from_pretrained("HuggingFaceTB/SmolVLM-256M-Instruct")
model = PeftModel.from_pretrained(base, "kareem-ansari/smolvlm-256m-neu-det-lora").merge_and_unload()
```

## Limitations

- **One dataset, one run.** 270 test images from the same source as the training images, one seed. I have not tested it on steel images from another camera or plant.
- **Prompt format.** It was trained and scored on three fixed question wordings that list the allowed answers. Free-form questions are untested.
- **Classification in disguise.** Naming one of six textures is an easy task; a small image classifier reaches similar accuracy on NEU. The value here is the method (LoRA, a held-out before-and-after, a baseline to beat), not a record score.

## Environment

Apple M4, macOS, Python 3.12, PyTorch (MPS), Transformers, PEFT. Base model `HuggingFaceTB/SmolVLM-256M-Instruct` (Apache-2.0).

## Dataset

NEU-DET: K. Song and Y. Yan, Applied Surface Science, 2013; boxes from Y. He et al., IEEE Transactions on Instrumentation and Measurement, 2020.
