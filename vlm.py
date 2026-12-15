"""Shared helpers: load SmolVLM (optionally with a LoRA adapter), build prompts, generate an answer."""
import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # let unsupported MPS operations run on the CPU

from pathlib import Path

import torch
from PIL import Image

MODEL_ID = "HuggingFaceTB/SmolVLM-256M-Instruct"
# The NEU-DET images and YOLO labels prepared in the edge-defect-inspect project
DATA_ROOT = Path(os.getenv("DATA_ROOT", "~/code/edge-defect-inspect/data/neu-det")).expanduser()


def pick_device():
    """DEVICE=cpu (or mps, cuda) overrides the automatic choice."""
    if os.getenv("DEVICE"):
        return os.environ["DEVICE"]
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load(adapter=None, device="cpu"):
    """Return (processor, model). With `adapter`, the LoRA weights are merged into the base model."""
    from transformers import AutoModelForImageTextToText, AutoProcessor

    # One 512-pixel tile per image. NEU-DET images are 200 x 200; the default
    # setting would cut each into many tiles and slow everything down.
    processor = AutoProcessor.from_pretrained(MODEL_ID, size={"longest_edge": 512})
    model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, dtype=torch.float32)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    return processor, model.to(device).eval()


def open_image(relative_path):
    return Image.open(DATA_ROOT / relative_path).convert("RGB")


def messages(question, answer=None):
    """Chat messages for one image and one question; with `answer`, the assistant's reply is included (training)."""
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
    if answer is not None:
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
    return msgs


@torch.no_grad()
def generate(processor, model, image, question, max_new_tokens=12):
    prompt = processor.apply_chat_template(messages(question), add_generation_prompt=True)
    inputs = processor(text=prompt, images=[image], return_tensors="pt").to(model.device)
    output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    new_tokens = output[:, inputs["input_ids"].shape[1]:]  # drop the prompt, keep only the answer
    return processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()
