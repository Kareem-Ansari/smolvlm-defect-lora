"""Fine-tune SmolVLM-256M on the steel-defect questions with LoRA, using a plain PyTorch training loop.

    python train_lora.py --limit 48 --epochs 1 --out out/smoke     # 1-minute check that everything runs
    python train_lora.py                                           # the full run
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import vlm  # sets the MPS fallback before torch is imported

import torch
from peft import LoraConfig, get_peft_model

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=2)
ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--accumulate", type=int, default=4, help="batches per weight update (effective batch = batch x accumulate)")
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--limit", type=int, default=0, help="train on only the first N questions")
ap.add_argument("--out", default="out/smolvlm-neu-lora")
args = ap.parse_args()


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


random.seed(0)
torch.manual_seed(0)
device = vlm.pick_device()
train_rows = read_jsonl("data/qa_train.jsonl")
val_rows = read_jsonl("data/qa_val.jsonl")
random.shuffle(train_rows)
random.shuffle(val_rows)
if args.limit:
    train_rows = train_rows[: args.limit]
val_rows = val_rows[:120]  # a fixed sample is enough to watch the loss

processor, model = vlm.load(device=device)
IMAGE_TOKEN_ID = model.config.image_token_id
PAD_TOKEN_ID = processor.tokenizer.pad_token_id

# LoRA: freeze the model and train small low-rank matrices added to the attention layers
model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05,
                                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
model.print_trainable_parameters()


def collate(rows):
    """Turn rows into model inputs. The loss ignores padding and image tokens."""
    texts = [processor.apply_chat_template(vlm.messages(r["question"], r["answer"]), add_generation_prompt=False).strip()
             for r in rows]
    images = [[vlm.open_image(r["image"])] for r in rows]
    batch = processor(text=texts, images=images, return_tensors="pt", padding=True)
    labels = batch["input_ids"].clone()
    labels[labels == PAD_TOKEN_ID] = -100
    labels[labels == IMAGE_TOKEN_ID] = -100
    batch["labels"] = labels
    return batch.to(device)


def batches(rows, size):
    return [rows[i: i + size] for i in range(0, len(rows), size)]


@torch.no_grad()
def val_loss():
    model.eval()
    losses = [model(**collate(b)).loss.item() for b in batches(val_rows, args.batch)]
    model.train()
    return sum(losses) / len(losses)


optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
steps_per_epoch = len(batches(train_rows, args.batch))
updates = math.ceil(steps_per_epoch * args.epochs / args.accumulate)
warmup = max(1, int(0.05 * updates))
# Learning rate: climb for the first 5% of updates, then fall in a straight line to zero
scheduler = torch.optim.lr_scheduler.LambdaLR(
    optimizer, lambda u: (u + 1) / warmup if u < warmup else max(0.0, (updates - u) / max(1, updates - warmup)))

print(f"Training on {len(train_rows)} questions, {args.epochs} epoch(s), device {device}, "
      f"{steps_per_epoch * args.epochs} steps, {updates} weight updates")
model.train()
step, start, running = 0, time.perf_counter(), []
for epoch in range(1, args.epochs + 1):
    random.shuffle(train_rows)
    for rows in batches(train_rows, args.batch):
        loss = model(**collate(rows)).loss           # forward pass
        (loss / args.accumulate).backward()           # backward pass; gradients add up across batches
        step += 1
        running.append(loss.item())
        if step % args.accumulate == 0 or step == steps_per_epoch * args.epochs:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()                          # update the LoRA weights
            scheduler.step()
            optimizer.zero_grad()
        if step % 20 == 0:
            rate = step / (time.perf_counter() - start)
            left = (steps_per_epoch * args.epochs - step) / rate / 60
            print(f"  epoch {epoch}  step {step}/{steps_per_epoch * args.epochs}  "
                  f"loss {sum(running) / len(running):.4f}  {rate:.2f} steps/s  about {left:.1f} min left")
            running = []
    print(f"epoch {epoch} done: validation loss {val_loss():.4f}")

model.save_pretrained(args.out)
minutes = (time.perf_counter() - start) / 60
size_mb = sum(f.stat().st_size for f in Path(args.out).rglob("*") if f.is_file()) / 1e6
Path("results").mkdir(exist_ok=True)
if not args.limit:
    Path("results/training.json").write_text(json.dumps(
        {"questions": len(train_rows), "epochs": args.epochs, "batch": args.batch, "accumulate": args.accumulate,
         "lr": args.lr, "device": device, "minutes": round(minutes, 1), "adapter_mb": round(size_mb, 1)}, indent=2) + "\n")
print(f"Saved the adapter to {args.out} ({size_mb:.1f} MB) after {minutes:.1f} minutes")
