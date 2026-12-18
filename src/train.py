"""Fine-tune BERT on TweetEval sentiment.  Run: python -m src.train [--resume]"""
import argparse
import json
import random
import time
from datetime import datetime

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

import config
from src.dataset import clean_train, load_splits
from src.model import build_model, get_device
from src.preprocessing import LengthGroupedSampler, TweetDataset, make_collate


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def validate(model, loader, device):
    """Mean loss, accuracy and macro-F1 over a loader."""
    model.eval()
    loss_sum, preds, golds = 0.0, [], []
    with torch.inference_mode():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            loss_sum += out.loss.item() * len(batch["labels"])
            preds += out.logits.argmax(-1).tolist()
            golds += batch["labels"].tolist()
    return {
        "loss": loss_sum / len(golds),
        "accuracy": accuracy_score(golds, preds),
        "f1_macro": f1_score(golds, preds, average="macro", labels=range(config.NUM_LABELS), zero_division=0),
    }


def train(model, tokenizer, train_data, val_data, *, epochs, batch_size, lr, output_dir,
          history_path, state_path=None, resume=False, device=None, log_every=50):
    """Train, validate each epoch and keep the checkpoint with the best macro-F1."""
    device = device or get_device()
    model.to(device)
    collate = make_collate(tokenizer.pad_token_id)
    sampler = LengthGroupedSampler([len(x) for x in train_data.input_ids], batch_size, config.SEED)
    train_loader = DataLoader(train_data, batch_sampler=sampler, collate_fn=collate)
    val_loader = DataLoader(val_data, batch_size=config.EVAL_BATCH_SIZE, collate_fn=collate)

    no_decay = ("bias", "LayerNorm.weight")
    groups = [
        {"params": [p for n, p in model.named_parameters() if not n.endswith(no_decay)], "weight_decay": config.WEIGHT_DECAY},
        {"params": [p for n, p in model.named_parameters() if n.endswith(no_decay)], "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(groups, lr=lr)
    total_steps = len(sampler) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * config.WARMUP_RATIO), total_steps)

    history = {
        "model": config.MODEL_NAME, "device": str(device), "epochs_requested": epochs,
        "batch_size": batch_size, "learning_rate": lr, "max_length": config.MAX_LENGTH,
        "train_samples": len(train_data), "validation_samples": len(val_data),
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "epochs": [], "train_loss_steps": [], "best_epoch": None, "completed": False,
    }
    first_epoch, best_f1 = 0, -1.0
    if resume and state_path and state_path.exists():
        state = torch.load(state_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        first_epoch, best_f1, history = state["next_epoch"], state["best_f1"], state["history"]
        print(f"Resumed after epoch {first_epoch}", flush=True)

    for epoch in range(first_epoch, epochs):
        model.train()
        sampler.epoch = epoch
        start, loss_sum, seen, window = time.time(), 0.0, 0, []
        for step, batch in enumerate(train_loader, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.MAX_GRAD_NORM)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            value = loss.item()
            loss_sum += value * len(batch["labels"])
            seen += len(batch["labels"])
            window.append(value)
            if step % log_every == 0 or step == len(sampler):
                mean = sum(window) / len(window)
                window = []
                history["train_loss_steps"].append({"step": epoch * len(sampler) + step, "loss": mean})
                eta = (time.time() - start) / step * (len(sampler) - step) / 60
                print(f"epoch {epoch + 1}/{epochs} step {step}/{len(sampler)} loss {mean:.4f} "
                      f"eta {eta:.0f} min", flush=True)

        val = validate(model, val_loader, device)
        record = {
            "epoch": epoch + 1, "train_loss": loss_sum / seen, "val_loss": val["loss"],
            "val_accuracy": val["accuracy"], "val_f1_macro": val["f1_macro"],
            "minutes": round((time.time() - start) / 60, 1),
        }
        history["epochs"].append(record)
        print("epoch summary", json.dumps(record), flush=True)

        if val["f1_macro"] > best_f1:
            best_f1 = val["f1_macro"]
            history["best_epoch"] = epoch + 1
            output_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(output_dir)
            tokenizer.save_pretrained(output_dir)
            print(f"saved best model (val macro-F1 {best_f1:.4f})", flush=True)

        history_path.parent.mkdir(parents=True, exist_ok=True)
        history_path.write_text(json.dumps(history, indent=2))
        if state_path and epoch + 1 < epochs:
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(), "next_epoch": epoch + 1,
                        "best_f1": best_f1, "history": history}, state_path)

    history["completed"] = True
    history["finished_at"] = datetime.now().isoformat(timespec="seconds")
    history_path.write_text(json.dumps(history, indent=2))
    if state_path and state_path.exists():
        state_path.unlink()
    return history


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--epochs", type=int, default=config.EPOCHS)
    p.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    p.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    p.add_argument("--resume", action="store_true", help="continue from the last finished epoch")
    args = p.parse_args()

    set_seed(config.SEED)
    device = get_device()
    if device.type == "cpu":
        print("No CUDA GPU found: training on CPU (expect a few hours).", flush=True)
    splits = load_splits()
    model, tokenizer = build_model()
    train_frame = clean_train(splits["train"])
    train_data = TweetDataset(train_frame["text"].tolist(), train_frame["label"].tolist(), tokenizer)
    val = splits["validation"]
    val_data = TweetDataset(val["text"].tolist(), val["label"].tolist(), tokenizer)
    print(f"train {len(train_data)} | validation {len(val_data)} | device {device}", flush=True)

    train(model, tokenizer, train_data, val_data, epochs=args.epochs, batch_size=args.batch_size,
          lr=args.lr, output_dir=config.BEST_MODEL_DIR, history_path=config.HISTORY_PATH,
          state_path=config.LAST_STATE_PATH, resume=args.resume, device=device)


if __name__ == "__main__":
    main()
