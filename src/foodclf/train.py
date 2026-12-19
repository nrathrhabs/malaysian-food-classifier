"""Train the classifier: python -m foodclf.train --config configs/default.yaml"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

from .data import make_loaders
from .model import build_model


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    train = optimizer is not None
    model.train(train)
    total_loss, correct, count = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = loss_fn(logits, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * x.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            count += x.size(0)
    return total_loss / count, correct / count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(open(args.config))
    set_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_loader, val_loader, _, classes = make_loaders(cfg)
    model = build_model(len(classes), cfg["backbone"], cfg["freeze_backbone"]).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=cfg["lr"])
    loss_fn = nn.CrossEntropyLoss()

    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    history, best = [], 0.0
    for epoch in range(cfg["epochs"]):
        tr_loss, tr_acc = run_epoch(model, train_loader, loss_fn, device, optimizer)
        va_loss, va_acc = run_epoch(model, val_loader, loss_fn, device)
        history.append(dict(epoch=epoch + 1, train_loss=tr_loss, train_acc=tr_acc, val_loss=va_loss, val_acc=va_acc))
        print(f"epoch {epoch + 1}: train_acc={tr_acc:.3f} val_acc={va_acc:.3f}")
        if va_acc > best:
            best = va_acc
            torch.save({"state_dict": model.state_dict(), "classes": classes}, out / "best.pt")
    (out / "history.json").write_text(json.dumps(history, indent=2))


if __name__ == "__main__":
    main()
