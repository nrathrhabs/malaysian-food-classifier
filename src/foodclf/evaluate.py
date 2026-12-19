"""Evaluate on the test split: python -m foodclf.evaluate --config configs/default.yaml"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import yaml
from sklearn.metrics import ConfusionMatrixDisplay, classification_report

from .data import make_loaders
from .model import build_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(open(args.config))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    _, _, test_loader, classes = make_loaders(cfg)
    ckpt = torch.load(Path(cfg["output_dir"]) / "best.pt", map_location=device)
    model = build_model(len(classes), cfg["backbone"], False).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    y_true, y_pred = [], []
    with torch.no_grad():
        for x, y in test_loader:
            pred = model(x.to(device)).argmax(1).cpu()
            y_true += y.tolist()
            y_pred += pred.tolist()

    print(classification_report(y_true, y_pred, labels=list(range(len(classes))), target_names=classes, zero_division=0))
    fig, ax = plt.subplots(figsize=(8, 8))
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, display_labels=classes, ax=ax, xticks_rotation=45)
    fig.tight_layout()
    Path("reports/figures").mkdir(parents=True, exist_ok=True)
    fig.savefig("reports/figures/confusion_matrix.png", dpi=150)


if __name__ == "__main__":
    main()
