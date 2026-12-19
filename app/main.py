"""FastAPI inference service."""
import io
import os
import sys
from pathlib import Path

import torch
import yaml
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
from foodclf.data import eval_transform  # noqa: E402
from foodclf.model import build_model  # noqa: E402

CONFIG = os.getenv("CONFIG", "configs/default.yaml")
cfg = yaml.safe_load(open(CONFIG))
CKPT = Path(os.getenv("CHECKPOINT", Path(cfg["output_dir"]) / "best.pt"))

app = FastAPI(title="Malaysian Food Classifier")
_state = {}


def load():
    if "model" not in _state:
        if not CKPT.exists():
            raise HTTPException(503, "Model checkpoint not found. Train a model first.")
        ckpt = torch.load(CKPT, map_location="cpu")
        model = build_model(len(ckpt["classes"]), cfg["backbone"], False)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        _state.update(model=model, classes=ckpt["classes"], tf=eval_transform(cfg["image_size"]))
    return _state


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    state = load()
    try:
        image = Image.open(io.BytesIO(await file.read())).convert("RGB")
    except Exception:
        raise HTTPException(400, "Could not read image.")
    x = state["tf"](image).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(state["model"](x), dim=1)[0]
    top = torch.topk(probs, k=min(3, len(state["classes"])))
    return {"predictions": [{"label": state["classes"][i], "probability": round(p, 4)} for p, i in zip(top.values.tolist(), top.indices.tolist())]}
