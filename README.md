# Malaysian Food Image Classifier

Fine-tunes a small pretrained CNN to recognise Malaysian dishes, serves it with FastAPI and packages it with Docker.

> Status: starter template. Replace the placeholders marked `TODO` as you build.

## Results (fill in)

| Model | Val accuracy | Test accuracy | Macro F1 | Notes |
| --- | --- | --- | --- | --- |
| Baseline (frozen backbone) | TODO | TODO | TODO | |
| Fine-tuned | TODO | TODO | TODO | |

Add a confusion matrix to `reports/figures/` and discuss the 3 most confused class pairs.

## Demo

TODO: link to Hugging Face Space and a short screen recording.

## Project structure

```
data/raw/<class_name>/*.jpg     images, one folder per class (not committed)
configs/default.yaml            hyperparameters
src/foodclf/                    data, model, train, evaluate code
app/main.py                     FastAPI inference service
tests/                          smoke tests
docs/model_card.md              intended use, data, limits
reports/figures/                plots for the README
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Data

See `data/README.md`. Only use images you took yourself or that have a licence allowing reuse, and record the source and licence of each batch.

## Train and evaluate

Training needs a GPU for speed; use Google Colab or Kaggle.

```bash
python -m foodclf.train --config configs/default.yaml
python -m foodclf.evaluate --config configs/default.yaml
```

Run these from the repo root with `PYTHONPATH=src` set (Windows PowerShell: `$env:PYTHONPATH="src"`).

## Serve

```bash
uvicorn app.main:app --reload
# POST an image to http://localhost:8000/predict
```

Docker (train first so `runs/exp1/best.pt` exists; the image copies the `runs` folder):

```bash
docker build -t food-classifier .
docker run -p 8000:8000 food-classifier
```

## Limitations

TODO: dataset size, class imbalance, lighting and background bias, dishes not covered.

## Next steps

TODO: more classes, calibration, on-device export (ONNX).

## Licence

TODO: choose a licence (MIT is common for portfolio code).
