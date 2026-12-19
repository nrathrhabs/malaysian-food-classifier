import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
torch = pytest.importorskip("torch")

from foodclf.model import build_model  # noqa: E402


def test_output_shape():
    model = build_model(num_classes=5, freeze_backbone=True)
    model.eval()
    out = model(torch.zeros(2, 3, 224, 224))
    assert out.shape == (2, 5)


def test_backbone_frozen():
    model = build_model(num_classes=5, freeze_backbone=True)
    assert not any(p.requires_grad for p in model.features.parameters())
