"""Dataset loading and splitting."""
import torch
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def train_transform(size: int):
    return transforms.Compose([
        transforms.RandomResizedCrop(size, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.2, 0.2, 0.2),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def eval_transform(size: int):
    return transforms.Compose([
        transforms.Resize(int(size * 1.14)),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def make_loaders(cfg: dict):
    """Return train/val/test loaders and the class names.

    Expects cfg['data_dir']/<class_name>/*.jpg. Train uses augmentation; val and
    test use the plain eval transform.
    """
    size = cfg["image_size"]
    full_train = datasets.ImageFolder(cfg["data_dir"], transform=train_transform(size))
    full_eval = datasets.ImageFolder(cfg["data_dir"], transform=eval_transform(size))
    n = len(full_train)
    n_val = int(n * cfg["val_fraction"])
    n_test = int(n * cfg["test_fraction"])
    n_train = n - n_val - n_test
    gen = torch.Generator().manual_seed(cfg["seed"])
    train_idx, val_idx, test_idx = random_split(range(n), [n_train, n_val, n_test], generator=gen)
    # TODO: use a stratified split so every class appears in val and test.
    kw = dict(batch_size=cfg["batch_size"], num_workers=cfg["num_workers"])
    train = DataLoader(Subset(full_train, list(train_idx)), shuffle=True, **kw)
    val = DataLoader(Subset(full_eval, list(val_idx)), **kw)
    test = DataLoader(Subset(full_eval, list(test_idx)), **kw)
    return train, val, test, full_train.classes
