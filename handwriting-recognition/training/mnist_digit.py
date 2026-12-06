"""CPU-first training pipeline for the MNIST digit CNN baseline."""

from __future__ import annotations

import copy
import platform
import random
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from config import get_path, load_config
from models.digit_cnn import INPUT_SHAPE, NUM_CLASSES, DigitCNN
from preprocessing.mnist import load_mnist_split, mnist_to_tensor


class IndexedMnistDataset(Dataset):
    """Expose selected MNIST indices without copying the dataset."""

    def __init__(self, images: np.ndarray, labels: np.ndarray, indices: np.ndarray) -> None:
        if len(images) != len(labels):
            raise ValueError("MNIST images and labels have different lengths")
        self.images = images
        self.labels = labels
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        sample_index = int(self.indices[index])
        image = torch.from_numpy(np.array(self.images[sample_index], dtype=np.uint8))
        return image, int(self.labels[sample_index])


def select_device(config: Mapping[str, Any]) -> torch.device:
    """Choose CPU by default; use CUDA only if configured and actually available."""
    requested = str(config["device"])
    if requested == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def set_seeds(seed: int) -> None:
    """Seed Python, NumPy and PyTorch RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _normalize(images: torch.Tensor, config: Mapping[str, Any]) -> torch.Tensor:
    return mnist_to_tensor(images.numpy(), config)


def _run_validation(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    config: Mapping[str, Any],
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    loss_sum = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, targets in loader:
            inputs = _normalize(images, config).to(device)
            labels = targets.to(device)
            logits = model(inputs)
            loss_sum += float(criterion(logits, labels)) * labels.size(0)
            correct += int((logits.argmax(dim=1) == labels).sum())
            total += int(labels.size(0))
    return loss_sum / max(total, 1), correct / max(total, 1)


def train_digit_cnn(config: Mapping[str, Any]) -> dict[str, Any]:
    """Train on a seeded subset of the MNIST train split; never touch test."""
    cfg = config["training"]["digit"]
    seed = int(config["random"]["seed"])
    set_seeds(seed)
    device = select_device(config)

    split = load_mnist_split(config, "train")
    if not split.integrity_ok:
        raise ValueError(f"MNIST train split failed integrity checks: {split.issues}")

    count = len(split.images)
    val_size = min(int(cfg["validation_size"]), count - 1)
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(count)
    val_indices = permutation[:val_size]
    train_indices = permutation[val_size:]

    train_loader = DataLoader(
        IndexedMnistDataset(split.images, split.labels, train_indices),
        batch_size=int(cfg["batch_size"]),
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        num_workers=int(cfg["num_workers"]),
    )
    val_loader = DataLoader(
        IndexedMnistDataset(split.images, split.labels, val_indices),
        batch_size=int(cfg["batch_size"]),
        shuffle=False,
        num_workers=int(cfg["num_workers"]),
    )

    model = DigitCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg["learning_rate"]))
    best_accuracy = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float]] = []

    for epoch in range(int(cfg["epochs"])):
        model.train()
        running_loss = 0.0
        seen = 0
        for images, targets in train_loader:
            inputs = _normalize(images, config).to(device)
            labels = targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.detach()) * labels.size(0)
            seen += int(labels.size(0))

        val_loss, val_accuracy = _run_validation(model, val_loader, criterion, config, device)
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": running_loss / max(seen, 1),
                "val_loss": val_loss,
                "val_accuracy": val_accuracy,
            }
        )
        print(
            f"epoch {epoch + 1}/{cfg['epochs']} "
            f"train_loss={history[-1]['train_loss']:.4f} "
            f"val_loss={val_loss:.4f} val_accuracy={val_accuracy:.4f}"
        )
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            best_state = copy.deepcopy(model.state_dict())

    if best_state is None:
        raise RuntimeError("training produced no model state")
    model.load_state_dict(best_state)

    checkpoint_path = get_path(config, "paths.model_dir") / str(cfg["checkpoint_name"])
    metadata = {
        "epochs": int(cfg["epochs"]),
        "best_val_accuracy": best_accuracy,
        "train_samples": len(train_indices),
        "val_samples": len(val_indices),
        "test_samples": 10000,
        "split_policy": "seeded split of official MNIST train; official test unused during training",
        "seed": seed,
        "device": str(device),
        "history": history,
    }
    save_checkpoint(checkpoint_path, model, config, metadata)
    return {"checkpoint": str(checkpoint_path), "device": str(device), "metadata": metadata}


def save_checkpoint(
    path: Path,
    model: nn.Module,
    config: Mapping[str, Any],
    metadata: Mapping[str, Any],
) -> Path:
    """Persist model, configuration, class mapping, metadata and versions."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "model_config": {
            "architecture": "digit_cnn",
            "input_shape": list(INPUT_SHAPE),
            "num_classes": NUM_CLASSES,
            "dropout": 0.25,
        },
        "class_mapping": {str(index): index for index in range(NUM_CLASSES)},
        "training_metadata": dict(metadata),
        "config": dict(config),
        "versions": {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "numpy": np.__version__,
        },
    }
    torch.save(payload, path)
    return path


def load_checkpoint(path: str | Path, map_location: str = "cpu") -> dict[str, Any]:
    """Load a checkpoint without executing arbitrary code."""
    payload = torch.load(path, map_location=map_location, weights_only=True)
    if not isinstance(payload, dict) or "model_state_dict" not in payload:
        raise ValueError("checkpoint is missing model_state_dict")
    return payload


def build_model_from_checkpoint(payload: Mapping[str, Any]) -> DigitCNN:
    """Construct a DigitCNN using the saved model configuration."""
    model_cfg = payload["model_config"]
    if model_cfg["architecture"] != "digit_cnn":
        raise ValueError(f"unsupported checkpoint architecture: {model_cfg['architecture']}")
    model = DigitCNN(
        num_classes=int(model_cfg["num_classes"]),
        dropout=float(model_cfg["dropout"]),
    )
    model.load_state_dict(payload["model_state_dict"])
    return model


if __name__ == "__main__":
    config = load_config()
    result = train_digit_cnn(config)
    print(f"checkpoint: {result['checkpoint']}")
    print(f"device: {result['device']}")
