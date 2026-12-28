"""CPU-first, resumable training pipeline for the CNN-BiLSTM-CTC line model."""

from __future__ import annotations

import copy
import platform
import random
import time
import tracemalloc
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from config import get_path, load_config
from dataset.iam_dataset import IamLineDataset, load_iam_samples
from evaluation.ctc_metrics import character_error_rate, word_error_rate
from models.crnn_ctc_model import CRNNCTC
from models.decoding import greedy_decode_batch
from models.vocab import CTCVocabulary
from training.ctc_collate import cnn_output_length, collate_ctc

REPO_ROOT = Path(__file__).resolve().parents[2]


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def select_device(config: Mapping[str, Any]) -> torch.device:
    if str(config["device"]) == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_model(config: Mapping[str, Any], vocabulary: CTCVocabulary) -> CRNNCTC:
    model_cfg = config["model"]
    return CRNNCTC(
        vocab_size=len(vocabulary.chars),
        cnn_channels=model_cfg["cnn_channels"],
        hidden_size=int(model_cfg["lstm_hidden_size"]),
        dropout=float(model_cfg["dropout"]),
    )


def _feasible_indices(
    dataset: Any,
    config: Mapping[str, Any],
    vocabulary: CTCVocabulary,
    split_name: str,
) -> tuple[list[int], list[str]]:
    """Report and exclude samples where CTC cannot align the target."""
    target_height = int(config["preprocessing"]["target_height_px"])
    keep: list[int] = []
    skipped: list[str] = []
    for index in range(len(dataset)):
        item = dataset[index]
        height, width = item["image"].shape
        scaled_width = round(width * target_height / height)
        time_steps = cnn_output_length(scaled_width)
        text = str(item["transcription"])
        encoded, _ = vocabulary.encode(text)
        if not text.strip():
            skipped.append(f"{split_name}/{item['line_id']}: empty transcription")
        elif time_steps < len(encoded):
            skipped.append(
                f"{split_name}/{item['line_id']}: ctc_time={time_steps} < target_length={len(encoded)}"
            )
        else:
            keep.append(index)
    return keep, skipped


def _collate_fn(config: Mapping[str, Any], vocabulary: CTCVocabulary, augment: bool = False):
    return lambda items: collate_ctc(items, config, vocabulary, augment=augment)


def _validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    vocabulary: CTCVocabulary,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    loss_total = 0.0
    seen = 0
    references: list[str] = []
    hypotheses: list[str] = []
    decode_seconds = 0.0
    with torch.no_grad():
        for batch in loader:
            images = batch.images.to(device)
            targets = batch.targets.to(device)
            target_lengths = batch.target_lengths.to(device)
            log_probs, output_lengths = model(images, batch.input_lengths)
            if not torch.isfinite(log_probs).all():
                raise RuntimeError("non-finite model output during validation")
            loss = criterion(log_probs.transpose(0, 1).contiguous(), targets, output_lengths, target_lengths)
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite CTC loss during validation")
            loss_total += float(loss) * images.size(0)
            seen += images.size(0)

            started = time.perf_counter()
            decoded = greedy_decode_batch(log_probs, vocabulary.chars, vocabulary.blank_index)
            decode_seconds += time.perf_counter() - started
            references.extend(vocabulary.normalize(text) for text in batch.transcriptions)
            hypotheses.extend(decoded)

    return {
        "loss": loss_total / max(seen, 1),
        "cer": character_error_rate(references, hypotheses),
        "wer": word_error_rate(references, hypotheses),
        "decode_seconds": decode_seconds,
        "samples": seen,
        "predictions": list(zip(references[:5], hypotheses[:5])),
    }


def save_line_checkpoint(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(payload), path)
    return path


def load_line_checkpoint(path: str | Path) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or "model_state_dict" not in payload:
        raise ValueError("invalid line checkpoint")
    return payload


def _payload(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    vocabulary: CTCVocabulary,
    config: Mapping[str, Any],
    epoch: int,
    best_cer: float,
    history: list[dict[str, Any]],
    parameter_count: int,
    device: torch.device,
) -> dict[str, Any]:
    numpy_state = np.random.get_state()
    return {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "vocab": vocabulary.to_dict(),
        "config": dict(config),
        "model_config": {"architecture": "crnn_ctc", "parameter_count": parameter_count},
        "epoch": epoch,
        "best_cer": best_cer,
        "history": history,
        "metadata": {
            "dataset_source": str(config["dataset"].get("line_source", "official")),
            "writer_ids_available": str(config["dataset"].get("line_source", "official")) == "official",
            "device": str(device),
            "parameter_count": parameter_count,
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "numpy": np.__version__,
        },
        "rng_state": {
            "python": random.getstate(),
            "numpy": [numpy_state[0], numpy_state[1].tolist(), numpy_state[2], numpy_state[3], numpy_state[4]],
            "torch": torch.get_rng_state(),
        },
    }


def train_line_ctc(config: Mapping[str, Any], resume_path: str | Path | None = None) -> dict[str, Any]:
    """Run one resumable training session using official IAM train/val splits only."""
    line_cfg = config["training"]["line"]
    seed = int(config["random"]["seed"])
    set_seeds(seed)
    device = select_device(config)
    vocabulary = CTCVocabulary.from_config(config)

    source = str(config["dataset"].get("line_source", "official"))
    if source == "hf":
        from dataset.hf_iam_dataset import HFLineDataset

        train_dataset = HFLineDataset(
            config, "train", max_samples=line_cfg.get("max_train_samples", config["dataset"].get("hf_train_subset"))
        )
        val_dataset = HFLineDataset(config, "val", max_samples=config["dataset"].get("hf_val_subset"))
        train_issues: list[str] = []
        val_issues: list[str] = []
    elif source == "official":
        train_samples, train_issues = load_iam_samples(
            config, "train", max_samples=line_cfg.get("max_train_samples")
        )
        val_samples, val_issues = load_iam_samples(config, "val")
        train_dataset = IamLineDataset(train_samples)
        val_dataset = IamLineDataset(val_samples)
    else:
        raise ValueError(f"unsupported dataset.line_source: {source!r}")

    train_keep, train_skipped = _feasible_indices(train_dataset, config, vocabulary, "train")
    val_keep, val_skipped = _feasible_indices(val_dataset, config, vocabulary, "val")
    train_count, val_count = len(train_keep), len(val_keep)
    if not train_count or not val_count:
        raise ValueError(
            "IAM train/val splits are empty or unavailable; "
            f"train issues: {(train_issues + train_skipped)[:5]}, "
            f"val issues: {(val_issues + val_skipped)[:5]}"
        )
    if train_skipped or val_skipped:
        print(f"excluded infeasible samples: train={len(train_skipped)}, val={len(val_skipped)}")
        for reason in (train_skipped + val_skipped)[:10]:
            print(f"  {reason}")

    loader_cfg = {"batch_size": int(line_cfg["batch_size"]), "shuffle": False, "num_workers": 0}
    train_loader = DataLoader(
        Subset(train_dataset, train_keep),
        batch_size=loader_cfg["batch_size"],
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        num_workers=0,
        collate_fn=_collate_fn(config, vocabulary, augment=True),
    )
    val_loader = DataLoader(
        Subset(val_dataset, val_keep),
        collate_fn=_collate_fn(config, vocabulary, augment=False),
        **loader_cfg,
    )

    model = build_model(config, vocabulary).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(line_cfg["learning_rate"]))
    criterion = nn.CTCLoss(blank=vocabulary.blank_index, zero_infinity=False, reduction="mean")
    parameter_count = sum(int(parameter.numel()) for parameter in model.parameters())

    start_epoch = 0
    best_cer = float("inf")
    history: list[dict[str, Any]] = []
    if resume_path is not None:
        payload = load_line_checkpoint(resume_path)
        model.load_state_dict(payload["model_state_dict"])
        optimizer.load_state_dict(payload["optimizer_state_dict"])
        start_epoch = int(payload["epoch"])
        best_cer = float(payload["best_cer"])
        history = list(payload["history"])

    patience = int(line_cfg["early_stopping_patience"])
    stale_epochs = 0
    best_state = copy.deepcopy(model.state_dict())
    model_dir = get_path(config, "paths.model_dir")
    best_path = model_dir / str(line_cfg["checkpoint_name"])
    last_path = model_dir / str(line_cfg["checkpoint_name"]).replace(".pt", "_last.pt")
    log_path = REPO_ROOT / str(line_cfg["log_path"])
    log_path.parent.mkdir(parents=True, exist_ok=True)

    tracemalloc.start()
    log_lines: list[str] = [
        "# CNN-BiLSTM-CTC Line Training Log",
        "",
        "All numbers below are measured during this run. No test-split data is used for training decisions.",
        "",
        f"- Device: {device}",
        f"- Batch size: {loader_cfg['batch_size']}",
        f"- Learning rate: {line_cfg['learning_rate']}",
        f"- Epochs configured: {line_cfg['epochs']}",
        f"- Model parameters: {parameter_count}",
        f"- Dataset source: {source}",
        f"- Train samples: {train_count}; validation samples: {val_count}",
        f"- Excluded infeasible: train={len(train_skipped)}, val={len(val_skipped)}",
        "- Exclusion reasons: empty transcription or CTC target longer than downsampled input",
        f"- Writer IDs available: {source == 'official'}",
        f"- Vocabulary size: {len(vocabulary.chars)}; blank index: {vocabulary.blank_index}",
        f"- Early-stopping patience: {patience}",
        f"- Resumed from: {resume_path or 'none'}",
        "",
        "| Epoch | Train loss | Val loss | Val CER | Val WER | Epoch seconds | Train img/s | Val decode s | Peak Python MB |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for epoch in range(start_epoch, int(line_cfg["epochs"])):
        tracemalloc.reset_peak()
        epoch_started = time.perf_counter()
        model.train()
        loss_total = 0.0
        seen = 0
        for batch in train_loader:
            images = batch.images.to(device)
            targets = batch.targets.to(device)
            target_lengths = batch.target_lengths.to(device)
            optimizer.zero_grad(set_to_none=True)
            log_probs, output_lengths = model(images, batch.input_lengths)
            loss = criterion(log_probs.transpose(0, 1).contiguous(), targets, output_lengths, target_lengths)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite CTC loss at epoch {epoch + 1}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(line_cfg["max_grad_norm"]))
            optimizer.step()
            loss_total += float(loss.detach()) * images.size(0)
            seen += images.size(0)

        val = _validate(model, val_loader, criterion, vocabulary, device)
        epoch_seconds = time.perf_counter() - epoch_started
        _, peak_bytes = tracemalloc.get_traced_memory()
        record = {
            "epoch": epoch + 1,
            "train_loss": loss_total / max(seen, 1),
            "val_loss": val["loss"],
            "val_cer": val["cer"],
            "val_wer": val["wer"],
            "epoch_seconds": epoch_seconds,
            "train_images_per_second": seen / max(epoch_seconds, 1e-6),
            "val_decode_seconds": val["decode_seconds"],
            "peak_python_mb": peak_bytes / (1024 * 1024),
        }
        history.append(record)
        log_lines.append(
            f"| {record['epoch']} | {record['train_loss']:.4f} | {record['val_loss']:.4f} | "
            f"{record['val_cer']:.4f} | {record['val_wer']:.4f} | {record['epoch_seconds']:.1f} | "
            f"{record['train_images_per_second']:.1f} | {record['val_decode_seconds']:.3f} | "
            f"{record['peak_python_mb']:.1f} |"
        )
        print(
            f"epoch {record['epoch']} loss={record['train_loss']:.4f} "
            f"val_cer={record['val_cer']:.4f} val_wer={record['val_wer']:.4f} "
            f"seconds={record['epoch_seconds']:.1f}"
        )

        if val["cer"] < best_cer - 1e-4:
            best_cer = val["cer"]
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
            save_line_checkpoint(
                best_path,
                _payload(
                    model, optimizer, vocabulary, config, epoch + 1, best_cer, history, parameter_count, device
                ),
            )
        else:
            stale_epochs += 1

        save_line_checkpoint(
            last_path,
            _payload(model, optimizer, vocabulary, config, epoch + 1, best_cer, history, parameter_count, device),
        )
        if patience > 0 and stale_epochs >= patience:
            log_lines.extend(["", f"Early stopping after {stale_epochs} epochs without CER improvement.", ""])
            break

    model.load_state_dict(best_state)
    final_val = _validate(model, val_loader, criterion, vocabulary, device)
    log_lines.extend(
        [
            "",
            "## Final validation predictions (normalized reference / prediction)",
            "",
        ]
    )
    log_lines.extend(f"- `{reference}` / `{prediction}`" for reference, prediction in final_val["predictions"])
    log_lines.extend(
        [
            "",
            "## Notes",
            "",
            "- CTC input lengths are computed after CNN downsampling, not from raw image width.",
            "- Infeasible alignments raise an explicit error during batching instead of being ignored.",
            "- Memory is Python `tracemalloc` peak only, not total process RSS.",
            "- No IAM test split was used for training or model selection.",
            "- Writer-independent split integrity is NOT verifiable for the Hugging Face mirror (no writer IDs)." if source == "hf" else "- Official writer IDs were available for split checks.",
            "",
        ]
    )
    log_path.write_text("\n".join(log_lines), encoding="utf-8")
    return {
        "best_cer": best_cer,
        "best_checkpoint": str(best_path),
        "last_checkpoint": str(last_path),
        "log": str(log_path),
        "parameter_count": parameter_count,
        "final_val_predictions": final_val["predictions"],
    }


if __name__ == "__main__":
    result = train_line_ctc(load_config())
    for key, value in result.items():
        print(f"{key}: {value}")
