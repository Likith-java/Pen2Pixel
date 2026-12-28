"""Final evaluation of a CTC checkpoint on the HF IAM-line test split.

Normalization: uppercase, strip, collapse repeated whitespace. Punctuation and
spaces are otherwise preserved. References come from the parquet `text` field.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path
from typing import Any, Mapping

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from torch.utils.data import DataLoader, Subset  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "handwriting-recognition"))

from config import get_path, load_config  # noqa: E402
from dataset.hf_iam_dataset import HFLineDataset  # noqa: E402
from evaluation.ctc_metrics import (  # noqa: E402
    character_error_rate,
    edit_operations,
    exact_match_rate,
    word_error_rate,
)
from models.crnn_ctc_model import CRNNCTC  # noqa: E402
from models.decoding import greedy_decode_batch  # noqa: E402
from models.vocab import CTCVocabulary  # noqa: E402
from training.ctc_collate import cnn_output_length, collate_ctc  # noqa: E402

PUNCTUATION = set(".,'?-")


def normalize(text: str, vocabulary: CTCVocabulary) -> str:
    return " ".join(vocabulary.normalize(text).split())


def _spelling_only_error(reference: str, hypothesis: str, strip_chars: set[str]) -> bool:
    left = "".join(char for char in reference if char not in strip_chars)
    right = "".join(char for char in hypothesis if char not in strip_chars)
    return left == right and reference != hypothesis


def _error_figure(samples: list[tuple[bytes, str, str]], path: Path) -> None:
    fig, axes = plt.subplots(4, 4, figsize=(12, 6))
    fig.suptitle("Misclassified IAM-line samples: reference / prediction")
    for ax, (image_bytes, reference, prediction) in zip(axes.flat, samples[:16]):
        ax.imshow(Image.open(io.BytesIO(image_bytes)), cmap="gray")
        ax.set_title(f"{reference[:18]}\n{prediction[:18]}", fontsize=7)
        ax.axis("off")
    for ax in axes.flat[len(samples[:16]) :]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def evaluate(config: Mapping[str, Any], checkpoint_path: Path) -> dict[str, Any]:
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    vocabulary = CTCVocabulary.from_dict(payload["vocab"])
    checkpoint_config = payload["config"]
    model_cfg = checkpoint_config["model"]
    model = CRNNCTC(
        vocab_size=len(vocabulary.chars),
        cnn_channels=model_cfg["cnn_channels"],
        hidden_size=int(model_cfg["lstm_hidden_size"]),
        dropout=0.0,
    ).eval()
    model.load_state_dict(payload["model_state_dict"])

    dataset = HFLineDataset(config, "test", max_samples=config.get("evaluation", {}).get("hf_test_subset"))
    target_height = int(checkpoint_config["preprocessing"]["target_height_px"])
    feasible: list[int] = []
    for index in range(len(dataset)):
        candidate = dataset[index]
        height, width = candidate["image"].shape
        time_steps = cnn_output_length(round(width * target_height / height))
        target_length = len(vocabulary.encode(str(candidate["transcription"]))[0])
        if str(candidate["transcription"]).strip() and time_steps >= target_length:
            feasible.append(index)
    excluded = len(dataset) - len(feasible)
    print(f"excluded infeasible test samples: {excluded}")
    loader = DataLoader(
        Subset(dataset, feasible),
        batch_size=int(config["training"]["line"]["batch_size"]),
        shuffle=False,
        collate_fn=lambda items: collate_ctc(items, checkpoint_config, vocabulary),
    )

    references: list[str] = []
    hypotheses: list[str] = []
    operations = {"substitutions": 0, "deletions": 0, "insertions": 0}
    spacing_errors = 0
    punctuation_errors = 0
    correct_std: list[float] = []
    wrong_std: list[float] = []
    examples: list[tuple[bytes, str, str]] = []

    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            log_probs, _ = model(batch.images, batch.input_lengths)
            decoded = greedy_decode_batch(log_probs, vocabulary.chars, vocabulary.blank_index)
            stds = batch.images.std(dim=(1, 2, 3)).cpu().tolist()
            for row, (raw_reference, hypothesis, image_std) in enumerate(
                zip(batch.transcriptions, decoded, stds)
            ):
                reference = normalize(raw_reference, vocabulary)
                hypothesis = normalize(hypothesis, vocabulary)
                references.append(reference)
                hypotheses.append(hypothesis)
                operations_update = edit_operations(reference, hypothesis)
                for key in operations:
                    operations[key] += operations_update[key]
                if reference == hypothesis:
                    correct_std.append(float(image_std))
                else:
                    wrong_std.append(float(image_std))
                    index = feasible[batch_index * int(config["training"]["line"]["batch_size"]) + row]
                    if len(examples) < 32:
                        examples.append((dataset.image_bytes[index], reference, hypothesis))
                if _spelling_only_error(reference, hypothesis, {" "}):
                    spacing_errors += 1
                if _spelling_only_error(reference, hypothesis, PUNCTUATION):
                    punctuation_errors += 1

    metrics = {
        "samples": len(references),
        "cer": character_error_rate(references, hypotheses),
        "wer": word_error_rate(references, hypotheses),
        "exact_match_rate": exact_match_rate(references, hypotheses),
        "operations": operations,
        "spacing_only_errors": spacing_errors,
        "punctuation_only_errors": punctuation_errors,
        "mean_std_correct": float(np.mean(correct_std)) if correct_std else 0.0,
        "mean_std_wrong": float(np.mean(wrong_std)) if wrong_std else 0.0,
        "examples": examples,
        "pairs": list(zip(references, hypotheses)),
    }

    report_path = get_path(config, "paths.ctc_final_report")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# CNN-BiLSTM-CTC — Final Test Evaluation (HF IAM-line mirror)",
        "",
        "**Limitation:** no writer IDs are available in this mirror, so writer-independent "
        "split integrity cannot be verified. Exact image-hash overlap was zero in the "
        "verification report, but that is not a writer-level guarantee.",
        "",
        f"- Checkpoint: `{checkpoint_path}`",
        f"- Test samples evaluated: {metrics['samples']} (excluded infeasible: {excluded})",
        f"- CER: {metrics['cer']:.4f}",
        f"- WER: {metrics['wer']:.4f}",
        f"- Exact line match rate: {metrics['exact_match_rate']:.4f}",
        f"- Substitutions / deletions / insertions: {operations['substitutions']} / {operations['deletions']} / {operations['insertions']}",
        f"- Spacing-only errors: {spacing_errors}; punctuation-only errors: {punctuation_errors}",
        f"- Mean normalized image std (correct): {metrics['mean_std_correct']:.4f}",
        f"- Mean normalized image std (wrong): {metrics['mean_std_wrong']:.4f}",
        "",
        "Normalization: uppercase, strip, collapse repeated whitespace; spaces and "
        "`. , ' -` are preserved; unsupported characters map to `?`.",
        "",
        "## Representative predictions",
        "",
        "| Reference | Prediction |",
        "|---|---|",
    ]
    for reference, prediction in metrics["pairs"][:25]:
        lines.append(f"| `{reference}` | `{prediction}` |")
    lines.append("")
    report_path.write_text("\n".join(lines), encoding="utf-8")

    figure_path = get_path(config, "paths.figures_dir") / "ctc_error_examples.png"
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    _error_figure(examples, figure_path)
    metrics["report"] = str(report_path)
    metrics["figure"] = str(figure_path)
    metrics.pop("examples")
    metrics.pop("pairs")
    return metrics


if __name__ == "__main__":
    cfg = load_config()
    checkpoint = get_path(cfg, "paths.model_dir") / str(cfg["training"]["line"]["checkpoint_name"])
    result = evaluate(cfg, checkpoint)
    for key, value in result.items():
        print(f"{key}: {value}")
