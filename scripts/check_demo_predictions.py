"""Print genuine predictions from a CTC checkpoint on real IAM test lines."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "handwriting-recognition"))

from config import load_config  # noqa: E402
from dataset.hf_iam_dataset import HFLineDataset  # noqa: E402
from models.crnn_ctc_model import CRNNCTC  # noqa: E402
from models.decoding import greedy_decode_batch  # noqa: E402
from models.vocab import CTCVocabulary  # noqa: E402
from training.ctc_collate import cnn_output_length, collate_ctc  # noqa: E402


def main() -> None:
    config = load_config()
    checkpoint_name = sys.argv[1] if len(sys.argv) > 1 else "ctc_demo.pt"
    path = REPO_ROOT / "handwriting-recognition" / "models" / "saved" / checkpoint_name
    if not path.is_file():
        raise SystemExit(f"checkpoint not found: {path}")

    payload = torch.load(path, map_location="cpu", weights_only=True)
    vocab = CTCVocabulary.from_dict(payload["vocab"])
    checkpoint_config = payload["config"]
    model_cfg = checkpoint_config["model"]
    model = CRNNCTC(
        len(vocab.chars),
        model_cfg["cnn_channels"],
        int(model_cfg["lstm_hidden_size"]),
        0.0,
    ).eval()
    model.load_state_dict(payload["model_state_dict"])

    dataset = HFLineDataset(checkpoint_config, "test")
    target_height = int(checkpoint_config["preprocessing"]["target_height_px"])
    items = []
    skipped = 0
    for index in range(len(dataset)):
        candidate = dataset[index]
        height, width = candidate["image"].shape
        time_steps = cnn_output_length(round(width * target_height / height))
        target_length = len(vocab.encode(str(candidate["transcription"]))[0])
        if time_steps >= target_length and str(candidate["transcription"]).strip():
            items.append(candidate)
        else:
            skipped += 1
        if len(items) == 12:
            break
    print(f"skipped infeasible before first 12 feasible: {skipped}")
    batch = collate_ctc(items, checkpoint_config, vocab, augment=False)
    with torch.no_grad():
        log_probs, _ = model(batch.images, batch.input_lengths)
    predictions = greedy_decode_batch(log_probs, vocab.chars, vocab.blank_index)

    references = [vocab.normalize(str(item["transcription"])) for item in items]
    lines = [
        "# CTC Demo Predictions (genuine, unedited)",
        "",
        f"- Checkpoint: `{checkpoint_name}`",
        f"- Test lines checked: {len(predictions)}",
        "- These are real model outputs on real IAM-line test images, not fabricated examples.",
        "",
        "| # | Reference | Prediction |",
        "|---:|---|---|",
    ]
    non_empty = 0
    for index, (reference, prediction) in enumerate(zip(references, predictions)):
        if prediction.strip():
            non_empty += 1
        lines.append(f"| {index} | `{reference[:70]}` | `{prediction[:70]}` |")
    lines.extend(["", f"Non-empty predictions: {non_empty}/{len(predictions)}", ""])
    out = REPO_ROOT / "reports" / "ctc_demo_predictions.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"non_empty: {non_empty}/{len(predictions)}")
    for index, (reference, prediction) in enumerate(zip(references, predictions)):
        print(f"{index}: ref={reference[:45]!r} pred={prediction[:45]!r}")
    print(f"report: {out.relative_to(REPO_ROOT).as_posix()}")


if __name__ == "__main__":
    main()
