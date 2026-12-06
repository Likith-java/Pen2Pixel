"""Validate the CTC training pipeline on synthetic IAM-format data.

This is NOT IAM data and produces NO recognition-performance claim. It exists
only to verify that CTC loss, decoding, checkpointing and CPU training execute.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "handwriting-recognition"))

from config import load_config  # noqa: E402
from training.line_ctc import train_line_ctc  # noqa: E402

TRANSCRIPTS = ["HELLO", "WORLD", "OPEN AI", "PEN2PIXEL", "CTC", "TRAIN", "VALID", "TEST LINE"]


def main() -> None:
    root = Path(tempfile.mkdtemp(prefix="pen2pixel_synthetic_iam_"))
    from tests.ctc_fixture import make_iam_fixture

    make_iam_fixture(root, TRANSCRIPTS)
    config = load_config(
        overrides={
            "paths": {"iam_dir": str(root), "model_dir": str(root / "models")},
            "model": {"cnn_channels": [16, 32], "lstm_hidden_size": 32, "dropout": 0.0},
            "training": {
                "line": {
                    "batch_size": 4,
                    "epochs": 2,
                    "checkpoint_name": "synthetic_line_ctc.pt",
                    "log_path": str(root / "synthetic_training_log.md"),
                    "early_stopping_patience": 0,
                }
            },
        }
    )
    result = train_line_ctc(config)
    print("Synthetic pipeline validation (NOT IAM data, NOT recognition performance)")
    for key, value in result.items():
        print(f"{key}: {value}")
    print(f"fixture: {root}")


if __name__ == "__main__":
    main()
