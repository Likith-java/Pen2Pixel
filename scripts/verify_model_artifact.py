"""Verify a model artifact against model_registry.json without training imports."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    registry = json.loads((REPO_ROOT / "model_registry.json").read_text(encoding="utf-8"))
    name = sys.argv[1] if len(sys.argv) > 1 else "ctc_improved"
    entry = registry["artifacts"].get(name)
    if entry is None:
        raise SystemExit(f"unknown artifact: {name}")

    path = REPO_ROOT / entry["file"]
    if not path.is_file():
        raise SystemExit(f"artifact not found: {path}")
    actual_digest = _digest(path)
    if actual_digest != entry["sha256"]:
        raise SystemExit(f"checksum mismatch: {actual_digest} != {entry['sha256']}")
    if path.stat().st_size != entry["size_bytes"]:
        raise SystemExit("size mismatch")

    payload = torch.load(path, map_location="cpu", weights_only=True)
    if entry["architecture"] == "crnn_ctc":
        if payload["model_config"]["architecture"] != "crnn_ctc":
            raise SystemExit("architecture mismatch")
        if payload["vocab"]["blank_index"] != entry["blank_index"]:
            raise SystemExit("blank index mismatch")
        if len(payload["vocab"]["chars"]) != entry["vocab_size"]:
            raise SystemExit("vocabulary size mismatch")
        params = sum(
            int(tensor.numel())
            for name, tensor in payload["model_state_dict"].items()
            if not any(part in name for part in ("running_mean", "running_var", "num_batches_tracked"))
        )
        if params != entry["parameter_count"]:
            raise SystemExit(f"parameter count mismatch: {params}")
    elif entry["architecture"] == "digit_cnn":
        if len(payload["class_mapping"]) != entry["num_classes"]:
            raise SystemExit("class mapping mismatch")
    else:
        raise SystemExit(f"unsupported registry architecture: {entry['architecture']}")

    print(f"artifact: {name}")
    print(f"status: {entry['status']}")
    print(f"sha256: {actual_digest}")
    print("verification: PASS")


if __name__ == "__main__":
    main()
