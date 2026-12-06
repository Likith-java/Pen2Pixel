"""Synthetic IAM-format fixtures for CTC pipeline tests (not real IAM data)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def make_iam_fixture(root: Path, transcripts: list[str]) -> None:
    """Create a minimal official-format IAM layout with generated line images."""
    lines_dir = root / "lines"
    split_dir = root / "split"
    lines_dir.mkdir(parents=True, exist_ok=True)
    split_dir.mkdir(parents=True, exist_ok=True)

    line_ids: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    line_rows: list[str] = []
    form_rows: list[str] = []
    for split_index, split_name in enumerate(("train", "val", "test")):
        writer = f"{split_index:03d}"
        for sample_index, text in enumerate(transcripts):
            line_id = f"f{split_index + 1:02d}-{sample_index + 1:02d}-01"
            form_id = line_id.rsplit("-", 1)[0]
            width = max(96, 12 * len(text) + 24)
            array = np.full((32, width), 255, dtype=np.uint8)
            array[8:24, 10 : width - 10] = 0
            form_dir = lines_dir / line_id.split("-")[0]
            form_dir.mkdir(parents=True, exist_ok=True)
            Image.fromarray(array, mode="L").save(form_dir / f"{line_id}.png")
            line_ids[split_name].append(line_id)
            line_rows.append(f"{line_id}\t{writer}\tok\t{text}")
            form_rows.append(f"{form_id} {writer} ok 1 {line_id}")

    (root / "lines.txt").write_text("\n".join(line_rows) + "\n", encoding="utf-8")
    (root / "forms.txt").write_text("\n".join(form_rows) + "\n", encoding="utf-8")
    (root / "words.txt").write_text("", encoding="utf-8")
    (root / "writers.txt").write_text("000\tA\n001\tB\n002\tC\n", encoding="utf-8")
    for split_name, ids in line_ids.items():
        (split_dir / f"{split_name}.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
