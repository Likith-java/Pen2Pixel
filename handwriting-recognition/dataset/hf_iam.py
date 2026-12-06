"""Read-only verification of the Teklia IAM-line Hugging Face parquet dataset.

This adapter computes statistics from the actual parquet rows and writes
manifests containing paths, row indices and metadata only. It never extracts or
duplicates image bytes, and it does NOT claim writer-level split integrity.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import cv2
import numpy as np
import pyarrow.parquet as pq

from config.loader import REPO_ROOT
from dataset.manifest import GENERATOR_VERSION, write_manifest

SPLIT_FILES = {"train": "train.parquet", "val": "validation.parquet", "test": "test.parquet"}
DECLARED_COUNTS = {"train": 6482, "val": 976, "test": 2915}


@dataclass
class SplitStats:
    name: str
    source: Path
    row_count: int = 0
    decode_failures: int = 0
    empty_transcriptions: int = 0
    dimensions: Counter[tuple[int, int]] = field(default_factory=Counter)
    aspect_ratios: Counter[str] = field(default_factory=Counter)
    text_lengths: list[int] = field(default_factory=list)
    characters: Counter[str] = field(default_factory=Counter)
    image_hashes: set[str] = field(default_factory=set)
    duplicate_image_hashes: int = 0
    duplicate_transcriptions: int = 0
    overflow_count: int = 0
    max_scaled_width: int = 0
    records: list[dict[str, Any]] = field(default_factory=list)
    samples: list[tuple[bytes, str]] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        lengths = np.asarray(self.text_lengths, dtype=np.int64)
        return {
            "name": self.name,
            "row_count": self.row_count,
            "declared_count": DECLARED_COUNTS[self.name],
            "count_matches_card": self.row_count == DECLARED_COUNTS[self.name],
            "decode_failures": self.decode_failures,
            "empty_transcriptions": self.empty_transcriptions,
            "dimension_counts": dict(self.dimensions.most_common(10)),
            "aspect_ratio_counts": dict(self.aspect_ratios.most_common(10)),
            "text_length_min": int(lengths.min()) if lengths.size else 0,
            "text_length_max": int(lengths.max()) if lengths.size else 0,
            "text_length_mean": round(float(lengths.mean()), 2) if lengths.size else 0.0,
            "top_characters": self.characters.most_common(20),
            "duplicate_image_hashes": self.duplicate_image_hashes,
            "duplicate_transcriptions": self.duplicate_transcriptions,
            "overflow_count": self.overflow_count,
            "max_scaled_width": self.max_scaled_width,
        }


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def verify_split(root: Path, split_name: str, config: Mapping[str, Any]) -> SplitStats:
    """Stream one parquet split and compute verified statistics."""
    path = root / "data" / SPLIT_FILES[split_name]
    if not path.is_file():
        raise FileNotFoundError(f"missing HF IAM parquet split: {path}")

    stats = SplitStats(split_name, path)
    target_height = int(config["preprocessing"]["target_height_px"])
    max_output_width = int(config["preprocessing"]["max_output_width_px"])
    seen_hashes: set[str] = set()
    seen_texts: set[str] = set()
    table = pq.ParquetFile(path)
    for batch in table.iter_batches(batch_size=256, columns=["image", "text"]):
        for row_index, row in enumerate(batch.to_pylist()):
            absolute_index = stats.row_count
            stats.row_count += 1
            image_struct = row["image"] or {}
            image_bytes = image_struct.get("bytes")
            text = str(row["text"] or "")

            decoded = None
            if image_bytes:
                decoded = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            if decoded is None:
                stats.decode_failures += 1
                width = height = -1
                aspect = "invalid"
                image_hash = ""
            else:
                height, width = decoded.shape
                aspect = f"{width / height:.2f}"
                stats.dimensions[(int(width), int(height))] += 1
                stats.aspect_ratios[aspect] += 1
                scaled_width = round(width * target_height / height)
                stats.max_scaled_width = max(stats.max_scaled_width, scaled_width)
                if scaled_width > max_output_width:
                    stats.overflow_count += 1
                image_hash = sha256_bytes(image_bytes)
                if image_hash in seen_hashes:
                    stats.duplicate_image_hashes += 1
                else:
                    seen_hashes.add(image_hash)
                    stats.image_hashes.add(image_hash)

            if not text.strip():
                stats.empty_transcriptions += 1
            if text in seen_texts:
                stats.duplicate_transcriptions += 1
            else:
                seen_texts.add(text)
            stats.text_lengths.append(len(text))
            stats.characters.update(text)
            stats.records.append(
                {
                    "id": f"hf-{split_name}-{absolute_index:05d}",
                    "split": split_name,
                    "source_parquet": path.name,
                    "row_index": absolute_index,
                    "image_sha256": image_hash,
                    "width": int(width),
                    "height": int(height),
                    "aspect_ratio": aspect,
                    "transcription": text,
                    "char_count": len(text),
                }
            )
            if len(stats.samples) < 16 and image_bytes:
                stats.samples.append((image_bytes, text))

    return stats


def verify_dataset(config: Mapping[str, Any]) -> dict[str, Any]:
    """Verify all three splits, write manifests and return a summary."""
    root = Path(config["dataset"]["iam_hf_root"])
    if not root.is_absolute():
        root = REPO_ROOT / root

    stats = {name: verify_split(root, name, config) for name in SPLIT_FILES}
    manifest_dir = Path(config["dataset"]["manifest_dir"])
    if not manifest_dir.is_absolute():
        manifest_dir = REPO_ROOT / manifest_dir
    manifest_paths: dict[str, Path] = {}
    for name, split_stats in stats.items():
        meta = {
            "generator_version": GENERATOR_VERSION,
            "dataset": "iam_hf_line",
            "source": f"Teklia/IAM-line:{split_stats.source.name}",
            "split": name,
            "declared_count": DECLARED_COUNTS[name],
            "actual_count": split_stats.row_count,
            "writer_ids_available": False,
            "writer_split_integrity_verifiable": False,
        }
        manifest_paths[name] = write_manifest(manifest_dir / f"iam_hf_{name}.jsonl", meta, split_stats.records)

    overlaps: dict[str, int] = {}
    names = list(stats)
    for index, first in enumerate(names):
        for second in names[index + 1 :]:
            overlaps[f"{first}_vs_{second}"] = len(stats[first].image_hashes & stats[second].image_hashes)

    return {
        "root": str(root),
        "stats": {name: split.summary() for name, split in stats.items()},
        "overlaps": overlaps,
        "manifests": {name: str(path) for name, path in manifest_paths.items()},
        "samples": {name: split.samples for name, split in stats.items()},
    }
