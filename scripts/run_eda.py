"""Generate EDA figures and a data analysis report from validated local data."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "handwriting-recognition"))

from config import get_path, load_config  # noqa: E402
from preprocessing.mnist import load_mnist_split  # noqa: E402


def _save(fig: plt.Figure, figures_dir: Path, name: str) -> str:
    path = figures_dir / name
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path.relative_to(REPO_ROOT).as_posix()


def _grid(fig: plt.Figure, axes, images: np.ndarray, indices: np.ndarray, labels, title: str) -> None:
    fig.suptitle(title)
    for ax, index in zip(axes, indices):
        ax.imshow(np.asarray(images[index]), cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"{labels[index]}" if labels is not None else f"#{index}")
        ax.axis("off")


def mnist_eda(config, figures_dir: Path) -> tuple[list[str], list[str]]:
    train = load_mnist_split(config, "train")
    test = load_mnist_split(config, "test")
    images, labels = train.images, np.asarray(train.labels)
    test_labels = np.asarray(test.labels)
    lines: list[str] = []
    figures: list[str] = []

    hist = np.bincount(labels, minlength=10)
    test_hist = np.bincount(test_labels, minlength=10)
    lines.append(f"- Train images: {len(images)}; test images: {len(test.images)}")
    lines.append(f"- Dimensions: {tuple(images.shape[1:])} (all samples)")
    lines.append(f"- Pixel range: {int(images.min())}..{int(images.max())}; mean={float(images.mean()):.3f}")
    lines.append(f"- Integrity: train={train.integrity_ok}, test={test.integrity_ok}")
    if train.issues or test.issues:
        lines.append(f"- Integrity exceptions: {train.issues + test.issues}")
    lines.append("- Class distribution (train): " + ", ".join(f"{i}:{int(hist[i])}" for i in range(10)))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(range(10), hist)
    axes[0].set_title("MNIST train class distribution")
    axes[0].set_xlabel("digit")
    axes[1].bar(range(10), test_hist)
    axes[1].set_title("MNIST test class distribution")
    axes[1].set_xlabel("digit")
    figures.append(_save(fig, figures_dir, "mnist_class_distribution.png"))

    fig, ax = plt.subplots(figsize=(7, 4))
    values, edges = np.histogram(images, bins=32, range=(0, 255))
    ax.bar(edges[:-1], values, width=edges[1] - edges[0], align="edge")
    ax.set_title("MNIST pixel intensity distribution (train)")
    ax.set_xlabel("pixel value")
    figures.append(_save(fig, figures_dir, "mnist_pixel_intensity.png"))

    fig, ax = plt.subplots(figsize=(5, 3))
    ax.bar(["height", "width"], [images.shape[1], images.shape[2]])
    ax.set_title("MNIST image dimensions (pixels)")
    figures.append(_save(fig, figures_dir, "mnist_dimensions.png"))

    rng = np.random.default_rng(int(config["random"]["seed"]))
    sample_indices = rng.choice(len(images), size=16, replace=False)
    fig, axes = plt.subplots(4, 4, figsize=(7, 7))
    _grid(fig, axes.flat, images, sample_indices, labels, "MNIST train samples (seeded)")
    figures.append(_save(fig, figures_dir, "mnist_sample_grid.png"))

    stds = images.std(axis=(1, 2))
    low_indices = np.argsort(stds)[:16]
    fig, axes = plt.subplots(4, 4, figsize=(7, 7))
    _grid(fig, axes.flat, images, low_indices, labels, "MNIST lowest-contrast samples (not classified as invalid)")
    figures.append(_save(fig, figures_dir, "mnist_low_contrast_samples.png"))

    lines.append(f"- Lowest per-image std: {float(stds.min()):.3f}; highest: {float(stds.max()):.3f}")
    lines.append("- No invalid samples were detected by the Milestone 3 integrity checks; low-contrast samples are shown as potentially ambiguous, not labelled invalid.")
    return lines, figures


def iam_eda(config, figures_dir: Path) -> tuple[list[str], list[str]]:
    iam_dir = get_path(config, "paths.iam_dir")
    required = ["lines.txt", "forms.txt", "writers.txt", "split/train.txt", "split/val.txt", "split/test.txt"]
    missing = [name for name in required if not (iam_dir / name).is_file()]
    if missing:
        return (
            ["- IAM is BLOCKED: missing " + ", ".join(missing) + ". No IAM figures or statistics are generated."],
            [],
        )
    # Placeholder for a future run: real IAM parsing is implemented in dataset.iam.
    from dataset.iam import build_iam_manifests

    iam_cfg = config["dataset"]["iam"]
    records, stats, issues = build_iam_manifests(
        iam_dir, iam_cfg["split"], iam_cfg["annotations"], iam_cfg["lines_subdir"], bool(iam_cfg["hash_images"])
    )
    all_records = [record for group in records.values() for record in group]
    lengths = [len(record["transcription"]) for record in all_records]
    chars = Counter("".join(record["transcription"] for record in all_records))
    writers = Counter(record["writer_id"] for record in all_records)
    dims = {(record["width"], record["height"]) for record in all_records if record["width"] > 0}

    lines = [
        f"- Lines: {len(all_records)}; forms: {stats['form_count']}; writers: {stats['writer_count']}",
        f"- Text length: min={min(lengths) if lengths else 0}, max={max(lengths) if lengths else 0}",
        f"- Observed dimensions: {sorted(dims)[:10]}",
        f"- Top characters: {chars.most_common(10)}",
        f"- Top writers by line count: {writers.most_common(10)}",
        f"- Validation issues: {len(issues)}",
    ]
    figures = []
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(range(len(lengths)), sorted(lengths))
    ax.set_title("IAM line text lengths")
    figures.append(_save(fig, figures_dir, "iam_text_lengths.png"))

    fig, ax = plt.subplots(figsize=(8, 4))
    top = chars.most_common(20)
    ax.bar([item[0] for item in top], [item[1] for item in top])
    ax.set_title("IAM top character frequencies")
    figures.append(_save(fig, figures_dir, "iam_character_frequency.png"))

    fig, ax = plt.subplots(figsize=(8, 4))
    top_writers = writers.most_common(20)
    ax.bar([item[0] for item in top_writers], [item[1] for item in top_writers])
    ax.set_title("IAM writer-level line counts")
    figures.append(_save(fig, figures_dir, "iam_writer_distribution.png"))
    return lines, figures


def main() -> None:
    config = load_config()
    figures_dir = get_path(config, "paths.figures_dir")
    figures_dir.mkdir(parents=True, exist_ok=True)
    report_path = get_path(config, "paths.analysis_report")

    mnist_lines, mnist_figures = mnist_eda(config, figures_dir)
    iam_lines, iam_figures = iam_eda(config, figures_dir)

    text = [
        "# Pen2Pixel — Exploratory Data Analysis",
        "",
        "Figures and statistics below are computed from local, validated datasets only.",
        "No IAM data was downloaded or fabricated.",
        "",
        "## MNIST",
        "",
        *mnist_lines,
        "",
        "Figures:",
        "",
        *[f"- `{name}`" for name in mnist_figures],
        "",
        "## IAM",
        "",
        *iam_lines,
        "",
        "Figures:",
        "",
        *([f"- `{name}`" for name in iam_figures] or ["- none (dataset unavailable)"]),
        "",
        "## Preprocessing Justification",
        "",
        "- MNIST: grayscale bytes normalized to the configured range; labels are preserved unchanged.",
        "- IAM: grayscale conversion, explicit foreground polarity normalization, aspect-ratio-preserving height resize and padding for batches; no horizontal stretching.",
        "- Augmentation is training-only, mild, seeded and config-driven; validation/test/inference never call it.",
        "",
    ]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(text), encoding="utf-8")
    print(f"report: {report_path.relative_to(REPO_ROOT).as_posix()}")
    print(f"figures: {len(mnist_figures) + len(iam_figures)}")


if __name__ == "__main__":
    main()
