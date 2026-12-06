"""Generate real IAM-line (Hugging Face) statistics, figures and manifests."""

from __future__ import annotations

import io
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "handwriting-recognition"))

from config import load_config  # noqa: E402
from dataset.hf_iam import verify_dataset  # noqa: E402


def _save(fig: plt.Figure, path: Path) -> str:
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path.relative_to(REPO_ROOT).as_posix()


def main() -> None:
    config = load_config()
    result = verify_dataset(config)
    figures_dir = REPO_ROOT / "reports" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    figure_paths: list[str] = []

    samples = result["samples"]["train"][:16]
    fig, axes = plt.subplots(4, 4, figsize=(9, 7))
    fig.suptitle("IAM-line (Hugging Face) train samples")
    from PIL import Image

    for ax, (image_bytes, text) in zip(axes.flat, samples):
        ax.imshow(Image.open(io.BytesIO(image_bytes)), cmap="gray")
        ax.set_title(text[:28], fontsize=7)
        ax.axis("off")
    figure_paths.append(_save(fig, figures_dir / "iam_hf_sample_grid.png"))

    stats = result["stats"]
    train = stats["train"]

    fig, ax = plt.subplots(figsize=(8, 4))
    dims = [(f"{w}x{h}", count) for (w, h), count in train["dimension_counts"].items()]
    ax.bar([item[0] for item in dims], [item[1] for item in dims])
    ax.set_title("IAM-line train image dimensions (top 10)")
    figure_paths.append(_save(fig, figures_dir / "iam_hf_dimensions.png"))

    fig, ax = plt.subplots(figsize=(8, 4))
    ratios = train["aspect_ratio_counts"]
    ax.bar(list(ratios.keys()), list(ratios.values()))
    ax.set_title("IAM-line train aspect ratios (top 10)")
    figure_paths.append(_save(fig, figures_dir / "iam_hf_aspect_ratios.png"))

    fig, ax = plt.subplots(figsize=(8, 4))
    lengths = [train["text_length_min"], train["text_length_mean"], train["text_length_max"]]
    ax.bar(["min", "mean", "max"], lengths)
    ax.set_title("IAM-line train transcription lengths")
    figure_paths.append(_save(fig, figures_dir / "iam_hf_text_lengths.png"))

    fig, ax = plt.subplots(figsize=(8, 4))
    top_chars = train["top_characters"][:20]
    ax.bar([item[0] for item in top_chars], [item[1] for item in top_chars])
    ax.set_title("IAM-line train character frequencies (top 20)")
    figure_paths.append(_save(fig, figures_dir / "iam_hf_character_frequency.png"))

    report_path = REPO_ROOT / str(config["dataset"]["iam_hf_report"])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = [
        "# IAM-line (Hugging Face) — Data Quality Verification",
        "",
        "Source: `https://huggingface.co/datasets/Teklia/IAM-line`.",
        "These statistics were computed from the downloaded parquet rows. No data was fabricated.",
        "",
        "**Important:** this is a line-level mirror, not the official full IAM database. "
        "It contains no writer IDs, forms or official annotation files, so **writer-level "
        "split integrity cannot be verified**. The MIT tag on the mirror conflicts with "
        "the original IAM non-commercial research terms; treat this as research-only.",
        "",
        "## Split counts (declared vs actual)",
        "",
        "| Split | Declared | Actual | Match | Decode failures | Empty transcriptions | Duplicate image hashes | Duplicate transcriptions | Width-overflow samples |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for name, item in stats.items():
        lines.append(
            f"| {name} | {item['declared_count']} | {item['row_count']} | {item['count_matches_card']} | "
            f"{item['decode_failures']} | {item['empty_transcriptions']} | "
            f"{item['duplicate_image_hashes']} | {item['duplicate_transcriptions']} | {item['overflow_count']} |"
        )
    cap = int(config["preprocessing"]["max_output_width_px"])
    lines.extend(
        [
            "",
            f"Configured width cap after height normalization: {cap} px. "
            "Observed maximum scaled widths: "
            + ", ".join(f"{name}={item['max_scaled_width']}" for name, item in stats.items())
            + ". A non-zero overflow count means those lines would be rejected by the current preprocessing policy. "
            f"A cap of at least {max(item['max_scaled_width'] for item in stats.values())} px is required to keep all observed samples.",
            "",
            "## Image geometry and text",
            "",
            "| Split | Top dimensions | Top aspect ratios | Text length min/mean/max |",
            "|---|---|---|---|",
        ]
    )
    for name, item in stats.items():
        lines.append(
            f"| {name} | {item['dimension_counts']} | {item['aspect_ratio_counts']} | "
            f"{item['text_length_min']}/{item['text_length_mean']}/{item['text_length_max']} |"
        )
    lines.extend(
        [
            "",
            "Top train characters: " + ", ".join(f"'{c}':{n}" for c, n in train["top_characters"]) + ".",
            "",
            "## Split overlap (exact image SHA-256)",
            "",
            "| Pair | Overlapping images |",
            "|---|---:|",
        ]
    )
    for pair, count in result["overlaps"].items():
        lines.append(f"| {pair} | {count} |")
    lines.extend(
        [
            "",
            "Zero overlap above means no identical image bytes appear in two splits; it is **not** "
            "proof of writer-independent partitioning, which requires writer IDs.",
            "",
            "## Figures",
            "",
        ]
    )
    lines.extend(f"- `{path}`" for path in figure_paths)
    lines.extend(
        [
            "",
            "## Manifests",
            "",
        ]
    )
    for name, path in result["manifests"].items():
        lines.append(f"- `{Path(path).relative_to(REPO_ROOT).as_posix()}` ({stats[name]['row_count']} records)")
    lines.extend(
        [
            "",
            "## Limitations",
            "",
            "- No writer distribution can be reported from this mirror.",
            "- No form/word hierarchy is available.",
            "- Official writer-independent split files are absent, so the repository's official IAM parser remains blocked.",
            "- Duplicate detection is exact-byte SHA-256 only.",
            "",
        ]
    )
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"report: {report_path.relative_to(REPO_ROOT).as_posix()}")
    for name, item in stats.items():
        print(f"{name}: declared={item['declared_count']} actual={item['row_count']} match={item['count_matches_card']}")
    print(f"overlaps: {result['overlaps']}")


if __name__ == "__main__":
    main()
