"""Measure real inference timings for the Pen2Pixel line recognizer."""

from __future__ import annotations

import io
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "handwriting-recognition"))

from config import get_path, load_config  # noqa: E402
from inference import recognize_line  # noqa: E402


def _sample_image() -> bytes:
    array = np.full((128, 800), 255, dtype=np.uint8)
    array[30:95, 40:760] = 40
    array[50:70, 100:700] = 0
    buffer = io.BytesIO()
    Image.fromarray(array, mode="L").save(buffer, format="PNG")
    return buffer.getvalue()


def main() -> None:
    config = load_config()
    image = _sample_image()
    started = time.perf_counter()
    first = recognize_line(image, config)
    load_wall = time.perf_counter() - started

    runs = [first] + [recognize_line(image, config) for _ in range(4)]
    preprocess = [run.preprocessing_ms for run in runs]
    inference = [run.inference_ms for run in runs]
    total = [run.elapsed_ms for run in runs]

    report = get_path(config, "paths.inference_report")
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(
        "\n".join(
            [
                "# Pen2Pixel Line Inference Benchmark",
                "",
                "Measured on CPU with a generated 800x128 grayscale PNG. No latency figures are estimated.",
                "",
                f"- Checkpoint model ID: `{first.model_id}`",
                f"- Model loading wall time: {load_wall * 1000:.1f} ms (first call includes engine construction)",
                f"- Reported model loading time: {first.model_loading_ms:.1f} ms",
                f"- Runs measured: {len(runs)}",
                f"- Preprocessing ms: min={min(preprocess):.1f}, mean={sum(preprocess)/len(preprocess):.1f}, max={max(preprocess):.1f}",
                f"- Inference ms: min={min(inference):.1f}, mean={sum(inference)/len(inference):.1f}, max={max(inference):.1f}",
                f"- Total prediction ms: min={min(total):.1f}, mean={sum(total)/len(total):.1f}, max={max(total):.1f}",
                f"- First prediction: `{first.text}` (warnings: {first.warnings})",
                "- Cached engine used for runs 2..N; weights were not reloaded.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(f"report: {report.relative_to(REPO_ROOT).as_posix()}")
    print(f"model_loading_ms: {first.model_loading_ms:.1f}")
    print(f"preprocess_mean_ms: {sum(preprocess)/len(preprocess):.1f}")
    print(f"inference_mean_ms: {sum(inference)/len(inference):.1f}")
    print(f"total_mean_ms: {sum(total)/len(total):.1f}")


if __name__ == "__main__":
    main()
