"""Measure real QA performance figures; no estimates or SLO claims."""

from __future__ import annotations

import sys
import time
import tracemalloc
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "handwriting-recognition"))

from backend.app import create_app  # noqa: E402
from backend.inference import InferenceService  # noqa: E402
from config import load_config  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from inference import LineRecognizer, reset_cache  # noqa: E402


def main() -> None:
    config = load_config()
    image = (REPO_ROOT / "reports" / "fixtures" / "real_iam_line.png").read_bytes()
    checkpoint = REPO_ROOT / "handwriting-recognition" / "models" / "saved" / str(
        config["inference"]["checkpoint_name"]
    )
    if not checkpoint.is_file():
        raise SystemExit(f"missing checkpoint: {checkpoint}")

    reset_cache()
    started = time.perf_counter()
    engine = LineRecognizer(config, checkpoint)
    init_ms = (time.perf_counter() - started) * 1000.0

    started = time.perf_counter()
    direct = engine.recognize(image)
    direct_ms = (time.perf_counter() - started) * 1000.0

    client = TestClient(create_app(config=config, inference_service=InferenceService(config)))
    tracemalloc.start()
    tracemalloc.reset_peak()
    started = time.perf_counter()
    response = client.post("/predict", files={"file": ("real_line.png", image, "image/png")})
    api_ms = (time.perf_counter() - started) * 1000.0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    if response.status_code != 200:
        raise SystemExit(f"API failed: {response.status_code} {response.text}")

    report = REPO_ROOT / "reports" / "qa_performance.md"
    report.write_text(
        "\n".join(
            [
                "# QA Performance Measurements",
                "",
                "Measured on CPU with one real IAM-line PNG (36,600 bytes). "
                "These are observations, not service-level objectives.",
                "",
                f"- Model initialization: {init_ms:.1f} ms",
                f"- Direct single-image inference (preprocess + model + decode): {direct_ms:.1f} ms",
                f"- API POST /predict response time: {api_ms:.1f} ms",
                f"- Peak Python tracemalloc during API call: {peak / (1024 * 1024):.2f} MB "
                "(not total process RSS)",
                f"- Model parameters: {engine.metadata.get('parameter_count', 'n/a')}",
                f"- Direct prediction text length: {len(direct.text)} characters",
                f"- API prediction text length: {len(response.json()['text'])} characters",
                "- Memory figure excludes native PyTorch/OpenCV allocations.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(f"init_ms: {init_ms:.1f}")
    print(f"direct_ms: {direct_ms:.1f}")
    print(f"api_ms: {api_ms:.1f}")
    print(f"peak_python_mb: {peak / (1024 * 1024):.2f}")
    print(f"report: {report.relative_to(REPO_ROOT).as_posix()}")


if __name__ == "__main__":
    main()
