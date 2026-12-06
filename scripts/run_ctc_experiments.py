"""Controlled CTC experiments on the HF IAM-line mirror, with held-out test."""

from __future__ import annotations

import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "handwriting-recognition"))

from config import load_config  # noqa: E402
from evaluation.evaluate_hf_line import evaluate  # noqa: E402
from training.line_ctc import train_line_ctc  # noqa: E402


def _config_for(name: str, channels: list[int], hidden: int, dropout: float, lr: float) -> dict:
    return load_config(
        overrides={
            "model": {"cnn_channels": channels, "lstm_hidden_size": hidden, "dropout": dropout},
            "training": {
                "line": {
                    "learning_rate": lr,
                    "batch_size": 8,
                    "epochs": 1,
                    "max_train_samples": 1000,
                    "early_stopping_patience": 0,
                    "checkpoint_name": f"ctc_{name}.pt",
                    "log_path": f"reports/ctc_{name}_log.md",
                }
            },
        }
    )


def _last_log_row(path: Path) -> dict[str, str]:
    rows = [line for line in path.read_text(encoding="utf-8").splitlines() if line.startswith("| ") and "Epoch" not in line and "---" not in line]
    if not rows:
        return {}
    cells = [cell.strip() for cell in rows[-1].strip("|").split("|")]
    keys = ["epoch", "train_loss", "val_loss", "val_cer", "val_wer", "epoch_seconds", "train_img_s", "val_decode_s", "peak_mb"]
    return dict(zip(keys, cells))


def main() -> None:
    experiments = [
        ("baseline", [16, 32], 64, 0.0, 0.001),
        ("improved", [32, 64], 128, 0.1, 0.0005),
    ]
    results: list[dict] = []
    for name, channels, hidden, dropout, lr in experiments:
        config = _config_for(name, channels, hidden, dropout, lr)
        started = time.perf_counter()
        trained = train_line_ctc(config)
        duration = time.perf_counter() - started
        log_path = REPO_ROOT / str(config["training"]["line"]["log_path"])
        log_row = _last_log_row(log_path)
        results.append(
            {
                "name": name,
                "config": config,
                "trained": trained,
                "duration": duration,
                "log_row": log_row,
            }
        )
        print(f"{name}: val_cer={trained['best_cer']:.4f} duration={duration:.1f}s")

    best = min(results, key=lambda item: item["trained"]["best_cer"])
    config = best["config"]
    checkpoint = REPO_ROOT / "handwriting-recognition" / "models" / "saved" / str(
        config["training"]["line"]["checkpoint_name"]
    )
    started = time.perf_counter()
    final = evaluate(config, checkpoint)
    final_duration = time.perf_counter() - started
    print(f"selected: {best['name']} test_cer={final['cer']:.4f} test_wer={final['wer']:.4f}")

    exp_path = REPO_ROOT / "reports" / "ctc_experiments.md"
    lines = [
        "# CTC Experiment Record",
        "",
        "All runs use the declared HF IAM-line splits. The test split was used only once, "
        "after model selection by validation CER. Writer IDs are absent in this mirror, "
        "so writer-independent split integrity is NOT verified.",
        "",
        "| Experiment | Seed | Train/Val samples | Channels | Hidden | Dropout | LR | Params | Wall seconds | Val CER | Val WER | Val loss |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in results:
        cfg, row = item["config"], item["log_row"]
        line_cfg = cfg["training"]["line"]
        lines.append(
            f"| {item['name']} | {cfg['random']['seed']} | "
            f"{line_cfg['max_train_samples']}/{cfg['dataset']['hf_val_subset']} | "
            f"{cfg['model']['cnn_channels']} | {cfg['model']['lstm_hidden_size']} | "
            f"{cfg['model']['dropout']} | {line_cfg['learning_rate']} | "
            f"{item['trained']['parameter_count']} | {item['duration']:.1f} | "
            f"{item['trained']['best_cer']:.4f} | {row.get('val_wer', 'n/a')} | {row.get('val_loss', 'n/a')} |"
        )
    lines.extend(
        [
            "",
            "## Final held-out test result (selected model only)",
            "",
            f"- Selected: **{best['name']}** (lowest validation CER)",
            f"- Checkpoint: `{checkpoint.relative_to(REPO_ROOT).as_posix()}`",
            f"- Test samples: {final['samples']}",
            f"- CER: {final['cer']:.4f}",
            f"- WER: {final['wer']:.4f}",
            f"- Exact line match: {final['exact_match_rate']:.4f}",
            f"- Substitutions/deletions/insertions: {final['operations']}",
            f"- Evaluation wall seconds: {final_duration:.1f}",
            "- Report: `reports/ctc_final_evaluation.md`",
            "- Error figure: `reports/figures/ctc_error_examples.png`",
            "",
        ]
    )
    exp_path.write_text("\n".join(lines), encoding="utf-8")

    comparison = REPO_ROOT / "reports" / "ctc_model_comparison.md"
    comparison.write_text(
        "\n".join(
            [
                "# CTC Model Comparison and Selection",
                "",
                "Selection was made on validation CER only; the test split was not used for tuning.",
                "",
                "| Experiment | Validation CER | Selected |",
                "|---|---:|---|",
                *[f"| {item['name']} | {item['trained']['best_cer']:.4f} | {item is best} |" for item in results],
                "",
                f"**Selected model:** `{best['name']}` because it achieved the lowest validation CER "
                f"({best['trained']['best_cer']:.4f}). No improvement is claimed beyond that measured difference.",
                "",
                "## Limitations",
                "",
                "- The HF mirror has no writer IDs; writer-independent evaluation cannot be verified.",
                "- Experiments used a fixed 1,000-sample training subset for CPU feasibility.",
                "- No beam search was evaluated; only greedy decoding was used.",
                "- One epoch per configuration; this is a baseline comparison, not a converged model.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(f"records: reports/ctc_experiments.md, reports/ctc_model_comparison.md")


if __name__ == "__main__":
    main()
