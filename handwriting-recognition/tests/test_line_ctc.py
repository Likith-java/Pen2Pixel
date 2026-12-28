"""CTC pipeline tests using synthetic IAM-format data, not real IAM."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch.nn import CTCLoss

from config import load_config
from dataset.iam_dataset import IamLineDataset, load_iam_samples
from models.vocab import CTCVocabulary
from training.ctc_collate import InfeasibleAlignmentError, cnn_output_length, collate_ctc
from dataset.iam_dataset import IamLineDataset
from training.line_ctc import build_model, load_line_checkpoint, train_line_ctc
from tests.ctc_fixture import make_iam_fixture

TRANSCRIPTS = ["HELLO", "WORLD"]


def _config(tmp_path, epochs: int = 1):
    return load_config(
        overrides={
            "dataset": {"line_source": "official"},
            "paths": {"iam_dir": str(tmp_path), "model_dir": str(tmp_path / "models")},
            "model": {"cnn_channels": [8, 16], "lstm_hidden_size": 16, "dropout": 0.0},
            "training": {
                "line": {
                    "batch_size": 2,
                    "epochs": epochs,
                    "max_train_samples": 2,
                    "log_path": str(tmp_path / "training_log.md"),
                    "checkpoint_name": "line_ctc.pt",
                    "early_stopping_patience": 0,
                }
            },
        }
    )


def test_vocab_maps_unknown_and_blank() -> None:
    vocab = CTCVocabulary.from_config(load_config())
    indices, unknown_count = vocab.encode("A Bé")
    assert unknown_count == 1
    assert indices[0] == vocab.char_to_index["A"]
    assert indices[1] == vocab.char_to_index[" "]
    assert indices[3] == vocab.unknown_index
    assert vocab.blank_index == len(vocab.chars)
    assert vocab.decode([0, vocab.blank_index, 0]) == "AA"


def test_collate_and_ctc_loss(tmp_path) -> None:
    make_iam_fixture(tmp_path, TRANSCRIPTS)
    config = _config(tmp_path)
    vocab = CTCVocabulary.from_config(config)
    samples, issues = load_iam_samples(config, "train")
    assert not issues and len(samples) == 2
    items = [IamLineDataset(samples)[index] for index in range(2)]
    batch = collate_ctc(items, config, vocab)

    assert batch.images.shape[0] == 2
    assert batch.images.shape[1] == 1
    assert batch.input_lengths.tolist() == [batch.images.shape[3]] * 2
    assert int(batch.targets.numel()) == int(batch.target_lengths.sum())
    assert torch.all(batch.targets != vocab.blank_index)

    model = build_model(config, vocab).eval()
    log_probs, output_lengths = model(batch.images, batch.input_lengths)
    assert output_lengths.tolist() == [cnn_output_length(batch.images.shape[3])] * 2
    criterion = CTCLoss(blank=vocab.blank_index, zero_infinity=False)
    loss = criterion(
        log_probs.transpose(0, 1).contiguous(),
        batch.targets,
        output_lengths,
        batch.target_lengths,
    )
    assert torch.isfinite(loss)


def test_infeasible_alignment_is_reported(tmp_path) -> None:
    config = _config(tmp_path)
    vocab = CTCVocabulary.from_config(config)
    short_image = torch.from_numpy(np.full((32, 12), 255, dtype=np.uint8))
    items = [{"image": short_image, "transcription": "ABCDEFGHIJ", "line_id": "short"}]
    with pytest.raises(InfeasibleAlignmentError, match="CTC target longer"):
        collate_ctc(items, config, vocab)


def test_training_checkpoint_resume_and_predictions(tmp_path) -> None:
    make_iam_fixture(tmp_path, TRANSCRIPTS)
    config = _config(tmp_path, epochs=1)
    first = train_line_ctc(config)
    payload = load_line_checkpoint(first["best_checkpoint"])
    assert payload["epoch"] == 1
    assert payload["vocab"]["blank_index"] == len(CTCVocabulary.from_config(config).chars)
    assert first["final_val_predictions"]

    second_config = _config(tmp_path, epochs=2)
    second = train_line_ctc(second_config, resume_path=first["last_checkpoint"])
    resumed = load_line_checkpoint(second["last_checkpoint"])
    assert resumed["epoch"] == 2
    assert second["final_val_predictions"]


def test_augmentation_is_training_only_in_collate(tmp_path) -> None:
    make_iam_fixture(tmp_path, ["HELLO"])
    config = _config(tmp_path)
    config["augmentation"]["enabled"] = True
    config["augmentation"]["noise_std"] = 60.0
    config["augmentation"]["probabilities"] = {
        "rotation": 0.0,
        "translation": 0.0,
        "scale": 0.0,
        "brightness": 0.0,
        "contrast": 0.0,
        "noise": 1.0,
    }
    vocab = CTCVocabulary.from_config(config)
    samples, issues = load_iam_samples(config, "train")
    assert not issues
    item = IamLineDataset(samples)[0]
    plain = collate_ctc([item], config, vocab, augment=False)
    augmented = collate_ctc([item], config, vocab, augment=True)
    assert plain.images.shape == augmented.images.shape
    assert not torch.equal(plain.images, augmented.images)
