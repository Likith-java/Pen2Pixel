"""Character vocabulary and CTC index mapping for line recognition."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class CTCVocabulary:
    """Immutable vocabulary shared by training, validation and inference."""

    chars: tuple[str, ...]
    char_to_index: dict[str, int]
    index_to_char: dict[int, str]
    blank_index: int
    blank_token: str
    unknown_index: int
    unknown_token: str

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "CTCVocabulary":
        model_cfg = config["model"]
        chars = tuple(str(char) for char in model_cfg["vocab"])
        char_to_index = {char: index for index, char in enumerate(chars)}
        return cls(
            chars=chars,
            char_to_index=char_to_index,
            index_to_char={index: char for char, index in char_to_index.items()},
            blank_index=len(chars),
            blank_token=str(model_cfg["blank_token"]),
            unknown_index=char_to_index[str(model_cfg["unknown_token"])],
            unknown_token=str(model_cfg["unknown_token"]),
        )

    @property
    def size(self) -> int:
        """Number of model classes including the CTC blank."""
        return len(self.chars) + 1

    def normalize(self, text: str) -> str:
        """Uppercase text; spaces and configured punctuation are kept."""
        return str(text).upper()

    def encode(self, text: str) -> tuple[list[int], int]:
        """Encode a transcription, returning indices and unknown-character count."""
        normalized = self.normalize(text)
        indices: list[int] = []
        unknown_count = 0
        for char in normalized:
            index = self.char_to_index.get(char)
            if index is None:
                unknown_count += 1
                index = self.unknown_index
            indices.append(index)
        return indices, unknown_count

    def decode(self, indices: list[int] | tuple[int, ...]) -> str:
        """Decode indices, dropping the blank token."""
        characters: list[str] = []
        for index in indices:
            if int(index) == self.blank_index:
                continue
            if int(index) not in self.index_to_char:
                raise ValueError(f"index {index} outside vocabulary")
            characters.append(self.index_to_char[int(index)])
        return "".join(characters)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the vocabulary for a checkpoint."""
        return {
            "chars": list(self.chars),
            "blank_index": self.blank_index,
            "blank_token": self.blank_token,
            "unknown_index": self.unknown_index,
            "unknown_token": self.unknown_token,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CTCVocabulary":
        chars = tuple(str(char) for char in payload["chars"])
        mapping = {char: index for index, char in enumerate(chars)}
        return cls(
            chars=chars,
            char_to_index=mapping,
            index_to_char={index: char for char, index in mapping.items()},
            blank_index=int(payload["blank_index"]),
            blank_token=str(payload["blank_token"]),
            unknown_index=int(payload["unknown_index"]),
            unknown_token=str(payload["unknown_token"]),
        )
