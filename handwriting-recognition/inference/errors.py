"""Typed inference errors."""


class InferenceError(Exception):
    """Base class for inference failures."""


class ImageValidationError(InferenceError):
    """Input image is missing, malformed, unsupported or too small."""


class CheckpointError(InferenceError):
    """Checkpoint is missing, corrupt or incompatible."""


class VocabularyMismatchError(CheckpointError):
    """Checkpoint vocabulary does not match the expected configuration."""
