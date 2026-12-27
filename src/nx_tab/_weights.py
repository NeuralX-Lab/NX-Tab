"""Locate and verify the released NX-Tab checkpoints."""

import hashlib
import os
from pathlib import Path
from typing import BinaryIO

from huggingface_hub import hf_hub_download

HF_REPO_ID = "NeuralX-Lab/NX-Tab"
HF_REVISION = "93fe28f9635b14776217556023201ec9a2ad9603"

_CHECKPOINTS = {
    "classification": (
        "classifier.pt",
        "bfe49600229202caf0c735eb2aef08e0d5956388c166887ba2e125a6c1ae6663",
    ),
    "regression": (
        "regressor.pt",
        "4cbf4e03f0fbdd76ec5f8ebb1a874d4b68a52548be7143a8dd6d690ccc17f5d6",
    ),
}


class _ChecksumMismatch(ValueError):
    pass


def _open_verified(path: Path, expected: str) -> BinaryIO:
    file = path.open("rb")
    try:
        actual = hashlib.file_digest(file, "sha256").hexdigest()
        if actual != expected:
            raise _ChecksumMismatch(
                f"SHA256 mismatch for {path}: expected {expected}, got {actual}"
            )
        file.seek(0)
    except BaseException:
        file.close()
        raise
    return file


def _open_checkpoint(task: str, weights_dir: str | os.PathLike[str] | None) -> BinaryIO:
    if not isinstance(task, str) or task not in _CHECKPOINTS:
        raise ValueError("task must be 'classification' or 'regression'")
    filename, expected = _CHECKPOINTS[task]

    if weights_dir is None:
        weights_dir = os.environ.get("NX_TAB_WEIGHTS") or None
    if weights_dir is not None:
        return _open_verified(Path(weights_dir).expanduser() / filename, expected)

    path = Path(
        hf_hub_download(
            repo_id=HF_REPO_ID,
            filename=filename,
            revision=HF_REVISION,
        )
    )
    return _open_verified(path, expected)


def checkpoint_path(
    task: str, *, weights_dir: str | os.PathLike[str] | None = None
) -> Path:
    """Return a SHA256-verified checkpoint path, downloading from Hugging Face Hub if needed.

    An explicit directory takes precedence over NX_TAB_WEIGHTS. If either
    supplies a directory, the released checkpoint must already exist there.
    """
    with _open_checkpoint(task, weights_dir) as file:
        return Path(file.name)
