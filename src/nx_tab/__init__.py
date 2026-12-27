"""Inference with NX-Tab."""

from ._model import load_model, load_network
from ._weights import checkpoint_path

__all__ = ["checkpoint_path", "load_model", "load_network"]
