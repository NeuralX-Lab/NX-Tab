"""Build NX-Tab with NVIDIA SDM's Medium backbone and estimator."""

from os import PathLike

import torch
from sdm.models import KumoTabular
from torch import nn

from ._groups import DependentCellEmbedding
from ._weights import _open_checkpoint


def load_network(
    task: str,
    *,
    device: str | torch.device = "cpu",
    weights_dir: str | PathLike[str] | None = None,
) -> nn.Module:
    """Load the NX-Tab backbone in eval mode for classification or regression."""
    return load_model(task, device=device, weights_dir=weights_dir).models[task]


def load_model(
    task: str,
    *,
    device: str | torch.device = "cpu",
    weights_dir: str | PathLike[str] | None = None,
) -> KumoTabular:
    """Load an SDM estimator with the NX-Tab backbone for the given task."""
    with _open_checkpoint(task, weights_dir) as checkpoint:
        estimator = KumoTabular(
            task=task, size="medium", pretrained=False, device="meta"
        )
        network = estimator.models[task]
        row = network.row_embedding
        cell = row.cell_embedding
        row.cell_embedding = DependentCellEmbedding(
            channels=cell.channels,
            group_size=cell.group_size,
            num_frequencies=cell.num_frequencies,
            device="meta",
        )
        # Keep Q/K normalization and remove column-position RoPE.
        for block in row.row_blocks:
            attn = block.attn
            attn.query_transform = nn.Sequential(attn.query_transform[-1])
            attn.key_transform = nn.Sequential(attn.key_transform[-1])

        state = torch.load(checkpoint, map_location=device, weights_only=True)
        network.load_state_dict(state, strict=True, assign=True)
    return estimator.eval()
