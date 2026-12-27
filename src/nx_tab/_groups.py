# Copyright 2026 Google LLC (TabFM cell projection).
# Portions adapted from NVIDIA's SDM CellEmbedding (Apache-2.0).
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Modified for NX-Tab: context-based groups, feature gather and group cache.
"""Build correlation-based cell groups on the in-context rows."""

import math
from typing import Literal, cast

import torch
import torch.nn.functional as F
from sdm._memory import chunk_memory_limit
from sdm.cache import Cache
from sdm.models.kumo.tabular.cell_embedding import CellEmbedding
from torch import Tensor


class DependentCellEmbedding(CellEmbedding):
    """Choose correlated partners per anchor feature and cache the groups."""

    max_rows = 8192

    @torch.no_grad()
    def _groups(self, x: Tensor, train_size: int) -> Tensor:
        columns = x.size(-1)
        partners = self.group_size - 1
        column_index = torch.arange(columns, device=x.device)
        own = column_index.unsqueeze(-1)
        with torch.autocast(device_type=x.device.type, enabled=False):
            step = max(1, math.ceil(train_size / self.max_rows))
            z = x[..., :train_size:step, :].float().nan_to_num(0.0, 0.0, 0.0)
            n = torch.tensor(float(max(z.size(-2), 1)), device=x.device)
            z = z - z.sum(-2, keepdim=True) / n
            std = (z.square().sum(-2, keepdim=True) / n).sqrt()
            z = torch.where(std > 1e-6, z / std.clamp(min=1e-6), 0.0).clamp(-5.0, 5.0)
            strength = (z.mT @ z).abs() / n
            strength = strength.masked_fill(own == own.mT, -1.0)
            if columns < partners:
                strength = F.pad(strength, (0, partners - columns), value=-1.0)
            value, index = strength.topk(partners, dim=-1)
            index = torch.where(value > 3.0 / n.sqrt(), index, own)
        return torch.cat([own.expand(*index.shape[:-1], 1), index], dim=-1)

    def forward(
        self,
        x: Tensor,
        categorical_mask: Tensor,
        *,
        train_size: int | None = None,
        cache: Cache | None = None,
        batch_size_limit: int | Literal["auto"] | None = None,
        out: Tensor | None = None,
    ) -> Tensor:
        missing = x.isnan()
        if cache is not None and cache.is_replaying:
            impute_mean = cast(Tensor, cache["cell_impute_mean"])
            groups = cast(Tensor, cache["cell_groups"])
            x = torch.where(missing, impute_mean, x)
        else:
            assert train_size is not None
            observed = x[..., :train_size, :]
            impute_mean = observed.nanmean(dim=-2, keepdim=True)
            impute_mean = impute_mean.masked_fill(impute_mean.isnan(), 0.0)
            x = torch.where(missing, impute_mean, x)
            groups = self._groups(x, train_size)
            if cache is not None and cache.is_recording:
                cache["cell_impute_mean"], cache["cell_groups"] = impute_mean, groups
        return self._embed(x, missing, categorical_mask, groups, batch_size_limit, out)

    def _embed(
        self,
        x: Tensor,
        missing: Tensor,
        categorical_mask: Tensor,
        groups: Tensor,
        batch_size_limit: int | Literal["auto"] | None,
        out: Tensor | None,
    ) -> Tensor:
        """Project the grouped features using SDM's cell embedding operations."""
        *batch, rows, columns = x.size()
        group_size = self.group_size
        index = groups.expand(*batch, columns, group_size).flatten(-2)
        row_index = index.unsqueeze(-2).expand(*batch, rows, -1)
        x = x.gather(-1, row_index).unflatten(-1, (columns, group_size))
        missing = missing.gather(-1, row_index).unflatten(-1, (columns, group_size))
        mask = categorical_mask.expand(*batch, columns).gather(-1, index)
        mask = mask.unflatten(-1, (columns, group_size)).unsqueeze(-3)

        freq = torch.where(
            mask.unsqueeze(-1),
            self.cat_freq.to(torch.float32),
            self.num_freq.to(torch.float32),
        )
        dtype = (
            torch.get_autocast_dtype(x.device.type)
            if torch.is_autocast_enabled(x.device.type) and not torch.is_grad_enabled()
            else self.num_lin.weight.dtype
        )
        ones = (1,) * mask.dim()
        weight = torch.where(
            mask[..., None, None],
            self.cat_lin.weight.to(dtype).view(*ones, *self.cat_lin.weight.size()),
            self.num_lin.weight.to(dtype).view(*ones, *self.num_lin.weight.size()),
        )
        bias = torch.where(
            mask[..., None],
            self.cat_lin.bias.view(*ones, -1),
            self.num_lin.bias.view(*ones, -1),
        )
        bias = bias.sum(dim=-2).to(dtype)

        if torch.is_grad_enabled():
            return self._forward(x, freq, weight, bias, missing=missing, out=out)
        if batch_size_limit == "auto":
            batch_size_limit = None
            if x.is_cuda:
                element = torch.empty((), dtype=dtype).element_size()
                per_cell = (
                    2 * group_size * self.num_frequencies * element
                    + 2 * self.channels * element
                )
                fixed = sum(t.numel() * t.element_size() for t in (freq, weight, bias))
                batch_size_limit = max(
                    (chunk_memory_limit(x.device) - fixed) // max(per_cell, 1), 1
                )
        if batch_size_limit is None:
            return self._forward(x, freq, weight, bias, missing=missing, out=out)
        if out is None:
            out = x.new_empty((*batch, rows, columns, self.channels), dtype=dtype)
        step = max(1, batch_size_limit // max(math.prod(batch) * columns, 1))
        for start in range(0, rows, step):
            section = slice(start, start + step)
            self._forward(
                x[..., section, :, :],
                freq,
                weight,
                bias,
                missing=missing[..., section, :, :],
                out=out[..., section, :, :],
            )
        return out
