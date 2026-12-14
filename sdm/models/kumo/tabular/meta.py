# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hierarchical in-context learning extensions for Kumo Tabular."""

from __future__ import annotations

from typing import Literal

import torch
from torch import Tensor, nn


class DatasetTokenDecoder(nn.Module):
    """Compress each auxiliary dataset into one learned-query token.

    Args:
        channels: Width of the Kumo row representations.
        num_heads: Number of attention heads used by the pooling attention.
        expansion: Hidden-layer expansion factor in the feed-forward block.

    Input row representations have shape ``[B, N, R, D]``. The output has
    shape ``[B, N, D]``; the dataset dimension is deliberately retained.
    """

    def __init__(
        self,
        channels: int,
        num_heads: int,
        expansion: int = 4,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        factory_kwargs = {"device": device, "dtype": dtype}
        query = torch.empty(1, 1, channels, **factory_kwargs)
        self.query = nn.Parameter(query)
        nn.init.normal_(self.query, std=0.02)
        self.attention = nn.MultiheadAttention(
            embed_dim=channels,
            num_heads=num_heads,
            batch_first=True,
            **factory_kwargs,
        )
        self.norm1 = nn.LayerNorm(channels, **factory_kwargs)
        self.feed_forward = nn.Sequential(
            nn.Linear(channels, expansion * channels, **factory_kwargs),
            nn.GELU(),
            nn.Linear(expansion * channels, channels, **factory_kwargs),
        )
        self.norm2 = nn.LayerNorm(channels, **factory_kwargs)

    def forward(
        self,
        row_states: Tensor,  # [B, N, R, D]
        row_padding_mask: Tensor | None = None,  # [B, N, R]
    ) -> Tensor:  # [B, N, D]
        """Return one attention-pooled token per dataset."""
        batch_size, num_datasets, num_rows, channels = row_states.shape
        rows = row_states.reshape(
            batch_size * num_datasets,
            num_rows,
            channels,
        )
        query = self.query.expand(batch_size * num_datasets, -1, -1)
        padding_mask = (
            None
            if row_padding_mask is None
            else row_padding_mask.reshape(
                batch_size * num_datasets,
                num_rows,
            )
        )
        attended, _ = self.attention(
            query=query,
            key=rows,
            value=rows,
            key_padding_mask=padding_mask,
            need_weights=False,
        )
        token = self.norm1(query + attended)
        token = self.norm2(token + self.feed_forward(token))
        return token.squeeze(-2).reshape(batch_size, num_datasets, channels)


class AuxiliaryCrossAttention(nn.Module):
    """Inject auxiliary dataset tokens into target row representations."""

    def __init__(
        self,
        channels: int,
        num_heads: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        factory_kwargs = {"device": device, "dtype": dtype}
        self.query_norm = nn.LayerNorm(channels, **factory_kwargs)
        self.memory_norm = nn.LayerNorm(channels, **factory_kwargs)
        self.attention = nn.MultiheadAttention(
            embed_dim=channels,
            num_heads=num_heads,
            batch_first=True,
            **factory_kwargs,
        )
        # Zero initialization makes the initial model exactly match Kumo.
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(
        self,
        target_states: Tensor,  # [B, R, D]
        auxiliary_memory: Tensor,  # [B, N, D]
        auxiliary_mask: Tensor | None = None,  # [B, N], True means masked
    ) -> Tensor:  # [B, R, D]
        """Attend from target rows to the auxiliary dataset tokens."""
        query = self.query_norm(target_states)
        memory = self.memory_norm(auxiliary_memory)
        attended, _ = self.attention(
            query=query,
            key=memory,
            value=memory,
            key_padding_mask=auxiliary_mask,
            need_weights=False,
        )
        return target_states + self.gate.tanh() * attended


class KumoMetaTabular(nn.Module):
    """Kumo augmented with a learned memory of related auxiliary datasets.

    ``backbone`` may be a :class:`KumoTabular` wrapper or its task-specific
    tensor model (for example ``model.models["regression"]``). The wrapped
    backbone is shared, not copied. The public tensor-level API intentionally
    avoids changing Kumo's existing preprocessing, estimator, or KV-cache
    interfaces during this first research iteration.

    Target inputs follow Kumo's tensor API: ``x`` is ``[B, R, C]``, ``y`` is
    ``[B, R_train]``, and ``categorical_mask`` is ``[B, C]``. Auxiliary inputs
    are ``x_aux=[B, N, R_aux, C_aux]``, ``y_aux=[B, N, R_aux]``, and
    ``categorical_mask_aux=[B, N, C_aux]``. Auxiliary datasets in a batch are
    padded to common row and column dimensions; ``row_lengths`` and
    ``num_columns`` carry their valid lengths.

    Args:
        backbone: A pretrained or randomly initialized Kumo Tabular model.
        task: Task key when ``backbone`` is a multi-task ``KumoTabular``.
            Omit it for a task-specific backbone or a single-task wrapper.
        num_heads: Number of heads in the new attention modules.
        freeze_backbone: Whether to freeze all original Kumo parameters.
    """

    def __init__(
        self,
        backbone: nn.Module,
        task: Literal["classification", "regression"] | None = None,
        num_heads: int = 8,
        freeze_backbone: bool = True,
    ) -> None:
        super().__init__()
        task_models = getattr(backbone, "models", None)
        if task_models is not None:
            if task is None:
                if len(task_models) != 1:
                    raise ValueError(
                        "Specify task when the KumoTabular wrapper has "
                        "multiple task models"
                    )
                task = next(iter(task_models.keys()))
            self.backbone = task_models[task]
        else:
            if task is not None:
                raise ValueError(
                    "task is only used when backbone is a KumoTabular wrapper"
                )
            self.backbone = backbone

        reference = next(self.backbone.parameters())
        factory_kwargs = {
            "device": reference.device,
            "dtype": reference.dtype,
        }
        channels = self.backbone.icl_block.head[0].in_features
        num_layers = len(self.backbone.icl_block.layers)
        self.dataset_decoder = DatasetTokenDecoder(
            channels, num_heads, **factory_kwargs
        )
        self.auxiliary_attention = nn.ModuleList(
            AuxiliaryCrossAttention(channels, num_heads, **factory_kwargs)
            for _ in range(num_layers)
        )
        self.freeze_backbone = freeze_backbone
        if freeze_backbone:
            for parameter in self.backbone.parameters():
                parameter.requires_grad_(False)

    def encode_auxiliary(
        self,
        x_aux: Tensor,  # [B, N, R, C]
        y_aux: Tensor,  # [B, N, R], all auxiliary targets observed
        categorical_mask_aux: Tensor,  # [B, N, C]
        *,
        row_lengths: Tensor | None = None,  # [B, N]
        num_columns: Tensor | None = None,  # [B, N]
    ) -> Tensor:  # [B, N, D]
        """Encode each fully labeled auxiliary dataset into one token."""
        batch_size, num_datasets, num_rows, num_features = x_aux.shape
        flat_x = x_aux.reshape(
            batch_size * num_datasets,
            num_rows,
            num_features,
        )
        flat_y = y_aux.reshape(batch_size * num_datasets, num_rows)
        flat_categorical_mask = categorical_mask_aux.reshape(
            batch_size * num_datasets,
            num_features,
        )
        has_row_padding = row_lengths is not None
        if row_lengths is None:
            row_lengths = torch.full(
                (batch_size, num_datasets),
                num_rows,
                dtype=torch.int32,
                device=x_aux.device,
            )
        flat_row_lengths = row_lengths.reshape(-1).to(torch.int32)
        flat_num_columns = (
            None if num_columns is None else num_columns.reshape(-1)
        )

        row_states = self.backbone.row_embedding(
            x=flat_x,
            y=flat_y,
            categorical_mask=flat_categorical_mask,
            num_columns=flat_num_columns,
            train_size=flat_row_lengths,
        )
        row_states = self.backbone.row_project(row_states)
        row_states = self.backbone.icl_block(
            x=row_states,
            y=flat_y,
            train_size=flat_row_lengths,
            return_hidden_states=True,
        )
        row_states = row_states.reshape(
            batch_size,
            num_datasets,
            num_rows,
            -1,
        )
        row_padding_mask = None
        if has_row_padding:
            row_indices = torch.arange(num_rows, device=x_aux.device)
            row_padding_mask = row_indices >= row_lengths[..., None]
        return self.dataset_decoder(row_states, row_padding_mask)

    def forward(
        self,
        x: Tensor,  # [B, R, C]
        y: Tensor,  # [B, R_train]
        categorical_mask: Tensor,  # [B, C]
        auxiliary_memory: Tensor,  # [B, N, D]
        *,
        auxiliary_mask: Tensor | None = None,  # [B, N]
        num_columns: Tensor | None = None,  # [B]
        train_size: Tensor | None = None,  # [B]
    ) -> Tensor:  # [B, R or R_test, output_channels]
        """Predict target queries conditioned on auxiliary dataset tokens."""
        row_states = self.backbone.row_embedding(
            x=x,
            y=y,
            categorical_mask=categorical_mask,
            num_columns=num_columns,
            train_size=train_size,
        )
        row_states = self.backbone.row_project(row_states)
        return self.backbone.icl_block(
            x=row_states,
            y=y,
            train_size=train_size,
            auxiliary_memory=auxiliary_memory,
            auxiliary_attention=self.auxiliary_attention,
            auxiliary_mask=auxiliary_mask,
        )
