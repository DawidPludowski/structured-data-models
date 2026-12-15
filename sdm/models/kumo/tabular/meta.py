# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hierarchical in-context learning extensions for Kumo Tabular."""

from __future__ import annotations

from typing import Literal

import torch
from torch import Tensor, nn

DecoderVariant = Literal[
    "legacy",
    "single",
    "support",
    "two_query",
    "dual",
    "target",
    "target_dual",
]

TARGET_CONDITIONED_VARIANTS = frozenset({"target", "target_dual"})


class SetAttentionPooler(nn.Module):
    """Pool a set of row representations into one token using attention."""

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
        row_states: Tensor,  # [B, R, D]
        padding_mask: Tensor | None = None,  # [B, R], True means masked
        query: Tensor | None = None,  # [B, D] or [B, 1, D]
    ) -> Tensor:  # [B, D]
        batch_size = row_states.size(0)
        if query is None:
            query = self.query.expand(batch_size, -1, -1)
        elif query.ndim == 2:
            query = query.unsqueeze(1)

        attended, _ = self.attention(
            query=query,
            key=row_states,
            value=row_states,
            key_padding_mask=padding_mask,
            need_weights=False,
        )
        token = self.norm1(query + attended)
        token = self.norm2(token + self.feed_forward(token))
        return token.squeeze(1)


class DatasetTokenDecoder(nn.Module):
    """Compress each auxiliary dataset into one or two learned memory tokens.

    All variants receive row representations produced by Kumo's ICL block.
    Auxiliary support labels are visible to that block; auxiliary query labels
    are not. The variants differ only in which row states are pooled and in
    whether the pooling query is learned or conditioned on target support.

    ``legacy`` reproduces the original setup: every auxiliary row is labelled
    and one learned query pools all rows. ``single`` pools all support and
    unlabelled-query row states into one token. ``support`` pools support rows
    only. ``two_query`` emits two independent learned tokens over all rows as
    a token-count control. ``dual`` emits separate support and query tokens.
    ``target`` uses a target-support summary as the pooling query over all rows.
    ``target_dual`` uses that summary to pool support and query rows
    separately.

    Args:
        channels: Width of the Kumo row representations.
        num_heads: Number of attention heads used by the pooling attention.
        variant: Decoder architecture to use.
        expansion: Hidden-layer expansion factor in each feed-forward block.
    """

    TOKEN_TYPES: dict[str, tuple[str, ...]] = {
        "legacy": ("all",),
        "single": ("all",),
        "support": ("support",),
        "two_query": ("global_1", "global_2"),
        "dual": ("support", "query"),
        "target": ("target_conditioned",),
        "target_dual": ("target_support", "target_query"),
    }

    def __init__(
        self,
        channels: int,
        num_heads: int,
        variant: DecoderVariant = "single",
        expansion: int = 4,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.variant = variant
        factory_kwargs = {"device": device, "dtype": dtype}
        self.all_pooler: SetAttentionPooler | None = None
        self.all_pooler_second: SetAttentionPooler | None = None
        self.support_pooler: SetAttentionPooler | None = None
        self.query_pooler: SetAttentionPooler | None = None
        self.target_pooler: SetAttentionPooler | None = None
        self.target_support_pooler: SetAttentionPooler | None = None
        self.target_query_pooler: SetAttentionPooler | None = None

        if variant in ("legacy", "single", "two_query"):
            self.all_pooler = SetAttentionPooler(
                channels, num_heads, expansion, **factory_kwargs
            )
            if variant == "two_query":
                self.all_pooler_second = SetAttentionPooler(
                    channels, num_heads, expansion, **factory_kwargs
                )
        elif variant == "support":
            self.support_pooler = SetAttentionPooler(
                channels, num_heads, expansion, **factory_kwargs
            )
        elif variant == "dual":
            self.support_pooler = SetAttentionPooler(
                channels, num_heads, expansion, **factory_kwargs
            )
            self.query_pooler = SetAttentionPooler(
                channels, num_heads, expansion, **factory_kwargs
            )
        elif variant == "target":
            self.target_pooler = SetAttentionPooler(
                channels, num_heads, expansion, **factory_kwargs
            )
            self.target_pooler.query.requires_grad_(False)
        elif variant == "target_dual":
            self.target_support_pooler = SetAttentionPooler(
                channels, num_heads, expansion, **factory_kwargs
            )
            self.target_query_pooler = SetAttentionPooler(
                channels, num_heads, expansion, **factory_kwargs
            )
            self.target_support_pooler.query.requires_grad_(False)
            self.target_query_pooler.query.requires_grad_(False)
            self.target_support_bias = nn.Parameter(
                torch.zeros(1, 1, channels, **factory_kwargs)
            )
            self.target_query_bias = nn.Parameter(
                torch.zeros(1, 1, channels, **factory_kwargs)
            )

    @property
    def token_type_names(self) -> tuple[str, ...]:
        return self.TOKEN_TYPES[self.variant]

    @property
    def requires_target_context(self) -> bool:
        return self.variant in TARGET_CONDITIONED_VARIANTS

    def forward(
        self,
        row_states: Tensor,  # [B, N, R, D]
        row_lengths: Tensor,  # [B, N], valid rows per dataset
        support_lengths: Tensor,  # [B, N], labelled rows per dataset
        target_context: Tensor | None = None,  # [B, D]
    ) -> Tensor:  # [B, N * tokens_per_dataset, D]
        batch_size, num_datasets, num_rows, channels = row_states.shape
        rows = row_states.reshape(
            batch_size * num_datasets,
            num_rows,
            channels,
        )
        row_indices = torch.arange(
            num_rows, device=row_states.device
        )[None, None]
        invalid = row_indices >= row_lengths[..., None]
        support_mask = invalid | (row_indices >= support_lengths[..., None])
        query_mask = invalid | (row_indices < support_lengths[..., None])
        all_mask = invalid

        def flatten_mask(mask: Tensor) -> Tensor:
            return mask.reshape(batch_size * num_datasets, num_rows)

        token_parts: list[Tensor]
        if self.variant == "legacy" or self.variant == "single":
            assert self.all_pooler is not None
            token_parts = [self.all_pooler(rows, flatten_mask(all_mask))]
        elif self.variant == "two_query":
            assert self.all_pooler is not None
            assert self.all_pooler_second is not None
            token_parts = [
                self.all_pooler(rows, flatten_mask(all_mask)),
                self.all_pooler_second(rows, flatten_mask(all_mask)),
            ]
        elif self.variant == "support":
            assert self.support_pooler is not None
            token_parts = [
                self.support_pooler(rows, flatten_mask(support_mask))
            ]
        elif self.variant == "dual":
            assert self.support_pooler is not None
            assert self.query_pooler is not None
            token_parts = [
                self.support_pooler(rows, flatten_mask(support_mask)),
                self.query_pooler(rows, flatten_mask(query_mask)),
            ]
        elif self.variant == "target":
            assert target_context is not None
            assert self.target_pooler is not None
            query = target_context[:, None, :].expand(
                -1, num_datasets, -1
            ).reshape(batch_size * num_datasets, channels)
            token_parts = [
                self.target_pooler(rows, flatten_mask(all_mask), query)
            ]
        elif self.variant == "target_dual":
            assert target_context is not None
            assert self.target_support_pooler is not None
            assert self.target_query_pooler is not None
            assert self.target_support_bias is not None
            assert self.target_query_bias is not None
            target_query = target_context[:, None, :].expand(
                -1, num_datasets, -1
            ).reshape(batch_size * num_datasets, channels)
            support_query = target_query + self.target_support_bias.reshape(
                1, -1
            )
            query_query = target_query + self.target_query_bias.reshape(1, -1)
            token_parts = [
                self.target_support_pooler(
                    rows, flatten_mask(support_mask), support_query
                ),
                self.target_query_pooler(
                    rows, flatten_mask(query_mask), query_query
                ),
            ]
        else:
            raise AssertionError(f"Unhandled decoder variant: {self.variant}")

        tokens = torch.stack(token_parts, dim=2)
        return tokens.reshape(
            batch_size,
            num_datasets * len(token_parts),
            channels,
        )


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

    Auxiliary datasets are represented as padded tensors. ``row_lengths``
    identifies valid rows, while ``support_lengths`` identifies how many of
    those rows have observed labels. Remaining valid rows are treated as
    unlabelled auxiliary queries by Kumo's ICL encoder.
    """

    def __init__(
        self,
        backbone: nn.Module,
        task: Literal["classification", "regression"] | None = None,
        num_heads: int = 8,
        freeze_backbone: bool = True,
        decoder_variant: DecoderVariant = "single",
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
        self.decoder_variant = decoder_variant
        # Initialize shared target-injection modules in the same order across
        # variants so paired sweeps start from identical cross-attention
        # weights.
        self.auxiliary_attention = nn.ModuleList(
            AuxiliaryCrossAttention(channels, num_heads, **factory_kwargs)
            for _ in range(num_layers)
        )
        self.target_context_pooler = SetAttentionPooler(
            channels, num_heads, **factory_kwargs
        )
        if decoder_variant not in TARGET_CONDITIONED_VARIANTS:
            self.target_context_pooler.requires_grad_(False)
        self.dataset_decoder = DatasetTokenDecoder(
            channels,
            num_heads,
            variant=decoder_variant,
            **factory_kwargs,
        )
        self.freeze_backbone = freeze_backbone
        if freeze_backbone:
            for parameter in self.backbone.parameters():
                parameter.requires_grad_(False)

    @property
    def requires_target_context(self) -> bool:
        return self.dataset_decoder.requires_target_context

    def encode_target_support(
        self,
        x_support: Tensor,  # [B, S, C]
        y_support: Tensor,  # [B, S]
        categorical_mask: Tensor,  # [B, C]
        *,
        num_columns: Tensor | None = None,  # [B]
    ) -> Tensor:  # [B, D]
        """Encode target support into a target-conditioned query vector."""
        support_lengths = torch.full(
            (x_support.size(0),),
            y_support.size(-1),
            dtype=torch.int32,
            device=x_support.device,
        )
        row_states = self.backbone.row_embedding(
            x=x_support,
            y=y_support,
            categorical_mask=categorical_mask,
            num_columns=num_columns,
            train_size=support_lengths,
        )
        row_states = self.backbone.row_project(row_states)
        row_states = self.backbone.icl_block(
            x=row_states,
            y=y_support,
            train_size=support_lengths,
            return_hidden_states=True,
        )
        return self.target_context_pooler(row_states)

    def encode_auxiliary(
        self,
        x_aux: Tensor,  # [B, N, R, C]
        y_aux: Tensor,  # [B, N, S_max], labelled support rows only
        categorical_mask_aux: Tensor,  # [B, N, C]
        *,
        row_lengths: Tensor | None = None,  # [B, N], valid total rows
        support_lengths: Tensor | None = None,  # [B, N], labelled rows
        num_columns: Tensor | None = None,  # [B, N]
        target_context: Tensor | None = None,  # [B, D] for target modes
    ) -> Tensor:  # [B, N * tokens_per_dataset, D]
        """Encode auxiliary datasets and return their dataset-level tokens."""
        batch_size, num_datasets, num_rows, num_features = x_aux.shape
        if row_lengths is None:
            row_lengths = torch.full(
                (batch_size, num_datasets),
                num_rows,
                dtype=torch.int32,
                device=x_aux.device,
            )
        if support_lengths is None:
            support_lengths = row_lengths

        flat_x = x_aux.reshape(
            batch_size * num_datasets,
            num_rows,
            num_features,
        )
        flat_y = y_aux.reshape(batch_size * num_datasets, -1)
        flat_categorical_mask = categorical_mask_aux.reshape(
            batch_size * num_datasets,
            num_features,
        )
        flat_row_lengths = row_lengths.reshape(-1).to(torch.int32)
        flat_support_lengths = support_lengths.reshape(-1).to(torch.int32)
        flat_num_columns = (
            None if num_columns is None else num_columns.reshape(-1)
        )

        row_states = self.backbone.row_embedding(
            x=flat_x,
            y=flat_y,
            categorical_mask=flat_categorical_mask,
            num_columns=flat_num_columns,
            train_size=flat_support_lengths,
        )
        row_states = self.backbone.row_project(row_states)
        row_states = self.backbone.icl_block(
            x=row_states,
            y=flat_y,
            train_size=flat_support_lengths,
            return_hidden_states=True,
        )
        row_states = row_states.reshape(
            batch_size,
            num_datasets,
            num_rows,
            -1,
        )
        return self.dataset_decoder(
            row_states,
            row_lengths.to(torch.long),
            support_lengths.to(torch.long),
            target_context,
        )

    def forward(
        self,
        x: Tensor,
        y: Tensor,
        categorical_mask: Tensor,
        auxiliary_memory: Tensor,
        *,
        auxiliary_mask: Tensor | None = None,
        num_columns: Tensor | None = None,
        train_size: Tensor | None = None,
    ) -> Tensor:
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
