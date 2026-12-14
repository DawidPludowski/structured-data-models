# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch

from sdm.models.kumo.tabular.meta import KumoMetaTabular
from sdm.models.kumo.tabular.model import _KumoTabular


def _backbone() -> _KumoTabular:
    return _KumoTabular(
        num_classes=0,
        num_quantiles=5,
        cell_channels=8,
        num_embedding_layers=1,
        num_embedding_heads=2,
        num_inducing_points=4,
        group_size=2,
        num_frequencies=4,
        num_readout_tokens=2,
        icl_channels=16,
        num_icl_layers=2,
        num_icl_heads=4,
    )


def test_zero_gates_preserve_backbone_predictions() -> None:
    backbone = _backbone().eval()
    model = KumoMetaTabular(
        backbone,
        num_heads=4,
        freeze_backbone=True,
    ).eval()
    x = torch.randn(2, 7, 4)
    y = torch.randn(2, 3)
    categorical_mask = torch.zeros(2, 4, dtype=torch.bool)
    auxiliary_memory = torch.randn(2, 3, 16)

    expected = backbone(x=x, y=y, categorical_mask=categorical_mask)
    actual = model(
        x=x,
        y=y,
        categorical_mask=categorical_mask,
        auxiliary_memory=auxiliary_memory,
    )

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_encode_auxiliary_keeps_one_token_per_dataset() -> None:
    model = KumoMetaTabular(
        _backbone(),
        num_heads=4,
        freeze_backbone=True,
    )
    x_aux = torch.randn(2, 3, 7, 4)
    y_aux = torch.randn(2, 3, 7)
    categorical_mask_aux = torch.zeros(2, 3, 4, dtype=torch.bool)
    row_lengths = torch.tensor([[7, 5, 6], [4, 7, 5]])

    memory = model.encode_auxiliary(
        x_aux=x_aux,
        y_aux=y_aux,
        categorical_mask_aux=categorical_mask_aux,
        row_lengths=row_lengths,
    )

    assert memory.shape == (2, 3, 16)
    assert memory.isfinite().all()


def test_gradients_reach_new_modules_but_not_frozen_backbone() -> None:
    backbone = _backbone()
    model = KumoMetaTabular(
        backbone,
        num_heads=4,
        freeze_backbone=True,
    )
    x_aux = torch.randn(2, 2, 6, 4)
    y_aux = torch.randn(2, 2, 6)
    categorical_mask_aux = torch.zeros(2, 2, 4, dtype=torch.bool)
    memory = model.encode_auxiliary(
        x_aux=x_aux,
        y_aux=y_aux,
        categorical_mask_aux=categorical_mask_aux,
    )

    # Nonzero gates allow gradients to reach cross-attention parameters.
    with torch.no_grad():
        for layer in model.auxiliary_attention:
            layer.gate.fill_(0.2)

    x_target = torch.randn(2, 7, 4)
    y_target = torch.randn(2, 3)
    target_mask = torch.zeros(2, 4, dtype=torch.bool)
    prediction = model(
        x=x_target,
        y=y_target,
        categorical_mask=target_mask,
        auxiliary_memory=memory,
    )
    prediction.square().mean().backward()

    assert model.dataset_decoder.query.grad is not None
    assert (
        model.auxiliary_attention[0].attention.in_proj_weight.grad is not None
    )
    assert all(parameter.grad is None for parameter in backbone.parameters())
    assert all(
        not parameter.requires_grad for parameter in backbone.parameters()
    )
