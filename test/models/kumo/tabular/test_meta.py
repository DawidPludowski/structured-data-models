import pytest
import torch
from torch import Tensor, nn

from sdm.models.kumo.tabular.meta import (
    TARGET_CONDITIONED_VARIANTS,
    DatasetTokenDecoder,
    KumoMetaTabular,
)


@pytest.mark.parametrize(
    ("variant", "tokens_per_dataset"),
    [
        ("legacy", 1),
        ("single", 1),
        ("support", 1),
        ("two_query", 2),
        ("dual", 2),
        ("target", 1),
        ("target_dual", 2),
    ],
)
def test_dataset_token_decoder_shapes_and_gradients(
    variant: str, tokens_per_dataset: int
) -> None:
    decoder = DatasetTokenDecoder(16, 4, variant=variant)
    row_states = torch.randn(2, 3, 7, 16, requires_grad=True)
    row_lengths = torch.tensor([[7, 6, 5], [7, 6, 5]])
    support_lengths = torch.tensor([[4, 3, 2], [4, 3, 2]])
    target_context = (
        torch.randn(2, 16)
        if variant in TARGET_CONDITIONED_VARIANTS
        else None
    )

    tokens = decoder(
        row_states,
        row_lengths,
        support_lengths,
        target_context,
    )

    assert tokens.shape == (2, 3 * tokens_per_dataset, 16)
    assert torch.isfinite(tokens).all()
    tokens.square().mean().backward()
    assert row_states.grad is not None
    assert torch.isfinite(row_states.grad).all()


def test_decoder_ignores_padded_rows() -> None:
    decoder = DatasetTokenDecoder(16, 4, variant="dual")
    row_states = torch.randn(2, 3, 7, 16)
    row_lengths = torch.tensor([[7, 6, 5], [7, 6, 5]])
    support_lengths = torch.tensor([[4, 3, 2], [4, 3, 2]])
    changed = row_states.clone()
    for batch_index in range(2):
        for dataset_index in range(3):
            valid_rows = row_lengths[batch_index, dataset_index]
            changed[batch_index, dataset_index, valid_rows:] = 1e4

    original_tokens = decoder(row_states, row_lengths, support_lengths)
    changed_tokens = decoder(changed, row_lengths, support_lengths)
    torch.testing.assert_close(original_tokens, changed_tokens)


def test_target_conditioned_decoder_requires_target_context() -> None:
    decoder = DatasetTokenDecoder(16, 4, variant="target")
    with pytest.raises(AssertionError):
        decoder(
            torch.randn(2, 3, 7, 16),
            torch.full((2, 3), 7),
            torch.full((2, 3), 4),
        )


class _DummyRowEmbedding(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.projection = nn.Linear(1, channels)

    def forward(
        self,
        x: Tensor,
        y: Tensor,
        categorical_mask: Tensor,
        *,
        num_columns: Tensor | None = None,
        train_size: Tensor | None = None,
    ) -> Tensor:
        states = self.projection(x.mean(dim=-1, keepdim=True))
        if y.numel():
            states[:, : y.size(-1)] += y.unsqueeze(-1)
        return states


class _DummyICLBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList([nn.Identity(), nn.Identity()])
        self.head = nn.Sequential(
            nn.Linear(channels, channels), nn.Linear(channels, 3)
        )

    def forward(
        self,
        x: Tensor,
        y: Tensor,
        *,
        train_size: Tensor | None = None,
        return_hidden_states: bool = False,
        **kwargs: object,
    ) -> Tensor:
        if return_hidden_states:
            return x
        return self.head(x)


class _DummyBackbone(nn.Module):
    def __init__(self, channels: int = 16) -> None:
        super().__init__()
        self.row_embedding = _DummyRowEmbedding(channels)
        self.row_project = nn.Identity()
        self.icl_block = _DummyICLBlock(channels)


def test_target_context_and_auxiliary_encoding() -> None:
    model = KumoMetaTabular(
        backbone=_DummyBackbone(),
        num_heads=4,
        decoder_variant="target_dual",
    )
    x_target_support = torch.randn(2, 4, 3)
    y_target_support = torch.randn(2, 4)
    target_mask = torch.zeros(2, 3, dtype=torch.bool)
    target_context = model.encode_target_support(
        x_target_support, y_target_support, target_mask
    )

    x_aux = torch.randn(2, 3, 8, 3)
    y_aux_support = torch.randn(2, 3, 4)
    aux_mask = torch.zeros(2, 3, 3, dtype=torch.bool)
    memory = model.encode_auxiliary(
        x_aux,
        y_aux_support,
        aux_mask,
        row_lengths=torch.full((2, 3), 8),
        support_lengths=torch.full((2, 3), 4),
        target_context=target_context,
    )

    assert memory.shape == (2, 6, 16)
    assert torch.isfinite(memory).all()
    memory.square().mean().backward()
    assert model.target_context_pooler.query.grad is not None


def test_shared_adapter_modules_start_from_paired_initialization() -> None:
    backbone = _DummyBackbone()
    torch.manual_seed(1234)
    single = KumoMetaTabular(
        backbone=backbone, num_heads=4, decoder_variant="single"
    )
    torch.manual_seed(1234)
    target_dual = KumoMetaTabular(
        backbone=backbone, num_heads=4, decoder_variant="target_dual"
    )

    for key, value in single.auxiliary_attention.state_dict().items():
        torch.testing.assert_close(
            value, target_dual.auxiliary_attention.state_dict()[key]
        )
    for key, value in single.target_context_pooler.state_dict().items():
        torch.testing.assert_close(
            value, target_dual.target_context_pooler.state_dict()[key]
        )
