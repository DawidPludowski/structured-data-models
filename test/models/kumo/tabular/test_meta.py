import pytest
import torch
from torch import Tensor, nn

from examples.tabular.kumo_meta_icl.run_synthetic import (
    apply_shared_task_latents,
    render_labels,
    sample_episode_latents,
    sample_feature_counts,
    sample_label_parameters,
)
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



def test_synthetic_generator_samples_noise_and_interaction_traits() -> None:
    generator = torch.Generator(device="cpu").manual_seed(17)
    batch_size, num_datasets, rows, max_features = 3, 2, 11, 5
    x = torch.randn(batch_size, num_datasets, rows, max_features)
    num_columns = torch.tensor([[1, 2], [3, 4], [5, 1]])
    noise_std = torch.tensor([[0.0, 0.01], [0.05, 0.1], [0.01, 0.05]])

    parameters = sample_label_parameters(
        x,
        generator,
        noise_std,
        interaction_probability=1.0,
        num_columns=num_columns,
    )
    family_ids = torch.tensor([0, 1, 2])
    y = render_labels(x, family_ids, parameters)

    assert y.shape == (batch_size, num_datasets, rows)
    assert torch.isfinite(y).all()
    torch.testing.assert_close(parameters["noise_std"], noise_std)
    assert torch.equal(
        parameters["interaction_enabled"],
        num_columns >= 2,
    )
    assert torch.equal(
        parameters["interaction_mask"].sum(dim=-1),
        parameters["interaction_feature_count"],
    )
    assert (parameters["interaction_feature_count"] <= num_columns).all()


def test_synthetic_generator_can_disable_interactions() -> None:
    generator = torch.Generator(device="cpu").manual_seed(23)
    x = torch.randn(2, 3, 7, 4)
    num_columns = torch.tensor([[1, 2, 4], [3, 4, 2]])
    parameters = sample_label_parameters(
        x,
        generator,
        0.01,
        interaction_probability=0.0,
        num_columns=num_columns,
    )
    assert not parameters["interaction_enabled"].any()
    assert not parameters["interaction_mask"].any()
    y = render_labels(x, torch.tensor([0, 1]), parameters)
    assert torch.isfinite(y).all()


def test_sample_feature_counts_respects_requested_range() -> None:
    generator = torch.Generator(device="cpu").manual_seed(29)
    counts = sample_feature_counts(8, 6, 1, 7, torch.device("cpu"), generator)
    assert counts.shape == (8, 6)
    assert counts.min() >= 1
    assert counts.max() <= 7



def test_hierarchical_coefficients_follow_requested_correlation() -> None:
    generator = torch.Generator(device="cpu").manual_seed(41)
    x = torch.randn(4, 3, 9, 2)
    private = sample_label_parameters(
        x,
        generator,
        0.0,
        interaction_probability=0.0,
    )
    shared = sample_episode_latents(4, 2, torch.device("cpu"), generator)

    independent = apply_shared_task_latents(
        private, shared, torch.zeros(4, 3)
    )
    torch.testing.assert_close(
        independent["coefficients"], independent["private_coefficients"]
    )

    fully_shared = apply_shared_task_latents(
        private, shared, torch.ones(4, 3)
    )
    expected_shared = shared["coefficients"].expand(4, 3, 2)
    torch.testing.assert_close(fully_shared["coefficients"], expected_shared)
    torch.testing.assert_close(
        fully_shared["intercept_noise"],
        shared["intercept_noise"].expand(4, 3, 1),
    )

    rho = torch.full((4, 3), 0.5)
    partially_shared = apply_shared_task_latents(private, shared, rho)
    expected = (
        rho.sqrt()[..., None] * shared["coefficients"].expand(4, 3, 2)
        + (1.0 - rho).sqrt()[..., None] * private["private_coefficients"]
    )
    torch.testing.assert_close(partially_shared["coefficients"], expected)


def test_hierarchical_task_parameters_reject_invalid_rho() -> None:
    generator = torch.Generator(device="cpu").manual_seed(43)
    x = torch.randn(2, 2, 5, 1)
    private = sample_label_parameters(x, generator, 0.0)
    shared = sample_episode_latents(2, 1, torch.device("cpu"), generator)

    with pytest.raises(ValueError, match=r"lie in \[0, 1\]"):
        apply_shared_task_latents(private, shared, 1.1)
