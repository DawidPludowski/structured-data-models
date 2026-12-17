# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Train and evaluate KumoMetaTabular on paired synthetic task-family episodes."""

from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from sdm import Task
from sdm.models.kumo.tabular.meta import KumoMetaTabular
from sdm.models.kumo.tabular.model import KumoTabular

FAMILY_NAMES = {
    0: "fourier",
    1: "linear",
    2: "tanh",
    3: "polynomial",
    4: "shifted_exponential",
}
TRAIN_FAMILIES = (0, 1, 2)
HELD_OUT_FAMILIES = (3, 4)
SHIFTED_FAMILY = 4
SHIFTED_OFFSET = 2.5
FLOW_NAMES = ("matched", "unrelated", "mixed", "shuffled")
METRIC_NAMES = (
    "zero",
    "support_mean",
    "baseline",
    *FLOW_NAMES,
)
QUANTILE_LEVELS = torch.arange(1, 1000, dtype=torch.float32) / 1000
QUANTILE_INDEX = {"q10": 99, "q50": 499, "q90": 899}
DISTANCE_BANDS = (("near", 0.0, 0.25), ("mid", 0.25, 0.75), ("far", 0.75, float("inf")))


def sample_inputs(
    batch_size: int,
    num_datasets: int,
    num_rows: int,
    num_features: int,
    low: float,
    high: float,
    device: torch.device,
    generator: torch.Generator,
    num_columns: Tensor | None = None,
) -> Tensor:
    """Sample padded inputs with shape ``[B, N, R, D_max]``."""
    x = low + (high - low) * torch.rand(
        batch_size,
        num_datasets,
        num_rows,
        num_features,
        device=device,
        generator=generator,
    )
    if num_columns is not None:
        feature_mask = (
            torch.arange(num_features, device=device)[None, None, None, :]
            < num_columns[:, :, None, None]
        )
        x = x.masked_fill(~feature_mask, 0.0)
    return x


def family_basis(x: Tensor, family_ids: Tensor) -> Tensor:
    """Apply a scalar basis per dataset; the new family has asymmetric curvature."""
    if family_ids.ndim == 1:
        family_ids = family_ids[:, None]
    ids = family_ids[..., None, None]
    fourier = torch.sin(torch.pi * x) / torch.pi
    linear = x
    tanh = torch.tanh(2.0 * x) / 2.0
    polynomial = x - 0.35 * x.pow(3)
    shifted_exponential = torch.exp(x) - 1.0
    return torch.where(
        ids == 0,
        fourier,
        torch.where(
            ids == 1,
            linear,
            torch.where(
                ids == 2,
                tanh,
                torch.where(ids == 3, polynomial, shifted_exponential),
            ),
        ),
    )


def sample_integer(
    low: int,
    high: int,
    device: torch.device,
    generator: torch.Generator,
) -> int:
    """Draw one inclusive integer from a reproducible device-local generator."""
    if low > high:
        raise ValueError(f"Invalid integer range [{low}, {high}]")
    return int(
        torch.randint(low, high + 1, (), device=device, generator=generator).item()
    )


def sample_feature_counts(
    batch_size: int,
    num_datasets: int,
    min_num_features: int,
    max_num_features: int,
    device: torch.device,
    generator: torch.Generator,
) -> Tensor:
    """Sample independent logical feature counts for target/auxiliary tasks."""
    return torch.randint(
        min_num_features,
        max_num_features + 1,
        (batch_size, num_datasets),
        device=device,
        generator=generator,
    )


def sample_noise_levels(
    batch_size: int,
    num_datasets: int,
    noise_std_values: tuple[float, ...] | list[float],
    device: torch.device,
    generator: torch.Generator,
) -> Tensor:
    """Sample an independent observation-noise level for every task."""
    levels = torch.as_tensor(noise_std_values, device=device, dtype=torch.float32)
    indices = torch.randint(
        levels.numel(),
        (batch_size, num_datasets),
        device=device,
        generator=generator,
    )
    return levels[indices]


def sample_episode_latents(
    batch_size: int,
    num_features: int,
    device: torch.device,
    generator: torch.Generator,
) -> dict[str, Tensor]:
    """Sample episode-level latent coefficients shared by related tasks."""
    return {
        "coefficients": 0.6 * torch.randn(
            batch_size, 1, num_features, device=device, generator=generator
        ),
        "intercept_noise": 0.2 * torch.randn(
            batch_size, 1, 1, device=device, generator=generator
        ),
        "interaction_weights": 0.6 * torch.randn(
            batch_size, 1, num_features, device=device, generator=generator
        ),
    }


def apply_shared_task_latents(
    parameters: dict[str, Tensor],
    shared_latents: dict[str, Tensor],
    coefficient_correlation: float | Tensor,
) -> dict[str, Tensor]:
    """Mix episode-level and task-private parameters with correlation rho.

    For each parameter block, task values are
    sqrt(rho) * shared + sqrt(1-rho) * private. This preserves the marginal
    variance while giving target/auxiliary task parameters correlation rho.
    """
    result = dict(parameters)
    reference = result["private_coefficients"]
    if isinstance(coefficient_correlation, Tensor):
        rho = coefficient_correlation.to(device=reference.device, dtype=reference.dtype)
    else:
        rho = torch.full(
            result["private_coefficients"].shape[:2],
            float(coefficient_correlation),
            device=reference.device,
            dtype=reference.dtype,
        )
    expected_shape = result["private_coefficients"].shape[:2]
    if rho.ndim == 1 and expected_shape[1] == 1:
        rho = rho[:, None]
    if tuple(rho.shape) != tuple(expected_shape):
        raise ValueError(
            "coefficient_correlation must have shape "
            f"{tuple(expected_shape)}, got {tuple(rho.shape)}"
        )
    if not torch.isfinite(rho).all() or (rho < 0).any() or (rho > 1).any():
        raise ValueError("coefficient_correlation values must lie in [0, 1]")

    shared_scale = rho.sqrt()[..., None]
    private_scale = (1.0 - rho).clamp_min(0.0).sqrt()[..., None]
    for name in ("coefficients", "intercept_noise", "interaction_weights"):
        shared = shared_latents[name].expand_as(result[f"private_{name}"])
        result[name] = (
            shared_scale * shared
            + private_scale * result[f"private_{name}"]
        )
    result["coefficient_correlation"] = rho
    return result


def sample_task_relatedness(
    batch_size: int,
    rho_values: tuple[float, ...] | list[float],
    device: torch.device,
    generator: torch.Generator,
) -> Tensor:
    """Sample a configured task-relatedness level independently per episode."""
    values = torch.as_tensor(rho_values, device=device, dtype=torch.float32)
    indices = torch.randint(
        values.numel(), (batch_size,), device=device, generator=generator
    )
    return values[indices]


def sample_label_parameters(
    x: Tensor,
    generator: torch.Generator,
    noise_std: float | Tensor,
    interaction_probability: float = 0.0,
    num_columns: Tensor | None = None,
    shared_latents: dict[str, Tensor] | None = None,
    coefficient_correlation: float | Tensor = 0.0,
) -> dict[str, Tensor]:
    """Sample coefficients and task traits for a batch of synthetic tasks.

    Interactions select a random subset of at least two features, project them
    to one scalar, and apply the same family basis to that projection. This is
    an alternative task construction, not an additional function family.
    """
    batch_size, num_datasets, num_rows, num_features = x.shape
    if num_columns is None:
        num_columns = torch.full(
            (batch_size, num_datasets),
            num_features,
            device=x.device,
            dtype=torch.long,
        )
    else:
        num_columns = num_columns.to(device=x.device, dtype=torch.long)
    if num_columns.shape != (batch_size, num_datasets):
        raise ValueError(
            "num_columns tensor must have shape "
            f"[{batch_size}, {num_datasets}], got {tuple(num_columns.shape)}"
        )
    if isinstance(noise_std, Tensor):
        noise_levels = noise_std.to(device=x.device, dtype=torch.float32)
        if noise_levels.shape != (batch_size, num_datasets):
            raise ValueError(
                "noise_std tensor must have shape "
                f"[{batch_size}, {num_datasets}], got {tuple(noise_levels.shape)}"
            )
    else:
        noise_levels = torch.full(
            (batch_size, num_datasets),
            float(noise_std),
            device=x.device,
            dtype=torch.float32,
        )

    interaction_enabled = (
        torch.rand(
            batch_size,
            num_datasets,
            device=x.device,
            generator=generator,
        )
        < interaction_probability
    ) & (num_columns >= 2)

    candidate_counts = 2 + torch.floor(
        torch.rand(
            batch_size,
            num_datasets,
            device=x.device,
            generator=generator,
        )
        * (num_columns - 1).clamp_min(1)
    ).to(torch.long)
    interaction_counts = torch.where(
        interaction_enabled,
        candidate_counts,
        torch.zeros_like(candidate_counts),
    )
    valid_feature_mask = (
        torch.arange(num_features, device=x.device)[None, None, :]
        < num_columns[..., None]
    )
    feature_scores = torch.rand(
        batch_size,
        num_datasets,
        num_features,
        device=x.device,
        generator=generator,
    ).masked_fill(~valid_feature_mask, 2.0)
    feature_ranks = feature_scores.argsort(dim=-1).argsort(dim=-1)
    interaction_mask = (
        (feature_ranks < interaction_counts[..., None])
        & valid_feature_mask
    )

    private_coefficients = 0.6 * torch.randn(
        batch_size, num_datasets, num_features,
        device=x.device, generator=generator,
    )
    private_intercept_noise = 0.2 * torch.randn(
        batch_size, num_datasets, 1,
        device=x.device, generator=generator,
    )
    private_interaction_weights = 0.6 * torch.randn(
        batch_size, num_datasets, num_features,
        device=x.device, generator=generator,
    )
    parameters = {
        "coefficients": private_coefficients,
        "private_coefficients": private_coefficients,
        "intercept_noise": private_intercept_noise,
        "private_intercept_noise": private_intercept_noise,
        "observation_noise": noise_levels[..., None]
        * torch.randn(
            batch_size,
            num_datasets,
            num_rows,
            device=x.device,
            generator=generator,
        ),
        "noise_std": noise_levels,
        "num_columns": num_columns,
        "interaction_enabled": interaction_enabled,
        "interaction_feature_count": interaction_counts,
        "interaction_mask": interaction_mask,
        "interaction_weights": private_interaction_weights,
        "private_interaction_weights": private_interaction_weights,
    }
    if shared_latents is not None:
        parameters = apply_shared_task_latents(
            parameters, shared_latents, coefficient_correlation
        )
    else:
        parameters["coefficient_correlation"] = torch.zeros_like(noise_levels)
    return parameters


def render_labels(
    x: Tensor,
    family_ids: Tensor,
    parameters: dict[str, Tensor],
) -> Tensor:
    """Render task labels from a function family plus task-level traits."""
    if family_ids.ndim == 1:
        family_ids = family_ids[:, None].expand(-1, x.size(1))
    basis = family_basis(x, family_ids)
    family_offset = torch.where(
        family_ids == SHIFTED_FAMILY,
        SHIFTED_OFFSET,
        0.0,
    )[..., None]
    additive = (
        basis * parameters["coefficients"][:, :, None, :]
    ).sum(dim=-1)

    interaction_count = parameters["interaction_feature_count"].clamp_min(1)
    interaction_projection = (
        x
        * parameters["interaction_weights"][:, :, None, :]
        * parameters["interaction_mask"][:, :, None, :]
    ).sum(dim=-1) / interaction_count[:, :, None].to(x.dtype).sqrt()
    interaction = family_basis(
        interaction_projection.unsqueeze(-1), family_ids
    ).squeeze(-1)
    additive = additive / (
        parameters["num_columns"][:, :, None].to(x.dtype).sqrt()
    )
    y = torch.where(
        parameters["interaction_enabled"][..., None],
        interaction,
        additive,
    )
    y = y + family_offset + parameters["intercept_noise"]
    return y + parameters["observation_noise"]


def sample_target(
    family_ids: Tensor,
    support_rows: int,
    query_rows: int,
    num_features: int,
    support_range: float,
    device: torch.device,
    generator: torch.Generator,
    noise_std: float | Tensor,
    interaction_probability: float = 0.0,
    num_columns: Tensor | None = None,
    shared_latents: dict[str, Tensor] | None = None,
    coefficient_correlation: float | Tensor = 0.0,
) -> tuple[Tensor, Tensor, Tensor, dict[str, Tensor]]:
    """Sample a target with support in [-support_range, support_range] and full-domain queries, without per-task centering."""
    batch_size = family_ids.numel()
    x_support = sample_inputs(
        batch_size, 1, support_rows, num_features,
        -support_range, support_range, device, generator,
        None if num_columns is None else num_columns[:, None],
    )
    x_query = sample_inputs(
        batch_size, 1, query_rows, num_features,
        -1.0, 1.0, device, generator,
        None if num_columns is None else num_columns[:, None],
    )
    x = torch.cat([x_support, x_query], dim=2)
    parameters = sample_label_parameters(
        x,
        generator,
        noise_std,
        interaction_probability=interaction_probability,
        num_columns=None if num_columns is None else num_columns[:, None],
        shared_latents=shared_latents,
        coefficient_correlation=(
            coefficient_correlation[:, None]
            if isinstance(coefficient_correlation, Tensor)
            and coefficient_correlation.ndim == 1
            else coefficient_correlation
        ),
    )
    y = render_labels(x, family_ids, parameters).squeeze(1)
    return (
        x.squeeze(1),
        y[:, :support_rows],
        y[:, support_rows:],
        parameters,
    )


def sample_auxiliary_inputs(
    batch_size: int,
    num_auxiliary: int,
    auxiliary_rows: int,
    num_features: int,
    device: torch.device,
    generator: torch.Generator,
    num_columns: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Sample padded full-domain auxiliary inputs and their numerical-column mask."""
    x_auxiliary = sample_inputs(
        batch_size, num_auxiliary, auxiliary_rows, num_features,
        -1.0, 1.0, device, generator, num_columns,
    )
    categorical_mask = torch.zeros(
        batch_size,
        num_auxiliary,
        num_features,
        dtype=torch.bool,
        device=device,
    )
    return x_auxiliary, categorical_mask


def sample_mixed_auxiliary_families(
    target_family_ids: Tensor,
    num_auxiliary: int,
    unrelated_families: tuple[int, ...],
    generator: torch.Generator,
) -> Tensor:
    """Return shuffled memories with at least one matched and one unrelated dataset."""
    if num_auxiliary < 2:
        raise ValueError("Mixed auxiliary memory requires at least two datasets")
    if not unrelated_families:
        raise ValueError("At least one unrelated family is required")

    batch_size = target_family_ids.numel()
    num_matched = (num_auxiliary + 1) // 2
    num_unrelated = num_auxiliary - num_matched
    family_ids = torch.empty(
        batch_size,
        num_auxiliary,
        device=target_family_ids.device,
        dtype=torch.long,
    )
    candidates = torch.tensor(
        unrelated_families,
        device=target_family_ids.device,
        dtype=torch.long,
    )
    family_ids[:, :num_matched] = target_family_ids[:, None]
    if num_unrelated:
        eligible = candidates[None, :] != target_family_ids[:, None]
        choices = torch.multinomial(
            eligible.float(),
            num_unrelated,
            replacement=True,
            generator=generator,
        )
        family_ids[:, num_matched:] = candidates[choices]
    order = torch.rand(
        batch_size,
        num_auxiliary,
        device=target_family_ids.device,
        generator=generator,
    ).argsort(dim=-1)
    return family_ids.gather(dim=1, index=order)


def pinball_loss(prediction: Tensor, target: Tensor) -> Tensor:
    """Mean pinball loss over Kumo's 999 predicted quantiles."""
    levels = QUANTILE_LEVELS.to(device=prediction.device)
    difference = target.unsqueeze(-1) - prediction.float()
    return torch.maximum(levels * difference, (levels - 1) * difference).mean()


def other_families_for(target_family: int) -> tuple[int, ...]:
    if target_family in TRAIN_FAMILIES:
        return tuple(family for family in TRAIN_FAMILIES if family != target_family)
    return TRAIN_FAMILIES


def sample_unrelated_auxiliary_families(
    target_family_ids: Tensor,
    num_auxiliary: int,
    candidate_families: tuple[int, ...],
    generator: torch.Generator,
) -> Tensor:
    """Sample auxiliary families that differ from each episode's target family."""
    candidates = torch.tensor(
        candidate_families, device=target_family_ids.device, dtype=torch.long
    )
    eligible = (candidates[None, :] != target_family_ids[:, None]).float()
    choices = torch.multinomial(
        eligible, num_auxiliary, replacement=True, generator=generator
    )
    return candidates[choices]


def _rho_key(rho: float) -> str:
    return f"{rho:.3f}".rstrip("0").rstrip(".")


def _build_episode_batch(
    args: argparse.Namespace,
    device: torch.device,
    generator: torch.Generator,
    target_family_ids: Tensor,
    target_rho: Tensor,
) -> dict[str, Any]:
    """Build paired target/auxiliary data for one batch of hierarchical tasks."""
    batch_size = target_family_ids.numel()
    target_rho = target_rho.to(device=device, dtype=torch.float32)
    if target_rho.shape != (batch_size,):
        raise ValueError(
            f"target_rho must have shape {(batch_size,)}, got {tuple(target_rho.shape)}"
        )

    target_num_columns = sample_feature_counts(
        batch_size, 1, args.min_num_features, args.num_features,
        device, generator,
    ).squeeze(1)
    auxiliary_num_columns = sample_feature_counts(
        batch_size, args.auxiliary_datasets,
        args.min_num_features, args.num_features, device, generator,
    )
    target_support_rows = sample_integer(
        args.min_target_support, args.target_support, device, generator
    )
    target_query_rows = sample_integer(
        args.min_target_query, args.target_query, device, generator
    )
    auxiliary_rows = sample_integer(
        args.min_auxiliary_rows, args.auxiliary_rows, device, generator
    )
    auxiliary_support_rows = sample_integer(
        args.min_auxiliary_support_rows,
        min(args.auxiliary_support_rows, auxiliary_rows - 1),
        device,
        generator,
    )

    x_aux, categorical_mask_aux = sample_auxiliary_inputs(
        batch_size,
        args.auxiliary_datasets,
        auxiliary_rows,
        args.num_features,
        device,
        generator,
        auxiliary_num_columns,
    )
    auxiliary_noise_std = sample_noise_levels(
        batch_size,
        args.auxiliary_datasets,
        args.noise_std_values,
        device,
        generator,
    )
    # Keep task-private parameters/noise fixed across evaluation flows. Only
    # the shared-vs-private latent mixing changes between matched/unrelated.
    auxiliary_private_parameters = sample_label_parameters(
        x_aux,
        generator,
        auxiliary_noise_std,
        interaction_probability=args.interaction_probability,
        num_columns=auxiliary_num_columns,
    )
    shared_latents = sample_episode_latents(
        batch_size, args.num_features, device, generator
    )

    matched_ids = target_family_ids[:, None].expand(-1, args.auxiliary_datasets)
    unrelated_ids = sample_unrelated_auxiliary_families(
        target_family_ids,
        args.auxiliary_datasets,
        TRAIN_FAMILIES,
        generator,
    )
    mixed_ids = sample_mixed_auxiliary_families(
        target_family_ids,
        args.auxiliary_datasets,
        TRAIN_FAMILIES,
        generator,
    )
    family_ids_by_flow = {
        "matched": matched_ids,
        "unrelated": unrelated_ids,
        "mixed": mixed_ids,
        "shuffled": matched_ids,
    }

    rho_matched = target_rho[:, None].expand(-1, args.auxiliary_datasets)
    rho_unrelated = torch.zeros_like(rho_matched)
    rho_mixed = rho_matched * (mixed_ids == target_family_ids[:, None]).to(
        rho_matched.dtype
    )
    rho_by_flow = {
        "matched": rho_matched,
        "unrelated": rho_unrelated,
        "mixed": rho_mixed,
        "shuffled": rho_matched,
    }

    y_by_flow: dict[str, Tensor] = {}
    for flow_name in ("matched", "unrelated", "mixed"):
        flow_parameters = apply_shared_task_latents(
            auxiliary_private_parameters,
            shared_latents,
            rho_by_flow[flow_name],
        )
        y_by_flow[flow_name] = render_labels(
            x_aux, family_ids_by_flow[flow_name], flow_parameters
        )

    shuffled_order = torch.rand(
        batch_size,
        args.auxiliary_datasets,
        auxiliary_rows,
        device=device,
        generator=generator,
    ).argsort(dim=-1)
    y_by_flow["shuffled"] = y_by_flow["matched"].gather(
        dim=-1, index=shuffled_order
    )

    target_noise_std = sample_noise_levels(
        batch_size, 1, args.noise_std_values, device, generator
    )
    x_target, y_support, y_query, target_parameters = sample_target(
        target_family_ids,
        target_support_rows,
        target_query_rows,
        args.num_features,
        args.support_range,
        device,
        generator,
        target_noise_std,
        interaction_probability=args.interaction_probability,
        num_columns=target_num_columns,
        shared_latents=shared_latents,
        coefficient_correlation=target_rho,
    )
    categorical_mask_target = torch.zeros(
        batch_size, args.num_features, dtype=torch.bool, device=device
    )

    trait_metadata = {
        "target": {
            "family_ids": target_family_ids.detach().cpu().tolist(),
            "num_features": target_num_columns.detach().cpu().tolist(),
            "support_rows": target_support_rows,
            "query_rows": target_query_rows,
            "noise_std": target_parameters["noise_std"][:, 0]
            .detach().cpu().tolist(),
            "interaction": target_parameters["interaction_enabled"][:, 0]
            .detach().cpu().tolist(),
            "interaction_feature_count": target_parameters[
                "interaction_feature_count"
            ][:, 0].detach().cpu().tolist(),
            "coefficient_correlation": target_rho.detach().cpu().tolist(),
        },
        "auxiliary": {
            "family_id_by_flow": {
                flow_name: ids.detach().cpu().tolist()
                for flow_name, ids in family_ids_by_flow.items()
            },
            "num_features": auxiliary_num_columns.detach().cpu().tolist(),
            "total_rows": auxiliary_rows,
            "support_rows": auxiliary_support_rows,
            "noise_std": auxiliary_private_parameters["noise_std"]
            .detach().cpu().tolist(),
            "interaction": auxiliary_private_parameters["interaction_enabled"]
            .detach().cpu().tolist(),
            "interaction_feature_count": auxiliary_private_parameters[
                "interaction_feature_count"
            ].detach().cpu().tolist(),
            "coefficient_correlation_by_flow": {
                flow_name: values.detach().cpu().tolist()
                for flow_name, values in rho_by_flow.items()
            },
        },
    }
    return {
        "x_aux": x_aux,
        "categorical_mask_aux": categorical_mask_aux,
        "y_by_flow": y_by_flow,
        "family_ids_by_flow": family_ids_by_flow,
        "x_target": x_target,
        "y_support": y_support,
        "y_query": y_query,
        "categorical_mask_target": categorical_mask_target,
        "target_num_columns": target_num_columns,
        "auxiliary_num_columns": auxiliary_num_columns,
        "target_support_rows": target_support_rows,
        "target_query_rows": target_query_rows,
        "auxiliary_rows": auxiliary_rows,
        "auxiliary_support_rows": auxiliary_support_rows,
        "task_traits": trait_metadata,
    }


def build_evaluation_data(
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, list[dict[str, Any]]]:
    """Build fixed paired episodes for every target family and rho level."""
    suite: dict[str, list[dict[str, Any]]] = {}
    target_families = (*TRAIN_FAMILIES, *HELD_OUT_FAMILIES)
    for family_index, target_family in enumerate(target_families):
        for rho_index, rho in enumerate(args.rho_values):
            generator = torch.Generator(device=device).manual_seed(
                args.seed + 100_000 + family_index * 10_000 + rho_index * 100
            )
            target_ids = torch.full(
                (args.batch_size,), target_family, device=device, dtype=torch.long
            )
            rho_batch = torch.full(
                (args.batch_size,), float(rho), device=device, dtype=torch.float32
            )
            batches = [
                _build_episode_batch(args, device, generator, target_ids, rho_batch)
                for _ in range(args.eval_episodes // args.batch_size)
            ]
            suite[f"{FAMILY_NAMES[target_family]}__rho_{_rho_key(float(rho))}"] = batches
    return suite


def build_validation_data(
    args: argparse.Namespace,
    device: torch.device,
) -> list[dict[str, Any]]:
    """Build a fixed, balanced validation bank from fresh training-family tasks."""
    generator = torch.Generator(device=device).manual_seed(args.seed + 700_001)
    validation_batches: list[dict[str, Any]] = []
    family_values = TRAIN_FAMILIES
    rho_values = tuple(float(value) for value in args.rho_values)

    # Cycle through family x rho combinations so the validation bank is balanced
    # even when its size is not an exact multiple of the number of combinations.
    episode_indices = torch.arange(args.validation_episodes, device=device)
    family_indices = episode_indices % len(family_values)
    rho_indices = (episode_indices // len(family_values)) % len(rho_values)
    all_family_ids = torch.tensor(family_values, device=device)[family_indices]
    all_rho = torch.tensor(rho_values, device=device)[rho_indices]

    for start in range(0, args.validation_episodes, args.batch_size):
        stop = start + args.batch_size
        validation_batches.append(
            _build_episode_batch(
                args,
                device,
                generator,
                all_family_ids[start:stop],
                all_rho[start:stop],
            )
        )
    return validation_batches

def _bootstrap_mean_ci(
    values: list[float],
    *,
    seed: int,
    replicates: int,
) -> list[float]:
    tensor = torch.tensor(values, dtype=torch.float64)
    if tensor.numel() < 2 or replicates < 1:
        mean = float(tensor.mean())
        return [mean, mean]
    generator = torch.Generator(device="cpu").manual_seed(seed)
    indices = torch.randint(
        tensor.numel(),
        (replicates, tensor.numel()),
        generator=generator,
    )
    bootstrap_means = tensor[indices].mean(dim=1)
    quantile_levels = torch.tensor([0.025, 0.975], dtype=bootstrap_means.dtype)
    bounds = torch.quantile(bootstrap_means, quantile_levels)
    return [float(bounds[0]), float(bounds[1])]


def _bootstrap_pooled_ci(
    episode_statistics: dict[str, Tensor],
    *,
    seed: int,
    replicates: int,
) -> dict[str, list[float]]:
    """Bootstrap pooled metrics by resampling complete target episodes."""
    episode_count = episode_statistics["sse"].numel()
    if episode_count < 2 or replicates < 1:
        return {}
    generator = torch.Generator(device="cpu").manual_seed(seed)
    indices = torch.randint(
        episode_count,
        (replicates, episode_count),
        generator=generator,
    )
    sse = episode_statistics["sse"][indices].sum(dim=1)
    sae = episode_statistics["sae"][indices].sum(dim=1)
    sum_target = episode_statistics["sum_target"][indices].sum(dim=1)
    sum_target_sq = episode_statistics["sum_target_sq"][indices].sum(dim=1)
    count = episode_statistics["count"][indices].sum(dim=1)
    target_sst = sum_target_sq - sum_target.square() / count
    values = {
        "rmse_pooled": torch.sqrt(sse / count),
        "mae_pooled": sae / count,
        "r2_pooled": 1 - sse / target_sst.clamp_min(1e-12),
    }
    levels = torch.tensor([0.025, 0.975], dtype=torch.float64)
    return {
        name: [float(value) for value in torch.quantile(metric, levels)]
        for name, metric in values.items()
    }


def _new_metric_accumulator(device: torch.device) -> dict[str, Any]:
    def scalar() -> Tensor:
        return torch.zeros((), dtype=torch.float64, device=device)

    return {
        "sse": scalar(),
        "sae": scalar(),
        "sum_error": scalar(),
        "sum_target": scalar(),
        "sum_target_sq": scalar(),
        "sum_prediction": scalar(),
        "count": 0,
        "episode_rmse": [],
        "episode_mae": [],
        "episode_r2": [],
        "episode_bias": [],
        "episode_sse_sum": [],
        "episode_sae_sum": [],
        "episode_target_sum": [],
        "episode_target_sq_sum": [],
        "episode_count": [],
        "episode_pinball": [],
        "episode_quantile_coverage": {name: [] for name in QUANTILE_INDEX},
        "episode_interval_80_coverage": [],
        "episode_interval_80_width": [],
        "episode_quantile_crossing_rate": [],
        "pinball_sum": scalar(),
        "pinball_count": 0,
        "quantile_hits": {name: scalar() for name in QUANTILE_INDEX},
        "interval_hits": scalar(),
        "interval_width_sum": scalar(),
        "quantile_crossings": scalar(),
        "quantile_pairs": 0,
        "distance_sse": {name: scalar() for name, _, _ in DISTANCE_BANDS},
        "distance_count": {name: scalar() for name, _, _ in DISTANCE_BANDS},
    }


def _update_metrics(
    accumulator: dict[str, Any],
    prediction: Tensor,
    target: Tensor,
    *,
    x_query: Tensor,
    support_range: float,
) -> None:
    error = prediction.float() - target
    squared_error = error.square()
    accumulator["sse"] += squared_error.sum().to(torch.float64)
    accumulator["sae"] += error.abs().sum().to(torch.float64)
    accumulator["sum_error"] += error.sum().to(torch.float64)
    accumulator["sum_target"] += target.sum().to(torch.float64)
    accumulator["sum_target_sq"] += target.square().sum().to(torch.float64)
    accumulator["sum_prediction"] += prediction.float().sum().to(torch.float64)
    accumulator["count"] += target.numel()

    episode_sse = squared_error.mean(dim=-1)
    episode_sae = error.abs().mean(dim=-1)
    episode_bias = error.mean(dim=-1)
    target_centered = target - target.mean(dim=-1, keepdim=True)
    episode_sst = target_centered.square().sum(dim=-1)
    episode_r2 = 1 - squared_error.sum(dim=-1) / episode_sst.clamp_min(1e-12)
    accumulator["episode_rmse"].append(episode_sse.sqrt().detach())
    accumulator["episode_mae"].append(episode_sae.detach())
    accumulator["episode_r2"].append(episode_r2.detach())
    accumulator["episode_bias"].append(episode_bias.detach())
    accumulator["episode_sse_sum"].append(squared_error.sum(dim=-1).detach())
    accumulator["episode_sae_sum"].append(error.abs().sum(dim=-1).detach())
    accumulator["episode_target_sum"].append(target.sum(dim=-1).detach())
    accumulator["episode_target_sq_sum"].append(target.square().sum(dim=-1).detach())
    accumulator["episode_count"].append(
        torch.full_like(episode_sse, target.size(-1), dtype=torch.float32)
    )

    # Distance to the observed support hypercube, rather than distance to zero.
    distance = torch.linalg.vector_norm(
        torch.relu(x_query.abs() - support_range),
        dim=-1,
    )
    for name, lower, upper in DISTANCE_BANDS:
        mask = (distance >= lower) & (distance < upper)
        accumulator["distance_sse"][name] += squared_error[mask].sum().to(torch.float64)
        accumulator["distance_count"][name] += mask.sum().to(torch.float64)


def _update_quantile_metrics(
    accumulator: dict[str, Any],
    quantiles: Tensor,
    target: Tensor,
) -> None:
    levels = QUANTILE_LEVELS.to(device=quantiles.device)
    difference = target.unsqueeze(-1) - quantiles.float()
    losses = torch.maximum(levels * difference, (levels - 1) * difference)
    accumulator["pinball_sum"] += losses.sum().to(torch.float64)
    accumulator["pinball_count"] += losses.numel()
    accumulator["episode_pinball"].append(losses.mean(dim=(1, 2)).detach())

    for name, index in QUANTILE_INDEX.items():
        hits = target <= quantiles[..., index]
        accumulator["quantile_hits"][name] += hits.sum().to(torch.float64)
        accumulator["episode_quantile_coverage"][name].append(
            hits.float().mean(dim=-1).detach()
        )
    lower = quantiles[..., QUANTILE_INDEX["q10"]]
    upper = quantiles[..., QUANTILE_INDEX["q90"]]
    accumulator["interval_hits"] += (
        (target >= lower) & (target <= upper)
    ).sum().to(torch.float64)
    interval_hits = (target >= lower) & (target <= upper)
    interval_width = upper - lower
    accumulator["interval_width_sum"] += interval_width.sum().to(torch.float64)
    accumulator["episode_interval_80_coverage"].append(
        interval_hits.float().mean(dim=-1).detach()
    )
    accumulator["episode_interval_80_width"].append(
        interval_width.mean(dim=-1).detach()
    )
    crossings = quantiles[..., :-1] > quantiles[..., 1:]
    accumulator["quantile_crossings"] += crossings.sum().to(torch.float64)
    accumulator["episode_quantile_crossing_rate"].append(
        crossings.float().mean(dim=(1, 2)).detach()
    )
    accumulator["quantile_pairs"] += quantiles[..., :-1].numel()


def _finalize_metrics(
    accumulator: dict[str, Any],
    *,
    bootstrap_seed: int,
    bootstrap_replicates: int,
    quantile_metrics: bool,
) -> dict[str, Any]:
    count = accumulator["count"]

    def to_float(value: Tensor) -> float:
        return float(value.detach().cpu())

    episode_values = {
        name: torch.cat(parts).detach().cpu().tolist()
        for name, parts in (
            ("rmse", accumulator["episode_rmse"]),
            ("mae", accumulator["episode_mae"]),
            ("r2", accumulator["episode_r2"]),
            ("bias", accumulator["episode_bias"]),
            ("sse_sum", accumulator["episode_sse_sum"]),
            ("sae_sum", accumulator["episode_sae_sum"]),
            ("target_sum", accumulator["episode_target_sum"]),
            ("target_sq_sum", accumulator["episode_target_sq_sum"]),
            ("count", accumulator["episode_count"]),
        )
    }
    if quantile_metrics:
        episode_values.update(
            {
                name: torch.cat(parts).detach().cpu().tolist()
                for name, parts in (
                    ("pinball", accumulator["episode_pinball"]),
                    ("interval_80_coverage", accumulator["episode_interval_80_coverage"]),
                    ("interval_80_width", accumulator["episode_interval_80_width"]),
                    ("quantile_crossing_rate", accumulator["episode_quantile_crossing_rate"]),
                )
            }
        )
        episode_values["quantile_coverage"] = {
            name: torch.cat(parts).detach().cpu().tolist()
            for name, parts in accumulator["episode_quantile_coverage"].items()
        }
    pooled_ci = _bootstrap_pooled_ci(
        {
            "sse": torch.tensor(episode_values["sse_sum"], dtype=torch.float64),
            "sae": torch.tensor(episode_values["sae_sum"], dtype=torch.float64),
            "sum_target": torch.tensor(episode_values["target_sum"], dtype=torch.float64),
            "sum_target_sq": torch.tensor(episode_values["target_sq_sum"], dtype=torch.float64),
            "count": torch.tensor(episode_values["count"], dtype=torch.float64),
        },
        seed=bootstrap_seed + 3,
        replicates=bootstrap_replicates,
    )
    sse = to_float(accumulator["sse"])
    sae = to_float(accumulator["sae"])
    sum_target = to_float(accumulator["sum_target"])
    sum_target_sq = to_float(accumulator["sum_target_sq"])
    target_mean = sum_target / count
    target_sst = sum_target_sq - count * target_mean**2
    metrics: dict[str, Any] = {
        "rmse_pooled": (sse / count) ** 0.5,
        "mae_pooled": sae / count,
        "r2_pooled": 1 - sse / max(target_sst, 1e-12),
        "bias_pooled": to_float(accumulator["sum_error"]) / count,
        "target_mean": target_mean,
        "prediction_mean": to_float(accumulator["sum_prediction"]) / count,
        "episode_count": len(episode_values["rmse"]),
        # Ordered exactly like the evaluation batches and their task-trait metadata.
        # This enables trait-conditioned evaluation without duplicating traits per decoder.
        "episode_metrics": {
            name: episode_values[name]
            for name in ("rmse", "mae", "bias", "r2")
        },
        "rmse_episode_mean": sum(episode_values["rmse"]) / len(episode_values["rmse"]),
        "mae_episode_mean": sum(episode_values["mae"]) / len(episode_values["mae"]),
        "r2_episode_mean": sum(episode_values["r2"]) / len(episode_values["r2"]),
        "bias_episode_mean": sum(episode_values["bias"]) / len(episode_values["bias"]),
        "rmse_episode_ci95": _bootstrap_mean_ci(
            episode_values["rmse"], seed=bootstrap_seed, replicates=bootstrap_replicates
        ),
        "mae_episode_ci95": _bootstrap_mean_ci(
            episode_values["mae"], seed=bootstrap_seed + 1, replicates=bootstrap_replicates
        ),
        "r2_episode_ci95": _bootstrap_mean_ci(
            episode_values["r2"], seed=bootstrap_seed + 2, replicates=bootstrap_replicates
        ),
        "bias_episode_ci95": _bootstrap_mean_ci(
            episode_values["bias"], seed=bootstrap_seed + 4, replicates=bootstrap_replicates
        ),
        "pooled_ci95": pooled_ci,
        "rmse_by_support_distance": {
            name: (
                to_float(accumulator["distance_sse"][name])
                / to_float(accumulator["distance_count"][name])
            )
            ** 0.5
            if to_float(accumulator["distance_count"][name]) > 0
            else None
            for name, _, _ in DISTANCE_BANDS
        },
        "count_by_support_distance": {
            name: int(to_float(value))
            for name, value in accumulator["distance_count"].items()
        },
    }
    if quantile_metrics:
        metrics.update(
            {
                "pinball_loss": to_float(accumulator["pinball_sum"])
                / accumulator["pinball_count"],
                "quantile_coverage": {
                    "q10": to_float(accumulator["quantile_hits"]["q10"]) / count,
                    "q50": to_float(accumulator["quantile_hits"]["q50"]) / count,
                    "q90": to_float(accumulator["quantile_hits"]["q90"]) / count,
                },
                "interval_80_coverage": to_float(accumulator["interval_hits"]) / count,
                "interval_80_mean_width": to_float(accumulator["interval_width_sum"]) / count,
                "quantile_crossing_rate": to_float(accumulator["quantile_crossings"])
                / max(accumulator["quantile_pairs"], 1),
                "pinball_loss_episode_mean": sum(episode_values["pinball"])
                / len(episode_values["pinball"]),
                "pinball_loss_episode_ci95": _bootstrap_mean_ci(
                    episode_values["pinball"],
                    seed=bootstrap_seed + 5,
                    replicates=bootstrap_replicates,
                ),
                "quantile_coverage_episode_mean": {
                    name: sum(values) / len(values)
                    for name, values in episode_values["quantile_coverage"].items()
                },
                "quantile_coverage_episode_ci95": {
                    name: _bootstrap_mean_ci(
                        values,
                        seed=bootstrap_seed + 6 + index,
                        replicates=bootstrap_replicates,
                    )
                    for index, (name, values) in enumerate(
                        episode_values["quantile_coverage"].items()
                    )
                },
                "interval_80_coverage_episode_ci95": _bootstrap_mean_ci(
                    episode_values["interval_80_coverage"],
                    seed=bootstrap_seed + 9,
                    replicates=bootstrap_replicates,
                ),
                "interval_80_width_episode_ci95": _bootstrap_mean_ci(
                    episode_values["interval_80_width"],
                    seed=bootstrap_seed + 10,
                    replicates=bootstrap_replicates,
                ),
            }
        )
    return metrics


def encode_auxiliary_memory(
    model: KumoMetaTabular,
    *,
    x_aux: Tensor,
    y_aux: Tensor,
    categorical_mask_aux: Tensor,
    x_target: Tensor,
    y_support: Tensor,
    categorical_mask_target: Tensor,
    args: argparse.Namespace,
    auxiliary_support_rows: int | None = None,
    num_columns_aux: Tensor | None = None,
    num_columns_target: Tensor | None = None,
) -> Tensor:
    """Encode auxiliary datasets with the selected support/query convention."""
    batch_size, num_datasets, num_rows, _ = x_aux.shape
    if model.decoder_variant == "legacy":
        # Historical condition: every auxiliary row has an observed label.
        y_observed = y_aux
        support_rows = num_rows
    else:
        support_rows = (
            args.auxiliary_support_rows
            if auxiliary_support_rows is None
            else auxiliary_support_rows
        )
        y_observed = y_aux[..., :support_rows]

    row_lengths = torch.full(
        (batch_size, num_datasets),
        num_rows,
        dtype=torch.int32,
        device=x_aux.device,
    )
    support_lengths = torch.full(
        (batch_size, num_datasets),
        support_rows,
        dtype=torch.int32,
        device=x_aux.device,
    )
    target_context = None
    if model.requires_target_context:
        target_context = model.encode_target_support(
            x_support=x_target[:, : y_support.size(-1)],
            y_support=y_support,
            categorical_mask=categorical_mask_target,
            num_columns=num_columns_target,
        )

    return model.encode_auxiliary(
        x_aux=x_aux,
        y_aux=y_observed,
        categorical_mask_aux=categorical_mask_aux,
        row_lengths=row_lengths,
        support_lengths=support_lengths,
        num_columns=num_columns_aux,
        target_context=target_context,
    )


@torch.inference_mode()
def evaluate_validation_loss(
    model: KumoMetaTabular,
    batches: list[dict[str, Any]],
    args: argparse.Namespace,
) -> float:
    """Evaluate matched-memory pinball loss on a fixed, held-out task bank."""
    model.eval()
    model.backbone.eval()
    weighted_loss = 0.0
    total_targets = 0

    for batch in batches:
        memory = encode_auxiliary_memory(
            model,
            x_aux=batch["x_aux"],
            y_aux=batch["y_by_flow"]["matched"],
            categorical_mask_aux=batch["categorical_mask_aux"],
            x_target=batch["x_target"],
            y_support=batch["y_support"],
            categorical_mask_target=batch["categorical_mask_target"],
            args=args,
            auxiliary_support_rows=batch["auxiliary_support_rows"],
            num_columns_aux=batch["auxiliary_num_columns"],
            num_columns_target=batch["target_num_columns"],
        )
        prediction = model(
            x=batch["x_target"],
            y=batch["y_support"],
            categorical_mask=batch["categorical_mask_target"],
            auxiliary_memory=memory,
            num_columns=batch["target_num_columns"],
        )
        count = batch["y_query"].numel()
        weighted_loss += float(pinball_loss(prediction, batch["y_query"])) * count
        total_targets += count

    if total_targets == 0:
        raise RuntimeError("Validation bank contains no query targets.")
    return weighted_loss / total_targets


def evaluate_family(
    model: KumoMetaTabular,
    batches: list[dict[str, Any]],
    *,
    target_family: int,
    args: argparse.Namespace,
    token_audit_episodes: int,
    seed: int,
    phase_label: str,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Tensor]]]:
    """Evaluate one family on fixed episodes and retain decoder tokens for audit."""
    model.eval()
    model.backbone.eval()
    metric_device = batches[0]["x_target"].device
    accumulators = {
        name: _new_metric_accumulator(metric_device) for name in METRIC_NAMES
    }
    token_parts: dict[str, dict[str, list[Tensor]]] = {
        name: {
            "tokens": [],
            "family_ids": [],
            "token_type_ids": [],
            "target_family_ids": [],
            "x_aux": [],
            "y_aux": [],
        }
        for name in FLOW_NAMES
    }
    captured_episodes = 0

    for batch_index, batch in enumerate(batches):
        if batch_index == 0 or (batch_index + 1) % args.eval_log_interval == 0:
            print(
                f"[{phase_label}] {FAMILY_NAMES[target_family]} "
                f"batch={batch_index + 1}/{len(batches)}",
                flush=True,
            )

        x_target = batch["x_target"]
        y_support = batch["y_support"]
        y_query = batch["y_query"]
        target_support_rows = batch["target_support_rows"]
        auxiliary_support_rows = batch["auxiliary_support_rows"]
        num_columns_target = batch["target_num_columns"]
        num_columns_aux = batch["auxiliary_num_columns"]
        x_query = x_target[:, target_support_rows:]
        categorical_mask_target = batch["categorical_mask_target"]

        baseline_quantiles = model.backbone.forward_train(
            x=x_target,
            y=y_support,
            categorical_mask=categorical_mask_target,
            num_columns=num_columns_target,
        )
        quantile_predictions: dict[str, Tensor] = {"baseline": baseline_quantiles}
        for flow_name in FLOW_NAMES:
            y_aux = batch["y_by_flow"][flow_name]
            memory = encode_auxiliary_memory(
                model,
                x_aux=batch["x_aux"],
                y_aux=y_aux,
                categorical_mask_aux=batch["categorical_mask_aux"],
                x_target=x_target,
                y_support=y_support,
                categorical_mask_target=categorical_mask_target,
                args=args,
                auxiliary_support_rows=auxiliary_support_rows,
                num_columns_aux=num_columns_aux,
                num_columns_target=num_columns_target,
            )
            if phase_label == "before":
                # All auxiliary gates are still exactly zero before training.
                quantile_predictions[flow_name] = baseline_quantiles
            else:
                quantile_predictions[flow_name] = model(
                    x=x_target,
                    y=y_support,
                    categorical_mask=categorical_mask_target,
                    auxiliary_memory=memory,
                    num_columns=num_columns_target,
                )

            remaining = token_audit_episodes - captured_episodes
            if remaining > 0:
                take = min(remaining, memory.size(0))
                tokens_per_dataset = memory.size(1) // args.auxiliary_datasets
                token_parts[flow_name]["tokens"].append(
                    memory[:take].detach().cpu()
                )
                token_parts[flow_name]["family_ids"].append(
                    batch["family_ids_by_flow"][flow_name][:take]
                    .repeat_interleave(tokens_per_dataset, dim=1)
                    .detach().cpu()
                )
                token_type_ids = torch.arange(tokens_per_dataset).repeat(
                    args.auxiliary_datasets
                )
                token_parts[flow_name]["token_type_ids"].append(
                    token_type_ids.unsqueeze(0).expand(take, -1)
                )
                token_parts[flow_name]["target_family_ids"].append(
                    torch.full((take,), target_family, dtype=torch.long)
                )
                x_aux_audit = F.pad(
                    batch["x_aux"],
                    (
                        0,
                        args.num_features - batch["x_aux"].size(-1),
                        0,
                        args.auxiliary_rows - batch["x_aux"].size(-2),
                    ),
                )
                y_aux_audit = F.pad(
                    y_aux,
                    (0, args.auxiliary_rows - y_aux.size(-1)),
                )
                token_parts[flow_name]["x_aux"].append(
                    x_aux_audit[:take].detach().cpu()
                )
                token_parts[flow_name]["y_aux"].append(
                    y_aux_audit[:take].detach().cpu()
                )

        support_mean = y_support.mean(dim=-1, keepdim=True).expand_as(y_query)
        median_predictions: dict[str, Tensor] = {
            "zero": torch.zeros_like(y_query),
            "support_mean": support_mean,
            "baseline": baseline_quantiles[..., QUANTILE_INDEX["q50"]],
        }
        for flow_name in FLOW_NAMES:
            median_predictions[flow_name] = quantile_predictions[flow_name][
                ..., QUANTILE_INDEX["q50"]
            ]

        for name in METRIC_NAMES:
            _update_metrics(
                accumulators[name],
                median_predictions[name],
                y_query,
                x_query=x_query,
                support_range=args.support_range,
            )
            if name in quantile_predictions:
                _update_quantile_metrics(
                    accumulators[name],
                    quantile_predictions[name],
                    y_query,
                )
        captured_episodes += min(
            max(token_audit_episodes - captured_episodes, 0),
            y_query.size(0),
        )

    metrics = {
        name: _finalize_metrics(
            accumulator,
            bootstrap_seed=seed + index * 100,
            bootstrap_replicates=args.bootstrap_replicates,
            quantile_metrics=name in quantile_predictions,
        )
        for index, (name, accumulator) in enumerate(accumulators.items())
    }
    baseline_rmse = metrics["baseline"]["rmse_pooled"]
    support_mean_rmse = metrics["support_mean"]["rmse_pooled"]
    for condition_metrics in metrics.values():
        condition_rmse = condition_metrics["rmse_pooled"]
        condition_metrics["rmse_skill_vs_baseline"] = (
            1.0 - condition_rmse / baseline_rmse
            if baseline_rmse > 0
            else None
        )
        condition_metrics["rmse_skill_vs_support_mean"] = (
            1.0 - condition_rmse / support_mean_rmse
            if support_mean_rmse > 0
            else None
        )

    paired_condition_pairs = (
        ("matched", "baseline"),
        ("matched", "unrelated"),
        ("mixed", "unrelated"),
        ("mixed", "shuffled"),
        ("unrelated", "baseline"),
    )
    paired_metric_keys = {
        "rmse": "episode_rmse",
        "mae": "episode_mae",
        "r2": "episode_r2",
        "bias": "episode_bias",
    }
    for pair_index, (left, right) in enumerate(paired_condition_pairs):
        paired_summary: dict[str, Any] = {}
        for metric_name, accumulator_key in paired_metric_keys.items():
            left_values = torch.cat(accumulators[left][accumulator_key]).detach().cpu()
            right_values = torch.cat(accumulators[right][accumulator_key]).detach().cpu()
            differences = (left_values - right_values).tolist()
            paired_summary[metric_name] = {
                "mean": sum(differences) / len(differences),
                "ci95": _bootstrap_mean_ci(
                    differences,
                    seed=seed + 10_000 + pair_index * 10 + len(paired_summary),
                    replicates=args.bootstrap_replicates,
                ),
            }
        paired_summary["n_episodes"] = len(
            accumulators[left]["episode_rmse"]
        ) * args.batch_size
        metrics[left].setdefault("paired_episode_differences", {})[right] = paired_summary

    token_audit = {
        flow_name: {
            key: torch.cat(parts, dim=0) if parts else torch.empty(0)
            for key, parts in fields.items()
        }
        for flow_name, fields in token_parts.items()
    }
    return metrics, token_audit


def _summarize_token_group(
    token_chunks: list[Tensor],
    family_chunks: list[Tensor],
    *,
    seed: int = 0,
    max_pairwise_tokens: int = 2048,
) -> dict[str, Any]:
    if not token_chunks:
        return {"num_tokens": 0}

    tokens = torch.cat(token_chunks, dim=0).float()
    family_ids = torch.cat(family_chunks, dim=0).long()
    num_tokens = tokens.size(0)
    if num_tokens > max_pairwise_tokens:
        generator = torch.Generator(device="cpu").manual_seed(seed)
        selection = torch.randperm(num_tokens, generator=generator)[:max_pairwise_tokens]
        tokens = tokens[selection]
        family_ids = family_ids[selection]

    normalized = F.normalize(tokens, dim=-1)
    similarity = normalized @ normalized.T
    centered_tokens = tokens - tokens.mean(dim=0, keepdim=True)
    centered_normalized = F.normalize(centered_tokens, dim=-1)
    centered_similarity = centered_normalized @ centered_normalized.T
    upper = torch.triu(torch.ones_like(similarity, dtype=torch.bool), diagonal=1)
    same_family = family_ids[:, None] == family_ids[None, :]
    within = similarity[upper & same_family]
    between = similarity[upper & ~same_family]
    centered_within = centered_similarity[upper & same_family]
    centered_between = centered_similarity[upper & ~same_family]

    per_family: dict[str, Any] = {}
    centroids: dict[int, Tensor] = {}
    for family_id, family_name in FAMILY_NAMES.items():
        family_tokens = tokens[family_ids == family_id]
        if family_tokens.numel() == 0:
            continue
        centroids[family_id] = F.normalize(family_tokens.mean(dim=0), dim=0)
        per_family[family_name] = {
            "count": int(family_tokens.size(0)),
            "mean_l2_norm": float(family_tokens.norm(dim=-1).mean()),
            "std_l2_norm": float(family_tokens.norm(dim=-1).std(unbiased=False)),
        }

    centroid_similarity = {
        FAMILY_NAMES[left]: {
            FAMILY_NAMES[right]: float(torch.dot(centroids[left], centroids[right]))
            for right in centroids
        }
        for left in centroids
    }
    return {
        "num_tokens": int(num_tokens),
        "num_tokens_used_for_pairwise": int(tokens.size(0)),
        "within_family_cosine_similarity_mean": float(within.mean())
        if within.numel()
        else None,
        "between_family_cosine_similarity_mean": float(between.mean())
        if between.numel()
        else None,
        "within_family_centered_cosine_similarity_mean": float(centered_within.mean())
        if centered_within.numel()
        else None,
        "between_family_centered_cosine_similarity_mean": float(centered_between.mean())
        if centered_between.numel()
        else None,
        "family_separation_cosine": (
            float(within.mean() - between.mean())
            if within.numel() and between.numel()
            else None
        ),
        "family_separation_centered_cosine": (
            float(centered_within.mean() - centered_between.mean())
            if centered_within.numel() and centered_between.numel()
            else None
        ),
        "within_family_pair_count": int(within.numel()),
        "between_family_pair_count": int(between.numel()),
        "per_family": per_family,
        "family_centroid_cosine_similarity": centroid_similarity,
    }


def summarize_token_geometry(
    token_audit: dict[str, dict[str, dict[str, Tensor]]],
    token_type_names: tuple[str, ...],
) -> dict[str, Any]:
    """Summarize token geometry overall, by flow, and by token type."""
    by_flow: dict[str, Any] = {}
    all_token_chunks: list[Tensor] = []
    all_family_chunks: list[Tensor] = []
    all_type_chunks: list[Tensor] = []

    for flow_index, flow_name in enumerate(FLOW_NAMES):
        token_chunks: list[Tensor] = []
        family_chunks: list[Tensor] = []
        type_chunks: list[Tensor] = []
        for family_flows in token_audit.values():
            fields = family_flows[flow_name]
            if fields["tokens"].numel() == 0:
                continue
            tokens = fields["tokens"].reshape(-1, fields["tokens"].size(-1))
            family_ids = fields["family_ids"].reshape(-1)
            token_type_ids = fields["token_type_ids"].reshape(-1)
            token_chunks.append(tokens)
            family_chunks.append(family_ids)
            type_chunks.append(token_type_ids)
            all_token_chunks.append(tokens)
            all_family_chunks.append(family_ids)
            all_type_chunks.append(token_type_ids)

        by_token_type = {}
        if type_chunks:
            flow_tokens = torch.cat(token_chunks)
            flow_families = torch.cat(family_chunks)
            flow_types = torch.cat(type_chunks)
            for token_type_id, token_type_name in enumerate(token_type_names):
                selected = flow_types == token_type_id
                by_token_type[token_type_name] = _summarize_token_group(
                    [flow_tokens[selected]],
                    [flow_families[selected]],
                    seed=flow_index * 10 + token_type_id,
                )
        by_flow[flow_name] = {
            "all_token_types": _summarize_token_group(
                token_chunks, family_chunks, seed=flow_index
            ),
            "by_token_type": by_token_type,
        }

    all_tokens = (
        torch.cat(all_token_chunks)
        if all_token_chunks
        else torch.empty(0, 0)
    )
    all_families = (
        torch.cat(all_family_chunks)
        if all_family_chunks
        else torch.empty(0, dtype=torch.long)
    )
    all_types = (
        torch.cat(all_type_chunks)
        if all_type_chunks
        else torch.empty(0, dtype=torch.long)
    )
    all_by_type = {
        token_type_name: _summarize_token_group(
            [all_tokens[all_types == token_type_id]],
            [all_families[all_types == token_type_id]],
            seed=100 + token_type_id,
        )
        for token_type_id, token_type_name in enumerate(token_type_names)
        if all_types.numel() and (all_types == token_type_id).any()
    }
    return {
        "all_flows": _summarize_token_group(
            all_token_chunks, all_family_chunks, seed=100
        ),
        "by_token_type": all_by_type,
        "by_flow": by_flow,
    }


def evaluate_suite(
    model: KumoMetaTabular,
    evaluation_data: dict[str, list[dict[str, Any]]],
    *,
    args: argparse.Namespace,
    seed: int,
    phase_label: str,
) -> tuple[dict[str, dict[str, dict[str, Any]]], dict[str, Any], dict[str, Any]]:
    """Evaluate every target family and capture tokens from every auxiliary flow."""
    results: dict[str, dict[str, dict[str, Any]]] = {}
    token_audit: dict[str, Any] = {}
    for family_index, (family_name, batches) in enumerate(evaluation_data.items()):
        base_family_name, rho_label = family_name.split("__rho_", maxsplit=1)
        family_id = next(
            identifier
            for identifier, name in FAMILY_NAMES.items()
            if name == base_family_name
        )
        print(
            f"[{phase_label}] evaluating target family {base_family_name} "
            f"at rho={rho_label} ({len(batches) * args.batch_size} episodes)",
            flush=True,
        )
        family_metrics, family_tokens = evaluate_family(
            model,
            batches,
            target_family=family_id,
            args=args,
            token_audit_episodes=args.token_audit_episodes,
            seed=seed + family_index * 1000,
            phase_label=phase_label,
        )
        results[family_name] = family_metrics
        token_audit[family_name] = family_tokens
    geometry = summarize_token_geometry(
        token_audit, model.dataset_decoder.token_type_names
    )
    return results, token_audit, geometry


def clone_module_state(module: torch.nn.Module) -> dict[str, Tensor]:
    """Copy adapter state to CPU so separate arms start identically."""
    return {
        name: value.detach().cpu().clone()
        for name, value in module.state_dict().items()
    }


def clone_adapter_state(model: KumoMetaTabular) -> dict[str, dict[str, Tensor]]:
    state = {
        "dataset_decoder": clone_module_state(model.dataset_decoder),
        "auxiliary_attention": clone_module_state(model.auxiliary_attention),
    }
    if any(
        parameter.requires_grad
        for parameter in model.target_context_pooler.parameters()
    ):
        state["target_context_pooler"] = clone_module_state(
            model.target_context_pooler
        )
    return state


def load_adapter_state(
    model: KumoMetaTabular,
    state: dict[str, dict[str, Tensor]],
) -> None:
    model.dataset_decoder.load_state_dict(state["dataset_decoder"])
    model.auxiliary_attention.load_state_dict(state["auxiliary_attention"])
    if "target_context_pooler" in state:
        model.target_context_pooler.load_state_dict(
            state["target_context_pooler"]
        )


def train_regime(
    model: KumoMetaTabular,
    args: argparse.Namespace,
    device: torch.device,
    regime: str,
    initial_adapter_state: dict[str, dict[str, Tensor]],
    validation_batches: list[dict[str, Any]],
) -> tuple[
    dict[str, dict[str, Tensor]],
    list[float],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
    float,
]:
    """Train one arm and stop using a fixed validation bank, not noisy train loss."""
    load_adapter_state(model, initial_adapter_state)
    torch.manual_seed(args.seed + 20_000)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed + 20_000)
    data_generator = torch.Generator(device=device).manual_seed(args.seed + 1)
    family_generator = torch.Generator(device=device).manual_seed(args.seed + 2)

    model.train()
    model.backbone.eval()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate)
    family_tensor = torch.tensor(TRAIN_FAMILIES, device=device)
    losses: list[Tensor] = []
    gate_history: list[dict[str, Any]] = []
    task_trait_history: list[dict[str, Any]] = []
    validation_history: list[dict[str, Any]] = []
    start_time = time.perf_counter()

    best_adapter_state = clone_adapter_state(model)
    best_validation_loss = evaluate_validation_loss(
        model, validation_batches, args
    )
    best_step = 0
    stale_validation_checks = 0
    validation_history.append({"step": 0, "pinball_loss": best_validation_loss})

    print(
        f"\n=== decoder={model.decoder_variant} regime={regime} "
        f"initial_validation={best_validation_loss:.6f} ===",
        flush=True,
    )
    for step in range(1, args.steps + 1):
        model.train()
        model.backbone.eval()
        family_indices = torch.randint(
            len(TRAIN_FAMILIES),
            (args.batch_size,),
            device=device,
            generator=data_generator,
        )
        target_family_ids = family_tensor[family_indices]
        if regime == "matched_only":
            auxiliary_family_ids = target_family_ids[:, None].expand(
                -1, args.auxiliary_datasets
            )
        elif regime == "mixed":
            auxiliary_family_ids = sample_mixed_auxiliary_families(
                target_family_ids,
                args.auxiliary_datasets,
                TRAIN_FAMILIES,
                family_generator,
            )
        else:
            raise ValueError(f"Unknown training regime: {regime}")

        target_rho = sample_task_relatedness(
            args.batch_size, args.rho_values, device, data_generator
        )
        shared_latents = sample_episode_latents(
            args.batch_size, args.num_features, device, data_generator
        )

        # Keep the existing task traits, but correlate the target and auxiliary
        # latent coefficients/intercepts/interaction weights at the requested rho.
        target_num_columns = sample_feature_counts(
            args.batch_size, 1, args.min_num_features, args.num_features,
            device, data_generator,
        ).squeeze(1)
        auxiliary_num_columns = sample_feature_counts(
            args.batch_size, args.auxiliary_datasets,
            args.min_num_features, args.num_features, device, data_generator,
        )
        target_support_rows = sample_integer(
            args.min_target_support, args.target_support, device, data_generator
        )
        target_query_rows = sample_integer(
            args.min_target_query, args.target_query, device, data_generator
        )
        auxiliary_rows = sample_integer(
            args.min_auxiliary_rows, args.auxiliary_rows, device, data_generator
        )
        auxiliary_support_rows = sample_integer(
            args.min_auxiliary_support_rows,
            min(args.auxiliary_support_rows, auxiliary_rows - 1),
            device,
            data_generator,
        )

        x_auxiliary, categorical_mask_auxiliary = sample_auxiliary_inputs(
            args.batch_size,
            args.auxiliary_datasets,
            auxiliary_rows,
            args.num_features,
            device,
            data_generator,
            auxiliary_num_columns,
        )
        auxiliary_noise_std = sample_noise_levels(
            args.batch_size,
            args.auxiliary_datasets,
            args.noise_std_values,
            device,
            data_generator,
        )
        auxiliary_private_parameters = sample_label_parameters(
            x_auxiliary,
            data_generator,
            auxiliary_noise_std,
            interaction_probability=args.interaction_probability,
            num_columns=auxiliary_num_columns,
        )
        auxiliary_rho = target_rho[:, None].expand(
            -1, args.auxiliary_datasets
        ) * (auxiliary_family_ids == target_family_ids[:, None]).to(torch.float32)
        auxiliary_parameters = apply_shared_task_latents(
            auxiliary_private_parameters,
            shared_latents,
            auxiliary_rho,
        )
        y_auxiliary = render_labels(
            x_auxiliary, auxiliary_family_ids, auxiliary_parameters
        )

        target_noise_std = sample_noise_levels(
            args.batch_size, 1, args.noise_std_values, device, data_generator
        )
        (
            x_target,
            y_support,
            y_query,
            target_parameters,
        ) = sample_target(
            target_family_ids,
            target_support_rows,
            target_query_rows,
            args.num_features,
            args.support_range,
            device,
            data_generator,
            target_noise_std,
            interaction_probability=args.interaction_probability,
            num_columns=target_num_columns,
            shared_latents=shared_latents,
            coefficient_correlation=target_rho,
        )
        categorical_mask_target = torch.zeros(
            args.batch_size,
            args.num_features,
            dtype=torch.bool,
            device=device,
        )
        memory = encode_auxiliary_memory(
            model,
            x_aux=x_auxiliary,
            y_aux=y_auxiliary,
            categorical_mask_aux=categorical_mask_auxiliary,
            x_target=x_target,
            y_support=y_support,
            categorical_mask_target=categorical_mask_target,
            args=args,
            auxiliary_support_rows=auxiliary_support_rows,
            num_columns_aux=auxiliary_num_columns,
            num_columns_target=target_num_columns,
        )
        prediction = model(
            x=x_target,
            y=y_support,
            categorical_mask=categorical_mask_target,
            auxiliary_memory=memory,
            num_columns=target_num_columns,
        )
        loss = pinball_loss(prediction, y_query)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
        optimizer.step()
        losses.append(loss.detach())

        # Retain episode traits with every optimizer step for later auditing.
        task_trait_history.append(
            {
                "step": step,
                "target_family_id": target_family_ids.detach(),
                "auxiliary_family_id": auxiliary_family_ids.detach(),
                "target_num_features": target_num_columns.detach(),
                "auxiliary_num_features": auxiliary_num_columns.detach(),
                "target_support_rows": target_support_rows,
                "target_query_rows": target_query_rows,
                "auxiliary_rows": auxiliary_rows,
                "auxiliary_support_rows": auxiliary_support_rows,
                "target_noise_std": target_parameters["noise_std"][:, 0].detach(),
                "auxiliary_noise_std": auxiliary_parameters["noise_std"].detach(),
                "target_interaction": target_parameters["interaction_enabled"][:, 0].detach(),
                "auxiliary_interaction": auxiliary_parameters["interaction_enabled"].detach(),
                "target_interaction_feature_count": target_parameters[
                    "interaction_feature_count"
                ][:, 0].detach(),
                "auxiliary_interaction_feature_count": auxiliary_parameters[
                    "interaction_feature_count"
                ].detach(),
                "target_coefficient_correlation": target_rho.detach(),
                "auxiliary_coefficient_correlation": auxiliary_rho.detach(),
            }
        )

        should_log = (
            step == 1
            or step % args.log_interval == 0
            or step == args.steps
        )
        if should_log:
            gates = [float(layer.gate.detach()) for layer in model.auxiliary_attention]
            gate_history.append(
                {
                    "step": step,
                    "gates": gates,
                    "gradient_norm": float(gradient_norm.detach()),
                    "pinball_loss": float(loss.detach()),
                }
            )
            elapsed = time.perf_counter() - start_time
            print(
                f"[{regime}] step={step}/{args.steps} "
                f"pinball_loss={float(loss.detach()):.5f} "
                f"rho={target_rho.float().mean().item():.2f} "
                f"gates={[round(gate, 4) for gate in gates]} "
                f"grad_norm={float(gradient_norm.detach()):.3f} "
                f"elapsed={elapsed:.1f}s",
                flush=True,
            )

        if step % args.early_stopping_interval == 0 or step == args.steps:
            validation_loss = evaluate_validation_loss(
                model, validation_batches, args
            )
            validation_history.append(
                {"step": step, "pinball_loss": validation_loss}
            )
            improved = validation_loss < (
                best_validation_loss - args.early_stopping_min_delta
            )
            if improved:
                best_validation_loss = validation_loss
                best_step = step
                best_adapter_state = clone_adapter_state(model)
                stale_validation_checks = 0
            elif step >= args.early_stopping_min_steps:
                stale_validation_checks += 1

            print(
                f"[{regime}] validation step={step} "
                f"pinball_loss={validation_loss:.6f} "
                f"best={best_validation_loss:.6f}@{best_step} "
                f"stale={stale_validation_checks}/{args.early_stopping_patience}",
                flush=True,
            )
            if (
                args.early_stopping
                and step >= args.early_stopping_min_steps
                and stale_validation_checks >= args.early_stopping_patience
            ):
                print(
                    f"[{regime}] early stopping at step {step}; "
                    f"restoring step {best_step}",
                    flush=True,
                )
                break

    final_step = len(losses)
    if args.early_stopping:
        load_adapter_state(model, best_adapter_state)
        selected_state = best_adapter_state
    else:
        selected_state = clone_adapter_state(model)

    tensor_trait_keys = (
        "target_family_id",
        "auxiliary_family_id",
        "target_num_features",
        "auxiliary_num_features",
        "target_noise_std",
        "auxiliary_noise_std",
        "target_interaction",
        "auxiliary_interaction",
        "target_interaction_feature_count",
        "auxiliary_interaction_feature_count",
        "target_coefficient_correlation",
        "auxiliary_coefficient_correlation",
    )
    stacked_traits = {
        key: torch.stack([record[key] for record in task_trait_history], dim=0)
        .detach()
        .cpu()
        .tolist()
        for key in tensor_trait_keys
    }
    scalar_trait_keys = (
        "target_support_rows",
        "target_query_rows",
        "auxiliary_rows",
        "auxiliary_support_rows",
    )
    task_trait_records = []
    for step_index, record in enumerate(task_trait_history):
        trait_record = {"step": record["step"]}
        trait_record.update(
            {key: stacked_traits[key][step_index] for key in tensor_trait_keys}
        )
        trait_record.update(
            {key: record[key] for key in scalar_trait_keys}
        )
        task_trait_records.append(trait_record)

    early_stopping_summary = {
        "enabled": args.early_stopping,
        "stopped_early": final_step < args.steps,
        "steps_completed": final_step,
        "best_step": best_step if args.early_stopping else final_step,
        "best_validation_pinball_loss": best_validation_loss,
        "patience": args.early_stopping_patience,
        "validation_interval": args.early_stopping_interval,
        "minimum_steps": args.early_stopping_min_steps,
        "minimum_delta": args.early_stopping_min_delta,
    }
    return (
        selected_state,
        torch.stack(losses).cpu().tolist(),
        gate_history,
        task_trait_records,
        validation_history,
        early_stopping_summary,
        time.perf_counter() - start_time,
    )

def _run_metadata(device: torch.device) -> dict[str, Any]:
    """Capture runtime details needed to reproduce a local or Slurm run."""
    try:
        git_commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=2,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        git_commit = None

    return {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": socket.gethostname(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "git_commit": git_commit,
        "slurm_job_id": os.getenv("SLURM_JOB_ID"),
        "slurm_array_job_id": os.getenv("SLURM_ARRAY_JOB_ID"),
        "slurm_array_task_id": os.getenv("SLURM_ARRAY_TASK_ID"),
    }


def _json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        return value.tolist()
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=("small", "medium", "large"), default="small")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--auxiliary-datasets", type=int, default=6)
    parser.add_argument("--auxiliary-rows", type=int, default=80)
    parser.add_argument("--auxiliary-support-rows", type=int, default=64)
    parser.add_argument(
        "--rho-values",
        nargs="+",
        type=float,
        default=(0.0, 0.5, 0.9, 1.0),
        help="Target/auxiliary latent-parameter correlations sampled per training episode.",
    )
    parser.add_argument("--validation-episodes", type=int, default=64)
    parser.add_argument(
        "--early-stopping",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Stop using fixed validation tasks and restore the best validation checkpoint.",
    )
    parser.add_argument("--early-stopping-interval", type=int, default=25)
    parser.add_argument("--early-stopping-min-steps", type=int, default=150)
    parser.add_argument("--early-stopping-patience", type=int, default=6)
    parser.add_argument("--early-stopping-min-delta", type=float, default=1e-4)
    parser.add_argument(
        "--decoder-variants",
        nargs="+",
        choices=(
            "legacy",
            "single",
            "support",
            "two_query",
            "dual",
            "target",
            "target_dual",
        ),
        default=("dual",),
    )
    parser.add_argument("--target-support", type=int, default=32)
    parser.add_argument("--min-target-support", type=int, default=None)
    parser.add_argument("--target-query", type=int, default=64)
    parser.add_argument("--min-target-query", type=int, default=None)
    parser.add_argument(
        "--num-features", type=int, default=1,
        help="Maximum numerical feature width; each task samples its own logical feature count.",
    )
    parser.add_argument("--min-num-features", type=int, default=1)
    parser.add_argument("--min-auxiliary-rows", type=int, default=None)
    parser.add_argument("--min-auxiliary-support-rows", type=int, default=None)
    parser.add_argument("--support-range", type=float, default=1.0)
    parser.add_argument(
        "--noise-std-values",
        nargs="+",
        type=float,
        default=(0.0,),
        help="Discrete observation-noise levels sampled independently per task.",
    )
    parser.add_argument(
        "--noise-std",
        type=float,
        default=None,
        help="Legacy override: use one fixed noise level instead of --noise-std-values.",
    )
    parser.add_argument("--interaction-probability", type=float, default=0.0)
    parser.add_argument(
        "--eval-episodes", type=int, default=32,
        help="Number of evaluation episodes per target-family and rho combination.",
    )
    parser.add_argument("--token-audit-episodes", type=int, default=8)
    parser.add_argument("--bootstrap-replicates", type=int, default=1000)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--log-interval", type=int, default=25)
    parser.add_argument("--eval-log-interval", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--regimes",
        nargs="+",
        choices=("matched_only", "mixed"),
        default=("matched_only",),
    )
    parser.add_argument(
        "--output", type=Path, default=Path("kumo-meta-icl-results.pt")
    )
    args = parser.parse_args()
    # Existing maximum-count arguments remain usable; the corresponding
    # minimums default to conservative ranges and are clamped for smoke runs.
    if args.min_target_support is None:
        args.min_target_support = args.target_support
    if args.min_target_query is None:
        args.min_target_query = args.target_query
    if args.min_auxiliary_rows is None:
        args.min_auxiliary_rows = args.auxiliary_rows
    if args.min_auxiliary_support_rows is None:
        args.min_auxiliary_support_rows = args.auxiliary_support_rows
    if args.noise_std is not None:
        args.noise_std_values = (args.noise_std,)
    else:
        args.noise_std_values = tuple(args.noise_std_values)

    if args.batch_size < 2:
        parser.error("--batch-size must be at least 2")
    if args.auxiliary_datasets < 2:
        parser.error("--auxiliary-datasets must be at least 2")
    if args.eval_episodes < args.batch_size or args.eval_episodes % args.batch_size:
        parser.error("--eval-episodes must be >= batch-size and divisible by it")
    if (
        args.validation_episodes < args.batch_size
        or args.validation_episodes % args.batch_size
    ):
        parser.error(
            "--validation-episodes must be >= batch-size and divisible by it"
        )
    if not args.rho_values or any(
        not 0.0 <= value <= 1.0 for value in args.rho_values
    ):
        parser.error("--rho-values must be non-empty and every value must lie in [0, 1]")
    if len(set(args.rho_values)) != len(args.rho_values):
        parser.error("--rho-values must not contain duplicates")
    if (
        args.early_stopping_interval < 1
        or args.early_stopping_min_steps < 1
        or args.early_stopping_min_steps > args.steps
        or args.early_stopping_patience < 1
        or args.early_stopping_min_delta < 0
    ):
        parser.error(
            "Invalid early-stopping settings: require positive interval/min-steps/"
            "patience, min-steps <= steps, and non-negative min-delta"
        )
    if args.token_audit_episodes < 0 or args.token_audit_episodes > args.eval_episodes:
        parser.error("--token-audit-episodes must be between 0 and eval-episodes")
    if (
        args.min_target_support < 2
        or args.min_target_support > args.target_support
        or args.target_query < 1
        or args.min_target_query < 1
        or args.min_target_query > args.target_query
    ):
        parser.error(
            "Require 2 <= min-target-support <= target-support and "
            "1 <= min-target-query <= target-query"
        )
    if (
        args.auxiliary_support_rows < 2
        or args.auxiliary_support_rows >= args.auxiliary_rows
        or args.min_auxiliary_support_rows < 2
        or args.min_auxiliary_support_rows > args.auxiliary_support_rows
        or args.min_auxiliary_rows <= args.min_auxiliary_support_rows
        or args.min_auxiliary_rows > args.auxiliary_rows
    ):
        parser.error(
            "Require 2 <= min-auxiliary-support-rows <= auxiliary-support-rows, "
            "min-auxiliary-rows > min-auxiliary-support-rows, and "
            "auxiliary-rows > auxiliary-support-rows"
        )
    if not args.decoder_variants or len(set(args.decoder_variants)) != len(args.decoder_variants):
        parser.error("--decoder-variants must contain unique variants")
    if not 0 < args.support_range <= 1:
        parser.error("--support-range must be in (0, 1]")
    if (
        args.min_num_features < 1
        or args.num_features < args.min_num_features
    ):
        parser.error("Require 1 <= min-num-features <= num-features")
    if not args.noise_std_values or any(value < 0 for value in args.noise_std_values):
        parser.error("--noise-std-values must contain non-negative values")
    if not 0.0 <= args.interaction_probability <= 1.0:
        parser.error("--interaction-probability must be between 0 and 1")
    if args.steps < 1 or args.log_interval < 1 or args.eval_log_interval < 1:
        parser.error("--steps and log intervals must be positive")
    if args.bootstrap_replicates < 0:
        parser.error("--bootstrap-replicates must be non-negative")

    run_start = time.perf_counter()
    metadata = _run_metadata(torch.device(args.device))
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    print(f"loading pretrained Kumo regression backbone on {device}...", flush=True)
    kumo = KumoTabular(task=Task.regression, size=args.size, device=device)
    print("building fixed evaluation episodes by family and rho...", flush=True)
    evaluation_data = build_evaluation_data(args, device)
    print(
        f"building fixed validation bank ({args.validation_episodes} episodes)...",
        flush=True,
    )
    validation_batches = build_validation_data(args, device)

    decoder_experiments: dict[str, dict[str, dict[str, Any]]] = {}
    metrics_before_by_variant: dict[str, Any] = {}
    token_geometry_before_by_variant: dict[str, Any] = {}
    token_audit_before_by_variant: dict[str, Any] = {}
    runtime_by_variant: dict[str, Any] = {}
    token_type_names_by_variant: dict[str, list[str]] = {}
    trainable_parameter_counts_by_variant: dict[str, int] = {}

    for variant_index, decoder_variant in enumerate(args.decoder_variants):
        print(
            f"\n######## decoder variant: {decoder_variant} "
            f"({variant_index + 1}/{len(args.decoder_variants)}) ########",
            flush=True,
        )
        # Reset the seed so comparable modules start from reproducible initial
        # values. Each variant keeps its own architecture-specific state.
        torch.manual_seed(args.seed + 30_000)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(args.seed + 30_000)
        model = KumoMetaTabular(
            backbone=kumo.models[Task.regression],
            num_heads=8,
            freeze_backbone=True,
            decoder_variant=decoder_variant,
        ).to(device)
        initial_adapter_state = clone_adapter_state(model)
        token_type_names_by_variant[decoder_variant] = list(
            model.dataset_decoder.token_type_names
        )
        trainable_parameter_counts_by_variant[decoder_variant] = sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        )

        trainable_ids = {
            id(parameter)
            for parameter in model.parameters()
            if parameter.requires_grad
        }
        adapter_modules = [model.dataset_decoder, model.auxiliary_attention]
        if any(
            parameter.requires_grad
            for parameter in model.target_context_pooler.parameters()
        ):
            adapter_modules.append(model.target_context_pooler)
        adapter_ids = {
            id(parameter)
            for module in adapter_modules
            for parameter in module.parameters()
            if parameter.requires_grad
        }
        if trainable_ids != adapter_ids:
            raise RuntimeError(
                "Expected dataset_decoder, target_context_pooler, and "
                "auxiliary_attention to contain all trainable parameters."
            )

        start_eval = time.perf_counter()
        metrics_before, tokens_before, geometry_before = evaluate_suite(
            model,
            evaluation_data,
            args=args,
            seed=args.seed + 200_000,
            phase_label=f"before:{decoder_variant}",
        )
        print(
            f"initial evaluation for {decoder_variant} finished in "
            f"{time.perf_counter() - start_eval:.1f}s",
            flush=True,
        )
        metrics_before_by_variant[decoder_variant] = metrics_before
        token_geometry_before_by_variant[decoder_variant] = geometry_before
        token_audit_before_by_variant[decoder_variant] = tokens_before

        variant_experiments: dict[str, dict[str, Any]] = {}
        for regime in args.regimes:
            (
                adapter_state,
                training_losses,
                gate_history,
                training_task_traits,
                validation_history,
                early_stopping_summary,
                training_seconds,
            ) = train_regime(
                model,
                args,
                device,
                regime,
                initial_adapter_state,
                validation_batches,
            )
            start_eval = time.perf_counter()
            metrics_after, tokens_after, geometry_after = evaluate_suite(
                model,
                evaluation_data,
                args=args,
                seed=args.seed + 200_000,
                phase_label=f"after:{decoder_variant}:{regime}",
            )
            evaluation_seconds = time.perf_counter() - start_eval
            print(
                f"after[{decoder_variant}/{regime}] metrics: "
                f"{json.dumps(_json_safe(metrics_after), sort_keys=True)}",
                flush=True,
            )
            variant_experiments[regime] = {
                "metrics_after": metrics_after,
                "token_geometry_after": geometry_after,
                "token_audit_after": tokens_after,
                "training_losses": training_losses,
                "gate_history": gate_history,
                "training_task_traits": training_task_traits,
                "validation_history": validation_history,
                "early_stopping": early_stopping_summary,
                "training_seconds": training_seconds,
                "evaluation_seconds": evaluation_seconds,
                "dataset_decoder": adapter_state["dataset_decoder"],
                "target_context_pooler": adapter_state.get("target_context_pooler"),
                "auxiliary_attention": adapter_state["auxiliary_attention"],
            }
        decoder_experiments[decoder_variant] = variant_experiments
        runtime_by_variant[decoder_variant] = {
            "training_seconds": sum(
                result["training_seconds"]
                for result in variant_experiments.values()
            ),
            "evaluation_seconds": sum(
                result["evaluation_seconds"]
                for result in variant_experiments.values()
            ),
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "task": "regression",
        "run_metadata": metadata,
        "run_total_seconds": time.perf_counter() - run_start,
        "size": args.size,
        "seed": args.seed,
        "config": _json_safe(
            vars(args)
            | {
                "regimes": list(args.regimes),
                "decoder_variants": list(args.decoder_variants),
            }
        ),
        "family_id_to_name": {str(key): value for key, value in FAMILY_NAMES.items()},
        "family_definitions": {
            "fourier": "sin(pi*x) / pi",
            "linear": "x",
            "tanh": "tanh(2*x) / 2",
            "polynomial": "x - 0.35*x^3",
            "shifted_exponential": "exp(x) - 1 + 2.5",
        },
        "train_families": [FAMILY_NAMES[family] for family in TRAIN_FAMILIES],
        "held_out_families": [FAMILY_NAMES[family] for family in HELD_OUT_FAMILIES],
        "family_offset": {FAMILY_NAMES[SHIFTED_FAMILY]: SHIFTED_OFFSET},
        "auxiliary_flows": list(FLOW_NAMES),
        "rho_values": list(args.rho_values),
        "validation_episodes": args.validation_episodes,
        "evaluation_episodes_per_family_rho": args.eval_episodes,
        "evaluation_task_traits": {
            family_name: [batch["task_traits"] for batch in batches]
            for family_name, batches in evaluation_data.items()
        },
        "decoder_token_types": token_type_names_by_variant,
        "metrics_before_by_decoder_variant": metrics_before_by_variant,
        "token_geometry_before_by_decoder_variant": token_geometry_before_by_variant,
        "token_audit_before_by_decoder_variant": token_audit_before_by_variant,
        "decoder_experiments": decoder_experiments,
        "runtime_by_decoder_variant": runtime_by_variant,
        "trainable_parameter_counts_by_decoder_variant": (
            trainable_parameter_counts_by_variant
        ),
        # Backwards-compatible aliases expose the first requested decoder.
        "metrics_before": metrics_before_by_variant[args.decoder_variants[0]],
        "token_geometry_before": token_geometry_before_by_variant[args.decoder_variants[0]],
        "token_audit_before": token_audit_before_by_variant[args.decoder_variants[0]],
        "experiments": decoder_experiments[args.decoder_variants[0]],
        "torch_version": torch.__version__,
    }
    torch.save(payload, args.output)

    json_payload = {
        key: value
        for key, value in payload.items()
        if key not in (
            "token_audit_before_by_decoder_variant",
            "token_audit_before",
            "experiments",
            "decoder_experiments",
        )
    }
    json_payload["decoder_experiments"] = {
        variant: {
            regime: {
                "metrics_after": result["metrics_after"],
                "token_geometry_after": result["token_geometry_after"],
                "training_losses": result["training_losses"],
                "gate_history": result["gate_history"],
                "training_task_traits": result["training_task_traits"],
                "validation_history": result["validation_history"],
                "early_stopping": result["early_stopping"],
                "training_seconds": result["training_seconds"],
                "evaluation_seconds": result["evaluation_seconds"],
            }
            for regime, result in variant_results.items()
        }
        for variant, variant_results in decoder_experiments.items()
    }
    json_payload["experiments"] = json_payload["decoder_experiments"][
        args.decoder_variants[0]
    ]
    json_path = args.output.with_suffix(".json")
    json_path.write_text(json.dumps(_json_safe(json_payload), indent=2))
    print(f"saved detailed results and token audit to {args.output}", flush=True)
    print(f"saved metrics summary to {json_path}", flush=True)


if __name__ == "__main__":
    main()
