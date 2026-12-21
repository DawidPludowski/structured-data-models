# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Training-free, TabPFN-2.5-only meta-ICL experiment."""

from __future__ import annotations

import argparse
import json
import math
import platform
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

import tabpfn
from tabpfn import TabPFNRegressor
from tabpfn.constants import ModelVersion

FAMILY_NAMES = {
    0: "fourier",
    1: "linear",
    2: "tanh",
    3: "polynomial",
    4: "shifted_exponential",
}
TRAIN_FAMILIES = (0, 1, 2)
HELD_OUT_FAMILIES = (3, 4)
FLOW_NAMES = ("matched", "unrelated", "mixed", "shuffled")


def sample_latents(
    num_features: int, generator: torch.Generator, device: torch.device
) -> dict[str, Tensor]:
    """Sample coefficients and interaction weights for one synthetic task."""
    return {
        "coefficients": 0.6 * torch.randn(
            num_features, generator=generator, device=device
        ),
        "intercept": 0.2 * torch.randn((), generator=generator, device=device),
        "interaction_weights": 0.6 * torch.randn(
            num_features, generator=generator, device=device
        ),
    }


def mix_latents(
    shared: dict[str, Tensor], private: dict[str, Tensor], rho: float
) -> dict[str, Tensor]:
    """Mix task parameters while preserving marginal variance."""
    return {
        key: math.sqrt(rho) * shared[key]
        + math.sqrt(1.0 - rho) * private[key]
        for key in shared
    }


def family_basis(x: Tensor, family: int) -> Tensor:
    if family == 0:
        return torch.sin(torch.pi * x) / torch.pi
    if family == 1:
        return x
    if family == 2:
        return torch.tanh(2.0 * x) / 2.0
    if family == 3:
        return x - 0.35 * x.pow(3)
    return torch.exp(x) - 1.0


def render_task(
    x: Tensor,
    family: int,
    parameters: dict[str, Tensor],
    noise_std: float,
    interaction_probability: float,
    generator: torch.Generator,
) -> Tensor:
    basis = family_basis(x, family)
    y = (basis * parameters["coefficients"]).sum(dim=-1) / math.sqrt(
        x.size(-1)
    )
    interaction_enabled = (
        x.size(-1) > 1
        and bool(
            torch.rand((), generator=generator, device=x.device)
            < interaction_probability
        )
    )
    if interaction_enabled:
        projected = (
            x * parameters["interaction_weights"]
        ).sum(dim=-1) / math.sqrt(x.size(-1))
        y = torch.tanh(2.0 * projected) / 2.0
    if family == 4:
        y = y + 2.5
    y = y + parameters["intercept"]
    return y + noise_std * torch.randn(
        y.shape, generator=generator, device=x.device
    )


def make_task(
    family: int,
    rows: int,
    num_features: int,
    noise_std: float,
    interaction_probability: float,
    support_range: float,
    support_rows: int,
    shared: dict[str, Tensor],
    rho: float,
    generator: torch.Generator,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    x = -1.0 + 2.0 * torch.rand(
        rows, num_features, generator=generator, device=device
    )
    x[:support_rows] = x[:support_rows] * support_range
    parameters = mix_latents(
        shared, sample_latents(num_features, generator, device), rho
    )
    return x, render_task(
        x, family, parameters, noise_std, interaction_probability, generator
    )


def build_episode(
    args: argparse.Namespace,
    family: int,
    rho: float,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    """Build paired target and auxiliary tasks for all four conditions."""
    generator = torch.Generator(device=device).manual_seed(seed)
    shared = sample_latents(args.num_features, generator, device)
    target_x = -1.0 + 2.0 * torch.rand(
        args.target_support + args.target_query,
        args.num_features,
        generator=generator,
        device=device,
    )
    target_x[:args.target_support] *= args.support_range
    target_parameters = mix_latents(
        shared, sample_latents(args.num_features, generator, device), rho
    )
    y_target = render_task(
        target_x,
        family,
        target_parameters,
        args.noise_std,
        args.interaction_probability,
        generator,
    )
    x_target = target_x
    auxiliary_x: list[Tensor] = []
    auxiliary_y: dict[str, list[Tensor]] = {
        flow: [] for flow in FLOW_NAMES
    }
    auxiliary_families: dict[str, list[int]] = {
        flow: [] for flow in FLOW_NAMES
    }
    matched_auxiliary_parameters: list[dict[str, Tensor]] = []

    for index in range(args.auxiliary_datasets):
        x = -1.0 + 2.0 * torch.rand(
            args.auxiliary_rows,
            args.num_features,
            generator=generator,
            device=device,
        )
        private = sample_latents(args.num_features, generator, device)
        matched_auxiliary_parameters.append(
            mix_latents(shared, private, rho)
        )
        auxiliary_x.append(x)
        unrelated = [
            candidate for candidate in TRAIN_FAMILIES if candidate != family
        ]
        unrelated_family = unrelated[
            int(torch.randint(len(unrelated), (), generator=generator, device=device))
        ]
        flow_families = {
            "matched": family,
            "unrelated": unrelated_family,
            "mixed": family if index % 2 == 0 else unrelated_family,
            "shuffled": family,
        }
        for flow, aux_family in flow_families.items():
            if flow == "matched" or flow == "shuffled":
                parameters = matched_auxiliary_parameters[-1]
            else:
                task_rho = rho if aux_family == family else 0.0
                parameters = mix_latents(shared, private, task_rho)
            y = render_task(
                x,
                aux_family,
                parameters,
                args.noise_std,
                args.interaction_probability,
                generator,
            )
            auxiliary_y[flow].append(y)
            auxiliary_families[flow].append(aux_family)

        # Make shuffled condition a strict row-label permutation of matched,
        # without an additional draw of function parameters or observation noise.
        permutation = torch.randperm(
            args.auxiliary_rows, generator=generator, device=device
        )
        auxiliary_y["shuffled"][-1] = auxiliary_y["matched"][-1][permutation]

    return {
        "x_target": x_target,
        "y_target": y_target,
        "x_aux": auxiliary_x,
        "y_aux": auxiliary_y,
        "family_ids": auxiliary_families,
    }


def make_regressor(
    device: torch.device, random_state: int
) -> TabPFNRegressor:
    """Load the v2.5 checkpoint explicitly; never resolve the latest default."""
    model = TabPFNRegressor.create_default_for_version(
        ModelVersion.V2_5,
        n_estimators=1,
        device=str(device),
        fit_mode="fit_preprocessors",
        random_state=random_state,
        enable_torch_compile=False,
        show_progress_bar=False,
    )
    # TabPFN initializes its model members lazily during fit().  Do not
    # access model.models_ here: it does not exist until the first fit call.
    return model


def _freeze_fitted_models(model: TabPFNRegressor) -> None:
    """Freeze model members after fit() has initialized models_."""
    if not hasattr(model, "models_"):
        raise RuntimeError(
            "TabPFN model members are not initialized. Call fit() before "
            "freezing or accessing model.models_."
        )
    for architecture in model.models_:
        architecture.eval()
        for parameter in architecture.parameters():
            parameter.requires_grad_(False)


def _block_hidden(output: Any) -> Tensor:
    if not isinstance(output, tuple) or not isinstance(output[0], Tensor):
        raise TypeError("Expected TabPFN-2.5 block output to be (hidden, cache).")
    return output[0]


def extract_layerwise_tokens(
    model: TabPFNRegressor,
    x_support: Tensor,
    y_support: Tensor,
    x_query: Tensor,
) -> tuple[Tensor, dict[str, Any]]:
    """Extract one feature-group meta-row per TabPFN layer from support rows."""
    model.fit(
        x_support.detach().cpu().numpy(),
        y_support.detach().cpu().numpy(),
    )
    _freeze_fitted_models(model)
    architecture = model.models_[0]
    thinking_rows = architecture.add_thinking_rows.num_thinking_rows
    support_end = thinking_rows + x_support.shape[0]
    captures: list[list[Tensor]] = [[] for _ in architecture.blocks]
    hidden_shapes: list[list[int] | None] = [None for _ in architecture.blocks]

    def make_capture(layer_index: int):
        def capture(
            _module: nn.Module, inputs: tuple[Any, ...]
        ) -> None:
            # Capture the state entering this block, matching the point at which
            # the corresponding auxiliary token is inserted in the target block.
            hidden, _wrapped = _hidden_from_block_input(inputs[0])
            if hidden.ndim != 4:
                raise RuntimeError(
                    "Expected [batch, rows, feature-groups, width], "
                    f"got {tuple(hidden.shape)}"
                )
            if support_end > hidden.shape[1]:
                raise RuntimeError(
                    "Captured tensor does not contain all auxiliary support rows: "
                    f"support_end={support_end}, rows={hidden.shape[1]}"
                )
            # Preserve the feature-group axis, including the target cell.
            support_hidden = hidden[:, thinking_rows:support_end, :, :]
            captures[layer_index].append(
                support_hidden.mean(dim=(0, 1)).detach()
            )
            if hidden_shapes[layer_index] is None:
                hidden_shapes[layer_index] = list(hidden.shape)

        return capture

    handles = [
        block.register_forward_pre_hook(make_capture(layer_index))
        for layer_index, block in enumerate(architecture.blocks)
    ]
    try:
        # fit_preprocessors uses the full support+query forward path.
        model.predict(x_query.detach().cpu().numpy())
    finally:
        for handle in handles:
            handle.remove()

    missing = [
        index for index, layer_captures in enumerate(captures)
        if not layer_captures
    ]
    if missing:
        raise RuntimeError(
            "No auxiliary activations captured for TabPFN layers "
            f"{missing}; check the inference path and fit_mode."
        )

    layer_tokens = torch.stack(
        [torch.stack(layer_captures).mean(dim=0) for layer_captures in captures]
    )
    if layer_tokens.ndim != 3:
        raise RuntimeError(
            "Expected layer tokens [layers, feature-groups, width], got "
            f"{tuple(layer_tokens.shape)}"
        )
    return layer_tokens, {
        "num_layers": len(architecture.blocks),
        "thinking_rows": thinking_rows,
        "support_rows_pooled": int(x_support.shape[0]),
        "token_shape": list(layer_tokens.shape),
        "hidden_shapes": hidden_shapes,
        "token_norms": [float(token.norm().cpu()) for token in layer_tokens],
        "includes_target_cell": True,
    }


def _hidden_from_block_input(container: Any) -> tuple[Tensor, bool]:
    """Return a block's hidden tensor and whether it uses a list wrapper."""
    if isinstance(container, list):
        if len(container) != 1 or not isinstance(container[0], Tensor):
            raise TypeError("Expected a one-element hidden-state container.")
        return container[0], True
    if isinstance(container, Tensor):
        return container, False
    raise TypeError(
        f"Unsupported TabPFN block input container: {type(container).__name__}"
    )


def inject_layerwise_support_tokens(
    model: TabPFNRegressor,
    layer_tokens: Tensor,
    mode: str,
    scale: float,
    last_n_layers: int | None,
) -> list[Any]:
    """Insert one auxiliary meta-row per layer into the target support sequence.

    Persistent mode retains each inserted row in later layers. Layer-local mode
    removes the row after its own block, so it only participates in that layer.
    If last_n_layers is set, insertion is restricted to the final N ICL blocks.
    """
    if mode not in {"persistent", "layer_local"}:
        raise ValueError(f"Unsupported memory injection mode: {mode}")
    if scale < 0:
        raise ValueError(f"Memory token scale must be non-negative, got {scale}")
    if layer_tokens.ndim != 3:
        raise ValueError(
            "Expected layer_tokens [layers, feature-groups, width], got "
            f"{tuple(layer_tokens.shape)}"
        )

    handles: list[Any] = []
    for architecture in model.models_:
        num_layers = len(architecture.blocks)
        if last_n_layers is not None and not 1 <= last_n_layers <= num_layers:
            raise ValueError(
                f"--memory-last-icl-layers must be in [1, {num_layers}], "
                f"got {last_n_layers}"
            )
        first_injected_layer = (
            0 if last_n_layers is None else num_layers - last_n_layers
        )
        if layer_tokens.shape[0] != num_layers:
            raise ValueError(
                f"Got {layer_tokens.shape[0]} layer tokens for "
                f"{len(architecture.blocks)} TabPFN blocks."
            )
        if layer_tokens.shape[2] != architecture.embedding_dim:
            raise ValueError(
                f"Memory width {layer_tokens.shape[2]} != TabPFN width "
                f"{architecture.embedding_dim}"
            )

        for layer_index, block in enumerate(architecture.blocks):
            if layer_index < first_injected_layer:
                continue
            token_for_layer = layer_tokens[layer_index]

            def make_pre_hook(token: Tensor, index: int):
                def insert_support_row(
                    _module: nn.Module, inputs: tuple[Any, ...]
                ) -> tuple[Any, ...]:
                    if len(inputs) < 2:
                        raise RuntimeError(
                            "Unexpected TabPFN block call: expected hidden input "
                            "and single_eval_pos."
                        )
                    hidden, wrapped = _hidden_from_block_input(inputs[0])
                    original_eval_pos = int(inputs[1])
                    previous_tokens = (
                        index - first_injected_layer
                        if mode == "persistent"
                        else 0
                    )
                    insert_at = original_eval_pos + previous_tokens
                    if not 0 <= insert_at <= hidden.shape[1]:
                        raise RuntimeError(
                            "Invalid support insertion position: "
                            f"{insert_at} for {hidden.shape[1]} rows."
                        )
                    if hidden.shape[2:] != token.shape:
                        raise ValueError(
                            "Layer token shape does not match target hidden "
                            f"feature-group layout: token={tuple(token.shape)}, "
                            f"hidden={tuple(hidden.shape[2:])}. Ensure auxiliary "
                            "and target tasks use the same feature schema and "
                            "preprocessing seed."
                        )

                    row = (
                        token.to(device=hidden.device, dtype=hidden.dtype)
                        .mul(scale)
                        .view(1, 1, *token.shape)
                        .expand(hidden.shape[0], 1, -1, -1)
                    )
                    augmented = torch.cat(
                        (hidden[:, :insert_at], row, hidden[:, insert_at:]),
                        dim=1,
                    )
                    new_container = [augmented] if wrapped else augmented
                    return (new_container, insert_at + 1, *inputs[2:])

                return insert_support_row

            handles.append(
                block.register_forward_pre_hook(
                    make_pre_hook(token_for_layer, layer_index)
                )
            )

            if mode == "layer_local":
                def remove_support_row(
                    _module: nn.Module,
                    inputs: tuple[Any, ...],
                    output: Any,
                ) -> Any:
                    hidden = _block_hidden(output)
                    remove_at = int(inputs[1]) - 1
                    if not 0 <= remove_at < hidden.shape[1]:
                        raise RuntimeError(
                            "Invalid layer-local token removal position: "
                            f"{remove_at} for {hidden.shape[1]} rows."
                        )
                    restored = torch.cat(
                        (hidden[:, :remove_at], hidden[:, remove_at + 1 :]),
                        dim=1,
                    )
                    return (restored, *output[1:])

                handles.append(block.register_forward_hook(remove_support_row))
    return handles


def predict_target(
    model: TabPFNRegressor,
    x_query: Tensor,
    layer_tokens: Tensor | None,
    injection_mode: str,
    memory_scale: float,
    memory_last_icl_layers: int | None,
) -> np.ndarray:
    """Run the frozen target model, optionally adding layer-wise support rows."""
    handles: list[Any] = []
    try:
        if layer_tokens is not None and memory_scale > 0:
            handles = inject_layerwise_support_tokens(
                model,
                layer_tokens,
                injection_mode,
                memory_scale,
                memory_last_icl_layers,
            )
        prediction = model.predict(x_query.detach().cpu().numpy())
    finally:
        for handle in handles:
            handle.remove()
    return np.asarray(prediction, dtype=np.float64).reshape(-1)


def metric_row(prediction: np.ndarray, target: Tensor) -> dict[str, float]:
    error = prediction.reshape(-1) - target.detach().cpu().numpy().reshape(-1)
    return {
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mae": float(np.mean(np.abs(error))),
        "bias": float(np.mean(error)),
    }


def evaluate_episode(
    episode: dict[str, Any],
    args: argparse.Namespace,
    device: torch.device,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    x_target = episode["x_target"]
    y_target = episode["y_target"]
    x_support = x_target[: args.target_support]
    y_support = y_target[: args.target_support]
    x_query = x_target[args.target_support :]
    y_query = y_target[args.target_support :]

    target_model = make_regressor(device, seed)
    target_model.fit(
        x_support.detach().cpu().numpy(),
        y_support.detach().cpu().numpy(),
    )
    _freeze_fitted_models(target_model)
    baseline = predict_target(
        target_model,
        x_query,
        None,
        args.memory_injection,
        args.memory_scale,
        args.memory_last_icl_layers,
    )
    metrics = {"baseline": metric_row(baseline, y_query)}
    audit: dict[str, Any] = {}

    for flow in FLOW_NAMES:
        tokens, extraction = [], []
        for x_aux, y_aux in zip(
            episode["x_aux"], episode["y_aux"][flow], strict=True
        ):
            support = args.auxiliary_support_rows
            layer_tokens, details = extract_layerwise_tokens(
                # Keep the feature-group ordering aligned with the target model.
                make_regressor(device, seed),
                x_aux[:support],
                y_aux[:support],
                x_aux[support:],
            )
            tokens.append(layer_tokens)
            extraction.append(details)
        token_stack = torch.stack(tokens)
        memory = token_stack.mean(dim=0)
        prediction = predict_target(
            target_model,
            x_query,
            memory,
            args.memory_injection,
            args.memory_scale,
            args.memory_last_icl_layers,
        )
        metrics[flow] = metric_row(prediction, y_query)
        audit[flow] = {
            "layer_tokens": token_stack.detach().cpu(),
            "pooled_layer_tokens": memory.detach().cpu(),
            "extraction": extraction,
            "family_ids": episode["family_ids"][flow],
        }
    return metrics, audit


def _git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=2,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def run(args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")
    started = time.perf_counter()
    task_families = (*TRAIN_FAMILIES, *HELD_OUT_FAMILIES)
    results: dict[str, Any] = {}
    audits: dict[str, Any] = {}
    total = len(task_families) * len(args.rho_values) * args.episodes
    completed = 0

    for family_index, family in enumerate(task_families):
        for rho_index, rho in enumerate(args.rho_values):
            key = f"{FAMILY_NAMES[family]}__rho_{rho:g}"
            per_condition = {name: [] for name in ("baseline", *FLOW_NAMES)}
            family_audit = []
            for episode_index in range(args.episodes):
                episode_seed = (
                    args.seed
                    + family_index * 100_000
                    + rho_index * 10_000
                    + episode_index * 100
                )
                episode = build_episode(
                    args, family, float(rho), episode_seed, device
                )
                metric, audit = evaluate_episode(
                    episode, args, device, episode_seed
                )
                for name, value in metric.items():
                    per_condition[name].append(value)
                family_audit.append(audit)
                completed += 1
                if completed % args.log_interval == 0 or completed == total:
                    print(
                        f"[{completed}/{total}] {key}: "
                        f"baseline RMSE={metric['baseline']['rmse']:.4f}, "
                        f"matched RMSE={metric['matched']['rmse']:.4f}",
                        flush=True,
                    )
            results[key] = {
                condition: {
                    name: float(np.mean([row[name] for row in rows]))
                    for name in ("rmse", "mae", "bias")
                }
                | {"episode_values": rows}
                for condition, rows in per_condition.items()
            }
            audits[key] = family_audit

    config = vars(args) | {
        "rho_values": list(args.rho_values),
        # argparse stores --output as pathlib.Path; keep result metadata JSON-safe.
        "output": str(args.output),
    }
    return {
        "metadata": {
            "model": "TabPFN-2.5 regression",
            "model_version": ModelVersion.V2_5.value,
            "n_estimators": 1,
            "training_free": True,
            "trainable_parameters": 0,
            "device": str(device),
            "torch_version": torch.__version__,
            "tabpfn_version": getattr(tabpfn, "__version__", "unknown"),
            "python_version": platform.python_version(),
            "git_commit": _git_commit(),
            "elapsed_seconds": time.perf_counter() - started,
            "feature_group_readout": (
                "mean over auxiliary support rows, retaining all feature groups "
                "including the target cell"
            ),
            "memory_injection": args.memory_injection,
            "memory_last_icl_layers": args.memory_last_icl_layers,
            "memory_injection_description": (
                "one auxiliary meta-row per layer inserted into the support "
                "sequence; persistent rows remain in later layers"
                if args.memory_injection == "persistent"
                else "one auxiliary meta-row inserted into the support sequence "
                "for its layer only, then removed before the next layer"
            ),
        },
        "config": config,
        "results": results,
        "memory_audit": audits,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--num-features", type=int, default=1)
    parser.add_argument("--target-support", type=int, default=16)
    parser.add_argument("--target-query", type=int, default=16)
    parser.add_argument("--auxiliary-datasets", type=int, default=2)
    parser.add_argument("--auxiliary-rows", type=int, default=32)
    parser.add_argument("--auxiliary-support-rows", type=int, default=16)
    parser.add_argument(
        "--rho-values", nargs="+", type=float, default=(0.0, 0.5, 1.0)
    )
    parser.add_argument("--noise-std", type=float, default=0.0)
    parser.add_argument("--interaction-probability", type=float, default=0.0)
    parser.add_argument("--support-range", type=float, default=1.0)
    parser.add_argument(
        "--memory-injection",
        choices=("persistent", "layer_local"),
        default="layer_local",
        help=(
            "persistent: retain each layer's meta-row in subsequent layers; "
            "layer_local: remove each meta-row after its own layer"
        ),
    )
    parser.add_argument(
        "--memory-last-icl-layers",
        type=int,
        default=None,
        help=(
            "Insert meta-tokens only in the final N ICL transformer blocks; "
            "default: all blocks"
        ),
    )
    parser.add_argument(
        "--memory-scale",
        type=float,
        default=1.0,
        help="Multiplicative scale applied to each inserted support meta-row (>= 0).",
    )
    parser.add_argument("--log-interval", type=int, default=1)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("runs/tabpfn_training_free_meta_icl/results.pt"),
    )
    args = parser.parse_args()
    if args.episodes < 1 or args.num_features < 1:
        parser.error("--episodes and --num-features must be positive")
    if args.target_support < 2 or args.target_query < 1:
        parser.error("Require target-support >= 2 and target-query >= 1")
    if not 2 <= args.auxiliary_support_rows < args.auxiliary_rows:
        parser.error("Require 2 <= auxiliary-support-rows < auxiliary-rows")
    if not args.rho_values or any(
        not 0 <= rho <= 1 for rho in args.rho_values
    ):
        parser.error("--rho-values must be non-empty values in [0, 1]")
    if args.memory_scale < 0:
        parser.error("--memory-scale must be non-negative")
    if (
        args.memory_last_icl_layers is not None
        and args.memory_last_icl_layers < 1
    ):
        parser.error("--memory-last-icl-layers must be >= 1")

    payload = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output)
    summary = {
        "metadata": payload["metadata"],
        "config": payload["config"],
        "results": {
            key: {
                condition: {
                    metric: value
                    for metric, value in metrics.items()
                    if metric != "episode_values"
                }
                for condition, metrics in conditions.items()
            }
            for key, conditions in payload["results"].items()
        },
    }
    args.output.with_suffix(".json").write_text(
        json.dumps(summary, indent=2)
    )
    print(f"Saved result tensors to {args.output}")
    print(f"Saved summary to {args.output.with_suffix('.json')}")


if __name__ == "__main__":
    main()
