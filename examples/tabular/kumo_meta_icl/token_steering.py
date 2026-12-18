# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Test whether a free token can steer frozen Kumo predictions toward two functions.

This is an oracle controllability experiment: the dense query labels are used
only as the optimization target for the token. No decoder or auxiliary dataset
encoder is instantiated.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
from torch import Tensor, nn

from sdm import Task
from sdm.models.kumo.tabular.model import KumoTabular

QUANTILE_LEVELS = torch.linspace(0.001, 0.999, 999)
QUANTILE_INDICES = {"q10": 99, "q50": 499, "q90": 899}
INJECTION_MODES = ("direct_add",)
TOKEN_LAYOUTS = ("shared",)
TARGETS = ("sin", "linear")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=("small", "medium", "large"), default="small")
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=(0, 1, 2))
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--learning-rate", type=float, default=1e-2)
    parser.add_argument("--token-init-std", type=float, default=0.02)
    parser.add_argument("--support-points", type=int, default=7)
    parser.add_argument("--support-limit", type=float, default=math.pi / 6)
    parser.add_argument("--query-points", type=int, default=401)
    parser.add_argument("--preprocessing-seed", type=int, default=1729)
    parser.add_argument("--log-interval", type=int, default=25)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("runs/kumo_meta_icl_token_steering/results.pt"),
    )
    args = parser.parse_args()

    if args.steps < 1:
        parser.error("--steps must be positive")
    if args.learning_rate <= 0:
        parser.error("--learning-rate must be positive")
    if args.token_init_std <= 0:
        parser.error("--token-init-std must be positive")
    if args.support_points < 3 or args.support_points % 2 == 0:
        parser.error("--support-points must be an odd integer >= 3")
    if args.query_points <= args.support_points:
        parser.error("--query-points must exceed --support-points")
    if args.support_limit <= 0:
        parser.error("--support-limit must be positive")
    if args.log_interval < 1:
        parser.error("--log-interval must be positive")
    if not args.seeds:
        parser.error("At least one seed is required")
    return args


def make_episode(
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Tensor | float]:
    """Build ambiguous support and dense query targets on the same domain."""
    x_support = torch.linspace(
        -args.support_limit, args.support_limit, args.support_points,
        device=device, dtype=torch.float32,
    )
    y_sin_support = torch.sin(torch.pi * x_support)
    y_linear_support = x_support
    y_support = 0.5 * (y_sin_support + y_linear_support)

    x_query = torch.linspace(
        -args.support_limit, args.support_limit, args.query_points,
        device=device, dtype=torch.float32,
    )
    y_query = {"sin": torch.sin(torch.pi * x_query), "linear": x_query}
    support_rmse = {
        "sin": torch.sqrt(torch.mean((y_support - y_sin_support).square())),
        "linear": torch.sqrt(torch.mean((y_support - y_linear_support).square())),
    }

    # The SDM default target recipe uses population standardization. Keep these
    # statistics for standardized loss reporting; pass raw data to Kumo.
    y_mean = y_support.mean()
    y_scale = y_support.std(unbiased=False).clamp_min(1e-6)
    return {
        "x_support": x_support, "y_support": y_support, "x_query": x_query,
        "y_query_sin": y_query["sin"], "y_query_linear": y_query["linear"],
        "y_mean": y_mean, "y_scale": y_scale,
        "support_rmse_sin": support_rmse["sin"],
        "support_rmse_linear": support_rmse["linear"],
        "support_max_abs_function_gap": torch.max(torch.abs(y_sin_support-y_linear_support)),
        "query_max_abs_function_gap": torch.max(torch.abs(y_query["sin"]-y_query["linear"])),
    }


def pinball_loss(prediction: Tensor, target: Tensor) -> Tensor:
    """Kumo regression objective: mean pinball loss over 999 quantile levels."""
    levels = QUANTILE_LEVELS.to(device=prediction.device, dtype=prediction.dtype)
    difference = target.unsqueeze(-1) - prediction
    return torch.maximum(levels * difference, (levels - 1.0) * difference).mean()


def quantile_matrix(
    prediction: Tensor,
    expected_queries: int | None = None,
) -> Tensor:
    """Reduce a leading prediction-member axis to [queries, quantiles].

    Kumo's default regression output aggregation uses a 20% trimmed mean.
    Apply that aggregation if the public forward returns multiple prediction
    members, then validate the query and quantile dimensions.
    """
    if prediction.ndim == 3:
        if prediction.size(-1) != 999:
            raise ValueError(
                f"Expected 999 quantiles, got shape {tuple(prediction.shape)}"
            )
        if expected_queries is not None and prediction.size(1) != expected_queries:
            raise ValueError(
                f"Expected {expected_queries} queries in Kumo output, "
                f"got shape {tuple(prediction.shape)}"
            )
        if prediction.size(0) > 1:
            cut = int(0.2 * prediction.size(0))
            ordered = prediction.sort(dim=0).values
            if cut:
                ordered = ordered[cut:-cut]
            prediction = ordered.mean(dim=0)
        else:
            prediction = prediction[0]
    if prediction.ndim != 2 or prediction.size(-1) != 999:
        raise ValueError(
            "Expected [num_queries, 999] quantiles after aggregation, "
            f"got {tuple(prediction.shape)}"
        )
    if expected_queries is not None and prediction.size(0) != expected_queries:
        raise ValueError(
            f"Expected {expected_queries} query rows, got {tuple(prediction.shape)}"
        )
    return prediction


def compact_quantiles(prediction: Tensor) -> dict[str, Tensor]:
    prediction = quantile_matrix(prediction)
    return {
        name: prediction[:, index].detach().float().cpu()
        for name, index in QUANTILE_INDICES.items()
    }


def standardized_pinball_loss(
    prediction: Tensor, target_original: Tensor, y_mean: Tensor, y_scale: Tensor
) -> Tensor:
    prediction = quantile_matrix(prediction)
    return pinball_loss(
        (prediction - y_mean) / y_scale,
        (target_original - y_mean) / y_scale,
    )


def prediction_metrics(
    prediction: Tensor,
    target_original: Tensor,
    y_mean: Tensor,
    y_scale: Tensor,
    baseline_median_original: Tensor,
) -> dict[str, float]:
    prediction = quantile_matrix(prediction)
    loss = standardized_pinball_loss(prediction, target_original, y_mean, y_scale)
    median_original = prediction[:, QUANTILE_INDICES["q50"]].float()
    error = median_original - target_original
    return {
        "pinball_loss_standardized": float(loss.detach()),
        "rmse_q50": float(torch.sqrt(torch.mean(error.square())).detach()),
        "mae_q50": float(torch.mean(torch.abs(error)).detach()),
        "bias_q50": float(torch.mean(error).detach()),
        "mean_abs_change_from_baseline": float(
            torch.mean(torch.abs(median_original - baseline_median_original)).detach()
        ),
    }


def make_initial_token(
    channels: int,
    layers: int,
    layout: str,
    seed: int,
    std: float,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    """Create one random base token; per-layer mode starts with copies of it."""
    generator = torch.Generator(device=device).manual_seed(seed)
    base = torch.randn(
        1, 1, channels, device=device, dtype=dtype, generator=generator
    ) * std
    if layout == "shared":
        return base
    if layout == "per_layer":
        return base.expand(layers, -1, -1).clone()
    raise ValueError(f"Unknown token layout: {layout}")


@contextmanager
def token_hooks(backbone: nn.Module, tokens: Tensor) -> Iterator[None]:
    """Add one shared token after every frozen Kumo ICL layer."""
    if tokens.shape[0] != 1:
        raise ValueError("Shared layout must contain exactly one token")
    handles = []
    for layer in backbone.icl_block.layers:
        def hook(_module: nn.Module, _inputs: tuple[Any, ...], output: Tensor) -> Tensor:
            if not isinstance(output, Tensor):
                raise TypeError(f"Expected Tensor ICL output, got {type(output).__name__}")
            return output + tokens.expand(output.size(0), -1, -1)
        handles.append(layer.register_forward_hook(hook))
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def run_icl(
    model: KumoTabular,
    backbone: nn.Module,
    x_support: Tensor,
    y_support: Tensor,
    x_query: Tensor,
    *,
    tokens: Tensor | None = None,
    preprocessing_seed: int = 1729,
) -> Tensor:
    """Run Kumo through its public API and default preprocessing recipe.

    A fresh generator with the same seed keeps the recipe's randomized sign
    flips fixed over all token updates. Requiring gradients on the query input
    activates SDM's differentiable forward path for the injected token.
    """
    query = x_query.reshape(-1, 1).detach().clone()
    if tokens is not None and torch.is_grad_enabled():
        query.requires_grad_(True)
    generator = torch.Generator(device=query.device).manual_seed(preprocessing_seed)
    kwargs = {
        "x_context": x_support.reshape(-1, 1),
        "y_context": y_support.reshape(-1, 1),
        "x_query": query,
        "num_estimators": 1,
        "generator": generator,
    }
    if tokens is None:
        output = model(**kwargs)
    else:
        with token_hooks(backbone, tokens):
            output = model(**kwargs)
    raw_prediction = output.numerical
    if (
        tokens is None
        and raw_prediction.ndim == 3
        and raw_prediction.size(0) > 1
    ):
        print(
            f"Kumo returned {raw_prediction.size(0)} prediction members; "
            "using its default 20% trimmed-mean regression aggregation.",
            flush=True,
        )
    return quantile_matrix(
        raw_prediction,
        expected_queries=x_query.numel(),
    )



def compute_prediction_metrics(
    prediction: Tensor,
    target_original: Tensor,
    episode: dict[str, Tensor | float],
    baseline_median_original: Tensor,
) -> dict[str, float]:
    return prediction_metrics(
        prediction, target_original,
        episode["y_mean"],  # type: ignore[arg-type]
        episode["y_scale"],  # type: ignore[arg-type]
        baseline_median_original,
    )



def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    torch.set_grad_enabled(True)
    torch.manual_seed(0)
    np.random.seed(0)

    print(f"Loading Kumo Tabular-{args.size} on {device} ...", flush=True)
    kumo = KumoTabular(task=Task.regression, size=args.size, device=device)
    backbone = kumo.models[Task.regression]
    backbone.eval()
    for parameter in backbone.parameters():
        parameter.requires_grad_(False)

    reference = next(backbone.parameters())
    dtype = reference.dtype
    channels = backbone.icl_block.head[0].in_features
    num_layers = len(backbone.icl_block.layers)

    episode = make_episode(args, device)
    x_support = episode["x_support"]  # type: ignore[assignment]
    y_support = episode["y_support"]  # type: ignore[assignment]
    x_query = episode["x_query"]  # type: ignore[assignment]

    with torch.no_grad():
        baseline_quantiles = run_icl(
            kumo, backbone, x_support, y_support, x_query,
            preprocessing_seed=args.preprocessing_seed,
        )
        repeated_baseline = run_icl(
            kumo, backbone, x_support, y_support, x_query,
            preprocessing_seed=args.preprocessing_seed,
        )
    if not torch.allclose(baseline_quantiles, repeated_baseline, atol=1e-6, rtol=1e-6):
        raise RuntimeError("Kumo default-recipe preprocessing is not deterministic")

    query_count = int(episode["x_query"].numel())  # type: ignore[union-attr]
    baseline_median_original = quantile_matrix(baseline_quantiles)[:, QUANTILE_INDICES["q50"]].float()
    baseline_predictions = compact_quantiles(baseline_quantiles)
    baseline_metrics = {}
    for target_name in TARGETS:
        target_original = episode[f"y_query_{target_name}"]
        baseline_metrics[target_name] = compute_prediction_metrics(
            baseline_quantiles, target_original,  # type: ignore[arg-type]
            episode, baseline_median_original,
        )

    support_rmse = {
        name: float(episode[f"support_rmse_{name}"])  # type: ignore[arg-type]
        for name in TARGETS
    }
    print(
        "Support ambiguity: "
        f"RMSE-to-sin={support_rmse['sin']:.6f}, "
        f"RMSE-to-linear={support_rmse['linear']:.6f}",
        flush=True,
    )
    print(
        "Function separation: "
        f"support max gap={float(episode['support_max_abs_function_gap']):.6f}, "
        f"query max gap={float(episode['query_max_abs_function_gap']):.6f}",
        flush=True,
    )

    payload: dict[str, Any] = {
        "metadata": {
            "model": f"KumoTabular-{args.size}",
            "device": str(device),
            "torch_version": torch.__version__,
            "python_version": platform.python_version(),
            "git_commit": _git_commit(),
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "num_layers": num_layers,
            "channels": channels,
            "query_count": query_count,
            "quantile_levels": 999,
            "prediction_member_aggregation": "20% trimmed mean when a leading member axis is returned",
            "note": (
                "Oracle controllability test: dense query labels optimize a shared "
                "token. Kumo remains frozen; the public SDM preprocessing and "
                "output postprocessing pipeline is applied."
            ),
        },
        "config": {
            "size": args.size,
            "seeds": list(args.seeds),
            "steps": args.steps,
            "learning_rate": args.learning_rate,
            "token_init_std": args.token_init_std,
            "support_points": args.support_points,
            "support_limit": args.support_limit,
            "query_points": args.query_points,
            "num_estimators": 1,
            "preprocessing_seed": args.preprocessing_seed,
            "inference_path": "KumoTabular public forward with default_recipe",
            "log_interval": args.log_interval,
        },
        "data": {
            key: value.detach().cpu() if isinstance(value, Tensor) else value
            for key, value in episode.items()
        },
        "baseline": {
            "predictions": baseline_predictions,
            "target_metrics": baseline_metrics,
        },
        "runs": {},
    }

    for seed in args.seeds:
        print(f"\n=== token initialization seed {seed} ===", flush=True)
        seed_key = str(seed)
        payload["runs"][seed_key] = {}

        # One initial vector is shared across every ICL layer.
        base_token = make_initial_token(
            channels=channels,
            layers=num_layers,
            layout="shared",
            seed=seed,
            std=args.token_init_std,
            device=device,
            dtype=dtype,
        )

        for injection in INJECTION_MODES:
            for layout in TOKEN_LAYOUTS:
                config_key = f"{injection}/{layout}"
                initial_values = (
                    base_token.clone()
                    if layout == "shared"
                    else base_token.expand(num_layers, -1, -1).clone()
                )
                initial_parameter = nn.Parameter(initial_values.clone())

                with torch.no_grad():
                    initial_prediction = run_icl(
                        kumo,
                        backbone,
                        x_support,
                        y_support,
                        x_query,
                        tokens=initial_parameter,
                        preprocessing_seed=args.preprocessing_seed,
                    )

                initial_target_metrics = {}
                for target_name in TARGETS:
                    initial_target_metrics[target_name] = compute_prediction_metrics(
                        initial_prediction,
                        episode[f"y_query_{target_name}"],  # type: ignore[arg-type]
                        episode,
                        baseline_median_original,
                    )

                config_record: dict[str, Any] = {
                    "initial": {
                        "predictions": compact_quantiles(initial_prediction),
                        "target_metrics": initial_target_metrics,
                        "token": initial_parameter.detach().cpu().clone(),
                    },
                    "targets": {},
                }

                for target_name in TARGETS:
                    target_original = episode[f"y_query_{target_name}"]

                    # Reset to the exact same initial token for each target.
                    tokens = nn.Parameter(initial_values.clone())
                    optimizer = torch.optim.AdamW(
                        [tokens],
                        lr=args.learning_rate,
                        weight_decay=0.0,
                    )
                    history: list[dict[str, float]] = []

                    with torch.no_grad():
                        initial_loss = float(
                            standardized_pinball_loss(
                                initial_prediction, target_original,  # type: ignore[arg-type]
                                episode["y_mean"],  # type: ignore[arg-type]
                                episode["y_scale"],  # type: ignore[arg-type]
                            )
                        )
                    history.append(
                        {
                            "step": 0.0,
                            "pinball_loss_standardized": initial_loss,
                            "token_norm": float(tokens.detach().norm()),
                        }
                    )

                    start_time = time.perf_counter()
                    for step in range(1, args.steps + 1):
                        optimizer.zero_grad(set_to_none=True)
                        prediction = run_icl(
                            kumo,
                            backbone,
                            x_support,
                            y_support,
                            x_query,
                            tokens=tokens,
                            preprocessing_seed=args.preprocessing_seed,
                        )
                        loss = standardized_pinball_loss(
                            prediction, target_original,  # type: ignore[arg-type]
                            episode["y_mean"],  # type: ignore[arg-type]
                            episode["y_scale"],  # type: ignore[arg-type]
                        )
                        if not torch.isfinite(loss):
                            raise RuntimeError(
                                f"Non-finite loss at {config_key}/{target_name}, "
                                f"seed={seed}, step={step}"
                            )
                        loss.backward()
                        if tokens.grad is None:
                            raise RuntimeError("Token received no gradient")
                        optimizer.step()

                        if (
                            step % args.log_interval == 0
                            or step == args.steps
                        ):
                            with torch.no_grad():
                                current_prediction = run_icl(
                                    kumo,
                                    backbone,
                                    x_support,
                                    y_support,
                                    x_query,
                                    tokens=tokens,
                                    preprocessing_seed=args.preprocessing_seed,
                                )
                                current_loss = float(
                                    standardized_pinball_loss(
                                        current_prediction, target_original,  # type: ignore[arg-type]
                                        episode["y_mean"],  # type: ignore[arg-type]
                                        episode["y_scale"],  # type: ignore[arg-type]
                                    )
                                )
                            history.append(
                                {
                                    "step": float(step),
                                    "pinball_loss_standardized": current_loss,
                                    "token_norm": float(tokens.detach().norm()),
                                }
                            )
                            print(
                                f"[{config_key}/{target_name}] "
                                f"seed={seed} step={step}/{args.steps} "
                                f"pinball={current_loss:.6f} "
                                f"token_norm={float(tokens.detach().norm()):.3f}",
                                flush=True,
                            )

                    with torch.no_grad():
                        final_prediction = run_icl(
                            kumo,
                            backbone,
                            x_support,
                            y_support,
                            x_query,
                            tokens=tokens,
                            preprocessing_seed=args.preprocessing_seed,
                        )
                    final_metrics = compute_prediction_metrics(
                        final_prediction, target_original,  # type: ignore[arg-type]
                        episode, baseline_median_original,
                    )
                    final_metrics["optimization_seconds"] = (
                        time.perf_counter() - start_time
                    )
                    final_metrics["token_norm"] = float(tokens.detach().norm())

                    config_record["targets"][target_name] = {
                        "token": tokens.detach().cpu().clone(),
                        "predictions": compact_quantiles(final_prediction),
                        "metrics": final_metrics,
                        "history": history,
                    }

                payload["runs"][seed_key][config_key] = config_record

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output)

    summary = make_json_summary(payload)
    json_path = args.output.with_suffix(".json")
    json_path.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved tensor results: {args.output}")
    print(f"Saved JSON summary: {json_path}")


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


def make_json_summary(payload: dict[str, Any]) -> dict[str, Any]:
    """Return a JSON-friendly summary without copying tensor predictions."""
    summary: dict[str, Any] = {
        "metadata": payload["metadata"],
        "config": payload["config"],
        "support_ambiguity": {
            "rmse_to_sin": float(payload["data"]["support_rmse_sin"]),
            "rmse_to_linear": float(payload["data"]["support_rmse_linear"]),
            "max_abs_function_gap": float(
                payload["data"]["support_max_abs_function_gap"]
            ),
        },
        "query_function_gap_max": float(
            payload["data"]["query_max_abs_function_gap"]
        ),
        "baseline": payload["baseline"]["target_metrics"],
        "runs": {},
    }
    for seed, configurations in payload["runs"].items():
        summary["runs"][seed] = {}
        for config_key, record in configurations.items():
            summary["runs"][seed][config_key] = {
                "initial": record["initial"]["target_metrics"],
                "targets": {
                    target: {
                        "metrics": target_record["metrics"],
                        "history": target_record["history"],
                    }
                    for target, target_record in record["targets"].items()
                },
            }
    return summary


if __name__ == "__main__":
    main()
