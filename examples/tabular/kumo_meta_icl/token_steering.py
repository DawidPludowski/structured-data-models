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
from sdm.models.kumo.tabular.meta import AuxiliaryCrossAttention
from sdm.models.kumo.tabular.model import KumoTabular

QUANTILE_LEVELS = torch.linspace(0.001, 0.999, 999)
QUANTILE_INDICES = {"q10": 99, "q50": 499, "q90": 899}
INJECTION_MODES = ("direct_add", "cross_attention")
TOKEN_LAYOUTS = ("shared", "per_layer")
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
    parser.add_argument("--query-limit", type=float, default=math.pi / 2)
    parser.add_argument("--attention-heads", type=int, default=8)
    parser.add_argument(
        "--cross-attention-gate",
        type=float,
        default=2.0,
        help="Raw gate parameter; the effective residual multiplier is tanh(value).",
    )
    parser.add_argument("--adapter-seed", type=int, default=1729)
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
    if not 0 < args.support_limit < args.query_limit:
        parser.error("Require 0 < support-limit < query-limit")
    if args.attention_heads < 1:
        parser.error("--attention-heads must be positive")
    if args.log_interval < 1:
        parser.error("--log-interval must be positive")
    if not args.seeds:
        parser.error("At least one seed is required")
    return args


def make_episode(
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Tensor | float]:
    """Build ambiguous support and two dense, paired query targets."""
    x_support = torch.linspace(
        -args.support_limit,
        args.support_limit,
        args.support_points,
        device=device,
        dtype=torch.float32,
    )
    y_sin_support = torch.sin(x_support)
    y_linear_support = x_support
    y_support = 0.5 * (y_sin_support + y_linear_support)

    x_query = torch.linspace(
        -args.query_limit,
        args.query_limit,
        args.query_points,
        device=device,
        dtype=torch.float32,
    )
    y_query = {
        "sin": torch.sin(x_query),
        "linear": x_query,
    }

    # The midpoint construction makes the support RMSE to sin and identity
    # exactly equal (up to floating-point roundoff).
    support_rmse = {
        "sin": torch.sqrt(torch.mean((y_support - y_sin_support).square())),
        "linear": torch.sqrt(torch.mean((y_support - y_linear_support).square())),
    }

    # Standardize features and targets from the support set, as described in
    # the Kumo paper's regression inference/training setup.
    x_mean = x_support.mean()
    x_scale = x_support.std(unbiased=False).clamp_min(1e-6)
    y_mean = y_support.mean()
    y_scale = y_support.std(unbiased=False).clamp_min(1e-6)

    x_all = torch.cat((x_support, x_query))
    x_all_standardized = ((x_all - x_mean) / x_scale).clamp(-100.0, 100.0)
    y_support_standardized = (y_support - y_mean) / y_scale
    y_query_standardized = {
        name: (values - y_mean) / y_scale
        for name, values in y_query.items()
    }

    return {
        "x_support": x_support,
        "y_support": y_support,
        "x_query": x_query,
        "y_query_sin": y_query["sin"],
        "y_query_linear": y_query["linear"],
        "x_all_standardized": x_all_standardized.reshape(1, -1, 1),
        "y_support_standardized": y_support_standardized.reshape(1, -1),
        "y_query_sin_standardized": y_query_standardized["sin"].reshape(1, -1),
        "y_query_linear_standardized": y_query_standardized["linear"].reshape(1, -1),
        "categorical_mask": torch.zeros((1, 1), dtype=torch.bool, device=device),
        "x_mean": x_mean,
        "x_scale": x_scale,
        "y_mean": y_mean,
        "y_scale": y_scale,
        "support_rmse_sin": support_rmse["sin"],
        "support_rmse_linear": support_rmse["linear"],
        "support_max_abs_function_gap": torch.max(
            torch.abs(y_sin_support - y_linear_support)
        ),
        "query_max_abs_function_gap": torch.max(
            torch.abs(y_query["sin"] - y_query["linear"])
        ),
    }


def pinball_loss(prediction: Tensor, target: Tensor) -> Tensor:
    """Kumo regression objective: mean pinball loss over 999 quantile levels."""
    levels = QUANTILE_LEVELS.to(device=prediction.device, dtype=prediction.dtype)
    difference = target.unsqueeze(-1) - prediction
    return torch.maximum(levels * difference, (levels - 1.0) * difference).mean()


def compact_quantiles(prediction: Tensor) -> dict[str, Tensor]:
    """Keep q10/q50/q90 for plotting; optimization uses all 999 quantiles."""
    return {
        name: prediction[0, :, index].detach().float().cpu()
        for name, index in QUANTILE_INDICES.items()
    }


def prediction_metrics(
    prediction: Tensor,
    target_standardized: Tensor,
    target_original: Tensor,
    y_mean: Tensor,
    y_scale: Tensor,
    baseline_median_original: Tensor,
) -> dict[str, float]:
    loss = pinball_loss(prediction, target_standardized)
    median_original = (
        prediction[0, :, QUANTILE_INDICES["q50"]].float() * y_scale + y_mean
    )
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


def build_fixed_cross_attention(
    layers: int,
    channels: int,
    heads: int,
    device: torch.device,
    dtype: torch.dtype,
    seed: int,
    raw_gate: float,
) -> nn.ModuleList:
    """Create fixed cross-attention adapters; only the token is optimized."""
    # Keep adapter initialization independent of token seeds and use the exact
    # same frozen adapter stack in every paired comparison.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        modules = nn.ModuleList(
            AuxiliaryCrossAttention(channels, heads)
            for _ in range(layers)
        )
    modules = modules.to(device=device, dtype=dtype)
    with torch.no_grad():
        for module in modules:
            module.gate.fill_(raw_gate)
    for parameter in modules.parameters():
        parameter.requires_grad_(False)
    modules.eval()
    return modules


@contextmanager
def token_hooks(
    backbone: nn.Module,
    tokens: Tensor,
    layout: str,
    injection: str,
    cross_attention: nn.ModuleList,
) -> Iterator[None]:
    """Inject token(s) after each ICL block, without changing Kumo's source."""
    layers = backbone.icl_block.layers
    if layout == "shared" and tokens.shape[0] != 1:
        raise ValueError("Shared layout must contain exactly one token")
    if layout == "per_layer" and tokens.shape[0] != len(layers):
        raise ValueError("Per-layer layout must contain one token per ICL layer")

    handles = []

    for layer_index, layer in enumerate(layers):
        def hook(
            _module: nn.Module,
            _inputs: tuple[Any, ...],
            output: Tensor,
            index: int = layer_index,
        ) -> Tensor:
            if not isinstance(output, Tensor):
                raise TypeError(
                    "Expected an ICL layer to return a Tensor; "
                    f"received {type(output).__name__}"
                )
            token_index = 0 if layout == "shared" else index
            memory = tokens[token_index : token_index + 1].expand(
                output.size(0), -1, -1
            )
            if injection == "direct_add":
                return output + memory
            if injection == "cross_attention":
                return cross_attention[index](output, memory)
            raise ValueError(f"Unknown injection mode: {injection}")

        handles.append(layer.register_forward_hook(hook))

    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def run_icl(
    backbone: nn.Module,
    row_states: Tensor,
    y_support_standardized: Tensor,
    tokens: Tensor | None = None,
    layout: str | None = None,
    injection: str | None = None,
    cross_attention: nn.ModuleList | None = None,
) -> Tensor:
    """Run the ICL stack, optionally installing the token-only intervention."""
    if tokens is None:
        return backbone.icl_block(
            x=row_states.clone(),
            y=y_support_standardized,
        )

    if layout is None or injection is None or cross_attention is None:
        raise ValueError("Token layout, injection mode, and adapters are required")
    with token_hooks(
        backbone,
        tokens,
        layout,
        injection,
        cross_attention,
    ):
        return backbone.icl_block(
            x=row_states.clone(),
            y=y_support_standardized,
        )


def compute_prediction_metrics(
    prediction: Tensor,
    target_standardized: Tensor,
    target_original: Tensor,
    episode: dict[str, Tensor | float],
    baseline_median_original: Tensor,
) -> dict[str, float]:
    return prediction_metrics(
        prediction,
        target_standardized,
        target_original,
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

    if channels % args.attention_heads != 0:
        raise ValueError(
            f"ICL width {channels} is not divisible by "
            f"{args.attention_heads} attention heads"
        )

    episode = make_episode(args, device)
    x_all = episode["x_all_standardized"]  # type: ignore[assignment]
    y_support = episode["y_support_standardized"]  # type: ignore[assignment]
    categorical_mask = episode["categorical_mask"]  # type: ignore[assignment]
    y_scale = episode["y_scale"]  # type: ignore[assignment]
    y_mean = episode["y_mean"]  # type: ignore[assignment]

    # The row encoder is fixed and its inputs never change. Cache its output
    # once; this is equivalent to recomputing it on every token step because
    # Kumo is frozen and in eval mode.
    with torch.no_grad():
        row_states = backbone.row_embedding(
            x=x_all,
            y=y_support,
            categorical_mask=categorical_mask,
        )
        row_states = backbone.row_project(row_states)
        baseline_quantiles = run_icl(
            backbone,
            row_states,
            y_support,
        )

        # Check that the cached path matches the ordinary frozen backbone.
        full_baseline = backbone(
            x=x_all,
            y=y_support,
            categorical_mask=categorical_mask,
        )
    if not torch.allclose(
        baseline_quantiles, full_baseline, atol=1e-5, rtol=1e-4
    ):
        raise RuntimeError(
            "Cached row-embedding path does not match the ordinary Kumo forward pass"
        )

    query_count = int(episode["x_query"].numel())  # type: ignore[union-attr]
    baseline_median_original = (
        baseline_quantiles[0, :, QUANTILE_INDICES["q50"]].float() * y_scale
        + y_mean
    )
    baseline_predictions = compact_quantiles(baseline_quantiles)
    baseline_metrics = {}
    for target_name in TARGETS:
        target_standardized = episode[f"y_query_{target_name}_standardized"]
        target_original = episode[f"y_query_{target_name}"]
        baseline_metrics[target_name] = compute_prediction_metrics(
            baseline_quantiles,
            target_standardized,  # type: ignore[arg-type]
            target_original,  # type: ignore[arg-type]
            episode,
            baseline_median_original,
        )

    cross_attention = build_fixed_cross_attention(
        layers=num_layers,
        channels=channels,
        heads=args.attention_heads,
        device=device,
        dtype=dtype,
        seed=args.adapter_seed,
        raw_gate=args.cross_attention_gate,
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
            "note": (
                "Oracle controllability test: dense query labels are used to "
                "optimize the token. Kumo and all injection modules are frozen."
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
            "query_limit": args.query_limit,
            "cross_attention_heads": args.attention_heads,
            "cross_attention_raw_gate": args.cross_attention_gate,
            "cross_attention_effective_gate": math.tanh(
                args.cross_attention_gate
            ),
            "adapter_seed": args.adapter_seed,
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

        # A common base vector pairs all four configurations at initialization.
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
                        backbone,
                        row_states,
                        y_support,
                        tokens=initial_parameter,
                        layout=layout,
                        injection=injection,
                        cross_attention=cross_attention,
                    )

                initial_median_original = (
                    initial_prediction[0, :, QUANTILE_INDICES["q50"]].float()
                    * y_scale
                    + y_mean
                )
                initial_target_metrics = {}
                for target_name in TARGETS:
                    initial_target_metrics[target_name] = compute_prediction_metrics(
                        initial_prediction,
                        episode[f"y_query_{target_name}_standardized"],  # type: ignore[arg-type]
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
                    target_standardized = episode[
                        f"y_query_{target_name}_standardized"
                    ]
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
                            pinball_loss(initial_prediction, target_standardized)  # type: ignore[arg-type]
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
                            backbone,
                            row_states,
                            y_support,
                            tokens=tokens,
                            layout=layout,
                            injection=injection,
                            cross_attention=cross_attention,
                        )
                        loss = pinball_loss(
                            prediction,
                            target_standardized,  # type: ignore[arg-type]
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
                                    backbone,
                                    row_states,
                                    y_support,
                                    tokens=tokens,
                                    layout=layout,
                                    injection=injection,
                                    cross_attention=cross_attention,
                                )
                                current_loss = float(
                                    pinball_loss(
                                        current_prediction,
                                        target_standardized,  # type: ignore[arg-type]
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
                            backbone,
                            row_states,
                            y_support,
                            tokens=tokens,
                            layout=layout,
                            injection=injection,
                            cross_attention=cross_attention,
                        )
                    final_metrics = compute_prediction_metrics(
                        final_prediction,
                        target_standardized,  # type: ignore[arg-type]
                        target_original,  # type: ignore[arg-type]
                        episode,
                        baseline_median_original,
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
