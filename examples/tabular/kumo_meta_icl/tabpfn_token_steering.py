# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Record a frozen TabPFN-2.5 oracle token-steering episode."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from tabpfn import TabPFNRegressor
from tabpfn.constants import ModelVersion


def make_episode(points: int, queries: int, limit: float, device: torch.device) -> dict[str, Tensor]:
    x_support = torch.linspace(-limit, limit, points, device=device)[:, None]
    x_query = torch.linspace(-limit, limit, queries, device=device)[:, None]
    sin_support = torch.sin(torch.pi * x_support[:, 0])
    linear_support = x_support[:, 0]
    return {
        "x_support": x_support,
        "y_support": 0.5 * (sin_support + linear_support),
        "x_query": x_query,
        "y_sin": torch.sin(torch.pi * x_query[:, 0]),
        "y_linear": x_query[:, 0],
    }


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--support-points", type=int, default=9)
    parser.add_argument("--query-points", type=int, default=101)
    parser.add_argument("--support-limit", type=float, default=0.5)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("runs/tabpfn_training_free_meta_icl/steering_episode.pt"),
    )
    args = parser.parse_args()
    device = torch.device(args.device)
    episode = make_episode(
        args.support_points, args.query_points, args.support_limit, device
    )
    model = TabPFNRegressor.create_default_for_version(
        ModelVersion.V2_5,
        n_estimators=1,
        device=str(device),
        fit_mode="fit_preprocessors",
        random_state=0,
        enable_torch_compile=False,
    )
    model.fit(
        episode["x_support"].cpu().numpy(),
        episode["y_support"].cpu().numpy(),
    )
    baseline = model.predict(episode["x_query"].cpu().numpy())
    payload: dict[str, Any] = {
        "metadata": {
            "model": "TabPFN-2.5",
            "oracle_steering": False,
            "git_commit": _git_commit(),
            "torch_version": torch.__version__,
            "python_version": platform.python_version(),
        },
        "data": {key: value.detach().cpu() for key, value in episode.items()},
        "baseline_prediction": np.asarray(baseline),
        "note": (
            "The public TabPFNRegressor.predict() path returns NumPy and does "
            "not expose a differentiable prediction graph. This file records "
            "the ambiguous-support episode and frozen-model baseline only. "
            "A direct differentiable v2.5 architecture forward, including "
            "fitted preprocessing and inverse target transform, is required "
            "before gradient-based token optimization can be added."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output)
    args.output.with_suffix(".json").write_text(
        json.dumps(
            {"metadata": payload["metadata"], "note": payload["note"]},
            indent=2,
        )
    )
    print(f"Saved episode and baseline to {args.output}")


if __name__ == "__main__":
    main()
