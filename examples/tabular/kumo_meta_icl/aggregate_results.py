# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Aggregate per-seed Kumo Meta-ICL JSON outputs into paired summaries."""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
from pathlib import Path
from typing import Any


def flatten_numeric(values: dict[str, Any], prefix: str = "") -> dict[str, float]:
    flattened: dict[str, float] = {}
    for key, value in values.items():
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            flattened.update(flatten_numeric(value, name))
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            flattened[name] = float(value)
    return flattened


def bootstrap_interval(
    values: list[float], *, seed: int, replicates: int = 10_000
) -> list[float]:
    if len(values) < 2:
        return [values[0], values[0]]
    rng = random.Random(seed)
    size = len(values)
    means = sorted(
        sum(values[rng.randrange(size)] for _ in range(size)) / size
        for _ in range(replicates)
    )
    return [means[int(0.025 * (replicates - 1))], means[int(0.975 * (replicates - 1))]]


def summarize(values: list[float], *, seed: int) -> dict[str, Any]:
    return {
        "n_seeds": len(values),
        "mean": statistics.mean(values),
        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
        "bootstrap_ci95": bootstrap_interval(values, seed=seed),
        "values_by_seed_order": values,
    }


def collect_runs(paths: list[Path]) -> dict[str, dict[int, dict[str, Any]]]:
    """Collect seed results by decoder variant and training regime."""
    runs: dict[str, dict[int, dict[str, Any]]] = {}
    for path in paths:
        payload = json.loads(path.read_text())
        seed = int(payload["seed"])
        decoder_experiments = payload.get("decoder_experiments")
        if decoder_experiments is None:
            # Backward compatibility with files produced before decoder sweeps.
            decoder_experiments = {
                payload.get("config", {}).get("decoder_variant", "legacy"):
                    payload.get("experiments", {})
            }
            metrics_before_by_variant = {
                next(iter(decoder_experiments)): payload["metrics_before"]
            }
            geometry_before_by_variant = {
                next(iter(decoder_experiments)): payload.get(
                    "token_geometry_before", {}
                )
            }
        else:
            metrics_before_by_variant = payload.get(
                "metrics_before_by_decoder_variant", {}
            )
            geometry_before_by_variant = payload.get(
                "token_geometry_before_by_decoder_variant", {}
            )

        for decoder_variant, regime_results in decoder_experiments.items():
            for regime, result in regime_results.items():
                run_key = f"{decoder_variant}::{regime}"
                if run_key not in runs:
                    runs[run_key] = {}
                if seed in runs[run_key]:
                    raise ValueError(
                        f"Duplicate {run_key} result for seed {seed}: {path}"
                    )
                runs[run_key][seed] = {
                    "path": str(path),
                    "decoder_variant": decoder_variant,
                    "regime": regime,
                    "metrics_after": result["metrics_after"],
                    "metrics_before": metrics_before_by_variant[
                        decoder_variant
                    ],
                    "token_geometry_before": geometry_before_by_variant.get(
                        decoder_variant, {}
                    ),
                    "token_geometry_after": result.get(
                        "token_geometry_after", {}
                    ),
                }
    return runs


def add_summary_rows(
    rows: list[dict[str, Any]],
    *,
    group: str,
    regime: str,
    family: str,
    condition: str,
    metric_values: dict[str, list[float]],
    seed: int,
) -> None:
    for metric, values in metric_values.items():
        summary = summarize(values, seed=seed)
        rows.append(
            {
                "group": group,
                "regime": regime,
                "family": family,
                "condition": condition,
                "metric": metric,
                "n_seeds": summary["n_seeds"],
                "mean": summary["mean"],
                "std": summary["std"],
                "ci95_low": summary["bootstrap_ci95"][0],
                "ci95_high": summary["bootstrap_ci95"][1],
            }
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("--json-output", type=Path, default=Path("aggregate_results.json"))
    parser.add_argument("--csv-output", type=Path, default=Path("aggregate_results.csv"))
    args = parser.parse_args()

    paths = sorted(
        path for path in args.results_dir.rglob("*.json")
        if path.name not in {args.json_output.name, args.csv_output.name}
    )
    if not paths:
        parser.error(f"No per-run JSON files found under {args.results_dir}")

    runs = collect_runs(paths)
    rows: list[dict[str, Any]] = []
    summary: dict[str, Any] = {
        "source_files": [str(path) for path in paths],
        "seeds_by_decoder_and_regime": {
            run_key: sorted(run_seeds) for run_key, run_seeds in runs.items()
        },
        "before_by_regime": {},
        "after_by_regime": {},
        "learning_differences_by_regime": {},
        "token_geometry_before_by_regime": {},
        "token_geometry_by_regime": {},
        "paired_condition_differences": {},
        "paired_regime_differences": {},
    }
    metric_seed = 0

    for regime, regime_runs in runs.items():
        common_families = set.intersection(
            *(set(run["metrics_after"]) for run in regime_runs.values())
        )

        # Aggregate the unadapted Kumo baseline for each seed.
        common_before_families = set.intersection(
            *(set(run["metrics_before"]) for run in regime_runs.values())
        )
        summary["before_by_regime"][regime] = {}
        for family in sorted(common_before_families):
            conditions = set.intersection(
                *(set(run["metrics_before"][family]) for run in regime_runs.values())
            )
            summary["before_by_regime"][regime][family] = {}
            for condition in sorted(conditions):
                flattened = {
                    seed: flatten_numeric(run["metrics_before"][family][condition])
                    for seed, run in regime_runs.items()
                }
                common_metrics = set.intersection(
                    *(set(value) for value in flattened.values())
                )
                metric_summaries = {}
                metric_values = {
                    metric: [flattened[seed][metric] for seed in sorted(flattened)]
                    for metric in sorted(common_metrics)
                }
                for metric, values in metric_values.items():
                    metric_summaries[metric] = summarize(values, seed=metric_seed)
                    metric_seed += 1
                summary["before_by_regime"][regime][family][condition] = metric_summaries
                add_summary_rows(
                    rows,
                    group="before_by_regime",
                    regime=regime,
                    family=family,
                    condition=condition,
                    metric_values=metric_values,
                    seed=metric_seed,
                )
                metric_seed += len(metric_values)

        summary["after_by_regime"][regime] = {}
        for family in sorted(common_families):
            conditions = set.intersection(
                *(set(run["metrics_after"][family]) for run in regime_runs.values())
            )
            summary["after_by_regime"][regime][family] = {}
            for condition in sorted(conditions):
                flattened = {
                    seed: flatten_numeric(run["metrics_after"][family][condition])
                    for seed, run in regime_runs.items()
                }
                common_metrics = set.intersection(*(set(value) for value in flattened.values()))
                metric_summaries = {}
                for metric in sorted(common_metrics):
                    values = [flattened[seed][metric] for seed in sorted(flattened)]
                    result = summarize(values, seed=metric_seed)
                    metric_seed += 1
                    metric_summaries[metric] = result
                summary["after_by_regime"][regime][family][condition] = metric_summaries
                add_summary_rows(
                    rows,
                    group="after_by_regime",
                    regime=regime,
                    family=family,
                    condition=condition,
                    metric_values={
                        metric: [flattened[seed][metric] for seed in sorted(flattened)]
                        for metric in sorted(common_metrics)
                    },
                    seed=metric_seed,
                )
                metric_seed += len(common_metrics)

        # Aggregate before-to-after changes within each seed. Negative RMSE/MAE
        # deltas and positive R2 deltas mean the adapted model improved.
        summary["learning_differences_by_regime"][regime] = {}
        learning_families = set.intersection(
            *(set(run["metrics_before"]) & set(run["metrics_after"])
              for run in regime_runs.values())
        )
        for family in sorted(learning_families):
            learning_conditions = set.intersection(
                *(
                    set(run["metrics_before"][family]) & set(run["metrics_after"][family])
                    for run in regime_runs.values()
                )
            )
            summary["learning_differences_by_regime"][regime][family] = {}
            for condition in sorted(learning_conditions):
                per_seed: dict[int, dict[str, float]] = {}
                for seed, run in regime_runs.items():
                    before = flatten_numeric(run["metrics_before"][family][condition])
                    after = flatten_numeric(run["metrics_after"][family][condition])
                    shared = set(before) & set(after)
                    per_seed[seed] = {
                        metric: after[metric] - before[metric]
                        for metric in shared
                    }
                common_metrics = set.intersection(
                    *(set(values) for values in per_seed.values())
                )
                differences = {
                    metric: [per_seed[seed][metric] for seed in sorted(per_seed)]
                    for metric in sorted(common_metrics)
                }
                metric_summaries = {
                    metric: summarize(values, seed=metric_seed + index)
                    for index, (metric, values) in enumerate(differences.items())
                }
                metric_seed += len(metric_summaries)
                summary["learning_differences_by_regime"][regime][family][condition] = (
                    metric_summaries
                )
                add_summary_rows(
                    rows,
                    group="learning_differences_by_regime",
                    regime=regime,
                    family=family,
                    condition=condition,
                    metric_values=differences,
                    seed=metric_seed,
                )
                metric_seed += len(differences)

        geometry_before_by_seed = {
            seed: flatten_numeric(run["token_geometry_before"])
            for seed, run in regime_runs.items()
        }
        common_before_geometry = set.intersection(
            *(set(value) for value in geometry_before_by_seed.values())
        )
        summary["token_geometry_before_by_regime"][regime] = {
            metric: summarize(
                [geometry_before_by_seed[seed][metric] for seed in sorted(geometry_before_by_seed)],
                seed=metric_seed,
            )
            for metric in sorted(common_before_geometry)
        }
        metric_seed += len(common_before_geometry)

        geometry_by_seed = {
            seed: flatten_numeric(run["token_geometry_after"])
            for seed, run in regime_runs.items()
        }
        common_geometry = set.intersection(*(set(value) for value in geometry_by_seed.values()))
        summary["token_geometry_by_regime"][regime] = {
            metric: summarize(
                [geometry_by_seed[seed][metric] for seed in sorted(geometry_by_seed)],
                seed=metric_seed,
            )
            for metric in sorted(common_geometry)
        }
        for metric in sorted(common_geometry):
            add_summary_rows(
                rows,
                group="token_geometry_by_regime",
                regime=regime,
                family="all_auxiliary_families",
                condition="all_flows",
                metric_values={
                    metric: [geometry_by_seed[seed][metric] for seed in sorted(geometry_by_seed)]
                },
                seed=metric_seed,
            )
            metric_seed += 1

        # Within each arm, compare conditions on the same seeds.
        condition_pairs = (
            ("matched", "baseline"),
            ("matched", "unrelated"),
            ("mixed", "unrelated"),
            ("mixed", "shuffled"),
            ("unrelated", "baseline"),
        )
        summary["paired_condition_differences"][regime] = {}
        for family in sorted(common_families):
            summary["paired_condition_differences"][regime][family] = {}
            for left, right in condition_pairs:
                available_seeds = [
                    seed for seed, run in regime_runs.items()
                    if left in run["metrics_after"][family]
                    and right in run["metrics_after"][family]
                ]
                if not available_seeds:
                    continue
                summary["paired_condition_differences"][regime][family][
                    f"{left}_minus_{right}"
                ] = {}
                flattened_pairs = [
                    (
                        flatten_numeric(run["metrics_after"][family][left]),
                        flatten_numeric(run["metrics_after"][family][right]),
                    )
                    for _, run in sorted(
                        (seed, regime_runs[seed]) for seed in available_seeds
                    )
                ]
                shared_metrics = set.intersection(
                    *(
                        set(left_metrics) & set(right_metrics)
                        for left_metrics, right_metrics in flattened_pairs
                    )
                )
                for metric in sorted(shared_metrics):
                    differences = [
                        left_metrics[metric] - right_metrics[metric]
                        for left_metrics, right_metrics in flattened_pairs
                    ]
                    result = summarize(differences, seed=metric_seed)
                    metric_seed += 1
                    summary["paired_condition_differences"][regime][family][
                        f"{left}_minus_{right}"
                    ][metric] = result
                    add_summary_rows(
                        rows,
                        group="paired_condition_differences",
                        regime=regime,
                        family=family,
                        condition=f"{left}_minus_{right}",
                        metric_values={metric: differences},
                        seed=metric_seed,
                    )
                    metric_seed += 1

    decoder_variants = sorted(
        {run_key.split("::", maxsplit=1)[0] for run_key in runs}
    )
    for decoder_variant in decoder_variants:
        matched_key = f"{decoder_variant}::matched_only"
        mixed_key = f"{decoder_variant}::mixed"
        if matched_key not in runs or mixed_key not in runs:
            continue
        matched_runs = runs[matched_key]
        mixed_runs = runs[mixed_key]
        shared_seeds = sorted(set(matched_runs) & set(mixed_runs))
        summary["paired_regime_differences"][decoder_variant] = {
            "mixed_minus_matched_only": {}
        }
        if not shared_seeds:
            continue

        common_families = set.intersection(
            *(
                set(matched_runs[seed]["metrics_after"])
                for seed in shared_seeds
            ),
            *(set(mixed_runs[seed]["metrics_after"]) for seed in shared_seeds),
        )
        for family in sorted(common_families):
            summary["paired_regime_differences"][decoder_variant][
                "mixed_minus_matched_only"
            ][family] = {}
            common_conditions = set.intersection(
                *(
                    set(runs[key][seed]["metrics_after"][family])
                    for key in (matched_key, mixed_key)
                    for seed in shared_seeds
                )
            )
            for condition in sorted(common_conditions):
                flattened = {
                    run_key: {
                        seed: flatten_numeric(
                            runs[run_key][seed]["metrics_after"][family][
                                condition
                            ]
                        )
                        for seed in shared_seeds
                    }
                    for run_key in (matched_key, mixed_key)
                }
                common_metrics = set.intersection(
                    *(
                        set(flattened[run_key][seed])
                        for run_key in (matched_key, mixed_key)
                        for seed in shared_seeds
                    )
                )
                differences_by_metric = {
                    metric: [
                        flattened[mixed_key][seed][metric]
                        - flattened[matched_key][seed][metric]
                        for seed in shared_seeds
                    ]
                    for metric in sorted(common_metrics)
                }
                metric_results = {}
                for metric, differences in differences_by_metric.items():
                    metric_results[metric] = summarize(
                        differences, seed=metric_seed
                    )
                    metric_seed += 1
                summary["paired_regime_differences"][decoder_variant][
                    "mixed_minus_matched_only"
                ][family][condition] = metric_results
                add_summary_rows(
                    rows,
                    group="paired_regime_differences",
                    regime=f"{decoder_variant}::mixed_minus_matched_only",
                    family=family,
                    condition=condition,
                    metric_values=differences_by_metric,
                    seed=metric_seed,
                )
                metric_seed += len(differences_by_metric)

    args.json_output.parent.mkdir(parents=True, exist_ok=True)
    args.csv_output.parent.mkdir(parents=True, exist_ok=True)
    args.json_output.write_text(json.dumps(summary, indent=2))
    with args.csv_output.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "group", "regime", "family", "condition", "metric",
                "n_seeds", "mean", "std", "ci95_low", "ci95_high",
            ),
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"aggregated {len(paths)} seed results into {args.json_output}")
    print(f"wrote long-form summary table to {args.csv_output}")


if __name__ == "__main__":
    main()
