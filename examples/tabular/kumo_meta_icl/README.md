# Kumo Meta-ICL: auxiliary dataset decoder sweep

## Recommended experiment: hierarchical task relatedness

The next experiment tests whether the decoder can use auxiliary observations to infer the **specific target function**, rather than only learning a population-level prior.

The five existing function families are unchanged. Each episode first samples one latent parameter vector (coefficients, intercept, and interaction weights). Target and auxiliary task parameters are then sampled as

`theta_task = sqrt(rho) * theta_shared + sqrt(1-rho) * theta_private`.

The shared and private components have the same marginal variance, so `rho` is the target/auxiliary parameter correlation:

| rho | Meaning |
|---:|---|
| 0.0 | Independent target and auxiliary parameters; negative control matching the old independence assumption |
| 0.5 | Partially related tasks |
| 0.9 | Strongly related tasks |
| 1.0 | Same latent coefficients/intercept/interaction weights; positive transfer control |

This correlation is applied only when an auxiliary task has the same function-family ID as its target. The `unrelated` evaluation flow has different families and rho zero; `mixed` combines related and unrelated auxiliary tasks; `shuffled` preserves the related latent parameters but shuffles labels across rows to break the input/label correspondence.

### Calibration defaults

The first run intentionally uses an easy learnability setting to isolate the relatedness question:

| Setting | Default |
|---|---:|
| Decoder | `dual` only |
| Training regime | `matched_only` |
| Target / auxiliary features | 1 |
| Target support | 32 |
| Target query | 64 |
| Target support domain | `[-1, 1]` |
| Query domain | `[-1, 1]` |
| Auxiliary tasks | 6 |
| Auxiliary labelled support | 64 |
| Auxiliary rows | 80 |
| Observation noise | 0 |
| Interactions | Disabled |
| rho values during training | `0, 0.5, 0.9, 1` |
| Evaluation | 32 episodes per family and rho |

This is Stage A/B: establish learnability in one-dimensional interpolation, then measure how performance changes with target/auxiliary parameter correlation. Noise, dimensionality, interactions and low-support regimes should be reintroduced only after this experiment demonstrates a transfer signal.

### Early stopping

Training loss is not used for stopping because every optimizer step sees newly sampled tasks. Instead, the script builds one **fixed validation bank of 64 fresh tasks**, balanced over the three training families and rho values. It evaluates matched-memory pinball loss every 25 steps.

Default rule: minimum 150 optimizer steps, patience of 6 consecutive validation checks without an improvement of at least `1e-4`, maximum 600 steps. The checkpoint with the best validation loss is restored before final test evaluation. Final evaluation episodes are not used for checkpoint selection. The JSON summary records the full validation history, stopping decision and selected step.

### Run the focused calibration

First run a tiny smoke test (it still downloads/loads the pretrained Kumo checkpoint):

```bash
uv run python examples/tabular/kumo_meta_icl/run_synthetic.py \
  --steps 2 --batch-size 2 --auxiliary-datasets 2 \
  --auxiliary-rows 8 --auxiliary-support-rows 4 \
  --target-support 4 --target-query 4 \
  --num-features 1 --min-num-features 1 \
  --rho-values 0 1 --validation-episodes 4 --eval-episodes 4 \
  --token-audit-episodes 0 --decoder-variants dual \
  --regimes matched_only --early-stopping-min-steps 1 \
  --output runs/kumo_meta_icl_hierarchical_smoke.pt
```

For a full local run with one seed, the default settings are already configured
for the focused calibration:

```bash
uv run python examples/tabular/kumo_meta_icl/run_synthetic.py \
  --decoder-variants dual --regimes matched_only \
  --output runs/kumo_meta_icl_hierarchical_local/dual/seed_0.pt
```

### Submit the five-seed Slurm array

The dedicated script runs only `dual` / `matched_only` for seeds 0–4. It does
not use `sbatch --export`, writes to a new result directory, and refuses to
overwrite an existing checkpoint or JSON summary.

```bash
mkdir -p logs runs/kumo_meta_icl_hierarchical/dual
sbatch examples/tabular/kumo_meta_icl/slurm/run_hierarchical.sbatch
```

The previous multi-decoder Slurm script remains available separately as
`slurm/run_array.sbatch`.

After the hierarchical array completes, aggregate its per-seed summaries:

```bash
uv run python examples/tabular/kumo_meta_icl/aggregate_results.py \
  runs/kumo_meta_icl_hierarchical \
  --json-output runs/kumo_meta_icl_hierarchical/aggregate.json \
  --csv-output runs/kumo_meta_icl_hierarchical/aggregate.csv
```

Open `analyze_decoder_sweep.ipynb` from the repository root to inspect the rho
sweep, paired gains over Kumo/support mean, and validation/early-stopping curves.
It defaults to `runs/kumo_meta_icl_hierarchical`; alternatively set
`KUMO_META_ICL_RESULTS` before launching Jupyter to point it at another run
directory.

### Previous decoder-variant / rich-trait sweep

The script now defaults to the focused hierarchical calibration described
above (`dual`, `matched_only`, one feature, noiseless, rho sweep, and early
stopping). To explicitly rerun the previous seven-variant comparison, pass
the decoder variants and regimes:

```bash
uv run python examples/tabular/kumo_meta_icl/run_synthetic.py \
  --decoder-variants legacy single support two_query dual target target_dual \
  --regimes matched_only mixed \
  --output runs/kumo_meta_icl_rich_traits/seed_0.pt
```

A small smoke configuration for that older variant sweep is:

```bash
uv run python examples/tabular/kumo_meta_icl/run_synthetic.py \
  --steps 2 --batch-size 2 --auxiliary-datasets 2 --auxiliary-rows 8 \
  --auxiliary-support-rows 4 --target-support 4 --target-query 8 \
  --eval-episodes 4 --token-audit-episodes 2 --bootstrap-replicates 100 \
  --decoder-variants legacy single support two_query dual target target_dual \
  --regimes matched_only --output runs/kumo_meta_icl_rich_traits/smoke.pt
```

Select individual variants with `--decoder-variants`, for example:

```bash
uv run python examples/tabular/kumo_meta_icl/run_synthetic.py \
  --decoder-variants dual target_dual --regimes matched_only mixed \
  --output runs/kumo_meta_icl_rich_traits/selected.pt
```

The `legacy` variant uses all `--auxiliary-rows` as labelled support. Every
other variant requires `2 <= --auxiliary-support-rows < --auxiliary-rows`.
## Slurm sweep

`slurm/run_array.sbatch` runs five seeds for each of the seven variants. Each
array task runs both training regimes for one `(variant, seed)` pair, writes a
separate result file under `runs/kumo_meta_icl_rich_traits/<variant>/`, and
loads Kumo only once. The array has 35 tasks and limits concurrency to two.
The script contains its own default settings; no `sbatch --export` argument is
required. Adjust the settings and resource directives in the script for the
cluster before submission.
It writes to `runs/kumo_meta_icl_rich_traits/` and refuses to overwrite an existing
`.pt` checkpoint or matching `.json` summary.

```bash
mkdir -p logs runs/kumo_meta_icl_rich_traits
sbatch examples/tabular/kumo_meta_icl/slurm/run_array.sbatch
```

## Aggregate results

After all jobs finish:

```bash
uv run python examples/tabular/kumo_meta_icl/aggregate_results.py \
  runs/kumo_meta_icl_rich_traits \
  --json-output runs/kumo_meta_icl_rich_traits/aggregate.json \
  --csv-output runs/kumo_meta_icl_rich_traits/aggregate.csv
```

The aggregate keys identify both decoder variant and training regime, for
example `dual::matched_only`. The paired regime analysis is performed
separately for every decoder variant. The aggregator remains backward
compatible with older result files that contain only the original
`experiments` mapping.

## Implementation notes

The encoder receives `x_aux` for all valid rows, but `y_aux` contains only the
labelled support prefix for non-legacy variants. The `.pt` token audit retains
full auxiliary labels for post-hoc diagnostics, but query labels are not passed
to either the Kumo encoder or the decoder. `support_lengths` and
`row_lengths` are passed separately to Kumo: the former controls which labels
are visible to the ICL block, while the latter masks padded rows during token
pooling. This prevents auxiliary query-label leakage.

Target-conditioned variants call `encode_target_support` on the target
support prefix only. The resulting target summary is used as the attention
query over each auxiliary dataset's row states. At inference, target support
and auxiliary inputs are both available, so this does not use target query
labels.

The full pretrained Kumo training run is not executed in this preparation
environment. Run the smoke configuration before launching the Slurm sweep.
