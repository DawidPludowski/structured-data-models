# Kumo Meta-ICL: relevance, mean-shift, and decoder-token audit

This experiment compares two training assumptions for auxiliary meta-datasets:

- **`matched_only`**: all auxiliary datasets belong to the target task family. This models a user who has already selected relevant datasets.
- **`mixed`**: each episode contains both target-family and unrelated datasets, with their positions shuffled. The model must learn which datasets are useful.

The pretrained Kumo regression backbone remains frozen. Only `DatasetTokenDecoder` and the auxiliary cross-attention modules are optimized. The low-level Kumo forward returns query rows only, so the script compares its `[batch, query_rows, 999]` output directly with query targets; it does not slice off support rows a second time.

## Task families

| Family | Basis | Adapter training? | Purpose |
|---|---|---:|---|
| Fourier | `sin(pi*x) / pi` | Yes | Seen family |
| Linear | `x` | Yes | Seen family |
| Tanh | `tanh(2*x) / 2` | Yes | Seen family |
| Polynomial | `x - 0.35*x^3` | No | Shape-generalization control; still has approximately zero expected mean |
| Shifted exponential | `exp(x) - 1`, with an intercept offset of `+2.5` | No | Distribution-shift test: asymmetric shape and non-zero expected target mean |

Every task has independently sampled feature coefficients and intercept noise. Auxiliary and target tasks share a family prior, not the same coefficients or underlying function. The shifted-exponential family is never used for adapter training, and its expected mean is approximately 2.5 because its coefficients are zero-mean.

**Important change from the previous script:** target and auxiliary labels are no longer standardized independently per dataset. Such standardization removes the target mean shift and removes auxiliary dataset means before token decoding, making the proposed `x=0 => y≈0` shortcut impossible to test. All conditions now use the same raw label scale.

## Paired training protocol

Both training arms start from the same decoder and auxiliary-attention initialization. For a given seed, they also use the same sequence of target families, target task parameters, target inputs, auxiliary inputs, auxiliary task coefficients, intercept noise, and observation noise. The intended difference is the family assignment of auxiliary datasets:

- `matched_only`: every auxiliary dataset is from the target family.
- `mixed`: half (rounded up) are from the target family and the remainder are from other seen families. Dataset positions are shuffled in each episode.

The arms can be run in one process or as separate Slurm jobs. The Slurm array runs one arm per task and pairs seeds across arms. Each training run records the per-step pinball-loss history plus periodic auxiliary-attention gates and gradient norms. Runtime metadata records the Python/PyTorch/CUDA versions, device, host, Git commit, and Slurm job identifiers when available.

## Paired evaluation conditions

The same fixed evaluation episodes are reused before training and after each arm. Each target family is evaluated under:

1. **`zero`**: constant prediction of zero. This directly tests whether a zero-mean prior is a useful shortcut.
2. **`support_mean`**: constant prediction equal to the mean of the target support labels.
3. **`baseline`**: original Kumo without auxiliary memory.
4. **`matched`**: all auxiliary datasets come from the target family.
5. **`unrelated`**: all auxiliary datasets come from a different family.
6. **`mixed`**: a shuffled combination of matched and unrelated datasets.
7. **`shuffled`**: matched auxiliary labels are permuted within each dataset, preserving their marginal label distribution while breaking the input-target mapping.

Within each episode, all four auxiliary flows use the **same auxiliary inputs and task-level coefficient/noise draws**. Only the family basis and the label permutation change. This makes matched-vs-unrelated comparisons more controlled than the previous implementation.

For the held-out polynomial target, matched memory contains polynomial datasets; unrelated memory comes from the three training families. For the shifted-exponential target, matched memory contains shifted-exponential datasets even though the adapter has never seen that family during training; unrelated memory comes from the three training families.

## Metrics

For every target family and condition, the script records:

- Pooled RMSE, MAE, and R² computed over the same flattened query observations.
- Episode-macro RMSE, MAE, R², and prediction bias, with 95% bootstrap confidence intervals over episodes.
- Paired episode-level differences for `matched - baseline`, `matched - unrelated`, `mixed - unrelated`, `mixed - shuffled`, and `unrelated - baseline`, each with bootstrap intervals. Negative RMSE differences favor the left-hand condition; positive R² differences favor it.
- Pooled prediction bias, target mean, and prediction mean, plus relative RMSE skill against both the original Kumo baseline and the support-mean baseline.
- RMSE grouped by distance from the observed support hypercube (`near`, `mid`, `far`) to expose extrapolation failures.
- For Kumo quantile predictions: full-distribution pinball loss, empirical coverage at q10/q50/q90, 80% interval coverage and width, and quantile-crossing rate.

The earlier inconsistent RMSE/R² aggregation is removed: pooled metrics now use pooled query observations; episode-level metrics are explicitly macro-averaged and separately accompanied by episode-bootstrap intervals.

## Decoder-token audit

Before training and after every arm, the script saves decoder tokens for **every auxiliary dataset** in each of the four flows (`matched`, `unrelated`, `mixed`, `shuffled`) and for every target family. Each saved flow includes:

- `tokens`: `[episodes, auxiliary_datasets, hidden_dim]` decoder outputs;
- `family_ids`: source family used to generate each auxiliary dataset's labels (for `shuffled`, this is the pre-shuffle family);
- `target_family_ids`: target-family context under which each memory was encoded;
- `x_aux` and `y_aux`: inputs and labels that produced the tokens.

The default audit captures the first 16 evaluation episodes per target family to keep file sizes manageable. Increase `--token-audit-episodes` to capture more. The script computes raw and globally centered within-family/between-family cosine similarity, their separation gaps, family-centroid cosine similarities, and per-family token norms, both pooled across flows and separately for each flow. Centering reduces the influence of a shared decoder-query direction. Pairwise geometry is computed on a deterministic subsample of at most 2,048 tokens per summary to bound memory use; the full selected token tensors remain saved. These summaries are diagnostics, not substitutes for inspecting the saved embeddings.

The `.pt` result contains the selected token tensors and adapter weights. A parallel `.json` file contains metrics and token-geometry summaries but omits the large token arrays and model weights.

## Local run

From the repository root:

```bash
uv run python examples/tabular/kumo_meta_icl/run_synthetic.py
```

Run one arm only:

```bash
uv run python examples/tabular/kumo_meta_icl/run_synthetic.py --regimes matched_only
uv run python examples/tabular/kumo_meta_icl/run_synthetic.py --regimes mixed
```

A small smoke configuration (still requires loading the Kumo checkpoint):

```bash
uv run python examples/tabular/kumo_meta_icl/run_synthetic.py \
  --steps 2 --batch-size 2 --auxiliary-datasets 2 --auxiliary-rows 8 \
  --target-support 4 --target-query 8 --eval-episodes 4 \
  --token-audit-episodes 2 --bootstrap-replicates 100 \
  --regimes matched_only --output runs/smoke.pt
```

Defaults are 600 optimizer steps, batch size 4, 6 auxiliary datasets of 48 rows, 6 target support rows, 64 target query rows, 128 evaluation episodes, 16 token-audit episodes, and 1000 episode-bootstrap replicates. The default Kumo size is `small` to keep local iteration more manageable.

## Slurm array

`slurm/run_array.sbatch` runs five seeds (5 array tasks total). Each task runs both `matched_only` and `mixed` sequentially in one process and writes one `.pt` and one `.json` file per seed. This avoids loading Kumo and rebuilding/running the shared pre-training evaluation twice for the same seed. The two arms still reset to the same adapter initialization and use the same paired training/evaluation data.

Before submission, adjust GPU, memory, wall-time, and concurrency directives to the cluster's policies. The example uses `--gres=gpu:1`; some clusters require `--gpus=1` instead. Create the log directory before calling `sbatch` because Slurm opens output files before executing the script:

```bash
mkdir -p logs
sbatch --export=ALL,NUM_SEEDS=5,OUTPUT_ROOT=runs/kumo_meta_icl \
  examples/tabular/kumo_meta_icl/slurm/run_array.sbatch
```

If `NUM_SEEDS` changes, update the `#SBATCH --array` range to `0..(NUM_SEEDS-1)` as well. The `%2` suffix limits concurrency to two jobs; change it to suit available GPUs and your cluster's array limit.

## Validation status

The script is syntax-checked and its synthetic data-generation, paired-family sampling, metric aggregation, and token-geometry helpers are smoke-tested independently. The full pretrained Kumo run is not executed in this preparation environment; run the small smoke configuration in the repository's `uv` environment before launching the full Slurm array.

## Aggregate Slurm runs

After the array jobs finish, aggregate per-seed JSON metrics, paired condition differences, paired training-regime differences, before-to-after learning deltas, and token geometry:

```bash
uv run python examples/tabular/kumo_meta_icl/aggregate_results.py runs/kumo_meta_icl \
  --json-output runs/kumo_meta_icl/aggregate.json \
  --csv-output runs/kumo_meta_icl/aggregate.csv
```

The JSON keeps the nested summaries; the CSV is a long-form table suitable for plotting. Use paired seeds when comparing `matched_only` against `mixed`.