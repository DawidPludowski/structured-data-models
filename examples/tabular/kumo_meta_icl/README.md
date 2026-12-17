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

### Run locally

Smoke test (still requires loading the pretrained Kumo checkpoint):

```bash
uv run python examples/tabular/kumo_meta_icl/run_synthetic.py \
  --steps 2 --batch-size 2 --auxiliary-datasets 2 \
  --auxiliary-rows 8 --auxiliary-support-rows 4 \
  --target-support 4 --min-target-support 4 \
  --target-query 4 --min-target-query 4 \
  --num-features 1 --min-num-features 1 \
  --min-auxiliary-rows 8 --min-auxiliary-support-rows 4 \
  --rho-values 0 1 --validation-episodes 4 --eval-episodes 4 \
  --token-audit-episodes 0 --decoder-variants dual \
  --regimes matched_only --early-stopping-min-steps 1 \
  --output runs/kumo_meta_icl_hierarchical/smoke.pt
```

Full local run for one seed:

```bash
uv run python examples/tabular/kumo_meta_icl/run_synthetic.py \
  --decoder-variants dual --regimes matched_only \
  --output runs/kumo_meta_icl_hierarchical/dual/seed_0.pt
```

The default settings already select one decoder, one regime, the easy calibration data, rho sweep and early stopping. The explicit flags above are useful when overriding defaults.

### Slurm: five seeds

The dedicated script runs only `dual` / `matched_only` for seeds 0–4. It does not use `sbatch --export`, writes to a new result directory, and refuses to overwrite an existing checkpoint or JSON file.

```bash
mkdir -p logs runs/kumo_meta_icl_hierarchical/dual
sbatch examples/tabular/kumo_meta_icl/slurm/run_hierarchical.sbatch
```

Outputs:

```text
runs/kumo_meta_icl_hierarchical/
  dual/
    seed_0.pt
    seed_0.json
    ...
    seed_4.pt
    seed_4.json
```

The existing `run_array.sbatch` remains the previous multi-decoder rich-trait sweep and is not changed by this focused experiment.

### How to read the result

The main plot is matched-memory gain versus rho. Also compare matched against shuffled and unrelated:

- A rising gain over `support_mean` and Kumo baseline as rho increases is evidence that the decoder uses information about the target's actual latent function.
- A matched advantage over shuffled indicates that row-level input/label correspondence matters.
- No gain at rho=1, despite the clean one-feature interpolation setting, suggests the current decoder/training pathway is not exploiting even highly informative auxiliary tasks.
- Improvement only at large rho indicates that task-level transfer requires substantial similarity.

The analysis notebook adds a rho-stratified table, paired seed-level gains, and validation/early-stopping plots.

---

This experiment compares seven ways to compress each auxiliary dataset into
memory tokens. The pretrained Kumo regression backbone remains frozen; only
the selected decoder poolers, target-support pooler (for conditioned variants),
and auxiliary cross-attention modules are optimized.

## Decoder variants

Every non-legacy variant uses the same auxiliary support/query partition.
Only the first `--auxiliary-support-rows` labels are visible to the encoder.
The remaining auxiliary rows are unlabelled queries: their features are
encoded and contextualized by Kumo, but their labels are never passed to the
model.

| Variant | Tokens per dataset | Pooling query and rows |
|---|---:|---|
| `legacy` | 1 | Original experiment: all auxiliary rows are labelled and pooled with one learned query. |
| `single` | 1 | One learned query pools support and unlabelled-query row states together. |
| `support` | 1 | One learned query pools support row states only. |
| `two_query` | 2 | Two independent learned queries both pool all row states; token-count control for dual-token variants. |
| `dual` | 2 | Separate learned queries pool support and unlabelled-query states. |
| `target` | 1 | A summary of the target support set queries all auxiliary row states. |
| `target_dual` | 2 | The target-support summary queries support and unlabelled-query states separately, with separate learned offsets. |

`legacy` is retained as the exact historical reference. `single` is the
one-token baseline under the new support/query split. For target-conditioned
variants, target context is computed exclusively from target support rows;
target query labels are never used.

The two-token variants double the number of memory slots per auxiliary
dataset. `two_query` is the capacity control: it has two tokens too, but both
pool over the same full set of row states. Comparing it with `dual` and
`target_dual` helps distinguish the value of support/query separation from
the effect of giving target rows more memory slots.

## Synthetic task families and factorized task traits

The five function families are unchanged:

| Family | Basis | Adapter training? | Purpose |
|---|---|---:|---|
| Fourier | `sin(pi*x) / pi` | Yes | Seen family |
| Linear | `x` | Yes | Seen family |
| Tanh | `tanh(2*x) / 2` | Yes | Seen family |
| Polynomial | `x - 0.35*x^3` | No | Shape-generalization control |
| Shifted exponential | `exp(x) - 1 + 2.5` | No | Asymmetric shape and non-zero target-mean shift |

We now vary several **task traits independently of the function-family ID**:

- **Observation noise:** each target and auxiliary task samples a noise standard deviation from `--noise-std-values` (default: `0.0 0.01 0.05 0.1`).
- **Feature count:** each task independently samples its logical feature count between `--min-num-features` and `--num-features`. Inputs are padded to the maximum width and Kumo receives the actual count through `num_columns`.
- **Interactions:** with probability `--interaction-probability` (default 0.5), a task selects a random subset of at least two active features, forms a weighted scalar projection, and applies the same family basis to that projection. Otherwise it uses the original additive construction `sum_j beta_j * phi(x_j)`.
- **Sample counts:** each training/evaluation batch samples target support/query counts and auxiliary total/support counts from configured minimum-to-maximum ranges. Counts vary between batches; feature, noise, and interaction traits vary independently across individual tasks.

The function-family label therefore refers only to the scalar response shape. Noise, dimensionality, interactions, and sample counts are recorded as separate task traits. In `matched_only`, auxiliary tasks match the target's function-family ID; the other traits remain independently sampled. This lets us test whether transfer comes from response-shape similarity rather than accidentally matching every aspect of a task.

Every task retains independently sampled coefficients and intercept noise. No per-task target centering or scaling is introduced. Evaluation batches record their task traits in `evaluation_task_traits`; training records sampled traits at every optimizer step in `training_task_traits`.

## Training regimes and paired evaluation

Both training regimes start from the same initialization within a decoder
variant and use the same sampled target/auxiliary episodes:

- `matched_only`: all auxiliary datasets belong to the target task family.
- `mixed`: each episode includes matched and unrelated auxiliary datasets,
  with their positions shuffled.

Evaluation uses fixed episodes and compares the pretrained Kumo baseline with
matched, unrelated, mixed, and shuffled auxiliary memories. The shuffled
condition preserves auxiliary label marginals while breaking input-target
correspondence. Metrics include pooled and episode-level RMSE/MAE/R²/bias,
paired episode differences, support-distance RMSE, quantile calibration, and
training histories.

Decoder-token audits save token type IDs alongside source-family IDs. Token
geometry summaries are computed overall, per auxiliary flow, and per token
type so support/query tokens can be inspected separately.

## Run locally

The default command runs all seven decoder variants and both training regimes:

```bash
uv run python examples/tabular/kumo_meta_icl/run_synthetic.py \
  --output runs/kumo_meta_icl_rich_traits/seed_0.pt
```

A small smoke configuration is:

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
