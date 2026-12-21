# Training-free TabPFN-2.5 meta-ICL

This experiment tests whether frozen TabPFN-2.5 can provide dataset-level context to another forward pass of the **same TabPFN-2.5 checkpoint**. Kumo, learned decoders, adapters, projections, optimizers and fine-tuning are not used.

## Method

For each auxiliary task, TabPFN-2.5 is fit on labelled support rows and run on the remaining query features. A forward pre-hook captures the hidden state entering **every** transformer block. At each layer, only the original auxiliary support rows are pooled; thinking rows and query rows are excluded. The feature-group axis is preserved, including the target cell, so each layer produces a support meta-row with shape `[feature_groups, embedding_dim]`.

Meta-rows from multiple auxiliary datasets are averaged independently at each layer. The target model receives one meta-row at each selected transformer layer. By default, all ICL layers receive tokens; `--memory-last-icl-layers N` restricts insertion to the final N ICL transformer blocks while retaining layer-aligned extraction. The `--memory-injection` argument selects how those rows behave:

- `persistent`: the layer-`l` meta-row is inserted at the support/query boundary before block `l` and remains in the hidden sequence for all later blocks. Later layers therefore see the representations of earlier meta-rows as part of support.
- `layer_local`: the layer-`l` meta-row is inserted before block `l`, participates in that block's support/query attention, and is removed from the sequence immediately after the block. Each layer sees only its own meta-row.

The tokens are inserted as actual support rows in TabPFN's internal `[batch, rows, feature_groups, embedding_dim]` representation, not blended into every cell. No model weights, projections, adapters, or optimizers are trained. The auxiliary and target models use the same preprocessing seed to keep feature-group order aligned.

## Conditions

- `baseline`: target TabPFN-2.5 without auxiliary memory.
- `matched`: auxiliary tasks share the target family and correlated latent parameters.
- `unrelated`: auxiliary tasks have another function family and independent parameters.
- `mixed`: alternating matched and unrelated auxiliary tasks.
- `shuffled`: matched-family labels are permuted across auxiliary rows.

The runner evaluates three training families and two held-out families over a rho sweep. It stores RMSE, MAE, bias, episode-level metrics, and token audits.

## Install and run

The repository keeps TabPFN optional. Install the tested package version:

```bash
uv pip install 'tabpfn==10.5.0'
```

Smoke test:

```bash
# Layer-local: each token is visible to one transformer layer only.
uv run python examples/tabular/kumo_meta_icl/run_tabpfn_training_free.py \
  --device cuda --episodes 1 --rho-values 0 1 \
  --target-support 8 --target-query 8 \
  --auxiliary-datasets 2 --auxiliary-rows 16 \
  --auxiliary-support-rows 8 \
  --memory-injection layer_local \
  --memory-last-icl-layers 4 \
  --output runs/tabpfn_training_free_meta_icl/smoke_layer_local_last4.pt

# Persistent: each inserted token remains in the support stream in later layers.
uv run python examples/tabular/kumo_meta_icl/run_tabpfn_training_free.py \
  --device cuda --episodes 1 --rho-values 0 1 \
  --target-support 8 --target-query 8 \
  --auxiliary-datasets 2 --auxiliary-rows 16 \
  --auxiliary-support-rows 8 \
  --memory-injection persistent \
  --output runs/tabpfn_training_free_meta_icl/smoke_persistent.pt
```

Focused run:

```bash
uv run python examples/tabular/kumo_meta_icl/run_tabpfn_training_free.py \
  --device cuda --episodes 4 --rho-values 0 0.5 0.9 1 \
  --target-support 32 --target-query 64 \
  --auxiliary-datasets 4 --auxiliary-rows 80 \
  --auxiliary-support-rows 64 \
  --memory-injection layer_local \
  --output runs/tabpfn_training_free_meta_icl/seed_0_layer_local.pt

# Repeat the same command with:
#   --memory-injection persistent
#   --output runs/tabpfn_training_free_meta_icl/seed_0_persistent.pt

# Inject only into the final four ICL blocks:
#   --memory-last-icl-layers 4
```

## Steering diagnostic

The steering script and notebook are a separate oracle controllability diagnostic. The notebook records an ambiguous-support two-function regression episode and frozen TabPFN-2.5 predictions. It does **not** claim gradient-based steering: the supported `TabPFNRegressor.predict()` returns NumPy, so a differentiable low-level v2.5 forward and inverse target-transform path is still required before optimizing a token through the loss.

## Implementation caveats

- This prototype depends on TabPFN 10.5.0 architecture internals and its non-KV-cache `fit_preprocessors` inference path. The support-row hooks rely on the v2.5 block input being a full support+query hidden sequence.
- Auxiliary and target tasks must have the same feature schema and feature-group layout. The runner uses the same preprocessing random state within an episode to align feature-group ordering.
- The initial experiment uses numerical data without constant or padded columns. Extend feature-group masking and schema alignment before using wide, categorical, padded or real datasets.
- `--memory-last-icl-layers N` controls target-side insertion only. Tokens are still extracted at every auxiliary layer so each selected target block receives its corresponding layer representation. Values larger than the architecture depth are rejected.
- Inspect the per-layer token shapes and norms in the audit after the smoke test. Run both injection modes with matched seeds and otherwise identical settings.
