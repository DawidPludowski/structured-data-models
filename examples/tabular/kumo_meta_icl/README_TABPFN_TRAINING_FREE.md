# Training-free TabPFN-2.5 meta-ICL

This experiment tests whether frozen TabPFN-2.5 can provide dataset-level context to another forward pass of the **same TabPFN-2.5 checkpoint**. Kumo, learned decoders, adapters, projections, optimizers and fine-tuning are not used.

## Method

For each auxiliary task, TabPFN-2.5 is fit on the labelled support rows and run on the unlabelled query features. A forward hook captures the final `TabPFNV2p5.blocks[-1]` hidden tensor. Thinking rows and the target column are excluded; the original row and actual feature-group axes are mean-pooled to one dataset vector, following the paper's training-free mean readout.

Auxiliary vectors are averaged into one episode-level memory token. For target prediction, the same TabPFN-2.5 checkpoint is fit on target support and run on target query features. The token is added to each cell state after every TabPFN-2.5 transformer block. It is already in the model's embedding space: no learned or fixed-width projection is used.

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
uv run python examples/tabular/kumo_meta_icl/run_tabpfn_training_free.py \
  --device cuda --episodes 1 --rho-values 0 1 \
  --target-support 8 --target-query 8 \
  --auxiliary-datasets 2 --auxiliary-rows 16 \
  --auxiliary-support-rows 8 \
  --output runs/tabpfn_training_free_meta_icl/smoke.pt
```

Focused run:

```bash
uv run python examples/tabular/kumo_meta_icl/run_tabpfn_training_free.py \
  --device cuda --episodes 4 --rho-values 0 0.5 0.9 1 \
  --target-support 32 --target-query 64 \
  --auxiliary-datasets 4 --auxiliary-rows 80 \
  --auxiliary-support-rows 64 \
  --output runs/tabpfn_training_free_meta_icl/seed_0.pt
```

## Steering diagnostic

The steering script and notebook are a separate oracle controllability diagnostic. The notebook records an ambiguous-support two-function regression episode and frozen TabPFN-2.5 predictions. It does **not** claim gradient-based steering: the supported `TabPFNRegressor.predict()` returns NumPy, so a differentiable low-level v2.5 forward and inverse target-transform path is still required before optimizing a token through the loss.

## Implementation caveats

- The public `get_embeddings()` API returns row-level embeddings, not the per-feature-group tensor required by this readout. The example uses a hook on the version-pinned v2.5 architecture.
- The initial experiment uses numerical data without constant or padded columns. Extend feature-group masking before using wide, categorical, padded or real datasets.
- This prototype depends on TabPFN 10.5.0 architecture internals. Inspect the hidden-shape and token-norm audit from the smoke test before larger runs.
