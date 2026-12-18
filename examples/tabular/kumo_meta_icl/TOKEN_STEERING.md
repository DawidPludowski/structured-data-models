# Kumo token-only steering diagnostic

This diagnostic tests whether one freely optimized token can steer a frozen
Kumo regressor toward either of two candidate functions. It uses one
intervention configuration: direct addition of a **shared token** after every
ICL layer. The dataset decoder is not instantiated.

## Construction

The candidate functions are

\[
f(x)=\sin(\pi x), \qquad g(x)=x.
\]

Seven support inputs are evenly spaced over \([-\pi/6,\pi/6]\). Their labels
are the midpoint

\[
y_s(x)=\frac{\sin(\pi x)+x}{2},
\]

so the support set is equally close in RMSE to both candidates. The query inputs
are 401 evenly spaced points over the **same interval**
\([-\pi/6,\pi/6]\). There is no extrapolation: the denser query grid covers
exactly the support domain. Its target labels are evaluated separately from
\(f\) and \(g\).

Features and targets are standardized using support-set statistics. The
optimization objective is the mean pinball loss over Kumo's 999 quantile
levels. Only the shared token is optimized; Kumo remains frozen.

## Token intervention

The active configuration is:

| Injection | Token layout | Operation |
|---|---|---|
| **direct_add** | **shared** | Add the same learnable vector after every ICL layer |

The run is deliberately restricted to this single configuration. The script
retains the other implementation hooks, but cross-attention and per-layer
tokens are disabled in the active configuration.

## Interpretation

This is an **oracle controllability / capacity test**, not a deployable
inference method: the dense query labels are used as the optimization target
for the token. A successful result shows that the frozen Kumo network can be
driven toward either function through this token pathway. It does not show
that the token can be inferred from the sparse support set without additional
information.

The baseline and the unoptimized random token are retained for every seed.
Optimization history, final tokens, and q10/q50/q90 curves are saved for
inspection.

## Run

From the repository root:

```bash
uv run python examples/tabular/kumo_meta_icl/token_steering.py \
  --device cuda --seeds 0 1 2 --steps 300
```

For a quick smoke test, use `--steps 2 --seeds 0`. The query grid always uses
the same endpoints as the support domain; adjust both by changing
`--support-limit`. No Slurm job is required.

The default output is:

- `runs/kumo_meta_icl_token_steering/results.pt`
- `runs/kumo_meta_icl_token_steering/results.json`

Open **analyze_token_steering.ipynb** from the repository root to inspect the
support construction, prediction curves, token-optimization trajectories, and
metrics. Set **RESULTS_PATH** in the notebook if the output was saved elsewhere.

## Main implementation

- **token_steering.py**: data construction, frozen-model token optimization, metrics, and serialization.
- **analyze_token_steering.ipynb**: visual and tabular analysis.
