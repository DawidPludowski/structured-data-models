# Kumo token-only steering diagnostic

This diagnostic asks whether a freely optimized vector can steer a frozen Kumo
regressor toward one of two functions that are nearly indistinguishable on a
small support set. It deliberately does not instantiate the dataset decoder or
train any adapter.

## Construction

The candidate functions are

\[
f(x)=\sin(x), \qquad g(x)=x.
\]

Seven support inputs are evenly spaced over \([-\pi/6,\pi/6]\). Their labels are
the midpoint

\[
y_s(x)=\frac{\sin(x)+x}{2},
\]

so the support set is equally close in RMSE to both candidates. The query inputs
are 401 evenly spaced points over \([-\pi/2,\pi/2]\), with one query target set
from \(f\) and another from \(g\). This intentionally includes extrapolation
beyond the narrow support interval: the two functions are close on the support
but clearly separated on much of the query interval.

Features and targets are standardized using support-set statistics. The
optimization objective is the mean pinball loss over Kumo's 999 quantile
levels, matching the Kumo regression objective in the technical paper. The
script reports median-quantile RMSE in original target units as an additional
interpretable metric.

## Four token configurations

The experiment crosses two injection mechanisms with two token parameterizations:

| Injection | Token layout | Operation |
|---|---|---|
| **direct_add** | **shared** | Add one shared vector after every ICL layer |
| **direct_add** | **per_layer** | Add a separate vector after each ICL layer |
| **cross_attention** | **shared** | Feed one shared token through a fixed cross-attention module after every ICL layer |
| **cross_attention** | **per_layer** | Feed a layer-specific token through its corresponding fixed cross-attention module |

In all four configurations, only the token parameter is optimized. Kumo and all
cross-attention parameters are frozen. Cross-attention modules use a fixed,
seeded initialization, and their residual gates are set to a nonzero constant.
With a single memory token per layer, attention has only one key/value choice;
therefore its softmax weight is always one. In this diagnostic, the
cross-attention path is a fixed token transformation followed by a residual
injection, not content-selective retrieval.

The shared and per-layer variants begin from the same random vector; the
per-layer vector is replicated across layers initially. This pairs their
initial conditions and isolates the extra per-layer degrees of freedom.

The two paths are not scale-matched: direct addition injects the raw token,
whereas cross-attention first applies its memory LayerNorm and then fixed random
value/output projections. The cross-attention residual gate is set to raw value
2.0 (effective multiplier tanh(2.0)). Treat this as a feasibility comparison
between two intervention mechanisms, not a clean ranking of their intrinsic
capacity. The gate, token initialization scale, and optimizer settings are
configurable from the command line.

## Interpretation

This is an **oracle controllability / capacity test**, not a deployable
inference method: the dense query labels are used as the optimization target
for the token. A successful result would show that the frozen Kumo network can
be driven toward either function through the tested token pathway. It would
not show that the token can be inferred from the sparse support set without
additional information.

The baseline and the unoptimized random token are retained for every
configuration. Optimization history, final tokens, and q10/q50/q90 curves are
saved for inspection.

## Run

From the repository root:

```bash
uv run python examples/tabular/kumo_meta_icl/token_steering.py \\
  --device cuda --seeds 0 1 2 --steps 300
```

For a quick smoke test, use **--steps 2 --seeds 0**. The pretrained Kumo
checkpoint is loaded once per script run. No Slurm job is required.

The default output is:

- **runs/kumo_meta_icl_token_steering/results.pt**
- **runs/kumo_meta_icl_token_steering/results.json**

Open **analyze_token_steering.ipynb** from the repository root to inspect support
ambiguity, prediction curves, token-optimization trajectories, and paired
metrics. Set **RESULTS_PATH** in the notebook if the output was saved elsewhere.

## Main implementation

- **token_steering.py**: data construction, frozen-model token optimization, metrics, and serialization.
- **analyze_token_steering.ipynb**: visual and tabular analysis.
