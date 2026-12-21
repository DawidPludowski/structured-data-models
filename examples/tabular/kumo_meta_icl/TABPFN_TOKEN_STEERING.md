# TabPFN-2.5 token steering diagnostic

This diagnostic follows the spirit of the Kumo token-steering experiment but uses only the TabPFN-2.5 regression checkpoint. It constructs two candidate functions, `sin(pi*x)` and `x`, with identical ambiguous support labels, and records the frozen TabPFN-2.5 baseline.

**Important limitation:** TabPFN's public `TabPFNRegressor.predict()` returns NumPy outputs. It does not expose a differentiable prediction graph through the supported public API. The preparation script therefore records the episode and baseline but does not claim to optimize a token. The training-free meta-ICL experiment itself uses inference-only direct token injection and does not require gradients.

To complete oracle steering, a direct differentiable call to the v2.5 architecture must reproduce the regressor's fitted preprocessing, target embedding, bar-distribution decoding, and inverse target transform while preserving autograd through the injected hidden-state token. That path is intentionally not approximated with a detached or fake gradient.

Run:

```bash
uv run python examples/tabular/kumo_meta_icl/tabpfn_token_steering.py --device cuda
```

Open `analyze_tabpfn_token_steering.ipynb` to inspect the shared support, candidate functions and frozen TabPFN baseline.
