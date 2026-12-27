# TabArena v0.1 Lite

Run from the NX-Tab root in a TabArena environment that includes the NX-Tab adapter (base revision [149be1e](https://github.com/autogluon/tabarena/commit/149be1ed1b9bb106bce5395423585945b0de04d4)). The adapter registers NX-Tab with the same default evaluation settings as Kumo-Tabular Medium.

```bash
python examples/run_lite.py --out lite --num-cpus 4
```

`examples/run_lite.py` evaluates all 51 Lite tasks on a single GPU. The included results were produced under the official 8-fold validation protocol (`8x1`) with 1 NVIDIA H200 GPU and 4 logical CPUs per worker.

## Files

- `lite.csv`: per-task scores for repeat 0, fold 0 across all 51 TabArena v0.1 datasets. Error is `1 − ROC AUC` for binary classification, log loss for multiclass classification, and RMSE for regression (lower is better).
- `leaderboard.csv`: output of `TabArenaContext.compare(subset="lite", plot=False)` with default filters.
- `models.csv`: output of `TabArenaContext.compare(subset="lite", plot=False, exclude_api=True, exclude_systems=True, remove_imputed=True)`.

Both comparison tables retain TabArena's method names, with NX-Tab listed as `[New] TA-NX-TAB (default)`. Row order reflects Elo standing, and `rank` gives mean task rank. Reference pools may change as new methods are added to TabArena.
