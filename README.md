# NX-Tab

NX-Tab is a tabular foundation model from Neural-X Lab based on the [Kumo-Tabular Medium](https://arxiv.org/abs/2611.23001) architecture. Instead of Kumo's fixed column-offset grouping, its cell encoder groups each feature with its most strongly correlated features estimated from the training context (falling back to the feature itself when no partner is significant), and its row attention omits column-position rotary embeddings. Both changes apply during pretraining and inference, so the checkpoints require NX-Tab's loader rather than the unmodified Kumo network. We pretrained separate classification and regression models from scratch on synthetic tables.

| Checkpoint | Output | Parameters |
|---|---|---:|
| `classifier.pt` | Class probabilities | 61,485,242 |
| `regressor.pt` | 999 quantiles | 62,492,055 |

## Quick start

Use Python 3.11 or later with Git and PyTorch. For GPU inference, install a PyTorch build compatible with your CUDA environment first.

```bash
git clone --branch v0.1.0 https://github.com/NeuralX-Lab/NX-Tab.git
cd NX-Tab
python -m pip install .
python examples/predict.py classification
python examples/predict.py regression
```

Append `--device cuda` to either example to use a GPU. On first use the loader downloads the pinned checkpoint from [Hugging Face Hub](https://huggingface.co/NeuralX-Lab/NX-Tab) (`93fe28f9635b14776217556023201ec9a2ad9603`) into the standard Hugging Face cache and verifies its [SHA-256 digest](SHA256SUMS).

For offline inference, put the two files in one directory and set `NX_TAB_WEIGHTS` to that directory, or pass `weights_dir=` to the loader. The explicit path takes precedence. A missing or invalid local file raises an error.

### Using the Python API

```python
import torch
from sdm import Stype
from nx_tab import load_model

rng = torch.Generator().manual_seed(7)
x = torch.randn(64, 4, generator=rng)
y = (x[:, :1] + x[:, 1:2] > 0).long()

model = load_model("classification", device="cpu")
model.fit(x[:56], y[:56], generator=rng)
out = model.predict(x[56:])
print(out.columns[Stype.numerical])
print(out.numerical)
```

The labeled rows provide context. Fitting caches the context for later queries without updating the network weights. For regression, call `load_model("regression")` and fit it with floating-point targets. Read the median from `out["q500"].numerical` or use the mean across quantiles for the point prediction used in our benchmark. The [full example](examples/predict.py) shows both tasks. For the underlying PyTorch module, use `nx_tab.load_network`.

## Training and evaluation

Both checkpoints were pretrained from scratch on synthetic tables only; no real-world tables were used for weight updates. Real development datasets separate from TabArena were used for model design and selection, and TabArena results were inspected during development.

We evaluated the default model on the first split of each of the 51 TabArena v0.1 datasets using the official 8-fold validation protocol and `TabArenaContext.compare()`. These author-run comparisons await maintainer verification. Positions refer to each comparison pool at evaluation time.

| Lite comparison | NX-Tab | Kumo Medium | ΔElo |
|---|---:|---:|---:|
| [Local models without imputation](results/models.csv) | 1997.4 | 1941.8 | +55.6 |
| [Default comparison](results/leaderboard.csv) | 1951.0 | 1903.1 | +47.9 |

NX-Tab placed 7th of 109 entries in the first comparison and 10th of 139 in the second. The pools differ, so compare scores within each row. See [individual scores](results/lite.csv) and the [reproduction instructions](results/README.md).

## License

The [NX-Tab Non-Commercial Research and Education License v1.0](LICENSE) covers our original code, documentation and both checkpoints. Commercial use requires prior written permission from the relevant rights holders. Third-party materials retain their own terms.

## Tests

```bash
python -m pip install pytest
NX_TAB_WEIGHTS=/path/to/weights python -m pytest -q
```

Tests verify checkpoint SHA-256 handling, cached and direct inference parity, estimator batching, and inductive prediction invariance across query order, neighbor perturbations, and batch sizes under FP32 and CUDA FP16. Without `NX_TAB_WEIGHTS`, only tests that do not require local weights run.

## Credits

NX-Tab uses [NVIDIA Structured Data Models](https://github.com/NVIDIA/structured-data-models) and adapts cell encoding code derived from [TabFM](https://github.com/google-research/tabfm). See [NOTICE](NOTICE) for attribution and changes. This is an independent Neural-X Lab release.
