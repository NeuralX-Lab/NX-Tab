"""Predict on synthetic held-out rows using NX-Tab.

    python examples/predict.py classification --weights-dir ./weights
    python examples/predict.py regression --weights-dir ./weights

Set NX_TAB_WEIGHTS to omit --weights-dir. Pass --device cuda to use a GPU.
"""

import argparse
from pathlib import Path

import torch
from nx_tab import load_model
from sdm import Stype


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("task", choices=("classification", "regression"))
    parser.add_argument("--weights-dir", type=Path, help="Defaults to NX_TAB_WEIGHTS")
    parser.add_argument("--device", default="cpu", help="PyTorch device (default cpu)")
    args = parser.parse_args()

    features = torch.randn(54, 3, generator=torch.Generator().manual_seed(7))
    features = features.to(args.device)
    score = 2 * features[:, :1] - features[:, 1:2] + 0.5 * features[:, 2:3]
    targets = (score > 0).long() if args.task == "classification" else score
    x_context, x_query = features[:48], features[48:]
    y_context, y_query = targets[:48], targets[48:]

    model = load_model(args.task, device=args.device, weights_dir=args.weights_dir)
    # Only the labeled context is supplied to fit. Query targets are for comparison.
    generator = torch.Generator(device=args.device).manual_seed(7)
    model.fit(x_context, y_context, generator=generator)
    out = model.predict(x_query)

    if args.task == "classification":
        classes = [int(label) for label in out.columns[Stype.numerical]]
        indices = out.numerical.argmax(dim=-1).tolist()
        predicted = [classes[index] for index in indices]
        print("Predicted classes", predicted)
    else:
        median = out["q500"].numerical.squeeze(-1)
        print("Predicted medians", median.tolist())
    print("Held-out targets", y_query.squeeze(-1).tolist())


if __name__ == "__main__":
    main()
