import os
from pathlib import Path

import pytest
import torch


def _data(task):
    rng = torch.Generator().manual_seed(7)
    x = torch.randn(96 + 1024, 4, generator=rng, dtype=torch.float32)
    x[:, 2] = 0.85 * x[:, 0] + 0.15 * x[:, 2]
    x[::5, 2] = float("nan")
    x[:, 3] = 1
    context, query = x.split([96, 1024])
    # Place the probe row near the decision boundary.
    anchor = 497
    query[anchor] = query.new_tensor([0.15, 0.3, 0.1, 1.0])
    score = context[:, :1] - 0.6 * context[:, 1:2] + 0.3 * context[:, 2:3].nan_to_num(0.0)
    target = 2 + 5 * (score > 0).long() if task == "classification" else score
    return context, target, query, anchor


@pytest.mark.parametrize("task", ["classification", "regression"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_inductive_predictions(task, device):
    checkpoint = "classifier.pt" if task == "classification" else "regressor.pt"
    weights = os.environ.get("NX_TAB_WEIGHTS")
    if not weights or not (Path(weights).expanduser() / checkpoint).is_file():
        pytest.skip(f"Set NX_TAB_WEIGHTS to a directory containing {checkpoint}")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    from nx_tab import load_model

    model = load_model(task, device=device)
    context, target, query, anchor = _data(task)
    context, target, query = (tensor.to(device) for tensor in (context, target, query))
    order = torch.randperm(len(query), generator=torch.Generator().manual_seed(17))
    changed = query.clone()
    changed[:, :3] = 100 - 50 * changed[:, :3]
    changed[anchor] = query[anchor]

    def predict(rows):
        return (
            model(
                context,
                target,
                rows,
                num_estimators=2,
                estimator_batch_size=1,
                generator=torch.Generator(device).manual_seed(7),
            )
            .numerical.float()
            .cpu()
        )

    precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        # Check both FP32 and CUDA FP16 autocast.
        for fp16 in (False, True) if device == "cuda" else (False,):
            with (
                torch.inference_mode(),
                torch.autocast(device, dtype=torch.float16, enabled=fp16),
            ):
                baseline = predict(query)
                reordered = predict(query[order])[order.argsort()]
                alone = predict(query[anchor : anchor + 1])[0]
                perturbed = predict(changed)[anchor]

            batched_anchor = torch.stack((baseline[anchor], reordered[anchor]))
            drifts = {
                "neighbors": (perturbed - baseline[anchor]).abs().max().item(),
                "reorder": (reordered - baseline).abs().max().item(),
                "alone": (alone - batched_anchor).abs().max().item(),
            }
            label = f"{task} {device} {'FP16 autocast' if fp16 else 'FP32'}"
            # A different batch size can select different kernels under FP16.
            # Regression measures all 999 quantiles in target units.
            fp16_shape_atol = 1e-3 if task == "classification" else 2e-3
            for comparison, drift in drifts.items():
                atol = fp16_shape_atol if fp16 and comparison == "alone" else 1e-5
                assert drift <= atol, f"{label} {comparison}: {drift:.3g} > {atol:.3g}"
    finally:
        torch.set_float32_matmul_precision(precision)
