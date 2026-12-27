import os

import pytest
import torch
from nx_tab import load_model
from sdm import Stype
from sdm.models import KumoTabular

pytestmark = pytest.mark.skipif(
    not os.environ.get("NX_TAB_WEIGHTS"),
    reason="Set NX_TAB_WEIGHTS to run real-weight prediction tests",
)


@pytest.fixture(scope="module", params=["classification", "regression"])
def task(request):
    return request.param


@pytest.fixture(scope="module")
def model(task):
    return load_model(task)


@pytest.fixture
def data(task):
    x_context = torch.stack(
        (torch.linspace(-2, 2, 16), torch.sin(torch.arange(16.0))), dim=1
    )
    score = 3 * x_context[:, :1] - x_context[:, 1:]
    y_context = 2 + 5 * (score > 0).long() if task == "classification" else score
    x_query = torch.tensor([[-1.5, -0.3], [1.4, 0.5], [0.4, -0.7]])
    return x_context, y_context, x_query


def _generator():
    return torch.Generator().manual_seed(7)


def _assert_predictions_close(actual, expected):
    assert actual.columns[Stype.numerical] == expected.columns[Stype.numerical]
    torch.testing.assert_close(
        actual.numerical, expected.numerical, rtol=1e-4, atol=1e-4
    )


def test_predicts_held_out_rows(task, model, data):
    assert isinstance(model, KumoTabular)
    x_context, y_context, x_query = data
    out = model(x_context, y_context, x_query, generator=_generator())
    values = out.numerical
    assert values.device.type == "cpu"
    assert torch.isfinite(values).all()
    assert values.shape[0] == len(x_query)

    if task == "classification":
        assert set(out.columns[Stype.numerical]) == {"2", "7"}
        assert ((0 <= values) & (values <= 1)).all()
        torch.testing.assert_close(values.sum(dim=-1), torch.ones_like(values[:, 0]))
    else:
        assert out.columns[Stype.numerical] == tuple(
            f"q{i:03d}" for i in range(1, 1000)
        )
        assert (values.diff(dim=-1) >= 0).all()

    assert not torch.allclose(values[0], values[1])


def test_cache_parity_query_order_and_query_batches(model, data):
    x_context, y_context, x_query = data
    expected = model(*data, generator=_generator())
    model.fit(x_context, y_context, generator=_generator())
    try:
        _assert_predictions_close(model.predict(x_query), expected)

        order = torch.tensor([2, 0, 1])
        _assert_predictions_close(model.predict(x_query[order]), expected[order])

        batches = [model.predict(rows) for rows in x_query.split(2)]
        _assert_predictions_close(torch.cat(batches), expected)
    finally:
        model.clear()


def test_estimator_batching_matches_sequential(model, data):
    sequential = model(
        *data, num_estimators=2, estimator_batch_size=1, generator=_generator()
    )
    batched = model(
        *data, num_estimators=2, estimator_batch_size=2, generator=_generator()
    )
    _assert_predictions_close(batched, sequential)


def test_prediction_is_independent_of_other_query_rows(model, data):
    x_context, y_context, x_query = data
    expected = model(*data, generator=_generator())[:1]

    alone = model(x_context, y_context, x_query[:1], generator=_generator())
    _assert_predictions_close(alone, expected)

    changed = x_query.clone()
    changed[1:] += 100
    changed_out = model(x_context, y_context, changed, generator=_generator())
    _assert_predictions_close(changed_out[:1], expected)
