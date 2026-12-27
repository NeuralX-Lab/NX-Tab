import re

import pytest
from nx_tab import checkpoint_path


@pytest.fixture(
    params=[("classification", "classifier.pt"), ("regression", "regressor.pt")],
    ids=["classification", "regression"],
)
def task_file(request):
    return request.param


def test_missing_checkpoint(task_file, tmp_path, monkeypatch):
    task, filename = task_file
    monkeypatch.setenv("NX_TAB_WEIGHTS", str(tmp_path))

    with pytest.raises(FileNotFoundError, match=re.escape(filename)):
        checkpoint_path(task)


def test_checkpoint_with_wrong_sha(task_file, tmp_path, monkeypatch):
    task, filename = task_file
    monkeypatch.setenv("NX_TAB_WEIGHTS", str(tmp_path / "other"))
    (tmp_path / filename).write_bytes(b"not the released checkpoint")

    with pytest.raises(ValueError, match=r"(?i)sha[- ]?256 mismatch"):
        checkpoint_path(task, weights_dir=tmp_path)
