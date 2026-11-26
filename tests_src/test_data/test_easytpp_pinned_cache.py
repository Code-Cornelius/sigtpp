import json
import shutil
from unittest.mock import patch

import pytest
import torch
from datasets import Dataset

from test.paper_experiments.data.real.easytpp.easytpp_dataset import EasyTPPDataModule


def _write_arrow_cache(root, revision):
    directory = root / "easytpp___fixture" / "default" / "0.0.0" / revision
    directory.mkdir(parents=True)
    (directory / "dataset_info.json").write_text(json.dumps({"splits": {}}))
    rows = {"seq_len": [4, 3], "time_since_start": [[0., 1., 2., 3.], [0., 2., 3.]],
            "type_event": [[0, 1, 0, 1], [1, 0, 1]], "dim_process": [2, 2]}
    saved = root / ("source_" + revision)
    Dataset.from_dict(rows).save_to_disk(str(saved))
    arrow = next(saved.glob("*.arrow"))
    for split in ("train", "validation", "test"):
        shutil.copyfile(str(arrow), str(directory / ("fixture-" + split + ".arrow")))


def test_exact_pinned_arrow_cache_loads_all_splits_without_hub(tmp_path, monkeypatch):
    from datasets import config
    monkeypatch.setattr(config, "HF_DATASETS_CACHE", str(tmp_path))
    monkeypatch.setattr(config, "HF_DATASETS_OFFLINE", True)
    _write_arrow_cache(tmp_path, "pinned")
    dm = object.__new__(EasyTPPDataModule)
    dm.DATASET_NAME, dm.DATASET_REVISION, dm.zero_marks = "fixture", "pinned", False
    monkeypatch.setattr(dm, "_cache_dir", lambda: str(tmp_path / "native"))
    with patch("test.paper_experiments.data.real.easytpp.easytpp_dataset.load_dataset") as hub:
        dm._load_data()
    hub.assert_not_called()
    assert dm.num_marks == 2
    for split in ("train", "val", "test"):
        values = getattr(dm, split + "_in")
        assert values.shape == (2, 5, 1) and values.dtype == torch.float32
        assert getattr(dm, split + "_in_len").dtype == torch.long
        assert getattr(dm, split + "_marks").dtype == torch.long
    assert len(list((tmp_path / "native").glob("*.pt"))) == 3


def test_offline_loading_rejects_a_different_cached_revision(tmp_path, monkeypatch):
    from datasets import config
    monkeypatch.setattr(config, "HF_DATASETS_CACHE", str(tmp_path))
    monkeypatch.setattr(config, "HF_DATASETS_OFFLINE", True)
    _write_arrow_cache(tmp_path, "other")
    dm = object.__new__(EasyTPPDataModule)
    dm.DATASET_NAME, dm.DATASET_REVISION, dm.zero_marks = "fixture", "pinned", False
    monkeypatch.setattr(dm, "_cache_dir", lambda: str(tmp_path / "native"))
    with patch("test.paper_experiments.data.real.easytpp.easytpp_dataset.load_dataset") as hub:
        with pytest.raises(FileNotFoundError, match="exact pinned cache"):
            dm._load_data()
    hub.assert_not_called()
