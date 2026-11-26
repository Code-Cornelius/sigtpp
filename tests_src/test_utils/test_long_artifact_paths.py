import os

import pytest
import torch

from src.utils.utils_os import factory_fct_linked_path


@pytest.mark.skipif(os.name != "nt", reason="Windows extended path namespace")
def test_long_training_artifact_path_saves_and_reloads_checkpoint(tmp_path):
    link = factory_fct_linked_path(str(tmp_path), "a" * 100, long_paths=True)
    directory = link(["models", "b" * 100, "c" * 60])
    os.makedirs(directory)
    checkpoint = os.path.join(directory, "model-epoch=0000-val_epdf=0.1000.ckpt")
    assert len(checkpoint) > 260
    assert checkpoint.startswith("\\\\?\\")
    torch.save({"weight": torch.ones(2, dtype=torch.float32)}, checkpoint)
    loaded = torch.load(checkpoint, map_location="cpu")["weight"]
    assert loaded.shape == (2,) and loaded.dtype == torch.float32
    assert torch.allclose(loaded, torch.ones(2))
