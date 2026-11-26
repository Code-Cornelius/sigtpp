"""Unit tests for TrainingManager._prune_non_top_models.

No Trainer is constructed: the manager is built with dummy factories and a cfg
whose output_dir points into a tmp dir, so path_link resolves model dirs there.
"""

import os

import pytest

pytest.importorskip("signatory")

from test.paper_experiments.experiment_results import ExperimentResults
from test.paper_experiments.trainingmanager import TrainingManager


def _manager(tmp_path, keep_k):
    cfg = {
        "output_dir": str(tmp_path),
        "experiment_type": "dummy_exp",
        "version": "sigtpp",
        "keep_top_k_models": keep_k,
    }
    return TrainingManager(
        data_factory=lambda c: None,
        model_factory=lambda *a, **k: None,
        model_namer=lambda *a, **k: "x",
        loss_metrics_fn=lambda *a, **k: [],
        config=cfg,
    )


def _make_model_dir(tmp_path, name):
    # Mirrors path_link([OUT_FILE_NAME, experiment_type, "models", name, ""]).
    directory = os.path.join(str(tmp_path), "out", "dummy_exp", "models", name)
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, "model.ckpt"), "wb") as handle:
        handle.write(b"0" * 100)
    return directory


def _row(name, ed):
    # Only val_ED_mean varies, so ranking order is deterministic (lower = better).
    return {"model_name": name, "metrics": {"val_ED_mean": ed}}


def test_prune_keeps_top_k_and_deletes_lowrank_and_failed(tmp_path):
    mgr = _manager(tmp_path, keep_k=2)
    rows = [_row("m1", 1.0), _row("m2", 2.0), _row("m3", 3.0), _row("m4", 4.0)]
    failed = {"model_name": "mfail", "metrics": {"error": "boom"}}
    results = ExperimentResults(rows + [failed], version="sigtpp")
    results.final_test_row = {"model_name": "m1"}
    dirs = {n: _make_model_dir(tmp_path, n) for n in ["m1", "m2", "m3", "m4", "mfail"]}

    mgr._prune_non_top_models(results)

    assert os.path.isdir(dirs["m1"])  # winner, kept
    assert os.path.isdir(dirs["m2"])  # 2nd best, kept
    assert not os.path.isdir(dirs["m3"])  # outside top-2, deleted
    assert not os.path.isdir(dirs["m4"])  # outside top-2, deleted
    assert not os.path.isdir(dirs["mfail"])  # failed config, deleted


def test_prune_keeps_all_top_n_tested_models(tmp_path):
    """When several configs are tested (evaluate_top_n_on_test > 1), every tested
    model's dir must survive pruning even if it falls outside keep_top_k."""
    mgr = _manager(tmp_path, keep_k=1)  # by rank, only m1 would be kept
    rows = [_row("m1", 1.0), _row("m2", 2.0), _row("m3", 3.0)]
    results = ExperimentResults(rows, version="sigtpp")
    # Top-2 tested on test: both must be protected from pruning.
    results.final_test_rows = [{"model_name": "m1"}, {"model_name": "m2"}]
    dirs = {n: _make_model_dir(tmp_path, n) for n in ["m1", "m2", "m3"]}

    mgr._prune_non_top_models(results)

    assert os.path.isdir(dirs["m1"])  # rank-1, kept
    assert os.path.isdir(dirs["m2"])  # tested (top-2), kept despite keep_k=1
    assert not os.path.isdir(dirs["m3"])  # not tested, outside keep_k, deleted


def test_prune_keeps_selected_configs_even_when_their_test_failed(tmp_path):
    """B3: a config SELECTED for top-N testing whose test threw is absent from
    final_test_rows, but its checkpoint must still survive pruning via
    final_test_selected_names (recorded before evaluation, for retry/debug)."""
    mgr = _manager(tmp_path, keep_k=1)  # by rank, only m1 would be kept
    rows = [_row("m1", 1.0), _row("m2", 2.0), _row("m3", 3.0)]
    results = ExperimentResults(rows, version="sigtpp")
    # m1 and m2 were both selected for the top-2 test; m2's test threw, so only m1
    # produced a row. m2 must still be protected via the selected-names set.
    results.final_test_selected_names = ["m1", "m2"]
    results.final_test_rows = [{"model_name": "m1"}]
    dirs = {n: _make_model_dir(tmp_path, n) for n in ["m1", "m2", "m3"]}

    mgr._prune_non_top_models(results)

    assert os.path.isdir(dirs["m1"])  # rank-1 + tested, kept
    assert os.path.isdir(dirs["m2"])  # selected but test failed, kept via selected_names
    assert not os.path.isdir(dirs["m3"])  # not selected, outside keep_k, deleted


@pytest.mark.parametrize("keep_k", [0, -1])
def test_prune_disabled_keeps_all_dirs(tmp_path, keep_k):
    mgr = _manager(tmp_path, keep_k=keep_k)
    rows = [_row("m1", 1.0), _row("m2", 2.0), _row("m3", 3.0)]
    results = ExperimentResults(rows, version="sigtpp")
    dirs = {n: _make_model_dir(tmp_path, n) for n in ["m1", "m2", "m3"]}

    mgr._prune_non_top_models(results)

    assert all(os.path.isdir(d) for d in dirs.values())


def test_prune_default_keep_k_is_one(tmp_path):
    """``keep_top_k_models`` absent/None defaults to one, not "disabled"."""
    mgr = _manager(tmp_path, keep_k=None)
    rows = [_row(f"m{i}", float(i)) for i in range(1, 4)]  # m1..m3, m1 best
    results = ExperimentResults(rows, version="sigtpp")
    results.final_test_row = {"model_name": "m1"}
    dirs = {row["model_name"]: _make_model_dir(tmp_path, row["model_name"]) for row in rows}

    mgr._prune_non_top_models(results)

    assert os.path.isdir(dirs["m1"])  # top-1, kept
    for i in range(2, 4):
        assert not os.path.isdir(dirs[f"m{i}"])  # outside top-1, deleted


def test_prune_skipped_when_interrupted(tmp_path):
    mgr = _manager(tmp_path, keep_k=1)
    mgr._stop_requested = True
    rows = [_row("m1", 1.0), _row("m2", 2.0)]
    results = ExperimentResults(rows, version="sigtpp")
    dirs = {n: _make_model_dir(tmp_path, n) for n in ["m1", "m2"]}

    mgr._prune_non_top_models(results)

    assert all(os.path.isdir(d) for d in dirs.values())


def test_prune_noop_when_no_rankable_rows(tmp_path):
    mgr = _manager(tmp_path, keep_k=1)
    rows = [
        {"model_name": "m1", "metrics": {"error": "x"}},
        {"model_name": "m2", "metrics": {"error": "y"}},
    ]
    results = ExperimentResults(rows, version="sigtpp")
    dirs = {n: _make_model_dir(tmp_path, n) for n in ["m1", "m2"]}

    mgr._prune_non_top_models(results)

    # No val ranking possible -> safe no-op, nothing deleted.
    assert all(os.path.isdir(d) for d in dirs.values())
