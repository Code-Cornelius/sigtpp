"""Shape/dtype contract tests for the time-horizon self-correcting and renewal datasets.

Covers `SelfCorrectingDataModule` and `StationaryRenewalDataModule`,
the freely regenerable ports of the ifl-tpp samplers. Both draw until `time_max`
is crossed instead of drawing a fixed event count, so sequence lengths vary.
"""

import numpy as np
import pytest
import torch

import test.paper_experiments.data.synthetic.self_correcting.self_correcting_dataset as self_correcting_dataset
from test.paper_experiments.data.synthetic.renewal.stationary_renewal_dataset import (
    StationaryRenewalDataModule,
)
from test.paper_experiments.data.synthetic.renewal.stationary_renewal_dataset import (
    lognormal_params,
)
from test.paper_experiments.data.synthetic.renewal.stationary_renewal_dataset import (
    sample_arrival_times as sample_renewal,
)
from test.paper_experiments.data.synthetic.self_correcting.self_correcting_dataset import (
    SelfCorrectingDataModule,
)
from test.paper_experiments.data.synthetic.self_correcting.self_correcting_dataset import (
    sample_arrival_times as sample_self_correcting,
)
from test.paper_experiments.data.synthetic_tpp_data_module import SyntheticTPPDataModule

TIME_MAX = 20.0
SMALL = dict(data_size=60, seed=42, time_max=TIME_MAX)

# Both modules share the (data_size, seed, time_max) constructor signature above,
# so every contract test below runs against both.
MODULES = [SelfCorrectingDataModule, StationaryRenewalDataModule]


@pytest.fixture()
def patched_cache(tmp_path, monkeypatch):
    """Redirect cache I/O to a temp directory so tests never write to data/."""
    monkeypatch.setattr(SyntheticTPPDataModule, "_DATA_LINKER", lambda parts: str(tmp_path / "__".join(parts)))
    yield tmp_path


# ── Samplers ─────────────────────────────────────────────────────────────────


class TestSamplers:
    @pytest.mark.parametrize("sampler", [sample_self_correcting, sample_renewal])
    def test_arrival_times_stay_below_horizon(self, sampler):
        rng = np.random.default_rng(0)
        for _ in range(50):
            times = sampler(TIME_MAX, rng)
            assert times.dtype == np.float64
            assert times.ndim == 1
            if times.size:
                assert times.min() > 0.0
                assert times.max() < TIME_MAX, "the overshooting event must be dropped, not clipped"

    @pytest.mark.parametrize("sampler", [sample_self_correcting, sample_renewal])
    def test_arrival_times_strictly_increasing(self, sampler):
        rng = np.random.default_rng(1)
        for _ in range(50):
            times = sampler(TIME_MAX, rng)
            if times.size > 1:
                assert (np.diff(times) > 0).all()

    @pytest.mark.parametrize("sampler", [sample_self_correcting, sample_renewal])
    def test_same_seed_reproduces_same_sequence(self, sampler):
        first = sampler(TIME_MAX, np.random.default_rng(7))
        second = sampler(TIME_MAX, np.random.default_rng(7))
        assert np.array_equal(first, second)

    @pytest.mark.parametrize("sampler", [sample_self_correcting, sample_renewal])
    def test_non_positive_horizon_raises(self, sampler):
        with pytest.raises(ValueError):
            sampler(0.0, np.random.default_rng(0))

    @pytest.mark.parametrize("alpha", [0.0, -1.0])
    def test_self_correcting_non_positive_alpha_raises(self, alpha):
        with pytest.raises(ValueError, match="alpha"):
            sample_self_correcting(TIME_MAX, np.random.default_rng(0), alpha=alpha)

    def test_self_correcting_event_cap_raises(self, monkeypatch):
        monkeypatch.setattr(self_correcting_dataset, "_MAX_EVENTS_PER_SEQUENCE", 1)
        with pytest.raises(RuntimeError, match="event cap"):
            sample_self_correcting(TIME_MAX, np.random.default_rng(0))

    def test_self_correcting_mean_interarrival_is_alpha_over_mu(self):
        """At stationarity E[tau] = alpha / mu, so a long horizon gives ~T*mu/alpha events."""
        rng = np.random.default_rng(3)
        counts = [len(sample_self_correcting(TIME_MAX, rng, mu=1.0, alpha=1.0)) for _ in range(200)]
        assert 17.0 < float(np.mean(counts)) < 23.0, f"mean count = {np.mean(counts):.2f}"

    def test_lognormal_params_give_unit_mean(self):
        s, mu = lognormal_params(6.0)
        mean = float(np.exp(mu + 0.5 * s * s))
        std = float(np.sqrt((np.exp(s * s) - 1.0) * np.exp(2.0 * mu + s * s)))
        assert mean == pytest.approx(1.0)
        assert std == pytest.approx(6.0)

    def test_lognormal_params_reject_non_positive_std(self):
        with pytest.raises(ValueError):
            lognormal_params(0.0)


# ── Data module contract ─────────────────────────────────────────────────────


class TestDataModuleContract:
    @pytest.mark.parametrize("module_cls", MODULES)
    def test_cumtimes_shape_and_dtype(self, module_cls, patched_cache):
        torch.manual_seed(0)
        dm = module_cls(**SMALL)
        for inputs in (dm.train_in, dm.val_in, dm.test_in):
            assert inputs.ndim == 3
            assert inputs.shape[2] == 1
            assert inputs.dtype == torch.float32
        assert dm.train_in.shape[0] + dm.val_in.shape[0] + dm.test_in.shape[0] == SMALL["data_size"]

    @pytest.mark.parametrize("module_cls", MODULES)
    def test_lengths_dtype_and_range(self, module_cls, patched_cache):
        torch.manual_seed(0)
        dm = module_cls(**SMALL)
        for lengths, inputs in (
            (dm.train_in_len, dm.train_in),
            (dm.val_in_len, dm.val_in),
            (dm.test_in_len, dm.test_in),
        ):
            assert lengths.dtype == torch.long
            assert lengths.shape == (inputs.shape[0],)
            # >= 2: the anchor plus at least one real event (empty draws are redrawn).
            assert (lengths >= 2).all()
            assert (lengths <= inputs.shape[1]).all()

    @pytest.mark.parametrize("module_cls", MODULES)
    def test_lengths_vary_across_sequences(self, module_cls, patched_cache):
        """Time-horizon sampling must not produce the fixed-length ifl-tpp shape."""
        torch.manual_seed(0)
        dm = module_cls(**SMALL)
        assert dm.train_in_len.unique().numel() > 1

    @pytest.mark.parametrize("module_cls", MODULES)
    def test_anchor_is_zero(self, module_cls, patched_cache):
        torch.manual_seed(0)
        dm = module_cls(**SMALL)
        assert torch.all(dm.train_in[:, 0, 0] == 0.0)
        assert torch.all(dm.val_in[:, 0, 0] == 0.0)

    @pytest.mark.parametrize("module_cls", MODULES)
    def test_cumtimes_contain_no_nan(self, module_cls, patched_cache):
        """Padding is constant, matching `TPPDataModule.train_in`'s documented contract."""
        torch.manual_seed(0)
        dm = module_cls(**SMALL)
        assert not torch.isnan(dm.train_in).any()
        assert not torch.isnan(dm.val_in).any()
        assert not torch.isnan(dm.test_in).any()

    @pytest.mark.parametrize("module_cls", MODULES)
    def test_padding_repeats_last_valid_time(self, module_cls, patched_cache):
        torch.manual_seed(0)
        dm = module_cls(**SMALL)
        padded_length = dm.train_in.shape[1]
        for i in range(dm.train_in.shape[0]):
            seq_len = int(dm.train_in_len[i].item())
            if seq_len == padded_length:
                continue
            last_valid = dm.train_in[i, seq_len - 1, 0]
            assert torch.allclose(dm.train_in[i, seq_len:, 0], last_valid)

    @pytest.mark.parametrize("module_cls", MODULES)
    def test_valid_events_strictly_increasing_and_below_horizon(self, module_cls, patched_cache):
        torch.manual_seed(0)
        dm = module_cls(**SMALL)
        for i in range(dm.train_in.shape[0]):
            seq_len = int(dm.train_in_len[i].item())
            times = dm.train_in[i, :seq_len, 0]
            assert (times[1:] - times[:-1] > 0).all(), f"sequence {i} has a non-positive inter-arrival"
            assert float(times[-1]) < TIME_MAX

    @pytest.mark.parametrize("module_cls", MODULES)
    def test_marks_are_trivial_single_class(self, module_cls, patched_cache):
        torch.manual_seed(0)
        dm = module_cls(**SMALL)
        assert dm.num_marks == 1
        for marks, inputs in (
            (dm.train_marks, dm.train_in),
            (dm.val_marks, dm.val_in),
            (dm.test_marks, dm.test_in),
        ):
            assert marks.shape == inputs.shape[:2]
            assert marks.dtype == torch.long
            assert torch.all(marks == 0)

    @pytest.mark.parametrize("module_cls", MODULES)
    def test_time_max_is_stored(self, module_cls, patched_cache):
        dm = module_cls(**SMALL)
        assert dm.time_max == TIME_MAX

    @pytest.mark.parametrize("module_cls", MODULES)
    def test_dataloader_emits_three_tuple(self, module_cls, patched_cache):
        dm = module_cls(**SMALL)
        batch = next(iter(dm.train_dataloader()))
        assert len(batch) == 3
        inputs, lengths, marks = batch
        assert inputs.shape[0] == lengths.shape[0] == marks.shape[0]


# ── Caching and seeding ──────────────────────────────────────────────────────


class TestCacheAndSeeding:
    @pytest.mark.parametrize("module_cls", MODULES)
    def test_cache_roundtrip_is_identical(self, module_cls, patched_cache):
        first = module_cls(**SMALL)
        second = module_cls(**SMALL)  # served from the cache written by `first`
        assert torch.equal(first.train_in, second.train_in)
        assert torch.equal(first.train_in_len, second.train_in_len)

    @pytest.mark.parametrize("module_cls", MODULES)
    def test_same_seed_is_reproducible_without_cache(self, module_cls, tmp_path, monkeypatch):
        """Regeneration is driven by `seed` alone: no reliance on the global numpy RNG."""
        monkeypatch.setattr(SyntheticTPPDataModule, "_DATA_LINKER", lambda parts: str(tmp_path / "a__".join(parts)))
        np.random.seed(1234)
        first = module_cls(**SMALL)
        monkeypatch.setattr(SyntheticTPPDataModule, "_DATA_LINKER", lambda parts: str(tmp_path / "b__".join(parts)))
        np.random.seed(4321)
        second = module_cls(**SMALL)
        assert torch.equal(first.train_in, second.train_in)

    @pytest.mark.parametrize("module_cls", MODULES)
    def test_different_seed_gives_different_data(self, module_cls, patched_cache):
        first = module_cls(**SMALL)
        second = module_cls(data_size=SMALL["data_size"], seed=SMALL["seed"] + 1, time_max=TIME_MAX)
        assert not torch.equal(first.train_in_len, second.train_in_len)

    def test_self_correcting_filename_encodes_parameters(self):
        name = SelfCorrectingDataModule.format_filename(seed=42, data_size=2000, time_max=20.0, mu=1.0, alpha=1.0)
        assert name == "self_correcting_seed42_size2000_tmax20,0_mu1,0_alpha1,0.pt"

    def test_stationary_renewal_filename_encodes_parameters(self):
        name = StationaryRenewalDataModule.format_filename(seed=42, data_size=2000, time_max=20.0, std=6.0)
        assert name == "stationary_renewal_seed42_size2000_tmax20,0_std6,0.pt"

    def test_different_parameters_give_different_filenames(self):
        assert SelfCorrectingDataModule.format_filename(
            seed=42, data_size=2000, time_max=20.0, mu=1.0, alpha=1.0
        ) != SelfCorrectingDataModule.format_filename(seed=42, data_size=2000, time_max=20.0, mu=2.0, alpha=1.0)
        assert StationaryRenewalDataModule.format_filename(
            seed=42, data_size=2000, time_max=20.0, std=6.0
        ) != StationaryRenewalDataModule.format_filename(seed=42, data_size=2000, time_max=20.0, std=2.0)


# ── Shared packing helper ────────────────────────────────────────────────────


class TestPackArrivalTimes:
    def test_prepends_anchor_and_constant_pads(self):
        inputs, inputs_len = SyntheticTPPDataModule.pack_arrival_times([np.array([1.0, 2.0, 3.0]), np.array([0.5])])
        assert inputs.shape == (2, 4, 1)
        assert inputs.dtype == torch.float32
        assert inputs_len.dtype == torch.long
        assert inputs_len.tolist() == [4, 2]
        assert inputs[0, :, 0].tolist() == pytest.approx([0.0, 1.0, 2.0, 3.0])
        assert inputs[1, :, 0].tolist() == pytest.approx([0.0, 0.5, 0.5, 0.5])

    def test_empty_sequence_is_anchor_only(self):
        inputs, inputs_len = SyntheticTPPDataModule.pack_arrival_times([np.array([1.0]), np.array([])])
        assert inputs_len.tolist() == [2, 1]
        assert inputs[1, :, 0].tolist() == pytest.approx([0.0, 0.0])
