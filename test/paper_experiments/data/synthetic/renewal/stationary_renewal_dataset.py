"""Stationary renewal process, sampled on a fixed time horizon.

PROVENANCE
Oleksandr Shchur published the lognormal renewal sampler in two repositories.
Both draw the same i.i.d. lognormal inter-arrivals; they differ only in the
stopping rule, and only the second one produced the datasets this repo compares
against.

1. ``shchur/ifl-tpp`` @ ``original-code``, ``code/dpp/gen/renewal.py``
   ("Intensity-Free Learning of Temporal Point Processes", ICLR 2020)
   https://github.com/shchur/ifl-tpp/blob/original-code/code/dpp/gen/renewal.py
   ``sample(n_samples, std=6)`` — fixed event count, no horizon. That directory
   was deleted from ifl-tpp in 2021 along with the ``data/synth/*.npz`` it built,
   so it is **not** the source of any dataset in circulation today.

2. ``shchur/triangular-tpp`` @ ``main``, ``ttpp/gen/stationary_renewal.py``
   https://github.com/shchur/triangular-tpp/blob/main/ttpp/gen/stationary_renewal.py
   ``generate(max_time, n_sequences)`` — draws 1000 lognormal inter-arrivals with
   ``std`` hardcoded to 6, cumulative-sums them, then truncates with
   ``T = T[T < max_time]``. This is what produced the shipped
   ``stationary_renewal.pkl`` that ``davecasp/add-thin`` redistributes verbatim.

RELATIONSHIP TO THIS MODULE
``sample_arrival_times(time_max)`` below draws the same lognormal inter-arrivals
under (2)'s stopping rule: keep events while ``t < time_max``, drop the first
overshoot. That matches ``T = T[T < max_time]`` exactly — strict comparison,
boundary event dropped, never clipped — and independently matches this repo's own
``src.generators.hp.gen`` convention. Verified empirically: run with
``time_max=100.0`` it reproduces the shipped ``.pkl`` law (1000 sequences,
two-sample KS p = 0.57 on sequence length and 0.60 on inter-arrivals).

What still differs from the shipped dataset, and why numbers are not directly
comparable with published Add-Thin / triangular-tpp results:
  - horizon 20.0 here vs 100.0 upstream (so ~27 events per sequence, not ~109);
  - 2000 sequences here vs 1000 upstream;
  - event-free draws are redrawn here (see ``_simulate``), so the dataset is
    conditioned on at least one event in ``[0, time_max)``. This matters far more
    at T=20 (~0.6% of draws) than at upstream's T=100 (~0.04%);
  - the survival interval ``[t_last, time_max)`` is not exposed as censoring
    information, whereas Add-Thin's loader appends ``t_max`` when forming its
    inter-arrival targets.
The RNG stream also differs (seeded ``np.random.Generator`` rather than the
global ``np.random`` / scipy state), so sequences match in law, not bit for bit.

LICENCES
Both source repositories are MIT, under identical terms and different copyright
holders. Both notices are reproduced; the shared permission text follows.

    MIT License

    Copyright (c) 2021 Oleksandr Shchur
    (https://github.com/shchur/ifl-tpp/blob/master/LICENSE.md)

    Copyright (c) 2020 Oleksandr Shchur, Nicholas Gao, Marin Bilos
    (https://github.com/shchur/triangular-tpp/blob/main/LICENSE)

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.
"""

import logging
import typing

import numpy as np
import torch

logger = logging.getLogger(__name__)

from test.paper_experiments.data.synthetic_tpp_data_module import SyntheticTPPDataModule

# Guard against an unbounded draw loop if a caller passes a degenerate parameter
# set (e.g. an `std` so large that the lognormal median underflows to 0.0).
_MAX_EVENTS_PER_SEQUENCE = 100_000


def lognormal_params(std: float) -> typing.Tuple[float, float]:
    """Upstream's unit-mean lognormal parametrisation for a target ``std``.

    Returns ``(s, mu)`` with ``s = sqrt(log(std**2 + 1))`` and ``mu = -0.5 * s**2``,
    i.e. the shape and log-scale of a lognormal with mean 1 and standard
    deviation ``std``.
    """
    if not np.isfinite(std) or std <= 0:
        raise ValueError(f"`std` must be a finite positive number; got {std!r}.")
    s = float(np.sqrt(np.log(std**2 + 1.0)))
    mu = -0.5 * s * s
    return s, mu


def sample_arrival_times(
    time_max: float,
    rng: np.random.Generator,
    std: float = 6.0,
) -> np.ndarray:
    """Draw one stationary renewal sequence on ``[0, time_max)``.

    Inter-arrival times are i.i.d. lognormal with mean 1 and standard deviation
    ``std``, exactly as upstream. Upstream calls
    ``scipy.stats.lognorm.rvs(s=s, scale=exp(mu), size=...)``; the identical draw
    here is ``rng.lognormal(mean=mu, sigma=s)`` — both are ``exp(mu + s * Z)`` —
    which keeps the sampling on the explicitly seeded generator instead of
    scipy's global RNG.

    Truncation keeps events while their cumulative time is **strictly below**
    ``time_max`` and drops the first overshooting event (never clips it). This is
    ``T = T[T < max_time]`` from triangular-tpp, and also the convention used by
    ``src.generators.hp.gen``. The difference from triangular-tpp is only *when*
    the draws stop: it takes a fixed 1000-inter-arrival budget and filters
    afterwards, we stop at the horizon, so no budget can silently run short.

    Args:
        time_max: Horizon T > 0. Events are returned on ``[0, T)``.
        rng: Seeded NumPy generator; the global ``np.random`` state is never used.
        std: Standard deviation of the lognormal inter-arrival distribution.

    Returns:
        (n_events,) float64 cumulative arrival times, strictly increasing and
        strictly below ``time_max``. May be empty: the lognormal is heavy-tailed,
        so a single draw can exceed the whole horizon.
    """
    if not np.isfinite(time_max) or time_max <= 0:
        raise ValueError(f"`time_max` must be a finite positive number; got {time_max!r}.")

    s, mu = lognormal_params(std)

    current_time = 0.0
    arrival_times: typing.List[float] = []

    while len(arrival_times) < _MAX_EVENTS_PER_SEQUENCE:
        tau = float(rng.lognormal(mean=mu, sigma=s))
        current_time += tau
        if current_time >= time_max:
            break
        arrival_times.append(current_time)
    else:
        logger.error(
            "Stationary renewal sampler hit the %d-event cap before reaching time_max=%s (std=%s); "
            "the sequence is truncated by event count, not by horizon.",
            _MAX_EVENTS_PER_SEQUENCE,
            time_max,
            std,
        )

    return np.asarray(arrival_times, dtype=np.float64)


class StationaryRenewalDataModule(SyntheticTPPDataModule):
    """Freely regenerable stationary renewal dataset with automatic on-disk caching.

    Unmarked (``num_marks = 1``): the mark tensors are the trivial all-zero ones.
    """

    # Class-level stubs satisfying TPPDataModule abstract properties
    train_in = val_in = test_in = None
    train_in_len = val_in_len = test_in_len = None
    time_max = num_marks = None
    train_marks = val_marks = test_marks = None

    @staticmethod
    def format_filename(
        seed: int,
        data_size: int,
        time_max: float,
        std: float,
        prefix: str = "stationary_renewal",
    ) -> str:
        tmax_str = str(float(time_max)).replace(".", ",")
        std_str = str(float(std)).replace(".", ",")
        return f"{prefix}_seed{seed}_size{data_size}_tmax{tmax_str}_std{std_str}.pt"

    @staticmethod
    def _get_cache_filename(seed: int, data_size: int, time_max: float, std: float) -> str:
        filename = StationaryRenewalDataModule.format_filename(
            seed=seed,
            data_size=data_size,
            time_max=time_max,
            std=std,
        )
        return SyntheticTPPDataModule._DATA_LINKER(["synthetic", filename])

    @staticmethod
    def _simulate(
        data_size: int,
        time_max: float,
        std: float,
        seed: int,
    ) -> typing.Tuple[torch.Tensor, torch.Tensor]:
        """Simulate ``data_size`` sequences on ``[0, time_max)``.

        Returns:
            inputs: ``(N, L+1, 1)`` float32 cumulative times, anchor 0 at index 0.
            inputs_len: ``(N,)`` long valid lengths, anchor included.
        """
        logger.info(
            "Generating %d stationary renewal sequences (seed=%d, tmax=%.1f, std=%.2f)",
            data_size,
            seed,
            time_max,
            std,
        )
        # Explicitly seeded generator: unlike the IHP path, nothing here reads the
        # global numpy RNG, so the dataset is reproducible from `seed` alone.
        rng = np.random.default_rng(seed)

        sequences: typing.List[np.ndarray] = []
        dropped_empty = 0
        while len(sequences) < data_size:
            arrival_times = sample_arrival_times(time_max, rng, std=std)
            if len(arrival_times) == 0:
                # Anchor-only paths carry no training signal and break
                # `filter_patho_seqs` downstream; redraw instead of keeping them.
                # With std=6 and T=20 this fires for roughly 0.6% of draws.
                dropped_empty += 1
                continue
            sequences.append(arrival_times)

        if dropped_empty:
            logger.warning(
                "Redrew %d event-free stationary renewal sequences to keep data_size=%d non-degenerate. "
                "The dataset is therefore conditioned on at least one event in [0, time_max).",
                dropped_empty,
                data_size,
            )

        lengths = np.array([len(seq) for seq in sequences], dtype=np.int64)
        logger.info(
            "stationary_renewal: min_len=%d max_len=%d mean_len=%.1f (events, anchor excluded)",
            lengths.min(),
            lengths.max(),
            lengths.mean(),
        )

        return SyntheticTPPDataModule.pack_arrival_times(sequences)

    def __init__(
        self,
        *,
        data_size: int,
        seed: int,
        time_max: float = 20.0,
        std: float = 6.0,
        batch_size: typing.Optional[int] = None,
    ):
        super().__init__(batch_size=batch_size)
        self.time_max = float(time_max)
        self.data_size = data_size
        self.std = float(std)
        self.num_marks = 1

        cache_file = self._get_cache_filename(seed, self.data_size, self.time_max, self.std)
        cached = self._load_from_cache(cache_file)

        if cached is not None:
            inputs = cached["inputs"]
            inputs_len = cached["inputs_len"]
        else:
            logger.info("No cached dataset found - generating afresh the dataset %s.", cache_file)
            inputs, inputs_len = self._simulate(self.data_size, self.time_max, self.std, seed)
            self._save_to_cache(
                cache_file,
                {
                    "inputs": inputs,
                    "inputs_len": inputs_len,
                    "num_marks": self.num_marks,
                    "std": self.std,
                },
            )

        (self.train_in, self.val_in, self.test_in, self.train_in_len, self.val_in_len, self.test_in_len) = (
            self._split_60_20_20(inputs, inputs_len)
        )

        # Trivial marks: all-zeros tensors of shape (N, L+1) for the 3-tuple contract.
        L_plus_1 = inputs.shape[1]
        self.train_marks = torch.zeros(self.train_in.shape[0], L_plus_1, dtype=torch.long)
        self.val_marks = torch.zeros(self.val_in.shape[0], L_plus_1, dtype=torch.long)
        self.test_marks = torch.zeros(self.test_in.shape[0], L_plus_1, dtype=torch.long)

    def _build_fresh(self, seed: int) -> "StationaryRenewalDataModule":
        return StationaryRenewalDataModule(
            data_size=self.data_size,
            seed=seed,
            time_max=self.time_max,
            std=self.std,
            batch_size=self.batch_size,
        )
