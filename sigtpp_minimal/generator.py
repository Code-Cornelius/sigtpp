"""SigTPP generator: sine/cosine embedding, LSTM with learned initial states, three-branch noise decoder with a skip.

The model generates every event from ``t = 0``, starting from a learned input. (The paper code in ``src/`` instead
starts each rollout from a first interarrival time drawn from the data.)
"""

import math
import typing

import torch
from torch import nn

from .scaling import LogDtScaler, masked_mean_std, valid_mask


def _mlp(in_size: int, hidden: int, out_size: int) -> nn.Sequential:
    """Linear-GELU-Linear with Xavier weights and zero biases."""
    net = nn.Sequential(nn.Linear(in_size, hidden), nn.GELU(), nn.Linear(hidden, out_size))
    for layer in (net[0], net[2]):
        nn.init.xavier_uniform_(layer.weight, gain=nn.init.calculate_gain("relu"))
        nn.init.zeros_(layer.bias)
    return net


class TimeEmbedding(nn.Module):
    """Learned sine/cosine embedding: ``[sin(2 pi W t), cos(2 pi W t)] / sqrt(size)``."""

    def __init__(self, size: int = 64) -> None:
        super().__init__()
        if size % 2:
            raise ValueError(f"Embedding size must be even, got {size}.")
        self.size = size
        self.weights = nn.Linear(1, size // 2, bias=False)
        nn.init.xavier_uniform_(self.weights.weight, gain=nn.init.calculate_gain("tanh"))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        phi = self.weights(t) * (2.0 * math.pi)
        return torch.cat([torch.sin(phi), torch.cos(phi)], dim=-1) / math.sqrt(self.size)


class SigTPP(nn.Module):
    """Event-sequence generator on a fixed horizon ``[0, T]``.

    Call :meth:`fit` once on training data, then :meth:`forward` (with gradients) or :meth:`sample`. Every fitted
    statistic is a persistent buffer, so ``state_dict`` alone restores a fitted model.
    """

    EMBED_SIZE: typing.ClassVar[int] = 64
    NOISE_EPS: typing.ClassVar[float] = 1e-12  # decoder noise is log(Exp(1) + 1e-12)
    ELAPSED_CLAMP: typing.ClassVar[float] = 5.0  # upper clamp of the standardised elapsed-time input

    def __init__(self, hidden_size: int = 32) -> None:
        super().__init__()
        self.hidden_size = hidden_size

        self.embedding = TimeEmbedding(self.EMBED_SIZE)
        self.start = nn.Parameter(torch.zeros(1, 1, self.EMBED_SIZE))  # input of the first step
        self.lstm = nn.LSTM(self.EMBED_SIZE, hidden_size, num_layers=1, batch_first=True)
        self.h0 = nn.Parameter(torch.randn(1, 1, hidden_size))
        self.c0 = nn.Parameter(torch.randn(1, 1, hidden_size))
        self._init_lstm()

        # Decoder branches: noise, elapsed time, LSTM state.
        self.noise_net = _mlp(1, hidden_size, hidden_size)
        self.elapsed_net = _mlp(1, hidden_size, hidden_size)
        self.state_net = _mlp(hidden_size, 4 * hidden_size, hidden_size)
        self.head = _mlp(hidden_size, 2 * hidden_size, 1)
        # Noise straight to the output. Through the branches alone the decoder starts almost deterministic.
        self.noise_skip = nn.Parameter(torch.ones(()))

        # Set by fit.
        self.time_scaler = LogDtScaler()
        self.register_buffer("elapsed_mean", torch.zeros(()))
        self.register_buffer("elapsed_std", torch.ones(()))
        self.register_buffer("out_min", torch.zeros(()))
        self.register_buffer("out_max", torch.zeros(()))
        self.register_buffer("horizon", torch.zeros(()))
        self.register_buffer("max_events", torch.zeros((), dtype=torch.long))

    def _init_lstm(self) -> None:
        """Xavier weights per gate, zero biases, forget-gate biases at 1."""
        h = self.hidden_size
        for name, param in self.lstm.named_parameters():
            if "weight" in name:
                for gate in range(4):
                    nn.init.xavier_uniform_(param.data[gate * h : (gate + 1) * h])
            else:
                nn.init.zeros_(param.data)
                nn.init.constant_(param.data[h : 2 * h], 1.0)

    @property
    def is_fitted(self) -> bool:
        return int(self.max_events) > 0

    @torch.no_grad()
    def fit(self, times: torch.Tensor, lengths: torch.Tensor, *, horizon: float) -> "SigTPP":
        """Store everything learned from training data as buffers and initialise the noise skip. Does not optimise."""
        if times.ndim != 3 or times.shape[2] != 1 or lengths.shape != times.shape[:1]:
            raise ValueError(
                f"Expected (N, L+1, 1) times and (N,) lengths, got {tuple(times.shape)}, {tuple(lengths.shape)}."
            )
        if float(times.max()) > horizon:
            raise ValueError(f"Training events exceed the horizon {horizon}.")
        times, lengths = times.to(self.horizon.device), lengths.to(self.horizon.device)
        if int(lengths.max()) < 2:
            raise ValueError("Training data need at least one event.")

        self.time_scaler.fit(times, lengths)
        # Unit slope in log time: the first rollouts spread like exponential waiting times.
        self.noise_skip.fill_(1.0 / float(self.time_scaler.std))

        # Statistics over the cumulative times the decoder sees: the anchor and every event but the last.
        mean, std = masked_mean_std(times, valid_mask(lengths - 1, times.shape[1]))
        self.elapsed_mean.copy_(mean.squeeze())
        self.elapsed_std.copy_(std.squeeze())

        scaled = self.time_scaler(times.diff(dim=1)).squeeze(-1)  # (N, L)
        valid = scaled[valid_mask(lengths - 1, scaled.shape[1])]
        lo, hi = valid.min().item(), valid.max().item()
        # Hard clamp: move each bound outwards by 10% of its own magnitude.
        self.out_min.fill_(lo * (0.9 if lo > 0 else 1.1))
        self.out_max.fill_(hi * (1.1 if hi > 0 else 0.9))
        self.horizon.fill_(float(horizon))
        self.max_events.fill_(int(lengths.max()) - 1)
        return self

    def _decode(self, state: torch.Tensor, elapsed: torch.Tensor, bounds: typing.Tuple[float, float]) -> torch.Tensor:
        """``(N, 1, H), (N, 1, 1) -> (N, 1, 1)``: the next scaled log interarrival time, clamped."""
        # Fresh noise, also in evaluation.
        noise = torch.empty_like(elapsed).exponential_(1.0).add_(self.NOISE_EPS).log_()
        scaled = ((elapsed - self.elapsed_mean) / self.elapsed_std).clamp(max=self.ELAPSED_CLAMP).detach()
        mixed = (self.noise_net(noise) + self.elapsed_net(scaled) + self.state_net(state)) / 2.0
        # Extra term to make the training easier in the demo
        out = self.head(nn.functional.gelu(mixed)) + self.noise_skip * noise
        return out.clamp(min=bounds[0], max=bounds[1])

    def rollout(self, *, batch_size: int) -> torch.Tensor:
        """Free rollouts with gradients: scaled log interarrival times ``(batch_size, max_events, 1)``."""
        if not self.is_fitted:
            raise RuntimeError("Call fit before generating.")
        bounds = (self.out_min.item(), self.out_max.item())
        hn, cn = self.h0.repeat(1, batch_size, 1), self.c0.repeat(1, batch_size, 1)
        inputs = self.start.expand(batch_size, 1, -1)
        elapsed = torch.zeros(batch_size, 1, 1, device=self.horizon.device)
        steps = []  # a list: in-place writes would break autograd through the recurrence
        for _ in range(int(self.max_events)):
            state, (hn, cn) = self.lstm(inputs, (hn, cn))
            x = self._decode(state, elapsed, bounds)
            elapsed = elapsed + self.time_scaler.inverse(x)
            inputs = self.embedding(x)
            steps.append(x)
        return torch.cat(steps, dim=1)

    def to_contract(self, scaled: torch.Tensor) -> typing.Tuple[torch.Tensor, torch.Tensor]:
        """Scaled log interarrival times ``(N, M, 1)`` -> ``(times (N, M+1, 1), lengths (N,))`` cut at the horizon.

        An event counts only if it is at or before T, up to the first one past T. ``lengths == M + 1`` means the
        rollout used every step before reaching T. A first event past T gives ``lengths == 1``.
        """
        cum = self.time_scaler.inverse(scaled).cumsum(dim=1)  # (N, M, 1)
        n, steps = cum.shape[0], cum.shape[1]
        with torch.no_grad():
            before_t = (cum[:, :, 0] <= self.horizon).long().cumprod(dim=1)
            lengths = before_t.sum(dim=1) + 1
        times = torch.cat([cum.new_zeros(n, 1, 1), cum], dim=1)
        last = times[torch.arange(n, device=times.device), lengths - 1].unsqueeze(1)
        return torch.where(valid_mask(lengths, steps + 1).unsqueeze(-1), times, last), lengths

    def forward(self, *, batch_size: int) -> typing.Tuple[torch.Tensor, torch.Tensor]:
        """Free rollouts with gradients, in the data contract: ``(times, lengths)`` with ``max_events + 1`` columns."""
        return self.to_contract(self.rollout(batch_size=batch_size))

    @torch.no_grad()
    def sample(self, *, batch_size: int) -> typing.Tuple[torch.Tensor, torch.Tensor]:
        """:meth:`forward` without gradients."""
        return self(batch_size=batch_size)
