"""SigTPP minimal: train an event-sequence generator on a fixed horizon by matching expected path signatures."""

from .data import load_data, make_hawkes, make_inh_poisson
from .generator import SigTPP
from .loss import SignatureLoss
from .train import evaluate, train

__all__ = ["SigTPP", "SignatureLoss", "evaluate", "load_data", "make_hawkes", "make_inh_poisson", "train"]
