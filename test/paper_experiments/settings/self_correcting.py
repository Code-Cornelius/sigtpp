"""
Experiment factories for the regenerable self-correcting dataset (`self_correcting`).

Simulated on demand at time_max=20; see `data/synthetic/self_correcting/self_correcting_dataset.py` for the
provenance chain and how it differs from the Add-Thin `.pkl` (time_max=100).

Model wiring is reused from settings.poisson.get_model — no duplication of the
per-architecture switch.
"""

import logging

logger = logging.getLogger(__name__)

from src.nn.architectures.architecture_types import Architectures
from test.paper_experiments.data.synthetic.self_correcting.self_correcting_dataset import (
    SelfCorrectingDataModule,
)
from test.paper_experiments.settings.poisson import get_model
from test.paper_experiments.training_helpers import get_model_name, register_experiment


@register_experiment('self_correcting')
def register_self_correcting_factories():
    def data_factory(cfg):
        return SelfCorrectingDataModule(
            data_size=int(cfg.get("smoke_data_size", cfg["data_size"])),
            # Dataset seed is independent of the (multiseed) training seed: every
            # seed in a sweep must train/test against the same data so that
            # cross-seed variance reflects training stochasticity only.
            seed=cfg.get("data_seed", 42),
            time_max=float(cfg["time_max"]),
            mu=float(cfg["mu"]),
            alpha=float(cfg["alpha"]),
            batch_size=cfg["parameter_sets"].get("batch_size", None),
        )

    def model_factory(cfg, data, period_plot_val, datamodel_path, logger_custom, checkpoint=None):
        return get_model(
            version=Architectures(cfg["version"]),
            config=cfg["parameter_sets"],
            data=data,
            period_plot_val=period_plot_val,
            datamodel_path=datamodel_path,
            total_epochs=cfg["epochs"],
            model_checkpoint_path=checkpoint,
            logger_custom=logger_custom,
            server_training=cfg.get("server_training", False),
            n_bootstraps=cfg["n_bootstraps"],
        )

    def model_namer(time_max, cfg, custom_file_name=None):
        return get_model_name(
            'self_correcting',
            cfg["version"],
            custom_file_name,
            cfg["parameter_sets"],
            time_max,
            seed=cfg.get("_multiseed_seed_tag"),
        )

    return {
        "data_factory": data_factory,
        "model_factory": model_factory,
        "model_namer": model_namer,
        "loss_metrics_fn": Architectures.get_metrics,
    }
