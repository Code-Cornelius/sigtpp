"""
Shared model-factory logic for all EDITPP datasets.

Each dataset settings file imports make_editpp_factories() and calls it with its
own data-module class and canonical experiment name.
"""

import typing

from src.data_types.sigw_loss_data_props import SigWLossDataProps, sigw_loss_data_props_from_config
from src.metrics.anchors.terminal_anchor_mode import TerminalAnchorMode
from src.nn.architectures.architecture_types import Architectures
from src.nn.architectures.tpp_architecture import TPPArchitecture
from test.paper_experiments.training_helpers import get_model_name, register_experiment


def _build_model(
    version: Architectures,
    config: dict,
    data,
    period_plot_val: int,
    datamodel_path: str,
    total_epochs: int,
    model_checkpoint_path: typing.Optional[str] = None,
    logger_custom=None,
    server_training: bool = False,
    n_bootstraps: int = 1,
    train_seq_cap: typing.Optional[int] = None,
) -> TPPArchitecture:
    model_class = Architectures.get_model_class(version)
    if Architectures.is_sigtpp_family(version):
        model_kwargs = {
            "data_train": data.train_in,
            "data_train_lens": data.train_in_len,
            "data_val": data.val_in,
            "data_val_lens": data.val_in_len,
            "period_plot_val": period_plot_val,
            "loss_properties": sigw_loss_data_props_from_config(config, False, True),
            "learning_rate": config["lr_gen"],
            "concentration_factor": config["concentration_factor"],
            "hid_size_rep": config["hid_size_rep"],
            "use_teacher_forcing": config["use_teacher_forcing"],
            "total_epochs": total_epochs,
            "t_max": data.time_max,
            "output_dir": datamodel_path,
            "enable_plot": not server_training,
            "plot_every_n_val_steps": 2 if server_training else 1,
            "terminal_anchor_mode": TerminalAnchorMode(config["terminal_anchor"]),
            "detach_cum_channel": config["detach_cum_channel"],
            "use_lr_scheduler": config.get("use_lr_scheduler", False),
            "num_marks": data.num_marks,
            "train_marks": data.train_marks,
            "val_marks": data.val_marks,
            "mark_loss_weight": config["mark_loss_weight"],
            # Cap sequence lengths during training on long EditTPP datasets.
            "train_seq_cap": train_seq_cap,
        }
        if version is Architectures.SIGREG:
            model_kwargs.update(
                regression_loss_type=config.get("regression_loss_type", "mae"),
                lambda_regression=config.get("lambda_regression", 1.0),
                noise_mode=config.get("noise_mode", "existing"),
            )
    elif version == Architectures.WGAN:
        model_kwargs = {
            "data_train": data.train_in,
            "data_train_lens": data.train_in_len,
            "data_val": data.val_in,
            "data_val_lens": data.val_in_len,
            "lr_gen": config["lr_gen"],
            "lr_disc": config["lr_disc"],
            "hidden_size_rnn": config["hid_size_rnn"],
            "concentration_factor": config["concentration_factor"],
            "lipschitz_reg": config["lipschitz_reg"],
            "t_max": data.time_max,
            "period_plot_val": period_plot_val,
            "output_dir": datamodel_path,
            "enable_plot": not server_training,
            "plot_every_n_val_steps": 2 if server_training else 1,
            "num_marks": data.num_marks,
            "train_marks": data.train_marks,
            "val_marks": data.val_marks,
        }
    elif version == Architectures.DDPM:
        model_kwargs = {
            "data_train": data.train_in,
            "data_train_lens": data.train_in_len,
            "data_val": data.val_in,
            "data_val_lens": data.val_in_len,
            "lr": config["lr"],
            "hidden_size_rnn": config["hid_size_rnn"],
            "concentration_factor": config["concentration_factor"],
            "num_diff_steps": config["num_diff_steps"],
            "t_max": data.time_max,
            "period_plot_val": period_plot_val,
            "output_dir": datamodel_path,
            "enable_plot": not server_training,
            "plot_every_n_val_steps": 50 if server_training else 10,
            "num_marks": data.num_marks,
            "train_marks": data.train_marks,
            "val_marks": data.val_marks,
        }
    elif version == Architectures.DETER:
        model_kwargs = {
            "data_train": data.train_in,
            "data_train_lens": data.train_in_len,
            "data_val": data.val_in,
            "data_val_lens": data.val_in_len,
            "period_plot_val": period_plot_val,
            "loss_properties": SigWLossDataProps(5, False, True),
            "learning_rate": config["lr_gen"],
            "concentration_factor": 1.0,
            "hid_size_rep": config["hid_size_rep"],
            "t_max": data.time_max,
            "output_dir": datamodel_path,
            "enable_plot": not server_training,
            "plot_every_n_val_steps": 1,
            "num_marks": data.num_marks,
            "train_marks": data.train_marks,
            "val_marks": data.val_marks,
        }
    elif version == Architectures.GAMMA:
        model_kwargs = {
            "data_train": data.train_in,
            "data_train_lens": data.train_in_len,
            "data_val": data.val_in,
            "data_val_lens": data.val_in_len,
            "loss_properties": SigWLossDataProps(5, False, True),
            "learning_rate": config["learning_rate"],
            "t_max": data.time_max,
            "output_dir": datamodel_path,
            "enable_plot": not server_training,
            "period_plot_val": period_plot_val,
            "num_marks": data.num_marks,
            "train_marks": data.train_marks,
            "val_marks": data.val_marks,
        }
    elif version == Architectures.VAE:
        model_kwargs = {
            "data_train": data.train_in,
            "data_train_lens": data.train_in_len,
            "data_val": data.val_in,
            "data_val_lens": data.val_in_len,
            "lr": config["lr"],
            "hidden_size_rnn": config["hid_size_rnn"],
            "concentration_factor": config["concentration_factor"],
            "latent_dim": config["latent_dim"],
            "t_max": data.time_max,
            "period_plot_val": period_plot_val,
            "output_dir": datamodel_path,
            "enable_plot": not server_training,
            "plot_every_n_val_steps": 2 if server_training else 1,
            "kl_anneal_epochs": config["kl_anneal_epochs"],
            "free_bits": config["free_bits"],
            "recon_weight": config["recon_weight"],
            "num_marks": data.num_marks,
            "train_marks": data.train_marks,
            "val_marks": data.val_marks,
        }
    else:
        raise ValueError(f"Unknown version: {version}")

    model_kwargs["n_bootstraps"] = n_bootstraps

    if model_checkpoint_path:
        return model_class.load_from_checkpoint(checkpoint_path=model_checkpoint_path, **model_kwargs)

    model = model_class(**model_kwargs)

    if logger_custom is not None and hasattr(model, "approx_err") and hasattr(model, "approx_err_histoloss"):
        logger_custom.set_base_error(
            model.approx_err if Architectures.is_sigtpp_family(version) else None,
            model.approx_err_histoloss,
        )

    return model


def make_editpp_factories(experiment_name: str, data_module_class):
    """
    Register and return the 4-callable bundle for one EDITPP dataset.

    Parameters
    ----------
    experiment_name : str
        The name used both in @register_experiment and in model file naming.
    data_module_class : type
        The EditTPPDataModule subclass for this dataset.
    """

    @register_experiment(experiment_name)
    def _register():
        def data_fn(cfg):
            return data_module_class(
                batch_size=cfg["parameter_sets"].get("batch_size", None),
            )

        def model_fn(cfg, data, period_plot_val, datamodel_path, logger_custom, checkpoint=None):
            return _build_model(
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
                # Per-dataset training length cap supplied at the top level of the dataset's
                # experiment.yaml (parameter_sets cannot carry it: the shared model config
                # wins the shallow merge in load_experiment_config). None => uncapped.
                train_seq_cap=cfg.get("train_seq_cap"),
            )

        def name_fn(time_max, cfg, custom_file_name=None):
            return get_model_name(
                experiment_name,
                cfg["version"],
                custom_file_name,
                cfg["parameter_sets"],
                time_max,
                seed=cfg.get("_multiseed_seed_tag"),
            )

        return {
            "data_factory": data_fn,
            "model_factory": model_fn,
            "model_namer": name_fn,
            "loss_metrics_fn": Architectures.get_metrics,
        }
