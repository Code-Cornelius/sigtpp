import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from config import ROOT_DIR
from test.paper_experiments.training_helpers import (
    get_experiment_entry,
    get_model_name,
    load_experiment_config,
    parse_model_dir_to_cfg,
)


class TestLoadExperimentConfig(unittest.TestCase):

    def test_signature_cutoff_names_roundtrip_and_legacy_names_keep_default(self):
        for version in ("sigtpp", "sigreg"):
            cfg = load_experiment_config(f"poisson_three_marks/{version}.yaml")
            params = {key: values[0] for key, values in cfg["parameter_sets"].items()}
            names = set()
            for threshold in (None, 1e-8, 1e-7, 1.00001e-7):
                params["signature_std_threshold"] = threshold
                name = get_model_name("x", version, None, params, 12.0)
                names.add(name)
                recovered = parse_model_dir_to_cfg(name, "poisson_three_marks", "", ref_cfg_override=cfg)["parameter_sets"]
                if threshold is None:
                    self.assertIsNone(recovered["signature_std_threshold"])
                else:
                    self.assertEqual(recovered["signature_std_threshold"], threshold)
            self.assertEqual(len(names), 4)

            # Historical names must not inherit the new YAML's 1e-8 cutoff.
            del params["signature_std_threshold"]
            legacy_name = get_model_name("x", version, None, params, 12.0)
            recovered = parse_model_dir_to_cfg(legacy_name, "poisson_three_marks", "", ref_cfg_override=cfg)["parameter_sets"]
            self.assertIsNone(recovered["signature_std_threshold"])
            # An old reference YAML must also parse a new explicit cutoff token.
            del cfg["parameter_sets"]["signature_std_threshold"]
            params["signature_std_threshold"] = 1e-7
            name = get_model_name("x", version, None, params, 12.0)
            recovered = parse_model_dir_to_cfg(name, "poisson_three_marks", "", ref_cfg_override=cfg)["parameter_sets"]
            self.assertAlmostEqual(recovered["signature_std_threshold"], 1e-7, delta=1e-12)

    def test_production_signature_grids_use_legacy_cutoff(self):
        for config in (
            "sigtpp",
            "sigtpp_degree_ablation",
            "sigreg",
        ):
            params = load_experiment_config(f"poisson_three_marks/{config}.yaml")["parameter_sets"]
            self.assertEqual(len(params["signature_std_threshold"]), 1)
            self.assertAlmostEqual(params["signature_std_threshold"][0], 1e-8, delta=1e-12)
        for config, scheduler in (("sigtpp", [False]), ("sigreg", [True])):
            params = load_experiment_config(f"poisson_three_marks/{config}.yaml")["parameter_sets"]
            self.assertEqual(params["use_lr_scheduler"], scheduler)


    def test_two_part_path_merges_experiment_yaml_into_shared_model_config(self):
        cfg = load_experiment_config("poisson_three_marks/ddpm_test.yaml")

        self.assertEqual(cfg["experiment_type"], "poisson_three_marks")
        self.assertEqual(cfg["version"], "ddpm")
        self.assertEqual(cfg["num_marks"], 3)
        self.assertEqual(cfg["mark_probs"], [0.7, 0.05, 0.25])

    def test_experiment_yaml_supplies_dataset_specific_params(self):
        cfg = load_experiment_config("hawkes_3x3/ddpm_test.yaml")

        self.assertEqual(cfg["experiment_type"], "hawkes_3x3")
        self.assertEqual(cfg["version"], "ddpm")
        self.assertEqual(cfg["time_max"], 15.0)
        self.assertEqual(cfg["baseline"], [0.5, 0.5, 0.5])
        self.assertEqual(cfg["adjacency"], [[0.5, 0.1, 0.0], [0.1, 0.0, 0.0], [0.0, 0.0, 0.1]])
        self.assertEqual(cfg["decays"], [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]])

    def test_model_yaml_wins_on_conflict(self):
        """Model YAML values must overwrite experiment.yaml values on conflict."""
        # Patch _load_yaml_file so both calls return controlled data with a shared key (seeds).
        # hawkes_3x3/experiment.yaml exists on disk, so the merge branch is taken.
        with patch("test.paper_experiments.training_helpers._load_yaml_file") as mock_load:
            mock_load.side_effect = [
                {"version": "ddpm", "seeds": [42], "n_bootstraps": 5},  # model YAML
                {"seeds": [999], "time_max": 15.0},  # experiment.yaml with conflicting seeds
            ]
            cfg = load_experiment_config("hawkes_3x3/ddpm_test.yaml")

        self.assertEqual(cfg["seeds"], [42])  # model YAML wins
        self.assertEqual(cfg["time_max"], 15.0)  # experiment.yaml fills in

    def test_experiment_type_is_injected_from_path_not_experiment_yaml(self):
        # poisson_three_marks/experiment.yaml has no experiment_type key,
        # but even if it did, the path-injected value must win.
        cfg = load_experiment_config("poisson_three_marks/ddpm_test.yaml")
        self.assertEqual(cfg["experiment_type"], "poisson_three_marks")

    def test_no_experiment_yaml_still_loads(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            configs = Path(temp_dir) / "test/paper_experiments/configs"
            configs.mkdir(parents=True)
            (configs / "ddpm_test.yaml").write_text(
                "version: ddpm\nn_bootstraps: 5\nseeds: [42]\n", encoding="utf-8"
            )
            with patch("test.paper_experiments.training_helpers.ROOT_DIR", temp_dir):
                cfg = load_experiment_config("example_dataset/ddpm_test.yaml")

        self.assertEqual(cfg["experiment_type"], "example_dataset")
        self.assertEqual(cfg["version"], "ddpm")
        self.assertNotIn("num_marks", cfg)
        self.assertNotIn("mark_probs", cfg)

    def test_sigtpp_config_uses_relative_sig_degree_grid(self):
        cfg = load_experiment_config("poisson_three_marks/sigtpp_test.yaml")

        params = cfg["parameter_sets"]
        self.assertEqual(params["relative_sig_degree"], [0])
        self.assertNotIn("use_degree_detector", params)
        self.assertNotIn("sig_degree", params)

    def test_sigtpp_run_name_grammar_roundtrips(self):
        """The run-name parser must recover parameters from the shared SigTPP grid.

        Hand-written names previously masked a parsing failure on the actual
        grid. The grid can use either of two mutually exclusive sig-degree modes
        (`relative_sig_degree` vs the absolute `sig_degree`), so this test
        discovers whichever mode is live rather than assuming one, keeping it
        stable across paper-param sweeps.
        """
        cfg = load_experiment_config("poisson_three_marks/sigtpp.yaml")
        params = {key: values[0] for key, values in cfg["parameter_sets"].items()}
        sig_keys = {"relative_sig_degree", "sig_degree"} & params.keys()
        self.assertEqual(len(sig_keys), 1, f"expected exactly one sig-degree mode key, got {sig_keys}")
        sig_key = sig_keys.pop()
        sig_value = -2 if sig_key == "relative_sig_degree" else 2
        self.assertIn("use_teacher_forcing", params)
        self.assertIn("use_lr_scheduler", params)
        params[sig_key] = sig_value
        params["use_teacher_forcing"] = False
        params["use_lr_scheduler"] = True

        # The inverse parser recovers the grid values, distinguishing the two use_* booleans.
        configs_root = os.path.join(ROOT_DIR, "test", "paper_experiments", "configs")
        parsed_name = get_model_name("x", "sigtpp", None, params, 1000.0)
        out_cfg = parse_model_dir_to_cfg(
            parsed_name, "poisson_three_marks", configs_root, ref_cfg_override=cfg
        )
        recovered = out_cfg["parameter_sets"]
        self.assertEqual(recovered[sig_key], sig_value)
        self.assertIs(recovered["use_teacher_forcing"], False)
        self.assertIs(recovered["use_lr_scheduler"], True)
        self.assertEqual(recovered["hid_size_rep"], params["hid_size_rep"])
        self.assertEqual(recovered["lr_gen"], params["lr_gen"])

    def test_parse_model_dir_rejects_legacy_ambiguous_use_tokens(self):
        """Legacy sigtpp dirs carry two `use_<bool>` tokens; parsing must fail
        loudly (duplicate key) instead of silently overwriting one boolean with
        the other. Only the colliding tokens are needed here; other grid keys
        (hid_size_rep, mark_loss_weight, ...) are irrelevant to this contract
        and would otherwise couple this fixture to today's specific grid."""
        cfg = load_experiment_config("poisson_three_marks/sigtpp.yaml")
        configs_root = os.path.join(ROOT_DIR, "test", "paper_experiments", "configs")
        legacy_name = "x_sigtpp_TX1000_use_F_use_T"
        with self.assertRaisesRegex(ValueError, "[Dd]uplicate"):
            parse_model_dir_to_cfg(legacy_name, "poisson_three_marks", configs_root, ref_cfg_override=cfg)

    def test_get_experiment_entry_returns_registered_factories(self):
        entry = {"data_factory": object()}
        self.assertIs(
            get_experiment_entry("stationary_renewal", registry={"stationary_renewal": entry}), entry
        )

    def test_get_experiment_entry_raises_readable_error_with_suggestion(self):
        registry = {"stationary_renewal": {}, "yelp_mississauga": {}}

        with self.assertRaisesRegex(
            ValueError,
            r"Unknown experiment_type 'yelp'.*Available experiments: stationary_renewal, yelp_mississauga\..*Did you mean 'yelp_mississauga'\?",
        ):
            get_experiment_entry("yelp", registry=registry)
