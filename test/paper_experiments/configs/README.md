# Experiment configs

Pass `<dataset>/<model>.yaml` to `python -m test.paper_experiments.train_model`.

## Layout

```text
configs/
|- deter.yaml, gamma.yaml, ddpm.yaml, vae.yaml, wgan.yaml, sigtpp.yaml   # the six benchmark models
|- sigtpp_degree_ablation.yaml                                          # signature-degree ablation
|- sigreg.yaml                                                          # SigReg ablation
|- *_test.yaml                                                          # setup checks
`- <dataset>/
   `- experiment.yaml   # optional dataset-specific values
```

The shared root-level YAMLs define model families. Optional `configs/<dataset>/experiment.yaml` files provide dataset-specific values such as `time_max`, `adjacency`, or `mark_probs`.

## Loading

The first path component sets `experiment_type`. The model YAML overrides values from `experiment.yaml`. See [config resolution](../README.md#config-resolution) for the paths the loader checks.

## Top-level keys

- `version`: one of `ddpm`, `wgan`, `sigtpp`, `sigreg`, `vae`, `deter`, `gamma`
- `seeds`: list of random seeds; use one value for a normal single-seed run or multiple values for multi-seed training
- `gpu_id`: GPU indices for PyTorch Lightning. Use `[]` for CPU.
- `epochs`: max epochs
- `patience`: early-stopping patience in epochs, rounded down to whole validation checks
- `period_log`: epochs between validation checks
- `period_plotting_in_logs`: how often the custom logger updates plotted metrics
- `verbose`, `server_training`, `diagnostic_only`, and `skip_diagnostics`: see [run controls](#run-controls).
- `output_dir`: base directory; the code appends `out/<dataset>/...`
- `parameter_sets`: hyperparameter grid
- `n_bootstraps`: required replicate count for validation diagnostics. The six benchmark configs use `20`. Set it to `1` to disable bootstrapping.
- `refine_best_n_bootstraps`: replicate count for the final held-out evaluation of validation winners, including each ablation arm's winner. The benchmark and ablation configs use `100`. Omit it or set it to `null` to use `n_bootstraps` for this evaluation as well.
- `keep_top_k_models`: retain the top K model directories by validation rank and those selected for the standard held-out test pass. Defaults to `1`; the six benchmark configs set `10`. A value of `0` or less keeps all model directories, as in both ablations.
- `evaluate_top_n_on_test`: how many of the validation-ranked configs to evaluate on the held-out test split. Defaults to `1` (winner only). Set it to `3` to test the top three by validation rank. The combined final-test report orders those rows by test score, and `keep_top_k_models` pruning protects the selected checkpoints. A multi-seed run writes a combined `multiseed_test_summary` with a row per tested config.
- `ablation_axis`: name of a swept key in `parameter_sets`. A single-seed run picks the lowest `val_norm_score` within each value of that key and tests that configuration on the held-out split.
- `evaluate_winner_on_test`: set to `false` to skip the standard top-N test pass in a single-seed run. The `ablation_axis` test pass still runs when configured.

## Run controls

### `seeds`

Use `seeds: [42]` for a single run or list several seeds as shown below.

```yaml
seeds: [ 0, 1, 2, 3, 4 ]
```

For a multi-seed run, the runner sets `n_bootstraps: 1` for each seed's validation pass. It appends `_seed<N>` to each model directory name. The summary columns `*_seed_std` report standard deviations across seeds.

### `verbose`

Controls progress bars and console output.

### `server_training`

This flag sets `period_plot_val`, the interval between validation plots.

- `server_training: False`: `1` for `deter`, `100` for `gamma`, `500` for the other models
- `server_training: True`: `100000` for every model, so plots are almost never drawn

### `diagnostic_only`

Skips training and attempts to load the best existing checkpoint for the run directory.

### `skip_diagnostics`

Runs training with its regular validation checks. Skips post-training validation diagnostics, held-out testing, and their plots.

## `output_dir`

The default configs use:

```yaml
output_dir: "test/paper_experiments"
```

The code then writes under:

```text
test/paper_experiments/out/<dataset>/
|- res_val_txt/
|- res_test_txt/
|- res_test_npz/
|- res_ablation/               # one-axis ablation report and per-replicate vectors
|- res_multiseed/              # all per-seed + aggregate output (when `seeds` has >1 entry)
`- models/
```

See [outputs](../../../README.md#-outputs) for file names.

## `parameter_sets`

`parameter_sets` defines the grid. The runner tries each combination.

```yaml
parameter_sets:
  lr: [ 1.0e-4, 1.0e-5 ]
  hid_size_rnn: [ 16, 32 ]
  concentration_factor: [ 1.0 ]
```

For `sigtpp` or `sigreg`, specify exactly one of:

- `sig_degree`: an absolute signature degree.
- `relative_sig_degree`: an offset from the degree detector's largest usable degree. The detector considers degrees up to 10 by default, so if it finds 8, offsets `[ -2, -1, 0, 1 ]` resolve to training degrees `[ 6, 7, 8, 9 ]`. Relative configs resolving below 3 or above 10 are skipped.

For `sigreg`, the signature branch must keep `use_teacher_forcing: [False]`. The architecture then adds a separate teacher-forced one-step term with:

- `regression_loss_type`: `mae` or `mse`;
- `lambda_regression`: finite, non-negative weight on that term;
- `noise_mode`: `existing` for sampled decoder noise or `fixed` for the deterministic-noise ablation.

`lambda_regression: 0` skips the extra forward pass, so it does not consume an additional random draw. Its only valid pairing is `regression_loss_type: mae` with `noise_mode: existing`; duplicate control cells are skipped. Both MAE and MSE operate on the existing scaled log-inter-arrival output and share the same valid-position mask.

The shared `sigreg.yaml` selects one validation winner for each `lambda_regression` value in `[0.0, 0.1, 1.0]`. The ablation tests these three winners with 100 bootstrap replicates and writes their scores to `res_ablation/`.
