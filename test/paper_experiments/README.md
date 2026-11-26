# Paper Experiments

Run `python -m test.paper_experiments.train_model <dataset>/<model>.yaml` from the repository root.

## Config resolution

1. The loader tries `configs/<model>.yaml` first.
2. If the shared file is missing, it tries `configs/<dataset>/<model>.yaml`.
3. The model config overrides values in `configs/<dataset>/experiment.yaml` if that file exists. A model config with `parameter_sets` replaces the whole block.

The paper runs use these shared model files:

- `deter.yaml`, `gamma.yaml`, `ddpm.yaml`, `vae.yaml`, `wgan.yaml`, `sigtpp.yaml`: the six benchmark models
- `sigtpp_degree_ablation.yaml`: the signature-degree ablation
- `sigreg.yaml`: the SigReg ablation
- `*_test.yaml`: setup checks with smaller grids

## Datasets

The 12 paper datasets and their experiment names are listed in [DATASETS.md](../../DATASETS.md).

To register a dataset, add a settings module and import it at the end of [trainingmanager.py](trainingmanager.py).

## Reproduce the paper tables and plot

Set up the [full experiment environment](../../README.md#%EF%B8%8F-installation) and prepare the [datasets](../../DATASETS.md). The benchmark configs use seed 42, 20 bootstrap replicates for validation, and 100 for held-out testing. For each trial, the runner saves the checkpoint with the lowest `val_epdf`, the mean of the validation interarrival and intensity histogram losses. It ranks the trials by `val_norm_score`, the sum of ranks across the [eight validation metrics](selection_policy.py#L5), and tests the winner. The ranking includes one-step conditional CRPS. The runner keeps up to ten top-ranked model directories and protects the selected checkpoint.

Run this block in Bash from the repository root. It runs 72 grid searches (six paper-table models on all 12 datasets) one after another, then combines the 72 single-winner test reports into `results_held_out.txt` in a fresh run directory. The paper runs used NVIDIA L40S GPUs. `set -e` stops the block at the first failure. To split the work, set `run_root` to a fixed directory in place of `mktemp`, run the loop with shorter `datasets` or `models` lists, then run the `awk` step on `"$run_root"/out/*/res_test_txt/*_final_test_B100_*.txt`.

```bash
(
  set -eu
  shopt -s nullglob
  export PYTHONPATH=src:.
  export MPLBACKEND=Agg
  mkdir -p test/paper_experiments/out
  run_root=$(mktemp -d test/paper_experiments/out/reproduction.XXXXXX)
  printf 'Run directory: %s\n' "$run_root"

  datasets=(poisson_three_marks inh_poisson_three_marks hawkes hawkes_3x3
            stationary_renewal self_correcting earthquake stackoverflow
            taobao taxi yelp_mississauga yelp_airport)
  models=(deter gamma ddpm vae wgan sigtpp)
  reports=()
  for dataset in "${datasets[@]}"; do
    for model in "${models[@]}"; do
      python -m test.paper_experiments.train_model "$dataset/$model.yaml" \
        --gpu 0 --output-dir "$run_root"
      paths=("$run_root/out/$dataset/res_test_txt/${model}_final_test_B100_"*.txt)
      if [[ ${#paths[@]} -ne 1 ]]; then
        printf 'Expected one B100 test report for %s/%s\n' "$dataset" "$model" >&2
        exit 1
      fi
      reports+=("${paths[0]}")
    done
  done

  results="$run_root/results_held_out.txt"
  if ! awk '
    FNR == 1 {
      $1 = $1
      if ($1 != "MODEL" || $NF == "ERROR" || (NR != 1 && $0 != header)) exit 1
      if (NR == 1) { header = $0; columns = NF; print }
      next
    }
    FNR != 2 || NF != columns { exit 1 }
    { print; rows++ }
    END { if (rows != 72) exit 1 }
  ' "${reports[@]}" > "$results"; then
    printf 'Expected 72 successful test rows with a shared header\n' >&2
    exit 1
  fi
  printf 'Held-out results: %s\n' "$results"
)
```

Set `results` to the printed path and run the table and plot tools from the repository root. The plot needs `latex`, `amsmath`, `amsfonts`, and `dvipng` on the host; see the [Matplotlib LaTeX guide](https://matplotlib.org/3.7.5/tutorials/text/usetex.html).

```bash
results=test/paper_experiments/out/reproduction.XXXXXX/results_held_out.txt
PYTHONPATH=src:. python -m test.paper_extra_experiments.extract_tables_bootstrap --results "$results"
MPLBACKEND=Agg PYTHONPATH=src:. python -m test.paper_extra_experiments.plot_relative_score_per_metric --results "$results"
```

The first command writes metric tables to `test/paper_extra_experiments/out/tables/per_loss/` and SigTPP comparisons to `test/paper_extra_experiments/out/tables/sigtpp_analysis/`. The plot command writes `gmrae_per_metric_all.pdf`, `gmrae_per_metric_synthetic.pdf`, and `gmrae_per_metric_real.pdf` under `test/paper_extra_experiments/out/figures/`.

## Signature-degree ablation

Run the shared degree-ablation config on three-dimensional Hawkes, Taxi, and Stack Overflow from the repository root. Keep the default output directory so the table extractor can find the reports.

```bash
(
  set -e
  export PYTHONPATH=src:.
  export MPLBACKEND=Agg
  for dataset in hawkes_3x3 taxi stackoverflow; do
    python -m test.paper_experiments.train_model "$dataset/sigtpp_degree_ablation.yaml" --gpu 0
  done
  python -m test.paper_extra_experiments.extract_ablation_degree_tables
)
```

The runner tests the validation winner for each degree with 100 bootstrap replicates and writes the reports under `test/paper_experiments/out/<dataset>/res_ablation/`. The extractor uses the latest report for each dataset and writes the CSV and LaTeX tables under `test/paper_extra_experiments/out/tables/ablation/`.

## SigReg ablation

SigReg adds a one-step prediction loss given observed event history. This command runs the ablation on homogeneous Poisson.

```bash
PYTHONPATH=src:. python -m test.paper_experiments.train_model poisson_three_marks/sigreg.yaml --gpu 0
```

The runner picks one config by validation rank for each regression weight (`0.0`, `0.1`, `1.0`). The zero-weight run supplies the control. The runner tests each winner with 100 bootstrap replicates and writes the three-row report `sigreg_lambda_regression_ablation_B100_<timestamp>.txt` and per-winner `.npz` files under `test/paper_experiments/out/poisson_three_marks/res_ablation/`.

## Troubleshooting

- For import errors, run the module command from the repository root with the experiment environment active.
- If the loader reports `No config found`, check the config paths above.
- If the runner reports `No checkpoint files found`, check that validation finished and saved a `model-*.ckpt` file.
