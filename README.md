<div align="center">

# From Jumps to Signatures

### A Generative Method for Temporal Point Processes

<p>
  <img alt="Python 3.8" src="https://img.shields.io/badge/Python-3.8-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch 1.12.1" src="https://img.shields.io/badge/PyTorch-1.12.1-EE4C2C?logo=pytorch&logoColor=white">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-3da639.svg"></a>
  <a href="https://arxiv.org/abs/2607.06652"><img alt="arXiv: 2607.06652" src="https://img.shields.io/badge/arXiv-2607.06652-b31b1b.svg"></a>
</p>

<p>
  <a href="sigtpp-neurips-2026-paper.pdf">Paper (PDF)</a> &middot;
  <a href="sigtpp-neurips-2026-poster.pdf">Poster (PDF)</a>
</p>

<img src="assets/readme/embedding.png" alt="The interarrival embedding Φ turns a counting staircase into a continuous path" width="360">

<em>The interarrival embedding Φ maps a counting path to a continuous path.</em>

</div>

This is the research code for *From Jumps to Signatures: A Generative Method for Temporal Point Processes* (Cariou-Kotlarek & Lampos, 2026), accepted at **NeurIPS 2026**. The experiments compare SigTPP with WGAN, DDPM, VAE, and other baselines on unconditional sequence generation and on one-step prediction given observed event history.

## 🧩 Minimal version

Start with [`demo.ipynb`](sigtpp_minimal/demo.ipynb), a standalone example that trains SigTPP on inhomogeneous Poisson, three-node Hawkes and Taxi data, then shows metrics and plots. The model and synthetic data helpers need only Torch, including a pure-Torch signature implementation.

See the [minimal README](sigtpp_minimal/README.md) for the Torch 1.9 setup.

## 📊 Key results

- 🏆 Best average rank across 8 metrics.
- ✅ Beat the strongest baseline or came within one standard error on 57% of dataset–metric pairs.
- 📈 Improved the relative score by at least 24% on average over each baseline.
- 🗃️ Evaluated on 12 datasets, six synthetic and six real-world.

On all 12 datasets, the average relative-score gains were **37%** over WGAN, **25%** over VAE, and **33%** over DDPM. On the synthetic datasets alone, they were **50%**, **39%**, and **46%**. The strongest baselines scored better on one-step CRPS.

The relative score of model $A$ on one metric is the geometric mean over the $D$ datasets of its score divided by the Deter baseline's score: $\bar{s}_A = \big(\prod_{i=1}^{D} s_A^{(i)} / s_{\text{Deter}}^{(i)}\big)^{1/D}$. Lower is better, and 1 means no better than Deter. The Average bars are the geometric mean over the 8 metrics. A gain over baseline $B$ is $1 - \bar{s}_{\text{SigTPP}} / \bar{s}_B$, which does not depend on the reference model.

<div align="center">
<img src="assets/readme/relative_score.png" alt="Relative scores per metric across all 12 datasets on a log scale (lower is better)" width="760">

<em>Geometric means of score ratios to the deterministic baseline across all 12 datasets. The dashed line marks the
baseline at 1. Lower is better.</em>
</div>

<div align="center">
<img src="assets/readme/qualitative_fit.png" alt="QQ plot on stationary renewal, intensity on univariate Hawkes, and autocorrelation error on Earthquake" width="820">

<em>(a) Interarrival QQ plot on stationary renewal: SigTPP and DDPM follow the heavy upper tail. (b) Empirical
intensity on univariate Hawkes: SigTPP stays flat, while DDPM and VAE drift upward late in the window. (c) Signed
autocorrelation error of interarrival times on Earthquake, lags 1 to 5: SigTPP stays closest to zero.</em>
</div>

## 🔄 How it works

SigTPP trains on complete trajectories. It embeds generated counting paths with Φ, computes their truncated signatures, and matches the mean signature of the samples to the mean signature of the training data. It computes the training target once. The paper derives three discrepancies for counting-path distributions using energy distance, Wasserstein-1 distance, and path signatures.

<div align="center">
<img src="assets/readme/sigtpp.png" alt="SigTPP optimisation pipeline" width="820">

<em>sample → Φ → truncated signature → expected signature → Sig-W₁ loss → backprop through the generator.</em>
</div>

## ⚙️ Installation

Use a fresh **Python 3.8** environment at the repository root. The full experiment suite uses a CUDA GPU, `torch==1.12.1+cu116`, and `signatory==1.2.6.1.9.0` built from source. Install the CUDA 11.6 toolkit and a compatible C++ compiler before building Signatory.

```bash
python3.8 -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell, use `py -3.8 -m venv .venv` and `.\.venv\Scripts\Activate.ps1`. Install PyTorch before Signatory so the extension builds against the installed PyTorch. Use TorchMetrics below 1.0, as in the test workflow.

```bash
python -m pip install --upgrade pip wheel "setuptools==59.5.0"
python -m pip install "torch==1.12.1+cu116" --extra-index-url https://download.pytorch.org/whl/cu116
python -m pip install --no-build-isolation --no-binary signatory --no-cache-dir "signatory==1.2.6.1.9.0"
python -m pip install -r requirements.txt "torchmetrics<1.0"
python -m pip check
```

For a CPU-only test environment, follow the dependency steps in the [GitHub Actions workflow](.github/workflows/tests.yml).

## 🗃️ Datasets

The loaders generate the synthetic datasets and download the four EasyTPP datasets. Download the two Yelp pickles before running the Yelp experiments. See [DATASETS.md](DATASETS.md) for sources and paths.

## 🚀 Running experiments

Run this five-epoch setup check on homogeneous Poisson data from the repository root.

```bash
python -m test.paper_experiments.train_model poisson_three_marks/deter_test.yaml --gpu 0
```

For a CPU run, copy the YAML under the same configs directory, set `gpu_id: []` in that copy, and pass its filename without a `--gpu` override.

See the [reproduction guide](test/paper_experiments/README.md#reproduce-the-paper-tables-and-plot) for the full training, held-out report, table, and plot commands. [SigReg](test/paper_experiments/README.md#sigreg-ablation) is a separate ablation of the one-step regression weight.

## 📁 Outputs

With the default configs, outputs are written under `test/paper_experiments/out/<dataset>/`. With `--output-dir <dir>`, they go under `<dir>/out/<dataset>/` instead.

```text
test/paper_experiments/out/<dataset>/
|- test_targets.pth                       # shared test-set targets for this dataset
|- res_val_txt/
|  `- <model>_val_tuning_<ts>.txt         # validation scores for every config in the grid
|- res_test_txt/
|  `- <model>_final_test[_B<b>]_<ts>.txt  # test report for the validation winner
|                                         #   (top N configs if evaluate_top_n_on_test > 1)
|- res_test_npz/
|  `- <model_name>[_B<b>]_<ts>.npz        # per-replicate bootstrap vectors for each tested config
|- res_ablation/
|  |- <model>_<axis>_ablation_B<b>_<ts>.txt  # one row per value of `ablation_axis`
|  `- <model_name>[_B<b>]_<ts>.npz          # per-replicate vectors for each arm's winner
|- res_multiseed/                         # only when `seeds` lists more than one seed
|  `- <model>_multiseed_*_<ts>.txt        # per-seed and summary tables for the config chosen across seeds
`- models/
   `- <model_name>/
      |- model-*.ckpt
      |- loss_history.svg
      |- *_test.png
      `- samples_gen.pth
```

The reproduction recipe combines one held-out row per dataset and paper-table model into `results_held_out.txt` under the chosen run root.

## 🧪 Running tests

Install pytest in your active environment.

```bash
python -m pip install pytest
```

```bash
# Linux/macOS
PYTHONPATH=src:. python -m pytest tests_src/ sigtpp_minimal/tests/ -v

# Windows PowerShell
$env:PYTHONPATH="src;."
python -m pytest tests_src/ sigtpp_minimal/tests/ -v
```

GitHub Actions runs the test suite on Python 3.8 with CPU-only PyTorch. Tests that need Signatory or `tick` skip when those packages are absent. To run the smoke tests explicitly, pass `-m smoke`.

## 🗂️ Project structure

```text
.
|- assets/readme/               # Figures displayed in this README
|- DATASETS.md                  # Dataset scope, access, preprocessing, and mark conventions
|- src/                         # Core library: architectures, metrics, plots, utils
|- sigtpp_minimal/              # Short standalone SigTPP package and demo notebook
|- test/paper_experiments/      # Main experiment runner, configs, dataset modules
|- tests_src/                   # Unit and integration tests
|- config.py
`- requirements.txt
```

## 🛠️ Implemented methods

| Key      | Model                                       | Source                                                                              |
|----------|---------------------------------------------|-------------------------------------------------------------------------------------|
| `sigtpp` | SigTPP (ours)                               | [architecture_one_to_one.py](src/nn/architectures/architecture_one_to_one.py)       |
| `wgan`   | Wasserstein GAN baseline                    | [architecture_wgan_baseline.py](src/nn/architectures/architecture_wgan_baseline.py) |
| `ddpm`   | Score-based (DDPM) model                    | [architecture_ddpm.py](src/nn/architectures/architecture_ddpm.py)                   |
| `vae`    | Variational autoencoder                     | [architecture_vae.py](src/nn/architectures/architecture_vae.py)                     |
| `deter`  | Deterministic RNN baseline                  | [architecture_deter.py](src/nn/architectures/architecture_deter.py)                 |
| `gamma`  | Parametric gamma baseline                   | [architecture_gamma.py](src/nn/architectures/architecture_gamma.py)                 |
| `sigreg` | SigTPP plus one-step regression (ablation)  | [architecture_sigreg.py](src/nn/architectures/architecture_sigreg.py)               |

## 📝 Citation

If you use this code in research, please cite the associated paper:

```bibtex
@inproceedings{cariou-kotlarek2026jumps,
  title = {From Jumps to Signatures: A Generative Method for Temporal Point Processes},
  author = {Cariou-Kotlarek, Niels and Lampos, Vasileios},
  booktitle = {Advances in Neural Information Processing Systems},
  note = {Accepted at NeurIPS 2026},
  eprint = {2607.06652},
  archivePrefix = {arXiv},
  year = {2026}
}
```

See [CITATION.cff](CITATION.cff) for machine-readable citation metadata.

## ⚖️ License

Released under the MIT License. See [LICENSE](LICENSE).
