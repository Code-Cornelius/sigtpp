# Datasets

The paper uses six synthetic and six real-world datasets. The experiment name is the first part of the config path passed to the runner, for example `hawkes/sigtpp.yaml`.

## Synthetic datasets

The loaders generate these datasets on first use and cache them under `data/synthetic/`. Every synthetic loader draws from `data_seed` (default 42), so all training seeds see the same data.

| Paper | Experiment                | Process                    | Marks                  | Settings                                                             |
|-------|---------------------------|----------------------------|------------------------|----------------------------------------------------------------------|
| PS    | `poisson_three_marks`     | Homogeneous Poisson        | 3 categorical          | `base_intensity=1.0`, `time_max=12.0`, `data_size=2000`              |
| IP    | `inh_poisson_three_marks` | Inhomogeneous Poisson      | 3 categorical          | `base_intensity=1.0`, `time_max=10.0`, `data_size=5000`              |
| H1    | `hawkes`                  | Univariate Hawkes          | All zero               | `mu=0.3`, `alpha=0.4`, `beta=1.0`, `time_max=20.0`, `data_size=2000` |
| H3    | `hawkes_3x3`              | 3-node multivariate Hawkes | Source node            | `baseline=[0.5, 0.5, 0.5]`, `time_max=15.0`, `data_size=2000`        |
| SR    | `stationary_renewal`      | Stationary renewal         | All zero               | lognormal gaps, mean 1, `std=6.0`, `time_max=20.0`, `data_size=2000` |
| SC    | `self_correcting`         | Self-correcting            | All zero               | `mu=1.0`, `alpha=1.0`, `time_max=20.0`, `data_size=2000`             |

**Poisson.** The mark probabilities come from the dataset YAML (`[0.7, 0.05, 0.25]` for both).

**Hawkes.** Both loaders use `tick` to simulate on a cache miss. The [three-node config](test/paper_experiments/configs/hawkes_3x3/experiment.yaml) sets the excitation and decay matrices.

**Renewal and self-correcting.** The self-correcting intensity is `lambda*(t) = exp(mu * t - alpha * N(t))`. Both loaders follow Oleksandr Shchur's MIT-licensed samplers in [triangular-tpp](https://github.com/shchur/triangular-tpp/tree/main/ttpp/gen), which also generated the SR and SC data of the Add-Thin benchmark. Each module's header gives the source files and licence text.

## Real-world datasets

| Paper | Experiment         | Source                           | Marks       |
|-------|--------------------|----------------------------------|-------------|
| EQ    | `earthquake`       | EasyTPP (Hugging Face)           | Categorical |
| SO    | `stackoverflow`    | EasyTPP (Hugging Face)           | Categorical |
| TB    | `taobao`           | EasyTPP (Hugging Face)           | Categorical |
| TX    | `taxi`             | EasyTPP (Hugging Face)           | Categorical |
| YLP   | `yelp_mississauga` | Add-Thin processed data (Yelp2)  | All zero    |
| YLA   | `yelp_airport`     | Add-Thin processed data (Yelp1)  | All zero    |

### EasyTPP

The loader reads converted splits from `data/easytpp/<dataset>/`. For a missing split, it checks the local Hugging Face cache, then downloads the pinned revision of the [EasyTPP dataset](https://huggingface.co/easytpp).

### Yelp

Download the two pickles from the pinned revision of the [Add-Thin data directory](https://github.com/davecasp/add-thin/tree/aeb051349f130636dca1a90a5582289a29968bfe/data) and check their hashes:

```bash
mkdir -p data/editpp
add_thin_data=https://raw.githubusercontent.com/davecasp/add-thin/aeb051349f130636dca1a90a5582289a29968bfe/data
curl -fL "$add_thin_data/yelp_airport.pkl" -o data/editpp/yelp_airport.pkl
curl -fL "$add_thin_data/yelp_mississauga.pkl" -o data/editpp/yelp_mississauga.pkl
sha256sum data/editpp/yelp_airport.pkl data/editpp/yelp_mississauga.pkl
```

| File                               | SHA-256                                                            |
|------------------------------------|--------------------------------------------------------------------|
| `data/editpp/yelp_airport.pkl`     | `16c9d7a6c23197f6053b620b6831d216e5e44aef2c16f46c3c2452a750b6b88e` |
| `data/editpp/yelp_mississauga.pkl` | `70b82847ea477e8049f70ac494fedc11c19d6b3562bb3e3955014c3696e66a0d` |

Each pickle stores cumulative event times. The loader drops empty sequences, prepends a zero anchor, shuffles with a fixed seed, splits 60/20/20 into train/validation/test, jitters zero interarrivals in each split, and sets all marks to zero.

## Batch format

All paper data modules return the same batch:

- `inputs`: cumulative event times with shape `(N, L+1, 1)`.
- `inputs_len`: valid sequence lengths, including the anchor position.
- `marks`: mark ids with shape `(N, L+1)`, dtype `long`, 0-indexed.

Synthetic and Yelp loaders prepend a zero-time anchor with mark 0. EasyTPP loaders shift the first event to time 0 and keep its mark at position 0.

Dataset-specific settings live in `test/paper_experiments/configs/<dataset>/experiment.yaml`. See [config resolution](test/paper_experiments/README.md#config-resolution) for how they combine with model configs, and [`test/paper_experiments/data/README.md`](test/paper_experiments/data/README.md) for the loader classes.

## Redistribution

This repository ships no datasets, experiment outputs, or model checkpoints. The Add-Thin files remain under their upstream licence and redistribution terms.
