# Data modules

The runner creates each Lightning data module through the `data_factory` registered in `settings/<name>.py`. [DATASETS.md](../../../DATASETS.md) lists the datasets, their parameters, sources, download steps and preprocessing.

## Batch format

All dataloaders return `(inputs, inputs_len, marks)` in the [shared batch format](../../../DATASETS.md#batch-format). Data modules store marks in `train_marks`, `val_marks`, and `test_marks`. Unmarked datasets fill these tensors with zeros. The experiment settings determine whether a model uses the marks.

## Modules

| Experiment                                       | Module                        | Loader                                                                                   |
|--------------------------------------------------|-------------------------------|------------------------------------------------------------------------------------------|
| `poisson_three_marks`, `inh_poisson_three_marks` | `PoissonDataModule`           | [poisson_dataset.py](synthetic/poisson/poisson_dataset.py)                               |
| `hawkes`                                         | `HawkesDataModule`            | [hawkes_dataset.py](synthetic/hawkes/hawkes_dataset.py)                                  |
| `hawkes_3x3`                                     | `Hawkes3x3DataModule`         | [hawkes_3x3_dataset.py](synthetic/hawkes/hawkes_3x3_dataset.py)                          |
| `stationary_renewal`                             | `StationaryRenewalDataModule` | [stationary_renewal_dataset.py](synthetic/renewal/stationary_renewal_dataset.py)         |
| `self_correcting`                                | `SelfCorrectingDataModule`    | [self_correcting_dataset.py](synthetic/self_correcting/self_correcting_dataset.py)       |
| `earthquake`, `stackoverflow`, `taobao`, `taxi`  | `EasyTPPDataModule`           | [easytpp_dataset.py](real/easytpp/easytpp_dataset.py)                                    |
| `yelp_mississauga`, `yelp_airport`               | `EditTPPDataModule`           | [editpp_dataset.py](real/editpp/editpp_dataset.py)                                       |

`PoissonDataModule` passes one seeded NumPy generator to the sampler for both interarrival times and marks. Its `use_IHP_or_HP` flag selects the inhomogeneous process.

`Hawkes3x3DataModule` merges the three node streams in time order and uses the source node ID (0, 1, or 2) as the mark.

Each `EasyTPPDataModule` subclass pins its Hugging Face revision in `DATASET_REVISION`.

`EditTPPDataModule` reads each pickle with `torch.load`. The file contains `sequences`, `t_max`, and `mean_number_items`, and each sequence stores cumulative event times in `arrival_times` as a NumPy array.
