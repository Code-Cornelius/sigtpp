from test.paper_experiments.data.real.easytpp.easytpp_dataset import EasyTPPDataModule


class EarthquakeDataModule(EasyTPPDataModule):
    """Earthquake occurrence events (EasyTPP 'earthquake' dataset)."""

    DATASET_NAME = "earthquake"
    # Pinned to easytpp/earthquake main HEAD as of 2024-02-14 for reproducibility.
    DATASET_REVISION = "1c16ceff43689ab725fc95d69c58cba4d88af247"
