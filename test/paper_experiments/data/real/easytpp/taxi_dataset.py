from test.paper_experiments.data.real.easytpp.easytpp_dataset import EasyTPPDataModule


class TaxiDataModule(EasyTPPDataModule):
    """NYC taxi pick-up events (EasyTPP 'taxi' dataset)."""

    DATASET_NAME = "taxi"
    # Pinned to easytpp/taxi main HEAD as of 2024-02-14 for reproducibility.
    DATASET_REVISION = "31af59ee1ae184b5b7abbf0094099b1172d66e2a"
