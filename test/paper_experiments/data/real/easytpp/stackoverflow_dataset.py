from test.paper_experiments.data.real.easytpp.easytpp_dataset import EasyTPPDataModule


class StackOverflowDataModule(EasyTPPDataModule):
    """User badge reward events (EasyTPP 'stackoverflow' dataset)."""

    DATASET_NAME = "stackoverflow"
    # Pinned to easytpp/stackoverflow main HEAD as of 2024-04-05 for reproducibility.
    DATASET_REVISION = "d356ab0d8bc4dd65f5e1f1f2ca9c0759bcfa7344"
