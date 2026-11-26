from test.paper_experiments.data.real.easytpp.easytpp_dataset import EasyTPPDataModule


class TaobaoDataModule(EasyTPPDataModule):
    """Online shopping behavior events (EasyTPP 'taobao' dataset)."""

    DATASET_NAME = "taobao"
    # Pinned to easytpp/taobao main HEAD as of 2024-05-26 for reproducibility.
    DATASET_REVISION = "a96ec6dc7ef311ca45993af9c8a80f78ed08ae47"
