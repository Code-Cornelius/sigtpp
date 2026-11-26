from test.paper_experiments.data.real.editpp.editpp_dataset import EditTPPDataModule


class YelpMississaugaDataModule(EditTPPDataModule):
    """Yelp Mississauga check-in events (EDITPP 'yelp_mississauga' dataset)."""

    DATASET_FILE = "yelp_mississauga.pkl"
