from test.paper_experiments.data.real.editpp.editpp_dataset import EditTPPDataModule


class YelpAirportDataModule(EditTPPDataModule):
    """Yelp McCarran International Airport check-in events (Add-Thin 'yelp_airport' / Yelp1).

    Check-ins for the McCarran International Airport recorded for 27 users in 2018.
    ~319 sequences, average length ~30 events. Short sequences, so no MAX_SEQ_LEN cap
    is needed (the companion 'yelp_mississauga' / Yelp2 dataset is also uncapped).
    """

    DATASET_FILE = "yelp_airport.pkl"
