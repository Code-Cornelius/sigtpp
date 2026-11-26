"""Experiment factories for the EDITPP 'yelp_airport' (Yelp1) dataset."""

from test.paper_experiments.data.real.editpp.yelp_airport_dataset import YelpAirportDataModule
from test.paper_experiments.settings.editpp_shared import make_editpp_factories

make_editpp_factories("yelp_airport", YelpAirportDataModule)
