"""The model. This is the file to make your own.

The starting point is deliberately simple: three inputs and logistic regression.
Change one thing at a time, rerun the training job, and compare runs in MLflow.

Exercises, roughly in order of value:
  1. Add bikes_change_1h, the expected flows and the weather columns from ALL_FEATURES.
  2. Swap in HistGradientBoostingClassifier, which handles missing values by itself.
  3. Encode hour as sine and cosine, so 23:00 and 00:00 sit next to each other.
  4. Add features from nearby stations (is the closest one also running out?).
  5. Calibrate the probabilities and plot a reliability curve.
"""

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["fill_ratio", "bikes", "docks"]

ALL_FEATURES = [
    "fill_ratio", "bikes", "docks", "ebikes", "capacity", "bikes_change_1h",
    "exp_departures_2h", "exp_arrivals_2h", "exp_net_flow_2h",
    "hour", "day_of_week", "month", "temperature_c", "precipitation_mm", "wind_kmh",
]


def build_model():
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(max_iter=1000),
    )


def inputs(df: pd.DataFrame) -> pd.DataFrame:
    """Model inputs as floats, so missing values are allowed everywhere."""
    return df[FEATURES].astype("float64")
