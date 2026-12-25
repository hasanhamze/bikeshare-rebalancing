"""Fair evaluation: a split by time, simple rules to beat, and a metric crews would recognise."""

import pandas as pd

HORIZON = pd.Timedelta(hours=2)


def candidates(df: pd.DataFrame, direction: str) -> pd.DataFrame:
    """Rows worth predicting: outcome known, and the station is not already empty (or full)."""
    level = {"empty": "bikes", "full": "docks"}[direction]
    out = df[df[f"y_{direction}"].notna() & (df[level] > 0)].copy()
    out["y"] = out[f"y_{direction}"].astype(int)
    out["direction"] = direction
    return out


def time_split(df: pd.DataFrame, test_days: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train on the past, test on the most recent days.

    Outcomes look two hours ahead, so training stops two hours before the test period starts.
    Without that gap, the last training rows would already contain test-period outcomes.
    """
    cutoff = df["ts_utc"].max() - pd.Timedelta(days=test_days)
    return df[df["ts_utc"] <= cutoff - HORIZON], df[df["ts_utc"] > cutoff]


def score_current_level(df: pd.DataFrame, direction: str) -> pd.Series:
    """Rule 1: the fewer bikes (or docks) left now, the higher the risk."""
    level = {"empty": "bikes", "full": "docks"}[direction]
    return 1 / (1 + df[level].astype(float))


def score_last_week(df: pd.DataFrame, history: pd.DataFrame, direction: str) -> pd.Series:
    """Rule 2: whatever happened at this station at this hour last week."""
    label = f"y_{direction}"
    past = history[["station_id", "hour_utc", label]].dropna().copy()
    past["hour_utc"] = past["hour_utc"] + pd.Timedelta(days=7)
    past = past.drop_duplicates(["station_id", "hour_utc"]).rename(columns={label: "_past"})
    joined = df[["station_id", "hour_utc"]].merge(past, on=["station_id", "hour_utc"], how="left")
    return pd.Series(joined["_past"].fillna(0).to_numpy(dtype=float), index=df.index)


def precision_at_k(df: pd.DataFrame, score: str, k: int = 50) -> float:
    """Each hour, flag the k riskiest cases. What share really happened? Averaged over hours."""
    # The tie-break is fixed and unrelated to the outcome, so tied scores cannot flatter a rule.
    ranked = df.sort_values([score, "station_id"], ascending=[False, True])
    top = ranked.groupby("hour_utc").head(k)
    return float(top.groupby("hour_utc")["y"].mean().mean())
