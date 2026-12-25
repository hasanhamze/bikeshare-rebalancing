import pandas as pd

from bikeshare import evaluation as ev
from bikeshare.model import build_model, inputs
from bikeshare.plan import build_plan


def frame(n_days=20):
    hours = pd.date_range("2027-01-01", periods=24 * n_days, freq="h")
    df = pd.DataFrame([(s, h) for h in hours for s in range(5)], columns=["station_id", "ts_utc"])
    df["hour_utc"] = df["ts_utc"]
    df["bikes"] = (df["station_id"] + df["ts_utc"].dt.hour) % 6
    df["docks"] = 10 - df["bikes"]
    df["fill_ratio"] = df["bikes"] / 10
    df["y_empty"] = (df["bikes"] <= 2).astype(float)
    df["y_full"] = 0.0
    return df


def test_split_leaves_a_two_hour_gap():
    train, test = ev.time_split(frame(), 7)
    assert test["ts_utc"].min() - train["ts_utc"].max() > ev.HORIZON


def test_candidates_drop_stations_already_empty_and_unknown_outcomes():
    df = frame()
    df.loc[df.index[:3], "y_empty"] = None
    out = ev.candidates(df, "empty")
    assert (out["bikes"] > 0).all() and out["y"].isin([0, 1]).all()


def test_last_week_rule_reads_the_same_hour_seven_days_earlier():
    df = frame()
    recent = df[df["ts_utc"] >= df["ts_utc"].min() + pd.Timedelta(days=7)]
    assert (ev.score_last_week(recent, df, "empty") == recent["y_empty"]).all()
    assert ev.score_last_week(df.head(5), df, "empty").sum() == 0


def test_precision_at_k_by_hand():
    df = pd.DataFrame(
        {"hour_utc": [1, 1, 1, 2, 2, 2], "station_id": [1, 2, 3] * 2,
         "s": [0.9, 0.8, 0.1, 0.9, 0.8, 0.1], "y": [1, 0, 1, 1, 1, 0]}
    )  # fmt: skip
    assert ev.precision_at_k(df, "s", k=2) == 0.75


def test_model_accepts_missing_values():
    df = frame()
    model = build_model().fit(inputs(df), df["y_empty"])
    holes = inputs(df).copy()
    holes.iloc[0] = None
    assert model.predict_proba(holes)[:, 1].min() >= 0


def test_plan_separates_out_now_from_at_risk():
    latest = pd.DataFrame(
        {
            "station_id": [1, 2, 3], "name": list("abc"), "lat": 43.6, "lon": -79.4,
            "bikes": [0, 2, 9], "docks": [10, 8, 1], "risk_empty": [0.2, 0.6, 0.1],
            "risk_full": [0.0, 0.1, 0.7], "exp_departures_2h": [4.0, 5.0, None],
            "exp_arrivals_2h": [1.0, 1.0, 10.0], "ts_utc": pd.Timestamp("2027-01-05"),
            "ts_local": pd.Timestamp("2027-01-04 19:00"),
        }
    )
    plan = build_plan(latest, top_n=2)
    risk = plan[plan["status"] == "at risk"]
    assert list(risk["station_id"]) == [3, 2] and list(risk["priority"]) == [1, 2]
    assert risk.iloc[0]["action"] == "Take bikes away" and risk.iloc[0]["trips_at_stake_2h"] == 7.0
    out_now = plan[plan["status"] == "out now"]
    assert list(out_now["station_id"]) == [1] and out_now["priority"].isna().all()
