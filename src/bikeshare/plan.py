"""Turn risks into a list a crew could use."""

import pandas as pd

COLUMNS = [
    "status", "priority", "direction", "risk", "action", "station_id", "name", "lat", "lon",
    "bikes", "docks", "trips_at_stake_2h", "ts_utc", "ts_local",
]
ACTION = {"empty": "Bring bikes", "full": "Take bikes away"}


def build_plan(latest: pd.DataFrame, top_n: int = 50) -> pd.DataFrame:
    """`latest` has one row per station, with risk_empty and risk_full."""
    parts = []
    for direction, level, demand in [
        ("empty", "bikes", "exp_departures_2h"),
        ("full", "docks", "exp_arrivals_2h"),
    ]:
        part = latest.copy()
        part["direction"] = direction
        part["action"] = ACTION[direction]
        part["risk"] = part[f"risk_{direction}"].astype(float)
        part["status"] = "at risk"
        part.loc[part[level] == 0, "status"] = "out now"
        part.loc[part[level] == 0, "risk"] = 1.0
        part["trips_at_stake_2h"] = part["risk"] * part[demand].astype(float)
        parts.append(part)
    everything = pd.concat(parts, ignore_index=True)

    out_now = everything[everything["status"] == "out now"].copy()
    at_risk = everything[everything["status"] == "at risk"]
    at_risk = at_risk.sort_values(["risk", "station_id"], ascending=[False, True]).head(top_n)
    at_risk = at_risk.assign(priority=range(1, len(at_risk) + 1))
    out_now["priority"] = None
    plan = pd.concat([at_risk.astype({"priority": object}), out_now], ignore_index=True)
    plan["priority"] = plan["priority"].astype("Int64")
    return plan[COLUMNS]
