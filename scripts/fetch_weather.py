"""Fetch hourly Toronto weather from Open-Meteo (free for non-commercial use, CC BY 4.0).

Recent days:  python scripts/fetch_weather.py
Past dates:   python scripts/fetch_weather.py --start 2025-01-01 --end 2025-12-31

Times are requested as Unix seconds because the API ignores clock changes in local time.
"""

import argparse
import gzip
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

VARIABLES = {
    "temperature_2m": "temperature_c",
    "precipitation": "precipitation_mm",
    "wind_speed_10m": "wind_kmh",
}


def build_url(start: str | None, end: str | None) -> str:
    params = {
        "latitude": 43.65,
        "longitude": -79.38,
        "hourly": ",".join(VARIABLES),
        "timeformat": "unixtime",
    }
    if start and end:
        host = "https://archive-api.open-meteo.com/v1/archive"
        params |= {"start_date": start, "end_date": end}
    else:
        host = "https://api.open-meteo.com/v1/forecast"
        params |= {"past_days": 7, "forecast_days": 2}
    return f"{host}?{urllib.parse.urlencode(params)}"


def to_rows(payload: dict, fetched_epoch: int) -> list[dict]:
    hourly = payload["hourly"]
    return [
        {
            "hour_epoch": hour,
            "fetched_epoch": fetched_epoch,
            **{new: hourly[old][i] for old, new in VARIABLES.items()},
        }
        for i, hour in enumerate(hourly["time"])
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start")
    parser.add_argument("--end")
    parser.add_argument("--out", type=Path, default=Path("data/weather"))
    args = parser.parse_args()
    if bool(args.start) != bool(args.end):
        parser.error("Give both --start and --end, or neither")
    with urllib.request.urlopen(build_url(args.start, args.end), timeout=60) as response:
        payload = json.load(response)
    now = int(time.time())
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"weather-{now}.json.gz"
    rows = to_rows(payload, now)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.writelines(json.dumps(row) + "\n" for row in rows)
    print(f"{len(rows)} hours -> {path}")
