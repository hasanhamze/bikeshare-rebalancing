"""Save one snapshot of every Bike Share Toronto station as gzipped JSON lines.

Runs in GitHub Actions, because Databricks Free Edition limits outbound internet access.
Standard library only, so the workflow needs no install step.
"""

import argparse
import gzip
import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

BASE = "https://tor.publicbikesystem.net/ube/gbfs/v1/en"


def fetch_json(url: str, tries: int = 3) -> dict:
    request = urllib.request.Request(url, headers={"User-Agent": "bikeshare-rebalancing"})
    for attempt in range(1, tries + 1):
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return json.load(response)
        except OSError:
            if attempt == tries:
                raise
            time.sleep(5 * attempt)
    raise RuntimeError("unreachable")


def as_int(value) -> int | None:
    return None if value is None else int(value)


def build_rows(status: dict, info: dict) -> list[dict]:
    """Join live counts to station details. One row per station."""
    details = {str(s["station_id"]): s for s in info["data"]["stations"]}
    rows = []
    for s in status["data"]["stations"]:
        station_id = str(s["station_id"])
        d = details.get(station_id, {})
        types = s.get("num_bikes_available_types") or {}
        rows.append(
            {
                "snapshot_epoch": as_int(status["last_updated"]),
                "station_id": as_int(station_id),
                "name": d.get("name"),
                "lat": d.get("lat"),
                "lon": d.get("lon"),
                "capacity": as_int(d.get("capacity")),
                "bikes": as_int(s.get("num_bikes_available")),
                "ebikes": as_int(types.get("ebike")),
                "docks": as_int(s.get("num_docks_available")),
                "bikes_disabled": as_int(s.get("num_bikes_disabled")),
                "docks_disabled": as_int(s.get("num_docks_disabled")),
                "is_installed": as_int(s.get("is_installed")),
                "is_renting": as_int(s.get("is_renting")),
                "is_returning": as_int(s.get("is_returning")),
                "last_reported": as_int(s.get("last_reported")),
            }
        )
    return rows


def write_rows(rows: list[dict], out_dir: Path) -> Path:
    if not rows:
        raise ValueError("The feed returned no stations")
    taken = datetime.fromtimestamp(rows[0]["snapshot_epoch"], tz=timezone.utc)
    path = out_dir / f"{taken:%Y-%m-%d}" / f"{taken:%H%M%S}.json.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/snapshots"))
    args = parser.parse_args()
    rows = build_rows(
        fetch_json(f"{BASE}/station_status"), fetch_json(f"{BASE}/station_information")
    )
    print(f"{len(rows)} stations -> {write_rows(rows, args.out)}")
