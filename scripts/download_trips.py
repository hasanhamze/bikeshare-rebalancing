"""Download one year of trip history and standardise the files before upload.

Only file-level faults are fixed here: text encoding, column names and column order.
The values stay exactly as published, so cleaning happens (and is tested) in Databricks.
"""

import argparse
import csv
import gzip
import hashlib
import io
import json
import re
import tempfile
import urllib.request
import zipfile
from pathlib import Path

CATALOGUE = (
    "https://ckan0.cf.opendata.inter.prod-toronto.ca/api/3/action/package_show"
    "?id=bike-share-toronto-ridership-data"
)
COLUMNS = [
    "trip_id", "trip_duration", "start_station_id", "start_time", "start_station_name",
    "end_station_id", "end_time", "end_station_name", "bike_id", "user_type", "model",
]
ALIASES = {  # names used in the 2017 and 2018 files
    "trip_duration_seconds": "trip_duration",
    "from_station_id": "start_station_id",
    "trip_start_time": "start_time",
    "from_station_name": "start_station_name",
    "to_station_id": "end_station_id",
    "trip_stop_time": "end_time",
    "to_station_name": "end_station_name",
}


def decode(raw: bytes) -> str:
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")


def clean_header(name: str) -> str:
    name = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return ALIASES.get(name, name)


def standardise(raw: bytes) -> tuple[bytes, int]:
    """Return a UTF-8 CSV with a fixed column order, and its row count."""
    reader = csv.reader(io.StringIO(decode(raw), newline=""))
    header = [clean_header(h) for h in next(reader)]
    missing = {"trip_id", "start_time", "start_station_id", "end_station_id"} - set(header)
    if missing:
        raise ValueError(f"Missing columns {sorted(missing)}; found {header}")
    position = {name: i for i, name in enumerate(header)}
    out = io.StringIO(newline="")
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(COLUMNS)
    count = 0
    for row in reader:
        if not any(row):
            continue
        writer.writerow(
            [row[position[c]] if c in position and position[c] < len(row) else "" for c in COLUMNS]
        )
        count += 1
    return out.getvalue().encode("utf-8"), count


def find_zip_url(catalogue: dict, year: int) -> str:
    for resource in catalogue["result"]["resources"]:
        if str(year) in resource["name"] and resource["format"].upper() == "ZIP":
            return resource["url"]
    raise SystemExit(f"No ZIP file is published for {year}")


def convert_zip(zip_path: Path, year: int, months: list[int] | None, out_dir: Path) -> list[Path]:
    written = []
    with zipfile.ZipFile(zip_path) as archive:
        for member in sorted(archive.namelist()):
            if not member.lower().endswith(".csv") or "__MACOSX" in member:
                continue
            match = re.search(r"20\d{2}[-_ ]?(0[1-9]|1[0-2])(?!\d)", Path(member).name)
            month = int(match.group(1)) if match else None
            if months and month not in months:
                continue
            data, count = standardise(archive.read(member))
            # A hash in the name means a corrected file from the city is loaded as a new file.
            digest = hashlib.sha256(data).hexdigest()[:8]
            label = f"{month:02d}" if month else re.sub(r"\W+", "-", Path(member).stem)
            path = out_dir / f"trips-{year}-{label}-{digest}.csv.gz"
            path.parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(path, "wb") as f:
                f.write(data)
            print(f"{member}: {count:,} trips -> {path}")
            written.append(path)
    if not written:
        raise SystemExit("No matching CSV files in the ZIP. Check --year and --months.")
    return written


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--months", type=int, nargs="*", help="for example: --months 6 7")
    parser.add_argument("--out", type=Path, default=Path("data/trips"))
    args = parser.parse_args()
    with urllib.request.urlopen(CATALOGUE, timeout=60) as response:
        url = find_zip_url(json.load(response), args.year)
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "trips.zip"
        print(f"Downloading {url}")
        urllib.request.urlretrieve(url, target)
        convert_zip(target, args.year, args.months, args.out)
