import csv
import gzip
import io
import json
import zipfile

import pytest

import collect_snapshots as snaps
import download_trips as trips
import fetch_weather as weather

HEADER_2024 = (
    "Trip Id,Trip  Duration,Start Station Id,Start Time,Start Station Name,"
    "End Station Id,End Time,End Station Name,Bike Id,User Type,Model"
)
ROW = (
    "1,600,7000,01/05/2026 08:00,Fort York Blvd,"
    "7001,01/05/2026 08:10,Wellesley,55,Casual Member,ICONIC"
)


def read(data: bytes) -> list[dict]:
    return list(csv.DictReader(io.StringIO(data.decode("utf-8"))))


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "cp1252"])
def test_every_published_encoding_gives_the_same_columns(encoding):
    raw = f"{HEADER_2024}\n{ROW.replace('Wellesley', 'Montréal Ave')}\n".encode(encoding)
    data, count = trips.standardise(raw)
    assert count == 1
    row = read(data)[0]
    assert list(row) == trips.COLUMNS
    assert row["trip_duration"] == "600" and row["end_station_name"] == "Montréal Ave"


def test_old_column_names_and_missing_model_column():
    raw = (
        b"trip_id,trip_start_time,trip_stop_time,trip_duration_seconds,from_station_id,"
        b"from_station_name,to_station_id,to_station_name,user_type\n"
        b"9,1/1/2017 0:00,1/1/2017 0:03,223,7051,A,7089,B,Member\n"
    )
    row = read(trips.standardise(raw)[0])[0]
    assert (row["start_station_id"], row["end_station_id"], row["model"]) == ("7051", "7089", "")


def test_unknown_layout_stops_with_a_clear_message():
    with pytest.raises(ValueError, match="Missing columns"):
        trips.standardise(b"a,b\n1,2\n")


def test_zip_month_filter(tmp_path):
    target = tmp_path / "t.zip"
    with zipfile.ZipFile(target, "w") as z:
        for month in ("01", "02"):
            z.writestr(f"x/Bike share ridership 2026-{month}.csv", f"{HEADER_2024}\n{ROW}\n")
        z.writestr("__MACOSX/x/._Bike share ridership 2026-01.csv", "junk")
    files = trips.convert_zip(target, 2026, [2], tmp_path / "out")
    assert len(files) == 1 and files[0].name.startswith("trips-2026-02-")


def feed():
    status = {
        "last_updated": 1798230424,
        "data": {
            "stations": [
                {
                    "station_id": "7000", "num_bikes_available": 3, "num_docks_available": 44,
                    "num_bikes_available_types": {"mechanical": 2, "ebike": 1},
                    "is_installed": 1, "is_renting": True, "is_returning": 1,
                },
                {"station_id": "7999", "num_bikes_available": 0, "num_docks_available": 9},
            ]
        },
    }
    info = {"data": {"stations": [{"station_id": "7000", "name": "Fort York", "capacity": 47}]}}
    return status, info


def test_snapshot_rows_and_file(tmp_path):
    rows = snaps.build_rows(*feed())
    assert rows[0]["ebikes"] == 1 and rows[0]["is_renting"] == 1 and rows[0]["capacity"] == 47
    assert rows[1]["name"] is None  # a station missing from the details feed is still kept
    path = snaps.write_rows(rows, tmp_path)
    assert path.relative_to(tmp_path).as_posix() == "2026-12-25/202704.json.gz"
    with gzip.open(path, "rt") as f:
        assert len([json.loads(line) for line in f]) == 2


def test_empty_feed_is_an_error(tmp_path):
    with pytest.raises(ValueError):
        snaps.write_rows([], tmp_path)


def test_weather_rows():
    payload = {
        "hourly": {
            "time": [3600], "temperature_2m": [-4.0], "precipitation": [0.2],
            "wind_speed_10m": [10.0],
        }
    }
    assert weather.to_rows(payload, 99) == [
        {
            "hour_epoch": 3600, "fetched_epoch": 99, "temperature_c": -4.0,
            "precipitation_mm": 0.2, "wind_kmh": 10.0,
        }
    ]
    assert "timeformat=unixtime" in weather.build_url("2026-01-01", "2026-01-02")
