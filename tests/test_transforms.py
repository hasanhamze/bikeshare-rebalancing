from datetime import datetime

from bikeshare import transforms as t

RAW = (
    "trip_id STRING, trip_duration STRING, start_station_id STRING, start_time STRING, "
    "end_station_id STRING, end_time STRING, user_type STRING, model STRING, "
    "_file_path STRING, _file_time TIMESTAMP"
)
OLD, NEW = datetime(2026, 2, 1), datetime(2026, 3, 1)


def raw(spark, *rows):
    return t.parse_trips(spark.createDataFrame(list(rows), RAW))


def trip(id="1", dur="600", a="7000", start="01/05/2026 08:50", b="7001",
         end="01/05/2026 09:00", path="f", time=OLD):  # fmt: skip
    return (id, dur, a, start, b, end, "Casual", "ICONIC", path, time)


def test_both_date_formats_are_read(spark):
    rows = raw(spark, trip(), trip(id="2", start="2026-01-05 08:50:00")).collect()
    assert {r.start_local for r in rows} == {datetime(2026, 1, 5, 8, 50)}


def test_bad_rows_are_kept_aside_not_lost(spark):
    good = trip()
    merged = trip(id="12345600", dur="7000", a="01/05/2026 08:50", start="Fort York")
    null_id = trip(id="NULL")
    parsed = raw(spark, good, merged, null_id)
    assert t.clean_trips(parsed).count() == 1
    assert t.rejected_trips(parsed).count() == 2


def test_corrected_file_wins_and_false_starts_go(spark):
    parsed = raw(
        spark,
        trip(dur="600", path="old", time=OLD),
        trip(dur="700", path="new", time=NEW),
        trip(id="2", dur="20", b="7000"),
        trip(id="3", b="7001.0"),
        trip(id="4", b=""),
    )
    rows = {r.trip_id: r for r in t.clean_trips(parsed).collect()}
    assert set(rows) == {1, 3, 4}
    assert rows[1].duration_s == 700 and rows[3].end_station_id == 7001


def test_station_hour_fills_quiet_hours_with_zero(spark):
    trips = t.clean_trips(
        raw(spark, trip(), trip(id="2", start="01/05/2026 11:10", end="01/05/2026 11:20"))
    )
    rows = {
        (r.station_id, r.hour_local.hour): r for r in t.station_hour(trips).collect()
    }
    assert rows[7000, 8].departures == 1 and rows[7000, 8].net_flow == -1
    assert rows[7000, 9].departures == 0 and rows[7000, 10].departures == 0
    assert rows[7001, 9].arrivals == 1


def test_missing_months_do_not_become_zero_demand(spark):
    trips = t.clean_trips(
        raw(spark, trip(), trip(id="2", start="12/05/2026 11:10", end="12/05/2026 11:20"))
    )
    months = {r.hour_local.month for r in t.station_hour(trips).collect()}
    assert months == {1, 12}


T0 = 1799150400  # 2027-01-05 12:00 UTC, a Tuesday, 07:00 in Toronto


def features(spark, series, profile=None):
    schema = "snapshot_epoch BIGINT, bikes INT, docks INT"
    from pyspark.sql import functions as F

    bronze = spark.createDataFrame([(T0 + m * 60, b, d) for m, b, d in series], schema)
    for name, value in {
        "station_id": 7000, "name": "A", "lat": 43.6, "lon": -79.4, "capacity": 20,
        "ebikes": 0, "is_installed": 1, "is_renting": 1, "is_returning": 1,
    }.items():  # fmt: skip
        bronze = bronze.withColumn(name, F.lit(value))
    profile = profile or [(7000, 2026, 1, False, 7, 3.0, 1.0), (7000, 2026, 1, False, 8, 5.0, 1.0)]
    p = spark.createDataFrame(
        profile,
        "station_id BIGINT, year INT, month INT, is_weekend BOOLEAN, hour INT, "
        "avg_departures DOUBLE, avg_arrivals DOUBLE",
    )
    w = spark.createDataFrame(
        [(datetime(2027, 1, 5, 12), -3.0, 0.0, 9.0)],
        "hour_utc TIMESTAMP, temperature_c DOUBLE, precipitation_mm DOUBLE, wind_kmh DOUBLE",
    )
    rows = t.station_features(t.clean_snapshots(bronze), p, w).orderBy("ts_utc").collect()
    return rows


def test_label_looks_forward_two_hours_only(spark):
    series = [(m, 5, 15) for m in range(0, 255, 15)]
    series[9] = (135, 0, 20)  # empties 2h15 after the first snapshot
    rows = features(spark, series)
    assert rows[0].y_empty == 0  # 2h15 ahead is outside the window
    assert rows[1].y_empty == 1  # exactly 2h ahead is inside
    assert rows[9].y_empty == 0  # being empty now is not a future event
    assert rows[1].y_full == 0


def test_unknown_outcomes_stay_unknown(spark):
    rows = features(spark, [(0, 5, 15), (15, 5, 15), (30, 0, 20)])
    assert all(r.y_empty is None for r in rows)


def test_profile_uses_last_year_only(spark):
    this_year = [(7000, 2027, 1, False, 7, 99.0, 99.0), (7000, 2027, 1, False, 8, 99.0, 99.0)]
    assert features(spark, [(0, 5, 15)], this_year)[0].exp_departures_2h is None
    row = features(spark, [(0, 5, 15)])[0]
    assert (row.exp_departures_2h, row.exp_arrivals_2h, row.exp_net_flow_2h) == (8.0, 2.0, -6.0)
    assert row.ts_local.hour == 7 and row.temperature_c == -3.0


def test_change_uses_the_past_hour(spark):
    rows = features(spark, [(0, 9, 11), (30, 7, 13), (60, 4, 16), (75, 4, 16)])
    assert [r.bikes_change_1h for r in rows] == [None, -2, -5, -3]
