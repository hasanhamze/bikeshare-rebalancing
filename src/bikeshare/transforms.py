"""Table logic as plain functions: DataFrame in, DataFrame out.

The pipeline files only connect these to tables, so everything here is testable on a laptop.
Assumes the Spark session time zone is UTC, which is the Databricks default.
"""

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

TZ = "America/Toronto"
HORIZON_SECONDS = 2 * 60 * 60  # predict two hours ahead
MIN_FUTURE_SNAPSHOTS = 4  # fewer than this and the outcome is unknown
MIN_FUTURE_COVER_SECONDS = 90 * 60

# ---------------------------------------------------------------- silver


def _whole_number(col: str):
    """'7000', ' 7000.0' -> 7000. 'NULL', '' and junk -> null, without failing the run."""
    return F.expr(rf"try_cast(regexp_replace(trim({col}), '\\.0$', '') AS BIGINT)")


def _local_time(col: str):
    """The files use more than one date format, so try each in turn."""
    formats = ["M/d/yyyy H:mm", "M/d/yyyy H:mm:ss", "yyyy-MM-dd H:mm:ss", "yyyy-MM-dd H:mm"]
    return F.coalesce(*[F.try_to_timestamp(F.trim(F.col(col)), F.lit(f)) for f in formats])


def parse_trips(bronze: DataFrame) -> DataFrame:
    """Give every trip a type. start_local and end_local are Toronto wall-clock times."""
    return bronze.select(
        _whole_number("trip_id").alias("trip_id"),
        _whole_number("trip_duration").alias("duration_s"),
        _whole_number("start_station_id").alias("start_station_id"),
        _whole_number("end_station_id").alias("end_station_id"),
        _local_time("start_time").alias("start_local"),
        _local_time("end_time").alias("end_local"),
        F.trim("user_type").alias("user_type"),
        F.trim("model").alias("bike_model"),
        "_file_path",
        "_file_time",
    )


VALID_TRIP = (
    "trip_id IS NOT NULL AND start_local IS NOT NULL AND start_station_id IS NOT NULL "
    "AND duration_s BETWEEN 1 AND 86400"
)


def clean_trips(parsed: DataFrame) -> DataFrame:
    """Keep valid trips, one row each. Drop bikes put straight back in the same dock."""
    newest = Window.partitionBy("trip_id").orderBy(F.col("_file_time").desc(), F.col("_file_path"))
    false_start = (F.col("duration_s") < 60) & F.col("start_station_id").eqNullSafe(
        F.col("end_station_id")
    )
    return (
        parsed.where(VALID_TRIP)
        .where(~false_start)
        .withColumn("_n", F.row_number().over(newest))
        .where("_n = 1")
        .drop("_n", "_file_path", "_file_time")
    )


def rejected_trips(parsed: DataFrame) -> DataFrame:
    """Rows that failed the checks, kept so you can count and explain them."""
    return parsed.where(f"NOT coalesce({VALID_TRIP}, false)")


def clean_snapshots(bronze: DataFrame) -> DataFrame:
    """One row per station per snapshot, in-service stations only."""
    return (
        bronze.where(
            "station_id IS NOT NULL AND snapshot_epoch IS NOT NULL AND is_installed = 1 "
            "AND is_renting = 1 AND is_returning = 1 AND bikes + docks > 0"
        )
        .dropDuplicates(["station_id", "snapshot_epoch"])
        .withColumn("ts_utc", F.timestamp_seconds("snapshot_epoch"))
        .withColumn("ts_local", F.from_utc_timestamp("ts_utc", TZ))
        .select(
            "station_id", "name", "lat", "lon", "capacity", "bikes", "ebikes", "docks",
            "snapshot_epoch", "ts_utc", "ts_local",
        )
    )


def clean_weather(bronze: DataFrame) -> DataFrame:
    """Keep the most recently fetched value for each hour."""
    newest = Window.partitionBy("hour_epoch").orderBy(F.col("fetched_epoch").desc())
    return (
        bronze.where("hour_epoch IS NOT NULL AND temperature_c IS NOT NULL")
        .withColumn("_n", F.row_number().over(newest))
        .where("_n = 1")
        .select(
            F.timestamp_seconds("hour_epoch").alias("hour_utc"),
            "temperature_c", "precipitation_mm", "wind_kmh",
        )
    )


# ---------------------------------------------------------------- gold


def station_hour(trips: DataFrame) -> DataFrame:
    """Departures and arrivals per station per hour, with real zeros for quiet hours."""
    out = trips.select(
        F.col("start_station_id").alias("station_id"),
        F.date_trunc("hour", "start_local").alias("hour_local"),
        F.lit(1).alias("dep"),
        F.lit(0).alias("arr"),
    )
    back = trips.where("end_station_id IS NOT NULL AND end_local IS NOT NULL").select(
        F.col("end_station_id").alias("station_id"),
        F.date_trunc("hour", "end_local").alias("hour_local"),
        F.lit(0).alias("dep"),
        F.lit(1).alias("arr"),
    )
    counts = (
        out.unionByName(back)
        .groupBy("station_id", "hour_local")
        .agg(F.sum("dep").alias("departures"), F.sum("arr").alias("arrivals"))
    )
    # One row for every hour between a station's first and last trip in a month. Working month
    # by month means a gap in the files you loaded is not mistaken for months of zero demand.
    spine = (
        counts.groupBy("station_id", F.date_trunc("month", "hour_local").alias("_m"))
        .agg(F.min("hour_local").alias("lo"), F.max("hour_local").alias("hi"))
        .select(
            "station_id",
            F.explode(F.sequence("lo", "hi", F.expr("INTERVAL 1 HOUR"))).alias("hour_local"),
        )
    )
    return (
        spine.join(counts, ["station_id", "hour_local"], "left")
        .fillna(0, ["departures", "arrivals"])
        .withColumn("net_flow", F.col("arrivals") - F.col("departures"))
    )


def flow_profile(hourly: DataFrame) -> DataFrame:
    """Typical flow for a station by year, month, weekday or weekend, and hour."""
    return (
        hourly.withColumn("year", F.year("hour_local"))
        .withColumn("month", F.month("hour_local"))
        .withColumn("is_weekend", F.dayofweek("hour_local").isin(1, 7))
        .withColumn("hour", F.hour("hour_local"))
        .groupBy("station_id", "year", "month", "is_weekend", "hour")
        .agg(
            F.avg("departures").alias("avg_departures"),
            F.avg("arrivals").alias("avg_arrivals"),
            F.count("*").alias("hours_seen"),
        )
    )


def station_features(snapshots: DataFrame, profile: DataFrame, weather: DataFrame) -> DataFrame:
    """One row per station per snapshot: what was known then, and what happened next.

    Every feature uses data available at the snapshot time. The flow profile comes from the
    same month LAST year, so it can never contain the trips we are trying to predict.
    """
    by_time = Window.partitionBy("station_id").orderBy("snapshot_epoch")
    past_hour = by_time.rangeBetween(-3600, -1)
    future = by_time.rangeBetween(1, HORIZON_SECONDS)

    df = (
        snapshots.withColumn("fill_ratio", F.col("bikes") / (F.col("bikes") + F.col("docks")))
        .withColumn("bikes_change_1h", F.col("bikes") - F.first("bikes").over(past_hour))
        .withColumn("hour", F.hour("ts_local"))
        .withColumn("next_hour", (F.hour("ts_local") + 1) % 24)
        .withColumn("day_of_week", F.dayofweek("ts_local"))
        .withColumn("is_weekend", F.dayofweek("ts_local").isin(1, 7))
        .withColumn("month", F.month("ts_local"))
        .withColumn("profile_year", F.year("ts_local") - 1)
        .withColumn("hour_utc", F.date_trunc("hour", "ts_utc"))
        # What happened in the next two hours
        .withColumn("_min_bikes", F.min("bikes").over(future))
        .withColumn("_min_docks", F.min("docks").over(future))
        .withColumn("_n_future", F.count("*").over(future))
        .withColumn("_cover", F.max("snapshot_epoch").over(future) - F.col("snapshot_epoch"))
    )
    known = (F.col("_n_future") >= MIN_FUTURE_SNAPSHOTS) & (
        F.col("_cover") >= MIN_FUTURE_COVER_SECONDS
    )
    df = df.withColumn("y_empty", F.when(known, (F.col("_min_bikes") == 0).cast("int"))).withColumn(
        "y_full", F.when(known, (F.col("_min_docks") == 0).cast("int"))
    )

    def expected(hour_col: str, suffix: str) -> DataFrame:
        return profile.select(
            "station_id",
            F.col("year").alias("profile_year"),
            "month",
            "is_weekend",
            F.col("hour").alias(hour_col),
            F.col("avg_departures").alias(f"_dep{suffix}"),
            F.col("avg_arrivals").alias(f"_arr{suffix}"),
        )

    keys = ["station_id", "profile_year", "month", "is_weekend"]
    return (
        df.join(expected("hour", "0"), [*keys, "hour"], "left")
        .join(expected("next_hour", "1"), [*keys, "next_hour"], "left")
        .join(weather, "hour_utc", "left")
        .withColumn("exp_departures_2h", F.col("_dep0") + F.col("_dep1"))
        .withColumn("exp_arrivals_2h", F.col("_arr0") + F.col("_arr1"))
        .withColumn("exp_net_flow_2h", F.col("exp_arrivals_2h") - F.col("exp_departures_2h"))
        .select(
            "station_id", "name", "lat", "lon", "ts_utc", "ts_local", "hour_utc",
            "capacity", "bikes", "ebikes", "docks", "fill_ratio", "bikes_change_1h",
            "exp_departures_2h", "exp_arrivals_2h", "exp_net_flow_2h",
            "hour", "day_of_week", "is_weekend", "month",
            "temperature_c", "precipitation_mm", "wind_kmh",
            "y_empty", "y_full",
        )
    )
