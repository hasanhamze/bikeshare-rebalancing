"""Bronze: load new files exactly once with Auto Loader."""

from pyspark import pipelines as dp
from pyspark.sql import functions as F

RAW = spark.conf.get("raw_path")  # noqa: F821  (Databricks provides `spark`)

TRIPS = ", ".join(
    f"{c} STRING"
    for c in [
        "trip_id", "trip_duration", "start_station_id", "start_time", "start_station_name",
        "end_station_id", "end_time", "end_station_name", "bike_id", "user_type", "model",
    ]
)
SNAPSHOTS = (
    "snapshot_epoch BIGINT, station_id BIGINT, name STRING, lat DOUBLE, lon DOUBLE, "
    "capacity INT, bikes INT, ebikes INT, docks INT, bikes_disabled INT, docks_disabled INT, "
    "is_installed INT, is_renting INT, is_returning INT, last_reported BIGINT"
)
WEATHER = (
    "hour_epoch BIGINT, fetched_epoch BIGINT, temperature_c DOUBLE, "
    "precipitation_mm DOUBLE, wind_kmh DOUBLE"
)


def load(folder: str, file_format: str, schema: str):
    reader = (
        spark.readStream.format("cloudFiles")  # noqa: F821
        .option("cloudFiles.format", file_format)
        .schema(schema)
    )
    if file_format == "csv":
        reader = reader.option("header", "true").option("escape", '"')
    return reader.load(f"{RAW}/{folder}").select(
        "*",
        F.col("_metadata.file_path").alias("_file_path"),
        F.col("_metadata.file_modification_time").alias("_file_time"),
    )


@dp.table(comment="Trip records as published")
def bronze_trips():
    return load("trips", "csv", TRIPS)


@dp.table(comment="Station snapshots as collected")
def bronze_snapshots():
    return load("snapshots", "json", SNAPSHOTS)


@dp.table(comment="Hourly weather as fetched")
def bronze_weather():
    return load("weather", "json", WEATHER)
