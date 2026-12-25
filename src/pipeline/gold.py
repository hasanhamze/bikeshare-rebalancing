"""Gold: tables that answer questions and feed the model."""

from pyspark import pipelines as dp

from bikeshare import transforms as t


@dp.materialized_view(comment="Departures and arrivals per station per hour")
def gold_station_hour():
    return t.station_hour(spark.read.table("silver_trips"))  # noqa: F821


@dp.materialized_view(comment="Typical flow by station, year, month, day type and hour")
def gold_flow_profile():
    return t.flow_profile(spark.read.table("gold_station_hour"))  # noqa: F821


@dp.materialized_view(comment="Model inputs and outcomes per station per snapshot")
def gold_station_features():
    return t.station_features(
        spark.read.table("silver_snapshots"),  # noqa: F821
        spark.read.table("gold_flow_profile"),  # noqa: F821
        spark.read.table("silver_weather"),  # noqa: F821
    )
