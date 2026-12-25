"""Silver: typed, checked and de-duplicated."""

from pyspark import pipelines as dp

from bikeshare import transforms as t


@dp.materialized_view(comment="Valid trips, one row each, in Toronto local time")
@dp.expect_or_fail("one_id_per_trip", "trip_id IS NOT NULL")
@dp.expect("ends_after_start", "end_local IS NULL OR end_local >= start_local")
def silver_trips():
    return t.clean_trips(t.parse_trips(spark.read.table("bronze_trips")))  # noqa: F821


@dp.materialized_view(comment="Trips that failed the checks")
def silver_trips_rejected():
    return t.rejected_trips(t.parse_trips(spark.read.table("bronze_trips")))  # noqa: F821


@dp.materialized_view(comment="In-service stations at each snapshot")
@dp.expect("bikes_within_capacity", "capacity IS NULL OR bikes <= capacity")
def silver_snapshots():
    return t.clean_snapshots(spark.read.table("bronze_snapshots"))  # noqa: F821


@dp.materialized_view(comment="Latest weather value for each hour")
def silver_weather():
    return t.clean_weather(spark.read.table("bronze_weather"))  # noqa: F821
