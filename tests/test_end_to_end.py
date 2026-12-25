"""Raw files -> bronze -> silver -> gold -> trained models -> crew list, on synthetic data.

Uses the real scripts, pipeline files and jobs. Only two Databricks features are replaced:
Auto Loader (by an ordinary file read) and the pipeline decorators (by functions that save tables).
"""

import math
import random
import runpy
import sys
import types
from datetime import datetime, timedelta
from pathlib import Path

import mlflow
import pytest

import collect_snapshots
import download_trips

SRC = Path(__file__).parents[1] / "src"
SCHEMA = "bikeshare_dev"
STATIONS = 60
START = 1799020800  # 2027-01-04 00:00 UTC
DAYS = 16


class FileReader:
    """Accepts the Auto Loader calls used in bronze.py, then does a plain batch read."""

    def __init__(self, spark):
        self.reader = spark.read.option("recursiveFileLookup", "true")

    def format(self, name):
        assert name == "cloudFiles"
        return self

    def option(self, key, value):
        if key == "cloudFiles.format":
            self.reader = self.reader.format(value)
        else:
            self.reader = self.reader.option(key, value)
        return self

    def schema(self, schema):
        self.reader = self.reader.schema(schema)
        return self

    def load(self, path):
        return self.reader.load(path)


class SparkStandIn:
    def __init__(self, spark, raw):
        self.read = spark.read
        self.readStream = FileReader(spark)
        self.conf = types.SimpleNamespace(get=lambda key: {"raw_path": raw}[key])

    def __getattribute__(self, name):
        if name == "readStream":  # a fresh reader each time
            return type(object.__getattribute__(self, name))(self._spark)
        return object.__getattribute__(self, name)


def fake_pipelines(saved):
    module = types.ModuleType("pyspark.pipelines")

    def dataset(**_):
        def wrap(fn):
            fn().write.mode("overwrite").saveAsTable(f"{SCHEMA}.{fn.__name__}")
            saved.append(fn.__name__)
            return fn

        return wrap

    module.table = module.materialized_view = dataset
    module.expect = module.expect_or_fail = lambda *_: lambda fn: fn
    return module


def write_raw(raw: Path):
    rng = random.Random(7)
    lines = [
        "Trip Id,Trip  Duration,Start Station Id,Start Time,Start Station Name,End Station Id,"
        "End Time,End Station Name,Bike Id,User Type"
    ]
    for i in range(20000):  # January last year, for the flow profile
        start = datetime(2026, 1, 1) + timedelta(minutes=rng.randrange(31 * 24 * 60))
        end = start + timedelta(minutes=10)
        a, b = rng.randrange(STATIONS), rng.randrange(STATIONS)
        lines.append(
            f"{i + 1},600,{7000 + a},{start:%m/%d/%Y %H:%M},S{a},{7000 + b},"
            f"{end:%m/%d/%Y %H:%M},S{b},1,Casual Member"
        )
    lines.append("99999600,7000,01/05/2026 08:00,S0,7001,01/05/2026 08:10,S1,1,Casual Member")
    data, _ = download_trips.standardise("\n".join(lines).encode())
    (raw / "trips").mkdir(parents=True)
    (raw / "trips" / "trips-2026-01-abc.csv").write_bytes(data)

    bikes = [rng.randrange(3, 18) for _ in range(STATIONS)]
    for step in range(DAYS * 96):
        epoch = START + step * 900
        hour = (epoch // 3600 - 5) % 24
        rows = []
        for s in range(STATIONS):
            pull = math.sin((hour + s % 24) / 24 * 2 * math.pi) * 1.2
            bikes[s] = min(20, max(0, bikes[s] + round(rng.gauss(pull, 1.0))))
            rows.append(
                {
                    "snapshot_epoch": epoch, "station_id": 7000 + s, "name": f"S{s}",
                    "lat": 43.6, "lon": -79.4, "capacity": 20, "bikes": bikes[s], "ebikes": 1,
                    "docks": 20 - bikes[s], "is_installed": 1, "is_renting": 1, "is_returning": 1,
                }
            )
        collect_snapshots.write_rows(rows, raw / "snapshots")

    (raw / "weather").mkdir()
    with open(raw / "weather" / "w.json", "w") as f:
        for h in range(DAYS * 24):
            f.write(
                f'{{"hour_epoch": {START + h * 3600}, "fetched_epoch": 1, "temperature_c": -2.0, '
                '"precipitation_mm": 0.0, "wind_kmh": 5.0}\n'
            )


@pytest.fixture(scope="module")
def tables(spark, tmp_path_factory):
    raw = tmp_path_factory.mktemp("raw")
    write_raw(raw)
    spark.sql(f"CREATE SCHEMA IF NOT EXISTS {SCHEMA}")
    spark.sql(f"USE {SCHEMA}")
    saved = []
    import pyspark

    module = fake_pipelines(saved)
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(sys.modules, "pyspark.pipelines", module)
        mp.setattr(pyspark, "pipelines", module, raising=False)
        SparkStandIn._spark = spark
        for name in ("bronze", "silver", "gold"):
            runpy.run_path(
                str(SRC / "pipeline" / f"{name}.py"), {"spark": SparkStandIn(spark, str(raw))}
            )
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path_factory.mktemp('mlflow')}/mlflow.db")
    return saved


def run_job(name, *extra):
    argv = ["job", "--catalog=spark_catalog", f"--schema={SCHEMA}", f"--src={SRC}", *extra]
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sys, "argv", argv)
        runpy.run_path(str(SRC / "jobs" / f"{name}.py"))


def test_pipeline_builds_every_table(spark, tables):
    assert len(tables) == 10
    assert spark.table("silver_trips").count() == 20000
    assert spark.table("silver_trips_rejected").count() == 1
    f = spark.table("gold_station_features")
    assert f.count() == STATIONS * DAYS * 96
    assert f.where("exp_net_flow_2h IS NULL").count() == 0
    assert f.where("y_empty IS NULL").count() == STATIONS * 6  # the last 90 minutes


def test_scoring_works_before_and_after_training(spark, tables):
    old_data_is_fine = "--max-age-minutes=999999999"
    run_job("score", old_data_is_fine)
    run_job("train", "--experiment=test", "--min-gain=2")  # impossible, so never promoted
    run_job("score", old_data_is_fine)
    run_job("train", "--experiment=test", "--min-gain=-1")  # always promoted
    run_job("score", old_data_is_fine)
    methods = [
        r.method
        for r in spark.table("gold_rebalancing_plan")
        .select("method", "created_utc").distinct().orderBy("created_utc").collect()
    ]
    assert methods == ["simple rule", "simple rule", "model"]
    per_run = spark.table("gold_rebalancing_plan").where("status = 'at risk'")
    assert {r["count"] for r in per_run.groupBy("run_id").count().collect()} == {50}


def test_dashboard_queries_run(spark, tables):
    run_job("score", "--max-age-minutes=999999999")
    text = (SRC.parent / "dashboards" / "queries.sql").read_text()
    code = "\n".join(line.split("--")[0] for line in text.splitlines())
    queries = [q for q in code.replace("workspace.", "").split(";") if q.strip()]
    assert len(queries) == 5
    for query in queries:
        spark.sql(query).collect()
