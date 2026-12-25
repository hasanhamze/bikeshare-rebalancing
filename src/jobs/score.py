"""Rank stations for the crew list, using the champion models or a simple rule if none exist."""

import argparse
import sys
import uuid
from datetime import datetime, timezone

parser = argparse.ArgumentParser()
parser.add_argument("--catalog", required=True)
parser.add_argument("--schema", required=True)
parser.add_argument("--src", required=True, help="folder that contains the bikeshare package")
parser.add_argument("--max-age-minutes", type=int, default=90)
args = parser.parse_args()
sys.path.insert(0, args.src)

import mlflow  # noqa: E402
from mlflow.exceptions import MlflowException  # noqa: E402
from pyspark.sql import SparkSession  # noqa: E402

from bikeshare import evaluation as ev  # noqa: E402
from bikeshare.model import inputs  # noqa: E402
from bikeshare.plan import build_plan  # noqa: E402

PLAN_SCHEMA = (
    "run_id STRING, created_utc TIMESTAMP, method STRING, status STRING, priority INT, "
    "direction STRING, risk DOUBLE, action STRING, station_id BIGINT, name STRING, lat DOUBLE, "
    "lon DOUBLE, bikes INT, docks INT, trips_at_stake_2h DOUBLE, ts_utc TIMESTAMP, "
    "ts_local TIMESTAMP"
)


def load_champions(prefix: str) -> dict | None:
    """Both models, or None if either has not been promoted yet."""
    try:
        client = mlflow.MlflowClient()
        for d in ("empty", "full"):
            client.get_model_version_by_alias(f"{prefix}.stockout_{d}", "champion")
    except MlflowException as error:
        missing = ("RESOURCE_DOES_NOT_EXIST", "NOT_FOUND", "INVALID_PARAMETER_VALUE")
        if error.error_code in missing:
            return None
        raise  # for example a permission problem, which should not be hidden
    return {
        d: mlflow.sklearn.load_model(f"models:/{prefix}.stockout_{d}@champion")
        for d in ("empty", "full")
    }


def plain(value):
    """Spark accepts Python datetimes but not pandas ones."""
    return value.to_pydatetime() if hasattr(value, "to_pydatetime") else value


def main() -> None:
    spark = SparkSession.builder.getOrCreate()
    prefix = f"{args.catalog}.{args.schema}"
    latest = spark.sql(
        f"""SELECT * FROM {prefix}.gold_station_features
            WHERE ts_utc = (SELECT max(ts_utc) FROM {prefix}.gold_station_features)"""
    ).toPandas()
    if latest.empty:
        raise SystemExit("No snapshots yet. Run the collect workflow, then the pipeline.")
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    age = (now - latest["ts_utc"].max().to_pydatetime()).total_seconds() / 60
    if age > args.max_age_minutes:
        raise SystemExit(f"The newest snapshot is {age:.0f} minutes old. Check the collector.")

    mlflow.set_registry_uri("databricks-uc" if args.catalog != "spark_catalog" else None)
    champions = load_champions(prefix)
    for direction in ("empty", "full"):
        latest[f"risk_{direction}"] = (
            champions[direction].predict_proba(inputs(latest))[:, 1]
            if champions
            else ev.score_current_level(latest, direction)
        )
    plan = build_plan(latest)
    plan.insert(0, "method", "model" if champions else "simple rule")
    plan.insert(0, "created_utc", now)
    plan.insert(0, "run_id", str(uuid.uuid4()))
    rows = [
        {k: plain(v) for k, v in row.items()}
        for row in plan.astype(object).where(plan.notna(), None).to_dict("records")
    ]
    spark.createDataFrame(rows, PLAN_SCHEMA).write.mode("append").saveAsTable(
        f"{prefix}.gold_rebalancing_plan"
    )
    print(f"{len(plan)} rows written using: {plan['method'].iloc[0]}")


main()
