"""Train both models, compare them with simple rules, and promote them only if they win."""

import argparse
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--catalog", required=True)
parser.add_argument("--schema", required=True)
parser.add_argument("--src", required=True, help="folder that contains the bikeshare package")
parser.add_argument("--test-days", type=int, default=7)
parser.add_argument("--experiment", required=True)
parser.add_argument("--min-gain", type=float, default=0.01, help="needed gain over the best rule")
args = parser.parse_args()
sys.path.insert(0, args.src)

import mlflow  # noqa: E402
import pandas as pd  # noqa: E402
from mlflow.models import infer_signature  # noqa: E402
from pyspark.sql import SparkSession  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402

from bikeshare import evaluation as ev  # noqa: E402
from bikeshare.model import FEATURES, build_model, inputs  # noqa: E402

PLAN_HOURS = [7, 16]  # local hours when the crew list is published


def load_hourly(spark: SparkSession) -> pd.DataFrame:
    """The first snapshot of each hour. Neighbouring snapshots are near copies of each other."""
    table = f"{args.catalog}.{args.schema}.gold_station_features"
    return spark.sql(
        f"""SELECT * EXCEPT (_n) FROM (
              SELECT *, row_number() OVER (PARTITION BY station_id, hour_utc ORDER BY ts_utc) AS _n
              FROM {table})
            WHERE _n = 1"""
    ).toPandas()


def main() -> None:
    spark = SparkSession.builder.getOrCreate()
    data = load_hourly(spark)
    days = 0 if data.empty else (data["ts_utc"].max() - data["ts_utc"].min()).days
    if days < args.test_days + 7:
        raise SystemExit(
            f"Only {days} days of snapshots. Training needs at least {args.test_days + 7}. "
            "The scoring job uses the simple rule until then."
        )

    mlflow.set_registry_uri("databricks-uc" if args.catalog != "spark_catalog" else None)
    mlflow.set_experiment(args.experiment)
    scored, versions = [], {}

    with mlflow.start_run(run_name="stockout-2h"):
        mlflow.log_params(
            {"features": ",".join(FEATURES), "test_days": args.test_days, "days_of_data": days}
        )
        for direction in ("empty", "full"):
            train, test = ev.time_split(ev.candidates(data, direction), args.test_days)
            if train["y"].nunique() < 2 or test.empty:
                raise SystemExit(f"Not enough '{direction}' cases to train on yet.")
            model = build_model().fit(inputs(train), train["y"])
            test = test.assign(
                model=model.predict_proba(inputs(test))[:, 1],
                current_level=ev.score_current_level(test, direction),
                last_week=ev.score_last_week(test, data, direction),
            )
            scored.append(test)
            mlflow.log_metric(f"{direction}_share_true", test["y"].mean())
            for name in ("model", "current_level", "last_week"):
                score = average_precision_score(test["y"], test[name])
                mlflow.log_metric(f"{direction}_avg_precision_{name}", score)
            info = mlflow.sklearn.log_model(
                model,
                name=f"stockout_{direction}",
                signature=infer_signature(inputs(train), model.predict_proba(inputs(train))),
                registered_model_name=f"{args.catalog}.{args.schema}.stockout_{direction}",
                serialization_format="cloudpickle",
            )
            versions[direction] = info.registered_model_version

        everything = pd.concat(scored)
        at_plan_time = everything[everything["ts_local"].dt.hour.isin(PLAN_HOURS)]
        result = {}
        for name in ("model", "current_level", "last_week"):
            result[name] = ev.precision_at_k(everything, name)
            mlflow.log_metric(f"precision_at_50_{name}", result[name])
            mlflow.log_metric(
                f"precision_at_50_{name}_plan_hours", ev.precision_at_k(at_plan_time, name)
            )
        print({k: round(v, 3) for k, v in result.items()})

        # A tie is not a win: a rule anyone can explain beats an equally good model.
        gain = result["model"] - max(result["current_level"], result["last_week"])
        wins = gain >= args.min_gain
        mlflow.set_tag("beats_simple_rules", str(wins).lower())
        if wins:
            client = mlflow.MlflowClient()
            for direction, version in versions.items():
                client.set_registered_model_alias(
                    f"{args.catalog}.{args.schema}.stockout_{direction}", "champion", version
                )
            print("Promoted: the scoring job will use this model from now on.")
        else:
            print("Not promoted: a simple rule did as well or better. See src/bikeshare/model.py.")


main()
