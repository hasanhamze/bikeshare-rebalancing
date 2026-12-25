# Bike share rebalancing on Databricks

Ranks the 50 Toronto bike share stations most likely to run empty or full in the next two hours,
so crews know where to go first.

> **Result:** _fill in once you have it._ Of the 50 stations flagged, **X%** ran empty or full
> within two hours, against **Y%** for a simple rule (fewest bikes or docks left).

_Add a screenshot of your dashboard here._

## The problem

When a station is empty nobody can start a trip there, and when it is full nobody can end one.
Crews move bikes between stations but cannot be everywhere, so the useful question is:
which stations will fail next?

## How it works

1. **Collect.** GitHub Actions saves every station's bikes and docks about every 15 minutes.
2. **Load and clean.** A Lakeflow pipeline builds bronze, silver and gold Delta tables.
3. **Predict.** Two models estimate the risk of running empty and full. MLflow tracks each run.
4. **Decide.** A job ranks stations before each rush hour and saves the crew list.
5. **Check.** A dashboard compares each past list with what really happened.

## Choices worth knowing about

- **A model must earn its place.** It is used only if it beats two simple rules by at least one
  percentage point of precision. Until then the list comes from the simple rule.
- **No peeking.** Splits are by time, with a two-hour gap. Typical flows come from last year only.
- **Hidden demand.** An empty station records no trips, which looks like no demand. Outcomes come
  from station snapshots, not trips, so an empty station counts as a failure, not a quiet hour.
- **Unknown stays unknown.** If the collector missed the next two hours, there is no label.

## Limits

- Snapshots cannot show crews already moving bikes, so some risks were fixed before they happened.
- A model trained on winter data should not be trusted in summer without retraining.
- _Add what you find._

## Where things are

| Path | What it holds |
|---|---|
| `scripts/` | Data collection, run outside Databricks |
| `src/bikeshare/` | Table logic, model, evaluation and ranking |
| `src/pipeline/` | Bronze, silver and gold tables |
| `src/jobs/` | Training and scoring jobs |
| `resources/`, `databricks.yml` | Everything Databricks deploys |
| `dashboards/queries.sql` | Dashboard queries |
| `tests/` | Unit tests and a full run on synthetic data |

## Run it

```bash
databricks auth login --host https://YOUR-WORKSPACE.cloud.databricks.com
# Run setup/00_setup.sql in the SQL editor, then:
python scripts/download_trips.py --year 2025 --months 12   # the same months, one year earlier
python scripts/download_trips.py --year 2026 --months 1 2 3
python scripts/fetch_weather.py
python scripts/collect_snapshots.py
databricks fs cp data dbfs:/Volumes/workspace/bikeshare/raw --recursive --overwrite
databricks bundle deploy
databricks bundle run crew_list
```

Tests need Java 17 or later: `pip install -r requirements-dev.txt && pytest`

## Data

- Contains information licensed under the Open Government Licence – Toronto
  ([trip history](https://open.toronto.ca/dataset/bike-share-toronto-ridership-data/)).
- Live station feed: Bike Share Toronto (GBFS).
- Weather data by [Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0).

This is a student project, not affiliated with Bike Share Toronto or the City of Toronto.
