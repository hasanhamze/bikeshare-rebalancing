-- One dashboard dataset per query. Development tables; change bikeshare_dev to bikeshare for prod.

-- 1. Crew list (table) and map (point map on lat, lon, coloured by direction)
SELECT priority, action, name, round(risk, 2) AS risk, bikes, docks,
       round(trips_at_stake_2h, 1) AS trips_at_stake, lat, lon, direction, method, ts_local
FROM workspace.bikeshare_dev.gold_rebalancing_plan
WHERE status = 'at risk'
  AND created_utc = (SELECT max(created_utc) FROM workspace.bikeshare_dev.gold_rebalancing_plan)
ORDER BY priority;

-- 2. Did it work? Share of flagged stations that really ran out, per list (line chart)
SELECT p.created_utc, p.method,
       avg(CASE p.direction WHEN 'empty' THEN f.y_empty ELSE f.y_full END) AS hit_rate,
       count(*) AS stations_checked
FROM workspace.bikeshare_dev.gold_rebalancing_plan p
JOIN workspace.bikeshare_dev.gold_station_features f
  ON f.station_id = p.station_id AND f.ts_utc = p.ts_utc
WHERE p.status = 'at risk' AND f.y_empty IS NOT NULL
GROUP BY p.created_utc, p.method
ORDER BY p.created_utc;

-- 3. When does it go wrong? Share of stations empty or full by hour (line chart)
SELECT hour(ts_local) AS hour, avg(CAST(bikes = 0 AS INT)) AS share_empty,
       avg(CAST(docks = 0 AS INT)) AS share_full
FROM workspace.bikeshare_dev.silver_snapshots
GROUP BY 1 ORDER BY 1;

-- 4. Hidden demand: stations empty for a large share of the time their riders want bikes (bar chart)
SELECT name, sum(CASE WHEN bikes = 0 THEN exp_departures_2h END) / sum(exp_departures_2h)
         AS share_of_demand_hours_empty
FROM workspace.bikeshare_dev.gold_station_features
WHERE exp_departures_2h IS NOT NULL
GROUP BY name HAVING sum(exp_departures_2h) > 0
ORDER BY 2 DESC NULLS LAST LIMIT 20;

-- 5. Data health: rejected trips and snapshot coverage (counters)
SELECT (SELECT count(*) FROM workspace.bikeshare_dev.silver_trips_rejected) AS rejected_trips,
       (SELECT count(*) FROM workspace.bikeshare_dev.silver_trips) AS good_trips,
       (SELECT count(DISTINCT snapshot_epoch) FROM workspace.bikeshare_dev.silver_snapshots
         WHERE ts_utc > current_timestamp() - INTERVAL 24 HOURS) AS snapshots_last_24h; -- 96 is perfect
