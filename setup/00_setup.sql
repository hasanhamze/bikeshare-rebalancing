-- Run once in the Databricks SQL editor.
-- "workspace" is the catalog name to expect on Free Edition. If yours differs,
-- change it here, in databricks.yml and in the GitHub variable CATALOG.
CREATE SCHEMA IF NOT EXISTS workspace.bikeshare COMMENT 'Bike share rebalancing: production tables and raw files';
CREATE SCHEMA IF NOT EXISTS workspace.bikeshare_dev COMMENT 'Bike share rebalancing: development tables';
CREATE VOLUME IF NOT EXISTS workspace.bikeshare.raw COMMENT 'Files as uploaded: trips, snapshots, weather';
