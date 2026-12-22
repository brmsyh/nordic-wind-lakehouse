# Databricks notebook source
# MAGIC %md
# MAGIC # 01 Bronze: 1-minute SCADA telemetry
# MAGIC Creates the schema and reference tables, then writes one month at a time.
# MAGIC Months already loaded are skipped, so the notebook can stop and resume.

# COMMAND ----------

import os, sys
dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "nordic_wind")
dbutils.widgets.text("turbines", "40")   # 320 = full fleet, about 505M rows
dbutils.widgets.text("months", "36")
catalog, schema = dbutils.widgets.get("catalog"), dbutils.widgets.get("schema")
n_turbines, n_months = int(dbutils.widgets.get("turbines")), int(dbutils.widgets.get("months"))
sys.path.insert(0, os.path.abspath("../src"))
spark.conf.set("spark.sql.session.timeZone", "UTC")

# COMMAND ----------

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {catalog}.{schema}")
spark.sql(f"USE {catalog}.{schema}")

from nordic_wind import config as C, refs, tables
refs.ship_package(spark)
tables.create_tables(spark)

# COMMAND ----------

ids = tables.pick_turbines(n_turbines)
import calendar
for m in C.months()[:n_months]:
    grid = calendar.monthrange(int(m[:4]), int(m[5:]))[1] * 1440 * len(ids)
    have = tables.month_rows(spark, tables.BRONZE, m)
    if 0.9 * grid < have < 1.1 * grid:   # use a new schema when you change the fleet size
        print(m, "already loaded", have)
        continue
    tables.load_bronze_month(spark, m, ids)
    print(m, "rows", tables.month_rows(spark, tables.BRONZE, m))

# COMMAND ----------

display(spark.sql(f"SELECT count(*) AS rows, count(DISTINCT turbine_id) AS turbines, min(ts) AS first_ts, max(ts) AS last_ts FROM {tables.BRONZE}"))
display(spark.sql(f"DESCRIBE DETAIL {tables.BRONZE}").select("numFiles", "sizeInBytes"))
