# Databricks notebook source
# MAGIC %md
# MAGIC # 02 Silver: clean 10-minute operating data
# MAGIC De-duplicate, remove logger error codes, detect frozen anemometers, aggregate to the 10-minute
# MAGIC interval used for wind turbine performance work, correct wind speed for air density.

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

spark.sql(f"USE {catalog}.{schema}")
from nordic_wind import config as C, tables
ids = tables.pick_turbines(n_turbines)
done = tables.silver_done(spark, len(ids))
for m in C.months()[:n_months]:
    if m in done:
        continue
    tables.load_silver_month(spark, m, len(ids))
    print(m, "done")

# COMMAND ----------

display(spark.table(tables.DQ).orderBy("month"))
