# Databricks notebook source
# MAGIC %md
# MAGIC # 03 Gold: expected energy, lost energy by cause, performance ratio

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
from pyspark.sql import functions as F
from nordic_wind import config as C, gold, tables
sl, dim, price = spark.table(tables.SILVER), spark.table("dim_turbine"), spark.table("ref_spot_price")
gold.reference_curve(sl, C.TRAIN_END).write.mode("overwrite").saveAsTable("gold_power_curve")
slots = gold.attribute_losses(sl, spark.table("gold_power_curve"), price, dim)
gold.turbine_daily(slots).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("gold_turbine_daily")
gold.performance_monthly(spark.table("gold_turbine_daily")).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("gold_performance_monthly")

# COMMAND ----------

display(spark.sql("""
SELECT site_id, round(sum(actual_mwh)/1000, 1) AS actual_gwh, round(sum(expected_mwh)/1000, 1) AS expected_gwh,
       round(100 * (1 - sum(down_slots)/sum(slots)), 2) AS availability_pct, round(sum(revenue_eur)/1e6, 2) AS revenue_meur
FROM gold_turbine_daily GROUP BY site_id ORDER BY actual_gwh DESC"""))
