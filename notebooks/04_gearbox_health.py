# Databricks notebook source
# MAGIC %md
# MAGIC # 04 Gearbox early warning
# MAGIC Baseline fitted on 2023, alert threshold chosen on 2024, result reported on 2025.
# MAGIC Use at least 160 turbines and all 36 months, otherwise there are too few failures to score.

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
import mlflow, pandas as pd
from nordic_wind import config as C, health
daily = spark.table("gold_turbine_daily").toPandas()
res = health.residuals(daily, C.TRAIN_END)
faults = spark.table("ref_fault_log").where("fault LIKE 'gearbox%'").toPandas()
faults = faults[faults.turbine_id.isin(res.turbine_id.unique())]
faults["failure_date"] = pd.to_datetime(faults.failure_date)

# COMMAND ----------

with mlflow.start_run(run_name="gearbox_residual_rule"):
    threshold, grid = health.tune(res, faults, C.TRAIN_END, C.TUNE_END)
    al = health.alerts(res, threshold)
    test = health.score(al, faults, C.TUNE_END, C.END.isoformat())
    mlflow.log_param("threshold_c", threshold)
    mlflow.log_metrics({f"test_{k}": float(v) for k, v in test.items()})
print(threshold, test)
display(grid)

# COMMAND ----------

spark.createDataFrame(al).write.mode("overwrite").saveAsTable("gold_gearbox_alerts")
spark.createDataFrame(res).write.mode("overwrite").saveAsTable("gold_gearbox_residuals")
