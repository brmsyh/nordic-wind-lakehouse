"""Delta / Unity Catalog reads and writes used by the Databricks notebooks."""
import calendar
from pyspark.sql import functions as F
from . import config as C, refs, simulate as S, silver

BRONZE, SILVER, DQ = "bronze_scada_1min", "silver_10min", "dq_month_log"


def pick_turbines(n):
    ids = [t["turbine_id"] for t in C.turbines()]
    return ids[::max(1, len(ids) // n)][:n]


def create_tables(spark):
    spark.sql(f"CREATE TABLE IF NOT EXISTS {BRONZE} ({C.BRONZE_SCHEMA}) CLUSTER BY (month, turbine_id) "
              "COMMENT 'Synthetic 1-minute SCADA telemetry, as received'")
    spark.sql(f"CREATE TABLE IF NOT EXISTS {DQ} (month string, turbines int, grid_minutes bigint, raw_rows bigint, "
              "unique_rows bigint, duplicates bigint, missing_minutes bigint, invalid_values bigint, "
              "frozen_slots bigint, imputed_slots bigint, silver_rows bigint)")
    spark.createDataFrame(refs.dim_turbine()).write.mode("overwrite").saveAsTable("dim_turbine")
    spark.createDataFrame(refs.spot_price()).write.mode("overwrite").saveAsTable("ref_spot_price")
    schema = "turbine_id string, fault string, size double, onset_date date, failure_date date, end_date date"
    spark.createDataFrame(refs.fault_truth(), schema).write.mode("overwrite").saveAsTable("ref_fault_log")


def month_rows(spark, table, month):
    return spark.table(table).where(F.col("month") == month).count()


def load_bronze_month(spark, month, ids):
    (refs.work_list(spark, [month], ids).mapInPandas(S.simulate_batches, C.BRONZE_SCHEMA)
     .write.mode("overwrite").option("replaceWhere", f"month = '{month}'").saveAsTable(BRONZE))


def load_silver_month(spark, month, n_turbines):
    out = silver.to_10min(silver.clean_minutes(spark.table(BRONZE).where(F.col("month") == month)), spark.table("dim_turbine"))
    w = out.write.mode("overwrite")
    if spark.catalog.tableExists(SILVER):
        w.option("replaceWhere", f"month = '{month}'").saveAsTable(SILVER)
    else:
        w.clusterBy("month", "turbine_id").saveAsTable(SILVER)
    q = (spark.table(SILVER).where(F.col("month") == month)
         .agg(F.sum("minutes"), F.sum("invalid_values"), F.sum(F.col("frozen_ws").cast("int")),
              F.sum(F.col("ws_imputed").cast("int")), F.count("*")).first())
    raw = month_rows(spark, BRONZE, month)
    grid = calendar.monthrange(int(month[:4]), int(month[5:]))[1] * 1440 * n_turbines
    vals = [grid, raw, q[0], raw - q[0], grid - q[0], q[1], q[2], q[3], q[4]]
    spark.sql(f"DELETE FROM {DQ} WHERE month = '{month}'")
    spark.sql(f"INSERT INTO {DQ} VALUES ('{month}', {n_turbines}, {', '.join(str(int(v)) for v in vals)})")


def silver_done(spark, n_turbines):
    return {r.month for r in spark.table(DQ).where(F.col("turbines") == n_turbines).collect()}
