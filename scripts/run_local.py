"""Run the whole pipeline on one machine with open-source Spark (Parquet instead of Delta).

python scripts/run_local.py --out ./lake                       # full scale, about 505M rows
python scripts/run_local.py --out ./lake_small --turbines 40 --months 36
"""
import argparse, json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
from pyspark.sql import SparkSession, functions as F
from nordic_wind import config as C, simulate as S, silver, gold, refs

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True); ap.add_argument("--turbines", type=int, default=320)
ap.add_argument("--months", type=int, default=36); ap.add_argument("--remote")
a = ap.parse_args()
b = SparkSession.builder.config("spark.sql.session.timeZone", "UTC").config("spark.ui.enabled", "false") \
    .config("spark.driver.memory", "4g").config("spark.ui.showConsoleProgress", "false").config("spark.sql.execution.arrow.pyspark.enabled", "true").config("spark.sql.shuffle.partitions", "8").config("spark.sql.parquet.compression.codec", "zstd") \
    .config("spark.sql.execution.arrow.maxRecordsPerBatch", "50000")
spark = (b.remote(a.remote) if a.remote else b.master("local[*]")).getOrCreate()
if not a.remote:
    spark.sparkContext.setLogLevel("ERROR")
refs.ship_package(spark)
P = lambda n: os.path.join(os.path.abspath(a.out), n)
all_ids = [t["turbine_id"] for t in C.turbines()]
step = max(1, 320 // a.turbines)
ids, months = all_ids[::step][:a.turbines], C.months()[:a.months]
dim = spark.createDataFrame(refs.dim_turbine()); dim.write.mode("overwrite").parquet(P("dim_turbine"))
price = spark.createDataFrame(refs.spot_price()); price.write.mode("overwrite").parquet(P("spot_price"))
spark.createDataFrame(refs.fault_truth(), "turbine_id string, fault string, size double, onset_date date, failure_date date, end_date date").write.mode("overwrite").parquet(P("fault_truth"))
dim, price = spark.read.parquet(P("dim_turbine")), spark.read.parquet(P("spot_price"))

log, T = [], time.time()
for m in months:
    if os.path.exists(P(f"silver_10min/month={m}/_SUCCESS")):
        continue
    t = time.time()
    (refs.work_list(spark, [m], ids, 8).mapInPandas(S.simulate_batches, C.BRONZE_SCHEMA).drop("month")
     .write.mode("overwrite").parquet(P(f"bronze_scada_1min/month={m}")))
    t1 = time.time()
    br = spark.read.parquet(P(f"bronze_scada_1min/month={m}")).withColumn("month", F.lit(m))
    raw = br.count()
    silver.to_10min(silver.clean_minutes(br, 8), dim).drop("month").coalesce(4).write.mode("overwrite").parquet(P(f"silver_10min/month={m}"))
    q = spark.read.parquet(P(f"silver_10min/month={m}")).agg(F.sum("minutes"), F.sum("invalid_values"), F.sum(F.col("frozen_ws").cast("int")), F.count("*"), F.sum(F.col("ws_imputed").cast("int"))).first()
    import calendar
    grid = calendar.monthrange(int(m[:4]), int(m[5:]))[1] * 1440 * len(ids)
    rec = dict(month=m, grid_minutes=grid, raw_rows=raw, unique_rows=q[0], duplicates=raw - q[0], missing_minutes=grid - q[0], invalid_values=q[1], frozen_slots=q[2], imputed_slots=q[4], silver_rows=q[3], bronze_s=round(t1 - t, 1), silver_s=round(time.time() - t1, 1))
    print(json.dumps(rec), flush=True)
    os.makedirs(P("dq"), exist_ok=True); json.dump(rec, open(P(f"dq/{m}.json"), "w"))

t = time.time()
sl = spark.read.parquet(P("silver_10min"))
gold.reference_curve(sl, C.TRAIN_END).write.mode("overwrite").parquet(P("power_curve"))
slots = gold.attribute_losses(sl, spark.read.parquet(P("power_curve")), price, dim)
gold.turbine_daily(slots).coalesce(2).write.mode("overwrite").parquet(P("gold_turbine_daily"))
gold.performance_monthly(spark.read.parquet(P("gold_turbine_daily"))).coalesce(1).write.mode("overwrite").parquet(P("gold_performance_monthly"))
print("gold_s", round(time.time() - t, 1), "total_s", round(time.time() - T, 1), flush=True)
