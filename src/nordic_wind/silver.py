"""Bronze 1-minute telemetry -> silver 10-minute operating data."""
from pyspark.sql import functions as F

LIMITS = {"wind_speed_ms": (0, 60), "gearbox_oil_temp_c": (-40, 130), "ambient_temp_c": (-45, 45)}


def clean_minutes(bronze, partitions=None):
    # One shuffle on turbine_id serves both the de-duplication and the 10-minute aggregation.
    keyed = bronze.repartition(partitions, "turbine_id") if partitions else bronze.repartition("turbine_id")
    df = keyed.dropDuplicates(["turbine_id", "ts"])
    invalid = F.lit(0)
    for c, (lo, hi) in LIMITS.items():
        bad = F.col(c).isNotNull() & ~F.col(c).between(lo, hi)
        invalid = invalid + bad.cast("int")
        df = df.withColumn(f"_bad_{c}", bad)
    df = df.withColumn("invalid_values", sum((F.col(f"_bad_{c}").cast("int") for c in LIMITS), F.lit(0)))
    for c in LIMITS:
        df = df.withColumn(c, F.when(~F.col(f"_bad_{c}"), F.col(c))).drop(f"_bad_{c}")
    return df


def to_10min(minutes, dim_turbine):
    agg = (minutes
           .withColumn("ts10", F.timestamp_seconds(F.floor(F.unix_timestamp("ts") / 600) * 600))
           .groupBy("turbine_id", "month", "ts10")
           .agg(F.count("*").alias("minutes"),
                F.avg("wind_speed_ms").alias("ws"), F.stddev("wind_speed_ms").alias("ws_sd"),
                F.avg("power_kw").alias("power_kw"), F.avg("gearbox_oil_temp_c").alias("gear_c"),
                F.avg("ambient_temp_c").alias("ambient_c"), F.mode("status_code").alias("status_code"),
                F.sum("invalid_values").alias("invalid_values")))
    agg = agg.withColumn("frozen_ws", F.coalesce((F.col("ws_sd") == 0) & (F.col("ws") > 0) & (F.col("minutes") >= 5), F.lit(False)))
    agg = agg.withColumn("ws", F.when(~F.col("frozen_ws"), F.col("ws")))
    df = agg.join(F.broadcast(dim_turbine.select("turbine_id", "site_id", "model", "rated_kw", "altitude_m")), "turbine_id")
    # A frozen or missing anemometer borrows the median of its neighbours for that 10-minute slot.
    site = df.groupBy("site_id", "ts10").agg(F.median("ws").alias("site_ws"), F.median("ambient_c").alias("site_t"))
    df = df.join(site, ["site_id", "ts10"], "left")
    df = (df.withColumn("ws_imputed", F.col("ws").isNull())
          .withColumn("ws", F.coalesce("ws", "site_ws")).withColumn("ambient_c", F.coalesce("ambient_c", "site_t")))
    rho_ratio = (288.15 / (273.15 + F.col("ambient_c"))) * F.exp(-F.col("altitude_m") / 8400)
    return (df.withColumn("ws_norm", F.col("ws") * F.pow(rho_ratio, F.lit(1 / 3)))
            .select("turbine_id", "site_id", "model", "rated_kw", "ts10", "minutes",
                    *[F.round(c, 3).cast("float").alias(c) for c in ("ws", "ws_norm", "power_kw", "gear_c", "ambient_c")],
                    "status_code", "invalid_values", "frozen_ws", "ws_imputed", "month"))
