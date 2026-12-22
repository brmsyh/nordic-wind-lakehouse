"""Silver 10-minute data -> expected energy, loss attribution and performance tables."""
from pyspark.sql import functions as F, Window as W

CAUSES = ["forced_outage", "maintenance", "icing", "curtailment", "high_wind", "performance"]


def reference_curve(silver, train_end):
    """Empirical power curve per turbine model: median power in 0.5 m/s bins, ice-free 2023 data."""
    healthy = silver.where((F.col("ts10") <= train_end) & (F.col("status_code") == 0)
                           & (F.col("ambient_c") > 3) & ~F.col("ws_imputed") & (F.col("minutes") >= 9))
    bins = (healthy.withColumn("k", F.round(F.col("ws_norm") * 2).cast("int"))
            .groupBy("model", "k").agg(F.expr("percentile_approx(power_kw, 0.5, 1000)").alias("p"),
                                       F.count("*").alias("n"), F.max("rated_kw").alias("rated_kw"))
            .where("n >= 200"))
    # complete the grid: zero below the first bin, flat above the last
    grid = (bins.groupBy("model").agg(F.min("k").alias("k0"), F.max("k").alias("k1"), F.max("rated_kw").alias("rated_kw"))
            .withColumn("k", F.explode(F.sequence(F.lit(0), F.lit(90)))))
    w = W.partitionBy("model").orderBy("k")
    full = (grid.join(bins.select("model", "k", "p"), ["model", "k"], "left")
            .withColumn("p", F.when(F.col("k") < F.col("k0"), 0.0).otherwise(F.last("p", True).over(w)))
            .withColumn("p", F.max("p").over(w)))
    return full.select("model", "k", F.col("p").alias("p_lo"), F.coalesce(F.lead("p").over(w), "p").alias("p_hi"))


def attribute_losses(silver, curve, price, dim_turbine):
    """Every 10-minute slot gets expected energy and one loss cause."""
    df = (silver.withColumn("k", F.least(F.floor(F.col("ws_norm") * 2), F.lit(90)).cast("int"))
          .join(F.broadcast(curve), ["model", "k"], "left")
          .withColumn("exp_kw", F.col("p_lo") + (F.col("p_hi") - F.col("p_lo")) * (F.col("ws_norm") * 2 - F.col("k"))))
    s = F.col("status_code")
    iced = (F.col("ambient_c") < 1) & (F.col("power_kw") < 0.85 * F.col("exp_kw")) & (F.col("exp_kw") > 0.1 * F.col("rated_kw"))
    cause = (F.when(s == 3, "forced_outage").when(s == 4, "maintenance").when(s == 5, "icing")
             .when(s == 2, "curtailment").when(s == 6, "high_wind").when(iced, "icing").otherwise("performance"))
    df = (df.withColumn("cause", cause)
          .withColumn("actual_mwh", F.col("power_kw") / 6000).withColumn("expected_mwh", F.col("exp_kw") / 6000)
          .withColumn("lost_mwh", F.col("expected_mwh") - F.col("actual_mwh"))
          .withColumn("hour", F.date_trunc("hour", "ts10")))
    df = df.join(F.broadcast(dim_turbine.select("turbine_id", "price_zone")), "turbine_id")
    return df.join(F.broadcast(price), ["price_zone", "hour"], "left")


def turbine_daily(slots):
    aggs = [F.count("*").alias("slots"), F.sum("actual_mwh").alias("actual_mwh"),
            F.sum("expected_mwh").alias("expected_mwh"),
            F.sum(F.col("actual_mwh") * F.col("price_eur_mwh")).alias("revenue_eur"),
            F.sum(F.col("status_code").isin(3, 4).cast("int")).alias("down_slots"),
            F.sum(F.when(F.col("cause") == "performance", F.col("expected_mwh"))).alias("clean_expected_mwh"),
            F.sum(F.when(F.col("cause") == "performance", F.col("actual_mwh"))).alias("clean_actual_mwh")]
    loaded = (F.col("power_kw") > 0.3 * F.col("rated_kw")) & (F.col("status_code") == 0)
    aggs += [F.sum(F.when(loaded & F.col("gear_c").isNotNull(), 1).otherwise(0)).alias("loaded_slots"),
             F.avg(F.when(loaded, F.col("gear_c"))).alias("gear_c"),
             F.avg(F.when(loaded, F.pow(F.col("power_kw") / F.col("rated_kw"), 0.8))).alias("load_x"),
             F.avg(F.when(loaded, F.col("ambient_c"))).alias("ambient_c")]
    for c in CAUSES:
        hit = F.col("cause") == c
        aggs += [F.sum(F.when(hit, F.col("lost_mwh")).otherwise(0)).alias(f"lost_mwh_{c}"),
                 F.sum(F.when(hit, F.col("lost_mwh") * F.col("price_eur_mwh")).otherwise(0)).alias(f"lost_eur_{c}")]
    return slots.groupBy("turbine_id", "site_id", F.to_date("ts10").alias("date")).agg(*aggs)


def performance_monthly(daily, min_expected=150.0, drop=0.04):
    """Performance ratio against the turbine's own first six months; two months in a row raise a flag."""
    m = (daily.withColumn("month", F.date_format("date", "yyyy-MM")).groupBy("turbine_id", "site_id", "month")
         .agg(F.sum("clean_actual_mwh").alias("a"), F.sum("clean_expected_mwh").alias("e"))
         .where(F.col("e") > min_expected).withColumn("pr", F.col("a") / F.col("e")))
    base = (m.where("month <= '2023-06'").groupBy("turbine_id").agg((F.sum("a") / F.sum("e")).alias("pr_base")))
    w = W.partitionBy("turbine_id").orderBy("month")
    m = m.join(base, "turbine_id").withColumn("pr_change", F.col("pr") / F.col("pr_base") - 1)
    low = (F.col("pr_change") <= -drop)
    return (m.withColumn("low", low).withColumn("flag", low & F.coalesce(F.lag("low").over(w), F.lit(False)))
            .select("turbine_id", "site_id", "month", F.col("e").alias("clean_expected_mwh"), "pr", "pr_change", "flag"))
