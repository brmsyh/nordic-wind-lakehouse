"""Small reference tables and the helper that ships this package to Spark workers."""
import os
import shutil
import tempfile
import numpy as np
import pandas as pd
from . import config as C, simulate as S


def dim_turbine():
    return pd.DataFrame(C.turbines())


def spot_price():
    hours = pd.date_range(C.START.isoformat(), periods=S.N_HOURS, freq="h").astype("datetime64[us]")
    return pd.concat([pd.DataFrame({"price_zone": z, "hour": hours, "price_eur_mwh": S.zone_price(z)}) for z in C.ZONES])


def fault_truth():
    f = S.fault_plan().copy()
    d0 = pd.Timestamp(C.START)
    for c in ("onset", "failure", "end"):
        f[f"{c}_date"] = [(d0 + pd.Timedelta(days=int(x))).date() if x >= 0 else None for x in f[f"{c}_day"]]
    f["size"] = [float(x) for x in f["size"]]
    return f.drop(columns=["onset_day", "failure_day", "end_day"])


def ship_package(spark):
    """Make `nordic_wind` importable inside Python UDFs (serverless, standard and classic clusters)."""
    src = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    build = tempfile.mkdtemp()
    shutil.copytree(os.path.join(src, "nordic_wind"), os.path.join(build, "pkg", "nordic_wind"),
                    ignore=shutil.ignore_patterns("__pycache__"))
    z = shutil.make_archive(os.path.join(build, "nordic_wind_pkg"), "zip", os.path.join(build, "pkg"))
    try:
        spark.addArtifacts(z, pyfile=True)
    except Exception as e:                    # second call in the same session: already shipped
        if "ARTIFACT_ALREADY_EXISTS" not in str(e):
            raise


def work_list(spark, months, turbine_ids=None, partitions=None):
    ids = turbine_ids or [t["turbine_id"] for t in C.turbines()]
    pdf = pd.DataFrame([(t, m) for m in months for t in ids], columns=["turbine_id", "month"])
    return spark.createDataFrame(pdf).repartition(partitions or max(1, len(pdf) // 20), "turbine_id", "month")
