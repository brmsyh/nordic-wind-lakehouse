import os, sys
os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from nordic_wind import config as C, simulate as S, silver, gold, health, refs


@pytest.fixture(scope="session")
def spark():
    from pyspark.sql import SparkSession
    s = (SparkSession.builder.master("local[2]").config("spark.sql.session.timeZone", "UTC")
         .config("spark.sql.shuffle.partitions", "4").config("spark.ui.enabled", "false")
         .config("spark.sql.execution.arrow.pyspark.enabled", "true").getOrCreate())
    yield s
    s.stop()


def test_fleet_grid_is_505_million_minutes():
    assert len(C.turbines()) * S.N_MIN == 505_036_800


def test_simulation_is_deterministic():
    pd.testing.assert_frame_equal(S.simulate_turbine_month("SE2-A-01", "2024-02"), S.simulate_turbine_month("SE2-A-01", "2024-02"))


def test_power_stays_inside_physical_limits():
    d = S.simulate_turbine_month("NO4-A-03", "2024-01", dirty=False)
    assert len(d) == 31 * 1440
    assert d.power_kw.between(0, 4200 * 1.02).all()
    assert (d.power_kw[d.status_code >= 3] == 0).all()


def test_silver_removes_duplicates_and_error_codes(spark):
    ids = ["NO3-A-01", "NO3-A-02", "NO3-A-03"]
    raw = pd.concat([S.simulate_turbine_month(t, "2023-02") for t in ids])
    b = spark.createDataFrame(raw)
    minutes = silver.clean_minutes(b)
    assert minutes.count() == len(raw.drop_duplicates(["turbine_id", "ts"])) < len(raw)
    out = silver.to_10min(minutes, spark.createDataFrame(refs.dim_turbine())).toPandas()
    assert out.minutes.max() == 10
    assert not out.duplicated(["turbine_id", "ts10"]).any()
    assert out.ws.dropna().between(0, 60).all() and out.gear_c.dropna().max() < 130


def test_silver_flags_a_frozen_sensor(spark):
    ts = pd.date_range("2023-06-01", periods=20, freq="min").astype("datetime64[us]")
    d = pd.DataFrame({"turbine_id": "NO3-A-01", "ts": ts, "wind_speed_ms": [7.0] * 10 + list(np.linspace(6, 8, 10)),
                      "power_kw": 1000.0, "rotor_rpm": 10.0, "pitch_deg": 0.0, "gearbox_oil_temp_c": 55.0,
                      "ambient_temp_c": 10.0, "status_code": 0, "month": "2023-06"})
    out = silver.to_10min(silver.clean_minutes(spark.createDataFrame(d)), spark.createDataFrame(refs.dim_turbine())).toPandas().sort_values("ts10")
    assert out.frozen_ws.tolist() == [True, False]


def test_loss_attribution_adds_up(spark):
    ids = ["NO4-A-01", "NO4-A-02", "NO4-A-03", "NO4-A-04"]
    raw = pd.concat([S.simulate_turbine_month(t, m) for t in ids for m in ("2023-01", "2023-06")])
    dim, price = spark.createDataFrame(refs.dim_turbine()), spark.createDataFrame(refs.spot_price())
    sl = silver.to_10min(silver.clean_minutes(spark.createDataFrame(raw)), dim).cache()
    slots = gold.attribute_losses(sl, gold.reference_curve(sl, C.TRAIN_END), price, dim)
    assert slots.count() == sl.count()
    d = gold.turbine_daily(slots).toPandas()
    lost = d[[f"lost_mwh_{c}" for c in gold.CAUSES]].sum(axis=1)
    np.testing.assert_allclose(lost, d.expected_mwh - d.actual_mwh, atol=1e-6)


def test_alert_needs_persistence():
    days = pd.date_range("2024-01-01", periods=20)
    r = pd.DataFrame({"turbine_id": "X", "date": days, "resid7": [0] * 5 + [9] * 3 + [0] * 4 + [9] * 8})
    a = health.alerts(r, 3.0)
    assert a.alert_date.tolist() == [days[16]]
