"""Fleet definition and pipeline settings. All sites are invented; no real operator is described."""
from dataclasses import dataclass
import datetime as dt

SEED = 20260101
START = dt.date(2023, 1, 1)
END = dt.date(2025, 12, 31)          # inclusive
TRAIN_END = "2023-12-31"             # gearbox baseline is fitted on 2023 only
TUNE_END = "2024-12-31"              # alert threshold is chosen on 2024, reported on 2025


@dataclass(frozen=True)
class Model:
    name: str
    rated_kw: float
    cut_in: float
    rated_ws: float
    cut_out: float


MODELS = {
    "NW-3.6": Model("NW-3.6", 3600, 3.0, 12.5, 25.0),
    "NW-4.2": Model("NW-4.2", 4200, 3.0, 12.0, 25.0),
    "NW-5.7": Model("NW-5.7", 5700, 3.0, 12.0, 26.0),
}

# site_id, country, price zone, model, turbines, nominal wind m/s, mean temp C,
# seasonal temp amplitude, icing exposure 0-1, altitude m
SITES = [
    ("NO3-A", "Norway", "NO3", "NW-4.2", 42, 8.3, 5.5, 8.0, 0.45, 380),
    ("NO3-B", "Norway", "NO3", "NW-3.6", 30, 8.0, 5.0, 8.0, 0.40, 330),
    ("NO2-A", "Norway", "NO2", "NW-4.2", 34, 8.5, 7.0, 7.0, 0.15, 420),
    ("NO2-B", "Norway", "NO2", "NW-3.6", 24, 8.2, 7.2, 7.0, 0.12, 300),
    ("NO4-A", "Norway", "NO4", "NW-4.2", 28, 8.1, 2.0, 9.5, 0.75, 310),
    ("NO4-B", "Norway", "NO4", "NW-3.6", 16, 8.6, 1.5, 8.5, 0.60, 240),
    ("NO1-A", "Norway", "NO1", "NW-4.2", 18, 7.0, 3.5, 11.5, 0.65, 620),
    ("SE2-A", "Sweden", "SE2", "NW-4.2", 40, 7.3, 2.5, 12.0, 0.90, 480),
    ("SE2-B", "Sweden", "SE2", "NW-5.7", 26, 7.5, 2.8, 12.0, 0.85, 450),
    ("SE3-A", "Sweden", "SE3", "NW-3.6", 22, 7.2, 6.5, 10.0, 0.25, 160),
    ("FI-A", "Finland", "FI", "NW-5.7", 24, 7.4, 3.5, 12.5, 0.55, 90),
    ("DK1-A", "Denmark", "DK1", "NW-3.6", 16, 8.4, 9.0, 8.0, 0.02, 30),
]
SITE_COLS = ["site_id", "country", "price_zone", "model", "turbines", "mean_ws",
             "mean_temp", "temp_amp", "icing", "altitude_m"]

# price zone: mean EUR/MWh, volatility, sensitivity to wind (illustrative, not market data)
ZONES = {"NO1": (62, 24, 8), "NO2": (68, 27, 11), "NO3": (38, 20, 11), "NO4": (27, 15, 8),
         "SE2": (33, 21, 13), "SE3": (48, 26, 14), "FI": (52, 34, 18), "DK1": (74, 34, 22)}

STATUS = {0: "normal", 1: "low wind", 2: "curtailment", 3: "forced outage",
          4: "scheduled maintenance", 5: "icing stop", 6: "high wind stop"}

BRONZE_SCHEMA = ("turbine_id string, ts timestamp, wind_speed_ms float, power_kw float, "
                 "rotor_rpm float, pitch_deg float, gearbox_oil_temp_c float, "
                 "ambient_temp_c float, status_code tinyint, month string")


def turbines():
    out = []
    for s in SITES:
        d = dict(zip(SITE_COLS, s))
        for i in range(1, d["turbines"] + 1):
            out.append({"turbine_id": f"{d['site_id']}-{i:02d}", "turbine_no": i,
                        "rated_kw": MODELS[d["model"]].rated_kw,
                        **{k: d[k] for k in SITE_COLS if k != "turbines"}})
    return out


def months(start=START, end=END):
    y, m, out = start.year, start.month, []
    while (y, m) <= (end.year, end.month):
        out.append(f"{y}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out
