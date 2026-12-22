"""Synthetic 1-minute SCADA data.

Every series is a deterministic function of (seed, site, turbine), so any month of any turbine
can be generated on any Spark worker and still line up with its neighbours. Nothing is uploaded:
the 505M rows are created inside the cluster.
"""
import zlib
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.signal import lfilter
from scipy.special import ndtr
from . import config as C

T0 = np.datetime64(C.START.isoformat(), "m")
N_HOURS = ((C.END - C.START).days + 1) * 24
N_MIN = N_HOURS * 60


def rng(*key):
    return np.random.default_rng([C.SEED, zlib.crc32("|".join(map(str, key)).encode())])


def ar1(r, n, phi):
    e = r.standard_normal(n) * np.sqrt(1 - phi ** 2)
    e[0] = r.standard_normal()
    return lfilter([1.0], [1.0, -phi], e)


@lru_cache(maxsize=None)
def zone_wind(zone):
    nordic = ar1(rng("nordic"), N_HOURS, 0.985)
    return 0.45 * nordic + np.sqrt(1 - 0.45 ** 2) * ar1(rng("zone", zone), N_HOURS, 0.98)


@lru_cache(maxsize=None)
def site_weather(site_id):
    """Hourly gaussian wind driver, ambient temperature and icing intensity (0-1) for one site."""
    s = dict(zip(C.SITE_COLS, next(x for x in C.SITES if x[0] == site_id)))
    h = np.arange(N_HOURS)
    season = np.cos(2 * np.pi * (h / 24 - 20) / 365.25)
    g = 0.8 * zone_wind(s["price_zone"]) + 0.6 * ar1(rng("site", site_id), N_HOURS, 0.95)
    g = (g + 0.38 * season) / np.sqrt(1 + 0.38 ** 2 / 2)
    temp = (s["mean_temp"] - s["temp_amp"] * season
            - 2.2 * np.cos(2 * np.pi * (h % 24 - 3) / 24) * (1 - 0.6 * season)
            + 3.6 * ar1(rng("temp", site_id), N_HOURS, 0.985))
    humid = ar1(rng("humid", site_id), N_HOURS, 0.97)
    ice = np.clip((humid - 1.55 + 1.15 * s["icing"]) / 1.6, 0, 1) * ((temp < -0.5) & (temp > -14))
    ice = lfilter([0.15], [1, -0.85], ice)               # builds up and melts gradually
    return s, g, temp, np.where(ice < 0.03, 0, ice)


def zone_price(zone):
    mean, vol, sens = C.ZONES[zone]
    h = np.arange(N_HOURS)
    season = np.cos(2 * np.pi * (h / 24 - 20) / 365.25)
    hour = h % 24
    daily = np.exp(-((hour - 8) / 2.5) ** 2) + 1.1 * np.exp(-((hour - 18) / 2.8) ** 2) - 0.35
    p = (mean + 0.28 * mean * season + 0.16 * mean * daily
         + vol * ar1(rng("price", zone), N_HOURS, 0.985) * 0.75 - sens * zone_wind(zone))
    return np.round(np.where(p < 0, p * 0.25, p), 2)


@lru_cache(maxsize=None)
def fault_plan():
    """Planted equipment faults. Written to a truth table that only the evaluation step reads."""
    r = rng("faults")
    ids = [t["turbine_id"] for t in C.turbines()]
    pick = [str(x) for x in r.permutation(ids)]
    rows = []
    for i in range(26):                                 # gearbox failures, 2024 and 2025
        year0 = 366 + 40 if i % 2 == 0 else 731 + 40
        fail = int(r.integers(year0, year0 + 300))
        silent = i % 7 == 5                             # some fail with no thermal warning
        onset = fail - (1 if silent else int(r.integers(25, 95)))
        rows.append((pick.pop(), "gearbox_silent" if silent else "gearbox", onset, fail,
                     fail + int(r.integers(9, 26)), 0.0 if silent else float(r.uniform(5, 15))))
    for _ in range(8):                                  # cooling fan fault: hot, but no failure
        a = int(r.integers(380, 1000))
        rows.append((pick.pop(), "cooling_fan", a, -1, a + int(r.integers(15, 60)), float(r.uniform(3, 6))))
    for _ in range(14):                                 # yaw misalignment: quiet power loss
        a = int(r.integers(200, 850))
        rows.append((pick.pop(), "yaw_misalignment", a, -1, min(a + int(r.integers(150, 500)), 1096),
                     float(r.uniform(0.05, 0.12))))
    return pd.DataFrame(rows, columns=["turbine_id", "fault", "onset_day", "failure_day", "end_day", "size"])


@lru_cache(maxsize=4)
def turbine_events(turbine_id):
    """(start_min, end_min, status) intervals for the whole period."""
    r, ev = rng("events", turbine_id), []
    for _ in range(r.poisson(7.5 * 3)):
        a = int(r.integers(0, N_MIN))
        ev.append((a, a + int(np.clip(r.lognormal(np.log(240), 1.15), 10, 14 * 1440)), 3))
    for y in range(3):
        a = (y * 365 + int(r.integers(125, 245))) * 1440 + 7 * 60
        ev.append((a, a + int(r.integers(8, 30)) * 60, 4))
    f = fault_plan()
    for x in f[(f.turbine_id == turbine_id) & f.fault.str.startswith("gearbox")].itertuples():
        ev.append((x.failure_day * 1440 + 500, x.end_day * 1440 + 900, 3))
    return ev


@lru_cache(maxsize=None)
def site_curtailment(site_id):
    r = rng("curtail", site_id)
    rate = {"NO4": 26, "SE2": 24, "DK1": 20, "NO3": 14}.get(site_id[:3], 7)
    starts = r.integers(0, N_HOURS, r.poisson(rate * 3))
    return [(int(a) * 60, int(a) * 60 + int(r.integers(2, 11)) * 60, float(r.choice([0.0, 0.3, 0.5]))) for a in starts]


def power_curve(ws, m):
    x = np.clip((ws - m.cut_in) / (m.rated_ws - m.cut_in), 0, None)
    return m.rated_kw * (1 - np.exp(-(1.62 * x) ** 2.45)) * (ws >= m.cut_in)


def _paint(n, m0, events, fill=0, out=None):
    out = np.full(n, fill, dtype=np.float32) if out is None else out
    for a, b, v in events:
        a, b = max(a - m0, 0), min(b - m0, n)
        if a < b:
            out[a:b] = v
    return out


def simulate_turbine_month(turbine_id, month, dirty=True):
    """One turbine, one month, 1-minute grain. `dirty=True` adds the defects silver must handle."""
    site_id = turbine_id.rsplit("-", 1)[0]
    s, g, temp_h, ice_h = site_weather(site_id)
    m = C.MODELS[s["model"]]
    start = np.datetime64(month, "M")
    m0 = int((start.astype("datetime64[m]") - T0).astype(int))
    n = int(((start + 1).astype("datetime64[m]") - start.astype("datetime64[m]")).astype(int))
    minute = np.arange(m0, m0 + n)
    hr, day = minute / 60.0, minute / 1440.0
    r, tr = rng("tm", turbine_id, month), rng("turbine", turbine_id)
    h = np.arange(N_HOURS)
    lo, hi = m0 // 60, min((m0 + n) // 60 + 2, N_HOURS)
    ip = lambda a: np.interp(hr, h[lo:hi], a[lo:hi])

    # wind: Weibull margin (k=2), farm position effect, turbulence
    u = np.clip(ndtr(ip(g)), 1e-6, 1 - 1e-7)
    ws = s["mean_ws"] * 1.004 * np.sqrt(-np.log1p(-u)) * tr.normal(1, 0.035)
    ws = np.clip(ws * (1 + 0.075 * ar1(r, n, 0.93) + 0.035 * r.standard_normal(n)), 0, None)
    temp = ip(temp_h) + 0.15 * r.standard_normal(n)
    ice = ip(ice_h)

    # denser cold air gives more power at the same wind speed
    rho = 1.225 * (288.15 / (273.15 + temp)) * np.exp(-s["altitude_m"] / 8400)
    p = power_curve(ws * np.cbrt(rho / 1.225), m) * tr.normal(1, 0.012)

    f = fault_plan()
    f = f[f.turbine_id == turbine_id]
    heat = np.zeros(n)
    for x in f.itertuples():
        on = (day >= x.onset_day) & (day < (x.failure_day if x.failure_day > 0 else x.end_day))
        if x.fault == "yaw_misalignment":
            p = np.where(on, p * (1 - x.size), p)
        elif x.fault == "gearbox":
            heat += on * x.size * (np.clip(day - x.onset_day, 0, None) / (x.failure_day - x.onset_day)) ** 1.5
        elif x.fault == "cooling_fan":
            heat += on * x.size
    p = p * (1 - 0.62 * ice)
    p = np.clip(p + r.normal(0, 0.008, n) * m.rated_kw * (p > 0), 0, m.rated_kw * 1.02)

    # operating state, lowest to highest priority
    status = np.where(p <= 0, 1, 0).astype(np.float32)
    cap = _paint(n, m0, site_curtailment(site_id), fill=9)
    curt = (cap < 9) & (p > cap * m.rated_kw)
    p, status = np.where(curt, cap * m.rated_kw, p), np.where(curt, 2, status)
    windy = lfilter([1 / 10] * 10, 1, ws) > m.cut_out
    icing = ice > 0.62
    status = np.where(windy, 6, np.where(icing, 5, status))
    status = _paint(n, m0, turbine_events(turbine_id), out=status.astype(np.float32))
    p = np.where(status >= 3, 0, p)

    load = p / m.rated_kw
    slow = lfilter([1 / 60], [1, -(1 - 1 / 60)], load, zi=[load[:60].mean() * (1 - 1 / 60)])[0]
    gear = 36 + tr.normal(0, 1.5) + 27 * slow ** 0.8 + 0.32 * temp + heat * np.sqrt(slow) + 0.5 * r.standard_normal(n)
    running = p > 0
    rpm = np.where(running, 6 + 7.2 * np.clip(ws / m.rated_ws, 0, 1), 0.4) + 0.08 * r.standard_normal(n)
    pitch = np.where(running, np.clip((ws - m.rated_ws) * 1.9, 0, 24), 88) + 0.1 * r.standard_normal(n)

    df = pd.DataFrame({
        "turbine_id": turbine_id,
        "ts": (start.astype("datetime64[m]") + np.arange(n)).astype("datetime64[us]"),
        "wind_speed_ms": np.round(ws, 1).astype("float32"), "power_kw": np.round(p, 0).astype("float32"),
        "rotor_rpm": np.round(np.clip(rpm, 0, None), 1).astype("float32"),
        "pitch_deg": np.round(pitch, 1).astype("float32"),
        "gearbox_oil_temp_c": np.round(gear, 1).astype("float32"),
        "ambient_temp_c": np.round(temp, 1).astype("float32"),
        "status_code": status.astype("int8"), "month": month})
    return _add_defects(df, r) if dirty else df


def _add_defects(df, r):
    n = len(df)
    w = df["wind_speed_ms"].to_numpy(copy=True)
    for _ in range(r.poisson(0.5)):                     # frozen anemometer
        a, k = int(r.integers(0, n - 60)), int(r.integers(60, 900))
        w[a:a + k] = w[a]
    df["wind_speed_ms"] = w
    for col, bad in (("wind_speed_ms", -999.0), ("gearbox_oil_temp_c", 850.0), ("ambient_temp_c", -273.0)):
        v = df[col].to_numpy(copy=True)
        v[r.random(n) < 0.0008] = bad                   # logger error codes
        v[r.random(n) < 0.0015] = np.nan
        df[col] = v
    keep = np.ones(n, bool)                             # communication gaps
    for _ in range(r.poisson(1.2)):
        a = int(r.integers(0, n))
        keep[a:a + int(r.integers(15, 300))] = False
    df = df[keep]
    dup = df[r.random(len(df)) < 0.003]                 # retransmitted packets
    return pd.concat([df, dup], ignore_index=True)


def simulate_batches(batches):
    """mapInPandas entry point: input rows are (turbine_id, month)."""
    for b in batches:
        for t, m in zip(b["turbine_id"], b["month"]):
            yield simulate_turbine_month(t, m)
