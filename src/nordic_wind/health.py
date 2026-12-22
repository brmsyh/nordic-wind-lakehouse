"""Gearbox early warning. Works on the daily gold table, about 350k rows, so pandas is enough."""
import numpy as np
import pandas as pd


def residuals(daily, train_end, min_slots=12):
    """Oil temperature above what load and ambient temperature explain, relative to the site that day."""
    d = daily[daily.loaded_slots >= min_slots].dropna(subset=["gear_c", "load_x", "ambient_c"]).copy()
    d["date"] = pd.to_datetime(d["date"])
    parts = []
    for _, g in d.groupby("turbine_id"):
        X = np.column_stack([np.ones(len(g)), g.load_x, g.ambient_c])
        tr = (g.date <= train_end).to_numpy()
        if tr.sum() < 60:
            continue
        beta, *_ = np.linalg.lstsq(X[tr], g.gear_c.to_numpy()[tr], rcond=None)
        parts.append(g.assign(resid=g.gear_c.to_numpy() - X @ beta))
    d = pd.concat(parts)
    d["resid"] -= d.groupby(["site_id", "date"])["resid"].transform("median")
    d = d.sort_values(["turbine_id", "date"])
    d["resid7"] = d.groupby("turbine_id")["resid"].transform(lambda s: s.rolling(7, min_periods=5).median())
    return d[["turbine_id", "site_id", "date", "resid", "resid7"]]


def alerts(res, threshold, persist=5, cooldown=45):
    """First day on which the 7-day median has stayed above the threshold for `persist` readings."""
    out = []
    for t, g in res.groupby("turbine_id"):
        run, last = 0, None
        for day, v in zip(g.date, g.resid7):
            run = run + 1 if v > threshold else 0
            if run >= persist and (last is None or (day - last).days > cooldown):
                out.append((t, day))
            if run >= persist:
                last = day
    return pd.DataFrame(out, columns=["turbine_id", "alert_date"])


def score(al, failures, start, end, horizon=100):
    """An alert is a hit if the same turbine's gearbox fails within `horizon` days."""
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    f = failures[(failures.failure_date > s) & (failures.failure_date <= e)]
    a = al[(al.alert_date > s) & (al.alert_date <= e)]
    lead, hits = {}, set()
    allf = failures.set_index("turbine_id").failure_date
    for i, r in enumerate(a.itertuples()):
        if r.turbine_id in allf.index:
            gap = (allf[r.turbine_id] - r.alert_date).days
            if 0 < gap <= horizon:
                hits.add(i)
                lead[r.turbine_id] = max(lead.get(r.turbine_id, 0), gap)
    lead_f = [lead.get(t, 0) for t in f.turbine_id]
    caught = [x for x in lead_f if x > 0]
    return {"failures": len(f), "caught": len(caught), "recall": len(caught) / max(len(f), 1), "alerts": len(a),
            "false_alerts": len(a) - len(hits), "precision": len(hits) / max(len(a), 1),
            "median_lead_days": float(np.median(caught)) if caught else 0.0}


def tune(res, failures, start, end, grid=np.arange(1.0, 6.01, 0.25)):
    """Pick the threshold with the best F1 on the tuning year; ties go to the higher threshold."""
    rows = []
    for th in grid:
        s = score(alerts(res, th), failures, start, end)
        s["f1"] = 2 * s["precision"] * s["recall"] / max(s["precision"] + s["recall"], 1e-9)
        rows.append({"threshold": float(th), **s})
    t = pd.DataFrame(rows)
    return float(t[t.f1 >= t.f1.max() - 1e-9].threshold.max()), t
