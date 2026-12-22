"""Turn the gold tables into results/*.csv and docs/data.json for the static dashboard.

python scripts/build_results.py --lake ./lake
"""
import argparse, glob, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np, pandas as pd
from nordic_wind import config as C, health
from nordic_wind.gold import CAUSES

ap = argparse.ArgumentParser(); ap.add_argument("--lake", required=True); a = ap.parse_args()
rd = lambda n: pd.read_parquet(os.path.join(a.lake, n))
out = lambda n: os.path.join(ROOT, "results", n)
d = rd("gold_turbine_daily"); d["date"] = pd.to_datetime(d["date"]); d["year"] = d.date.dt.year; d["month"] = d.date.dt.strftime("%Y-%m")
dim = rd("dim_turbine"); truth = rd("fault_truth"); perf = rd("gold_performance_monthly")
dq = pd.DataFrame([json.load(open(f)) for f in sorted(glob.glob(os.path.join(a.lake, "dq/*.json")))])
dq.drop(columns=["bronze_s", "silver_s"]).to_csv(out("data_quality_by_month.csv"), index=False)
mwh, eur = [f"lost_mwh_{c}" for c in CAUSES], [f"lost_eur_{c}" for c in CAUSES]
years = d.year.nunique()

def losses(g):
    return pd.DataFrame({"cause": CAUSES, "lost_gwh": g[mwh].sum().to_numpy() / 1e3, "lost_meur": g[eur].sum().to_numpy() / 1e6})
cause = losses(d); cause.round(3).to_csv(out("losses_by_cause.csv"), index=False)
cap = dim.groupby("site_id").rated_kw.sum() / 1000
site = d.groupby("site_id").agg(actual_gwh=("actual_mwh", lambda s: s.sum() / 1e3), expected_gwh=("expected_mwh", lambda s: s.sum() / 1e3),
                                revenue_meur=("revenue_eur", lambda s: s.sum() / 1e6), down=("down_slots", "sum"), slots=("slots", "sum"))
site["mw"] = cap; site["capacity_factor_pct"] = 100 * d.groupby("site_id").actual_mwh.sum() / (d.groupby("site_id").slots.sum() / 6 * cap / dim.groupby("site_id").size())
site["availability_pct"] = 100 * (1 - site.down / site.slots)
for c in CAUSES[:5]:
    site[f"{c}_meur"] = d.groupby("site_id")[f"lost_eur_{c}"].sum() / 1e6
    site[f"{c}_pct_of_expected"] = 100 * d.groupby("site_id")[f"lost_mwh_{c}"].sum() / d.groupby("site_id").expected_mwh.sum()
site = site.drop(columns=["down", "slots"]).join(dim.drop_duplicates("site_id").set_index("site_id")[["country", "model"]]).join(dim.groupby("site_id").size().rename("turbines"))
site.round(3).to_csv(out("site_summary.csv"))

# gearbox early warning
res = health.residuals(d, C.TRAIN_END)
gf = truth[truth.fault.str.startswith("gearbox")].assign(failure_date=lambda x: pd.to_datetime(x.failure_date))
th, grid = health.tune(res, gf, C.TRAIN_END, C.TUNE_END); al = health.alerts(res, th)
val, test = health.score(al, gf, C.TRAIN_END, C.TUNE_END), health.score(al, gf, C.TUNE_END, C.END.isoformat())
grid.round(3).to_csv(out("gearbox_threshold_tuning_2024.csv"), index=False)
al["alert_date"] = pd.to_datetime(al.alert_date)
al = al.merge(truth[["turbine_id", "fault", "failure_date"]], "left", "turbine_id")
al["days_to_failure"] = (pd.to_datetime(al.failure_date) - al.alert_date).dt.days
al.to_csv(out("gearbox_alerts.csv"), index=False)
g25 = gf[gf.failure_date.dt.year == 2025]
detail = [{"turbine": r.turbine_id, "failure": str(r.failure_date.date()), "silent": r.fault.endswith("silent"),
           "lead": int(max([x for x in al[al.turbine_id == r.turbine_id].days_to_failure if 0 < x <= 100], default=0))} for r in g25.sort_values("failure_date").itertuples()]
gb_out = 0.0
for r in gf.itertuples():
    q = d[(d.turbine_id == r.turbine_id) & (d.date >= r.failure_date) & (d.date <= pd.Timestamp(r.end_date))]
    gb_out += q.lost_eur_forced_outage.sum()

# lasting performance drops against the planted yaw faults
yaw = truth[truth.fault == "yaw_misalignment"].set_index("turbine_id")
fl = perf[perf.flag]; ft = fl.groupby("turbine_id").agg(first_flag=("month", "min"), last_flag=("month", "max"), months=("month", "size"), change_pct=("pr_change", lambda s: 100 * s.mean())).reset_index()
ft["planted"] = ft.turbine_id.isin(yaw.index)
ft["planted_size_pct"] = -100 * ft.turbine_id.map(yaw["size"])
lost_p = d.merge(perf[["turbine_id", "month", "pr_change", "flag"]], on=["turbine_id", "month"])
fx = lost_p[lost_p.flag]
under_gwh = float((-fx.pr_change * fx.clean_expected_mwh).sum() / 1e3)
under_eur = float((-fx.pr_change * fx.clean_expected_mwh * fx.revenue_eur.sum() / fx.actual_mwh.sum()).sum() / 1e6)
ft.sort_values("change_pct").round(2).to_csv(out("performance_drops.csv"), index=False)

iced = d.assign(m=d.month).groupby(["site_id", "m"]).agg(l=("lost_mwh_icing", "sum"), e=("expected_mwh", "sum"))
iced = (100 * iced.l / iced.e).unstack().round(2)
ex = max((x for x in detail if x["lead"]), key=lambda x: x["lead"])["turbine"] if any(x["lead"] for x in detail) else g25.turbine_id.iloc[0]
exf = gf.set_index("turbine_id").failure_date[ex]
e = res[(res.turbine_id == ex) & (res.date > exf - pd.Timedelta(days=200)) & (res.date <= exf)]
mon = d.groupby("month")[["actual_mwh", "expected_mwh"]].sum() / 1e3
J = dict(
    raw_rows=int(dq.raw_rows.sum()), grid=int(dq.grid_minutes.sum()), dup=int(dq.duplicates.sum()), missing=int(dq.missing_minutes.sum()),
    invalid=int(dq.invalid_values.sum()), frozen=int(dq.frozen_slots.sum()), silver_rows=int(dq.silver_rows.sum()), gold_rows=len(d),
    run_min=float((dq.bronze_s.sum() + dq.silver_s.sum()) / 60), turbines=len(dim), sites=len(site), mw=float(cap.sum()), years=int(years),
    actual_gwh=float(d.actual_mwh.sum() / 1e3), expected_gwh=float(d.expected_mwh.sum() / 1e3), revenue_meur=float(d.revenue_eur.sum() / 1e6),
    availability=float(100 * (1 - d.down_slots.sum() / d.slots.sum())),
    cause=cause.round(3).to_dict("records"), by_year={str(y): losses(g).round(3).to_dict("records") for y, g in d.groupby("year")},
    site=site.reset_index().round(3).to_dict("records"), months=list(iced.columns), icing={s: iced.loc[s].fillna(0).tolist() for s in site.sort_values("icing_pct_of_expected", ascending=False).index},
    month_actual=mon.actual_mwh.round(1).tolist(), month_expected=mon.expected_mwh.round(1).tolist(),
    gear=dict(threshold=th, tune=val, test=test, detail=detail, outage_value_meur=float(gb_out / 1e6), failures=len(gf), example=dict(turbine=ex, failure=str(exf.date()), dates=[str(x.date()) for x in e.date], v=e.resid7.round(2).where(e.resid7.notna(), None).tolist(),
              alert=next((str(x.date()) for x in al[(al.turbine_id == ex) & (al.days_to_failure > 0)].alert_date), None))),
    false_alerts_2025=[f"{r.turbine_id} ({r.fault if isinstance(r.fault, str) else 'no fault'})" for r in al[(al.alert_date.dt.year == 2025)].itertuples() if not (0 < (r.days_to_failure if r.days_to_failure == r.days_to_failure else -1) <= 100)],
    perf=dict(flagged=len(ft), planted=len(yaw), found=int(ft.planted.sum()), lost_gwh=under_gwh, lost_meur=under_eur, rows=ft.sort_values("change_pct").round(1).to_dict("records")))
J = json.loads(json.dumps(J, default=lambda x: x.item() if hasattr(x, "item") else str(x)).replace("NaN", "null"))
json.dump(J, open(os.path.join(ROOT, "docs", "data.json"), "w"))
print(json.dumps({k: v for k, v in J.items() if k not in ("site", "icing", "months", "by_year", "month_actual", "month_expected")}, indent=0)[:6000])
print(site.round(2).to_string())
