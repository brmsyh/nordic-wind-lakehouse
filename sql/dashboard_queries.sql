-- Queries for a Databricks AI/BI dashboard. Run after the job: USE <catalog>.nordic_wind;

-- 1. Lost energy and value by cause
SELECT cause, round(sum(mwh)/1000, 1) AS lost_gwh, round(sum(eur)/1e6, 2) AS lost_meur
FROM (SELECT stack(5,
        'Forced outage', lost_mwh_forced_outage, lost_eur_forced_outage,
        'Maintenance',   lost_mwh_maintenance,   lost_eur_maintenance,
        'Icing',         lost_mwh_icing,         lost_eur_icing,
        'Curtailment',   lost_mwh_curtailment,   lost_eur_curtailment,
        'High wind',     lost_mwh_high_wind,     lost_eur_high_wind) AS (cause, mwh, eur)
      FROM gold_turbine_daily) GROUP BY cause ORDER BY lost_meur DESC;

-- 2. Icing loss by site and month
SELECT site_id, date_trunc('MONTH', date) AS month, round(sum(lost_mwh_icing), 0) AS icing_mwh
FROM gold_turbine_daily GROUP BY ALL ORDER BY month, site_id;

-- 3. Turbines with a lasting drop in performance
SELECT turbine_id, min(month) AS first_flag, count(*) AS months_flagged, round(100 * avg(pr_change), 1) AS avg_change_pct
FROM gold_performance_monthly WHERE flag GROUP BY turbine_id ORDER BY months_flagged DESC;

-- 4. Data quality log
SELECT month, raw_rows, duplicates, missing_minutes, invalid_values, frozen_slots FROM dq_month_log ORDER BY month;
