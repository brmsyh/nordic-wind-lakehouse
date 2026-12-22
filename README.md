# Nordic Wind Lakehouse

A Databricks project that turns **504 million rows** of 1-minute wind turbine telemetry into three answers: how much energy is being lost and why, which turbines are quietly underperforming, and which gearboxes are likely to fail.

> **About the data.** This is a synthetic case study modelled on a Norwegian operator with 320 turbines in Norway, Sweden, Finland and Denmark. The telemetry, prices, sites and faults are all simulated. No real company is described.

![Dashboard](docs/dashboard.png)

## Results

| Question | Answer |
|---|---|
| What costs the most? | Icing: 188.5 GWh and EUR 6.5M over three years, ahead of forced outages at EUR 4.2M |
| Where? | The two SE2 sites in Sweden lose 3.1% and 4.5% of expected energy to ice |
| Which turbines underperform? | 14 turbines flagged with a lasting drop of 5% to 12%, worth about 9.7 GWh |
| Can gearbox failures be seen coming? | 11 of 13 failures in the 2025 test year were flagged, a median of 20 days ahead, with 2 false alerts |

## Scale

| Layer | Table | Rows |
|---|---|---|
| Bronze | `bronze_scada_1min` | 504,378,714 |
| Silver | `silver_10min` | 50,299,611 |
| Gold | `gold_turbine_daily` | 350,720 |

The size follows from the fleet: 320 turbines x 1,578,240 minutes = 505,036,800 readings, minus communication gaps, plus duplicate packets.

These figures come from a full run of `scripts/run_local.py` on open-source Spark 4.0 with Parquet: 38 minutes on a 2-core, 8 GB machine.

## Databricks run

The notebooks use the same transformation code and write Delta tables. They have been run on Databricks Free Edition (serverless) with a 40-turbine subset over all 36 months:

| Table | Rows |
|---|---|
| `bronze_scada_1min` | 63,051,573 |
| `silver_10min` | 6,287,834 |

Silver took 4 minutes and gold 12 seconds. Energy, availability and revenue per site match the local run for the same 40 turbines.

![Row counts in Databricks](docs/databricks-2-row-counts.png)

![Site summary in Databricks](docs/databricks-1-site-summary.png)

## Pipeline

```
simulate (mapInPandas) -> bronze 1-min -> silver 10-min -> gold daily -> dashboard
                                                       \-> gearbox alerts (MLflow)
```

1. **Bronze** generates data inside the cluster, one month at a time. Every month is replaced atomically, so the job can stop and resume.
2. **Silver** removes 1.5M duplicate packets and 1.2M logger error codes, detects frozen wind sensors, aggregates to 10 minutes and corrects wind speed for air density. A single shuffle on `turbine_id` serves both de-duplication and aggregation.
3. **Gold** learns a power curve per turbine model from healthy 2023 data, assigns every 10-minute shortfall to one cause, and values it at the hourly price of the zone.
4. **Gearbox health** fits each turbine's normal oil temperature on 2023, picks the alert threshold on 2024 and reports on 2025.

## Run it on Databricks

Add this repository as a Git folder and run notebooks `01` to `04` on serverless compute, or deploy the job:

```bash
databricks bundle deploy
databricks bundle run wind_pipeline              # 40 turbines, about 63M rows
databricks bundle deploy -t full
databricks bundle run wind_pipeline -t full      # 320 turbines, about 505M rows
```

Set the `catalog` parameter to your own catalog if it is not `workspace`. SQL for an AI/BI dashboard is in `sql/dashboard_queries.sql`.

## Run it locally

Python 3.10+ and Java 17 or 21.

```bash
pip install -r requirements-local.txt
pytest
python scripts/run_local.py --out ./lake --turbines 320
python scripts/build_results.py --lake ./lake
python scripts/build_dashboard.py
```

## Limits

- Faults were planted by the simulator, so detection is easier than on a real fleet. The 14 performance drops found are exactly the 14 planted ones, which real data would not give.
- Both missed gearbox failures were simulated without any temperature signal. Both false alerts were cooling fan faults, which also heat the oil.
- On the 2024 tuning year precision was lower: 12 of 13 failures caught with 6 false alerts.
- Icing without a stop code is inferred from cold weather and low output, so it can absorb other winter losses.
- Prices are simulated and only illustrate the method.
