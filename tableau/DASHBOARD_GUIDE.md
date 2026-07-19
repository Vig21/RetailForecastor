# Tableau Dashboard Guide — Cold-Chain Planning Workbook

Data: `tableau/extracts/*.csv` (or the BigQuery mart for live refresh).

## 1. Demand Monitor
`historical_volumes.csv` + `forecast_vs_actual_daily.csv`
- Line: date vs volume, color by commodity; overlay `lgbm`/`prophet` with the
  Prophet band (yhat_lower/upper as area, dual axis).
- Filters: commodity, date range. KPI cards: last-28d volume, forecast, wMAPE.

## 2. Accuracy Scorecard
`forecast_accuracy.csv`
- Highlight table: commodity x model colored by wMAPE (reversed diverging).
- Bar: model vs mean rmse; bias in tooltip.

## 3. Demand Drivers
`shap_importance.csv` + reports/figures/shap_summary.png (image object)
- Horizontal bar of mean |SHAP|, top 15.

## 4. Cold-Chain Policy Simulator
`simulation_policies.csv`, `simulation_optimal.csv`
- Frontier: z vs fill_rate (line) + waste_frac (line) + total cost (bars),
  filtered by commodity — the service-vs-spoilage tradeoff.
- Policy table: per commodity optimal z, order_up_to, fill, waste, cost.
- Parameter: target fill rate; highlight commodities below target.

Publishing: Tableau Public works directly off the CSVs; Server/Cloud should
point at BigQuery with scheduled extract refresh after each pipeline run.
