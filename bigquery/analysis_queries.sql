-- 1. Forecast accuracy by model x commodity
SELECT model, commodity,
       SAFE_DIVIDE(SUM(ABS(actual-yhat)), SUM(ABS(actual))) AS wmape,
       SQRT(AVG(POW(actual-yhat,2))) AS rmse
FROM `coldchain_forecasting.forecasts`
GROUP BY model, commodity ORDER BY commodity, wmape;

-- 2. Weather shock impact: volume vs origin precipitation decile
WITH j AS (
  SELECT s.commodity, s.date, s.volume_10klb, w.precip
  FROM `coldchain_forecasting.fact_shipments` s
  JOIN `coldchain_forecasting.dim_weather` w USING (date)
)
SELECT commodity,
       CASE WHEN precip = 0 THEN 'dry'
            WHEN precip < 10 THEN 'light rain' ELSE 'heavy rain' END AS wx,
       AVG(volume_10klb) AS avg_volume
FROM j GROUP BY commodity, wx ORDER BY commodity, wx;

-- 3. Freight cost vs shipment volume (weekly, national)
SELECT DATE_TRUNC(s.date, WEEK) AS week,
       SUM(s.volume_10klb) AS volume,
       AVG(r.rate_per_mile) AS rpm
FROM `coldchain_forecasting.fact_shipments` s
LEFT JOIN `coldchain_forecasting.fact_truck_rates` r
  ON DATE_TRUNC(s.date, WEEK) = DATE_TRUNC(r.date, WEEK)
GROUP BY week ORDER BY week;

-- 4. Wholesale price spread vs volume (supply-demand curve)
SELECT p.commodity, DATE_TRUNC(p.date, MONTH) AS month,
       AVG((p.avg_low+p.avg_high)/2) AS mid_price,
       SUM(s.volume_10klb) AS volume
FROM `coldchain_forecasting.fact_terminal_prices` p
JOIN `coldchain_forecasting.fact_shipments` s USING (date, commodity)
GROUP BY p.commodity, month ORDER BY p.commodity, month;

-- 5. Recommended cold-chain policies
SELECT commodity, z, shelf_life, order_up_to, fill_rate, waste_frac, total_cost
FROM `coldchain_forecasting.simulation_policies`
WHERE is_optimal ORDER BY total_cost DESC;
