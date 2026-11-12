-- Analytical queries on the `daily` table (SQLite).
-- Build the database first:  python -m src.to_sqlite
-- Then run:                 sqlite3 data/processed/aqi.db < sql/analysis.sql

-- 1) Station ranking: which district is dirtiest on average?
SELECT
    station,
    ROUND(AVG(pm25), 1) AS avg_pm25,
    ROUND(MAX(pm25), 1) AS max_pm25,
    COUNT(*)            AS days
FROM daily
GROUP BY station
ORDER BY avg_pm25 DESC;

-- 2) Seasonality: monthly averages across all stations/years.
SELECT
    CAST(strftime('%m', date) AS INTEGER) AS month,
    ROUND(AVG(pm25), 1)                   AS avg_pm25,
    COUNT(*)                              AS observations
FROM daily
GROUP BY month
ORDER BY month;

-- 3) How often is a day "light pollution or worse" (PM2.5 >= 75)?
SELECT
    station,
    COUNT(*) AS days,
    ROUND(100.0 * SUM(CASE WHEN pm25 >= 75 THEN 1 ELSE 0 END) / COUNT(*), 1) AS pct_polluted,
    ROUND(100.0 * SUM(CASE WHEN pm25 >= 150 THEN 1 ELSE 0 END) / COUNT(*), 1) AS pct_heavy
FROM daily
GROUP BY station
ORDER BY pct_polluted DESC;

-- 4) Wind speed vs PM2.5 (a simple dispersion signal).
SELECT
    CASE
        WHEN wspm < 1.0 THEN '<1 m/s'
        WHEN wspm < 2.0 THEN '1-2 m/s'
        WHEN wspm < 3.0 THEN '2-3 m/s'
        ELSE '>=3 m/s'
    END                    AS wind_bin,
    ROUND(AVG(pm25), 1)    AS avg_pm25,
    COUNT(*)               AS days
FROM daily
GROUP BY wind_bin
ORDER BY MIN(wspm);

-- 5) Model check: alert confusion on the daily table (needs predictions.csv).
--    This is easier in pandas; SQL version kept for the dashboard's data source.
SELECT
    SUM(CASE WHEN target >= 75 AND pred_gbdt >= 75 THEN 1 ELSE 0 END) AS tp,
    SUM(CASE WHEN target <  75 AND pred_gbdt >= 75 THEN 1 ELSE 0 END) AS fp,
    SUM(CASE WHEN target >= 75 AND pred_gbdt <  75 THEN 1 ELSE 0 END) AS fn,
    SUM(CASE WHEN target <  75 AND pred_gbdt <  75 THEN 1 ELSE 0 END) AS tn
FROM predictions;
