# Solar Generation Forecasting for Germany

Python, scikit-learn, Power BI

**Objective:** forecast hourly public net solar generation in Germany from weather data, quantify forecast uncertainty, and present the results in an interactive dashboard.

![Dashboard](dashboard/dashboard.png)

## Data
- **Solar generation:** hourly public net solar generation for Germany, 2024–2025, from the Energy-Charts API (Fraunhofer ISE; partly sourced from Bundesnetzagentur | SMARD.de, CC BY 4.0).
- **Installed capacity:** monthly installed solar capacity (AC) for Germany from the Energy-Charts API, interpolated to hourly values. Average installed capacity grew 18%, from 85.8 GW in 2024 to 101.3 GW in 2025.
- **Weather:** hourly shortwave radiation, cloud cover and temperature from the Open-Meteo historical weather API (CC BY 4.0), averaged over five cities (Hamburg, Berlin, Dortmund, Frankfurt, Munich).
- 8,783 training hours (2024) and 8,760 test hours (2025).

## Methods
- Features: radiation, cloud cover, temperature, and cyclical encodings of hour of day and day of year.
- Models: linear regression on radiation (baseline) and gradient boosting (`HistGradientBoostingRegressor`).
- Uncertainty: 5% and 95% quantile gradient boosting models give a nominal 90% prediction interval.
- Validation: trained on 2024, tested on the full year 2025 (time-based split, no shuffling).
- **Capacity factor:** a first model trained on raw MW underestimated 2025 output and its 90% interval covered only 75% of test hours, because more panels were installed in 2025 than in 2024 (distribution shift). The final model predicts the capacity factor (generation / installed capacity) and rescales by the capacity of the forecast period.

## Results (test year 2025)

| Model | RMSE (MW) | MAE (MW) | R² | 90% interval coverage |
|---|---|---|---|---|
| Linear baseline | 4,125 | 2,475 | 0.880 | – |
| Gradient boosting, raw MW | 2,465 | 1,276 | 0.957 | 75.1% |
| **Gradient boosting, capacity factor** | **2,387** | **1,228** | **0.960** | **88.5%** |

- The final model reduces RMSE by 42% and MAE by 50% compared with the baseline.
- Modelling the capacity factor raised interval coverage from 75.1% to 88.5% (daylight hours: 67.2% to 88.8%), close to the nominal 90%. The point forecast improved only slightly (RMSE −3%).
- Larger daily errors occur on changeable summer days; for example, on 29 July 2025 the model over-forecast daily generation by about 17%.

![Forecast week](dashboard/forecast_week.png)

## Dashboard
Power BI report (`dashboard/solar_forecast_dashboard.pbix`) built on `outputs/powerbi_solar_forecast.csv`: KPI cards (total 2025 generation, mean absolute error, interval coverage), daily actual vs forecast, and monthly actual vs forecast.

## Limitations
- Five-city average weather is a coarse proxy for national irradiance.
- Weather inputs are observed values, not weather forecasts, so a real day-ahead forecast would have larger errors.
- Monthly capacity is interpolated linearly within each month.
- The capacity-factor model over-forecasts some summer months (e.g. July 2025). A likely reason is that public net generation excludes rooftop self-consumption and curtailed output, so total installed capacity overstates the capacity that feeds the public grid.

## Run
```bash
pip install -r requirements.txt
python run.py          # downloads data on first run (~15 min, API rate limit), then trains and evaluates
python run.py --demo   # synthetic data, checks the pipeline end to end
pytest                 # tests on the feature pipeline
```

Data: Energy-Charts (Fraunhofer ISE) / Bundesnetzagentur | SMARD.de and Open-Meteo, both CC BY 4.0.
