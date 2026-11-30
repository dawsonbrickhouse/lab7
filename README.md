# Lab 7

Forecast of Melbourne's daily minimum temperature with Darts. The writeup is [Lab7_Darts_Temperature_Forecast.pdf](Lab7_Darts_Temperature_Forecast.pdf).

## Run

```bash
python3 -m venv .venv
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r requirements.txt
.venv/bin/python forecast_temperature.py
.venv/bin/python write_report.py
```

`forecast_temperature.py` writes figures and metrics to `outputs/`. `write_report.py` rebuilds the two-page PDF from those files.
