"""Forecast Melbourne daily minimum temperature with Darts.

The series is the classic daily minimum-temperature record (1 Jan 1981 through
31 Dec 1990). Models are fit only on 1981–1989 and scored on 1990, both as one
year-ahead forecast and as a forecast that is refreshed every seven days.
"""

from __future__ import annotations

import json
import logging
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge

from darts import TimeSeries, concatenate
from darts.metrics import mae, rmse
from darts.models import (
    ExponentialSmoothing,
    NaiveSeasonal,
    NLinearModel,
    SKLearnModel,
)
from darts.utils.utils import ModelMode, SeasonalityMode

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "daily-min-temperatures.csv"
OUTPUT_DIR = ROOT / "outputs"
TRAIN_END = pd.Timestamp("1989-12-31")
WEEK = 7
YEAR = 365
RANDOM_STATE = 42

# Colorblind-friendly palette. Actuals stay black so forecasts can be compared
# against one reference line.
COLORS = {
    "Actual": "#1a1a1a",
    "Persistence": "#9c755f",
    "Seasonal naive": "#4c78a8",
    "Holt-Winters": "#f58518",
    "Ridge regression": "#54a24b",
    "NLinear": "#e45756",
}


def load_temperature_series(csv_path: Path) -> tuple[TimeSeries, list[str]]:
    """Load the series and linearly fill the two omitted year-end days.

    The published file has exactly 365 rows per year. Leap years keep 29 Feb
    and drop 31 Dec (1984 and 1988), so the calendar is two days short of a
    regular daily index. Those two dates are inside the training period; the
    1990 scores use observed temperatures only.
    """
    frame = pd.read_csv(csv_path, parse_dates=["Date"])
    if list(frame.columns) != ["Date", "Temp"]:
        raise ValueError(f"Unexpected columns: {list(frame.columns)}")
    if frame["Temp"].isna().any() or frame["Date"].duplicated().any():
        raise ValueError("Temperature file has missing values or duplicate dates")

    raw = TimeSeries.from_dataframe(
        frame,
        time_col="Date",
        value_cols="Temp",
        freq="D",
        fill_missing_dates=True,
    )
    filled = raw.to_dataframe()
    missing = [ts.strftime("%Y-%m-%d") for ts in filled.index[filled["Temp"].isna()]]
    if missing != ["1984-12-31", "1988-12-31"]:
        raise ValueError(f"Expected the two dropped year-end days, found {missing}")
    filled["Temp"] = filled["Temp"].interpolate(method="time")
    if filled["Temp"].isna().any():
        raise ValueError("Interpolation left missing temperatures")

    series = TimeSeries.from_dataframe(
        filled.reset_index(),
        time_col="Date",
        value_cols="Temp",
        freq="D",
    )
    return series, missing


def build_models(work_dir: Path) -> dict[str, object]:
    """Baselines, one classical smoother, one linear model, one neural model."""
    return {
        "Persistence": NaiveSeasonal(K=1),
        "Seasonal naive": NaiveSeasonal(K=YEAR),
        "Holt-Winters": ExponentialSmoothing(
            trend=ModelMode.ADDITIVE,
            seasonal=SeasonalityMode.ADDITIVE,
            seasonal_periods=YEAR,
            random_state=RANDOM_STATE,
        ),
        "Ridge regression": SKLearnModel(
            lags=[-1, -2, -3, -7, -14, -28, -YEAR],
            output_chunk_length=WEEK,
            model=Ridge(alpha=1.0),
            multi_models=True,
        ),
        "NLinear": NLinearModel(
            input_chunk_length=YEAR,
            output_chunk_length=WEEK,
            n_epochs=40,
            batch_size=32,
            random_state=RANDOM_STATE,
            model_name="nlinear_temperature",
            work_dir=str(work_dir),
            save_checkpoints=False,
            force_reset=True,
            pl_trainer_kwargs={
                "accelerator": "cpu",
                "devices": 1,
                "enable_progress_bar": False,
                "enable_model_summary": False,
                "logger": False,
                "enable_checkpointing": False,
            },
        ),
    }


def year_ahead_forecasts(models: dict[str, object], horizon: int) -> dict[str, TimeSeries]:
    return {name: model.predict(horizon) for name, model in models.items()}


def refreshed_forecasts(
    models: dict[str, object],
    series: TimeSeries,
    start: pd.Timestamp,
) -> dict[str, TimeSeries]:
    """Forecast the next week from each weekly origin in the 1990 holdout.

    Ridge and NLinear keep the weights fit on 1981–1989 and only roll their
    inputs forward. Darts cannot do that for local models, so persistence,
    seasonal naive, and Holt-Winters are re-estimated at each origin. The two
    naive models have no fitted weights, so re-estimating them only changes
    which observation they copy.
    """
    frozen_weights = {"Ridge regression", "NLinear"}
    stitched: dict[str, TimeSeries] = {}
    for name, model in models.items():
        print(f"  refreshing {name}...", flush=True)
        parts = model.historical_forecasts(
            series,
            start=start,
            forecast_horizon=WEEK,
            stride=WEEK,
            retrain=name not in frozen_weights,
            last_points_only=False,
            overlap_end=False,
            show_warnings=False,
            verbose=False,
        )
        if isinstance(parts, TimeSeries):
            stitched[name] = parts
        else:
            stitched[name] = concatenate(list(parts))
    return stitched


def score_forecasts(
    actual: TimeSeries,
    forecasts: dict[str, TimeSeries],
    protocol: str,
) -> list[dict[str, float | str | int]]:
    rows: list[dict[str, float | str | int]] = []
    for name, forecast in forecasts.items():
        paired_actual = actual.slice_intersect(forecast)
        paired_forecast = forecast.slice_intersect(actual)
        if len(paired_actual) == 0:
            raise ValueError(f"{name} forecast does not overlap the test series")
        rows.append(
            {
                "protocol": protocol,
                "model": name,
                "mae": round(float(mae(paired_actual, paired_forecast)), 3),
                "rmse": round(float(rmse(paired_actual, paired_forecast)), 3),
                "days_scored": int(len(paired_actual)),
            }
        )
    return rows


def _draw_forecasts(
    ax: plt.Axes,
    actual: TimeSeries,
    forecasts: dict[str, TimeSeries],
    title: str,
) -> None:
    actual_frame = actual.to_dataframe()
    ax.plot(
        actual_frame.index,
        actual_frame["Temp"],
        color=COLORS["Actual"],
        linewidth=1.6,
        label="Actual",
        zorder=5,
    )
    for name, forecast in forecasts.items():
        if name == "Persistence":
            continue
        frame = forecast.slice_intersect(actual).to_dataframe()
        ax.plot(
            frame.index,
            frame["Temp"],
            color=COLORS[name],
            linewidth=1.15,
            alpha=0.95,
            label=name,
        )
    ax.set_title(title, loc="left", fontsize=11)
    ax.set_ylabel("Min temperature (°C)")
    ax.set_xlim(actual.start_time(), actual.end_time())


def _save_with_bottom_legend(fig: plt.Figure, legend_ax: plt.Axes, path: Path) -> None:
    handles, labels = legend_ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=5,
        frameon=False,
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_plots(
    series: TimeSeries,
    test: TimeSeries,
    year_ahead: dict[str, TimeSeries],
    refreshed: dict[str, TimeSeries],
    output_dir: Path,
) -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linewidth": 0.6,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "legend.frameon": False,
        }
    )

    history = series.to_dataframe()
    fig, ax = plt.subplots(figsize=(9.4, 3.15))
    ax.plot(history.index, history["Temp"], color="#4c78a8", linewidth=0.7)
    ax.axvspan(test.start_time(), test.end_time(), color="#f2c14e", alpha=0.35, label="1990 holdout")
    ax.set_title("Melbourne daily minimum temperature, 1981–1990", loc="left")
    ax.set_ylabel("Min temperature (°C)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(output_dir / "series_overview.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(9.4, 6.7), sharey=True)
    _draw_forecasts(axes[0], test, year_ahead, "One forecast for all of 1990, made on 31 Dec 1989")
    _draw_forecasts(axes[1], test, refreshed, "Same year, with a new 7-day forecast each week")
    axes[1].set_xlabel("Date")
    _save_with_bottom_legend(fig, axes[0], output_dir / "forecast_1990.png")

    # A winter window makes the week-ahead differences readable.
    winter_start = pd.Timestamp("1990-06-01")
    winter_end = pd.Timestamp("1990-07-31")
    winter = test.slice(winter_start, winter_end)
    fig, ax = plt.subplots(figsize=(9.4, 3.5))
    _draw_forecasts(
        ax,
        winter,
        {name: forecast.slice(winter_start, winter_end) for name, forecast in refreshed.items()},
        "June–July 1990, forecasts refreshed every 7 days",
    )
    ax.set_xlabel("Date")
    _save_with_bottom_legend(fig, ax, output_dir / "forecast_winter_zoom.png")


def main() -> None:
    warnings.filterwarnings("ignore", category=UserWarning)
    logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)
    logging.getLogger("lightning").setLevel(logging.ERROR)
    torch.set_num_threads(4)
    torch.manual_seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    series, filled_dates = load_temperature_series(DATA_PATH)
    train, test = series.split_after(TRAIN_END)
    if test.start_time() != pd.Timestamp("1990-01-01") or len(test) != YEAR:
        raise ValueError(f"Unexpected holdout: {test.start_time()} length {len(test)}")

    log_dir = ROOT / "darts_logs"
    models = build_models(log_dir)
    convergence: dict[str, str] = {}
    for name, model in models.items():
        print(f"fitting {name}...", flush=True)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.fit(train)
        messages = [str(item.message) for item in caught if "onverg" in str(item.message)]
        convergence[name] = messages[0] if messages else "fitted"
        print(f"  {convergence[name]}", flush=True)

    print("forecasting 1990...", flush=True)
    ahead = year_ahead_forecasts(models, len(test))
    refreshed = refreshed_forecasts(models, series, test.start_time())
    naive_gap = float(
        np.max(
            np.abs(
                ahead["Seasonal naive"].slice_intersect(refreshed["Seasonal naive"]).values()
                - refreshed["Seasonal naive"].values()
            )
        )
    )
    rows = score_forecasts(test, ahead, "one_shot_1990") + score_forecasts(
        test, refreshed, "refreshed_every_7_days"
    )
    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUTPUT_DIR / "metrics.csv", index=False)

    summary = {
        "library": "darts",
        "n_observations_raw": 3650,
        "n_observations_regular": len(series),
        "interpolated_dates": filled_dates,
        "train_start": str(train.start_time().date()),
        "train_end": str(train.end_time().date()),
        "test_start": str(test.start_time().date()),
        "test_end": str(test.end_time().date()),
        "train_length": len(train),
        "test_length": len(test),
        "convergence": convergence,
        "seasonal_naive_refresh_max_abs_diff_c": round(naive_gap, 6),
        "metrics": rows,
    }
    (OUTPUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    save_plots(series, test, ahead, refreshed, OUTPUT_DIR)
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
