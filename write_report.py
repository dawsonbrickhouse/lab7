"""Build the two-page lab report from the forecast outputs."""

from __future__ import annotations

import json
from pathlib import Path

from fpdf import FPDF
from PIL import Image

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"
SUMMARY_PATH = OUTPUT_DIR / "summary.json"
PDF_PATH = ROOT / "Lab7_Darts_Temperature_Forecast.pdf"
FONT_DIR = Path("/usr/share/fonts/truetype/liberation")

PAGE_W = 215.9
PAGE_H = 279.4
MARGIN_X = 15.0
MARGIN_TOP = 14.0
MARGIN_BOTTOM = 14.0
CONTENT_W = PAGE_W - 2 * MARGIN_X


def metric_map(summary: dict) -> dict[tuple[str, str], dict]:
    return {(row["protocol"], row["model"]): row for row in summary["metrics"]}


class Report(FPDF):
    def footer(self) -> None:
        self.set_y(-11)
        self.set_font("Sans", size=8)
        self.set_text_color(90, 90, 90)
        self.cell(0, 5, f"Lab 7  ·  Darts daily-temperature forecast  ·  {self.page_no()}", align="C")


def image_height(path: Path, width: float) -> float:
    with Image.open(path) as image:
        return width * image.height / image.width


def section(pdf: Report, title: str) -> None:
    pdf.ln(1.2)
    pdf.set_font("Sans", "B", 11.5)
    pdf.set_text_color(20, 20, 20)
    pdf.cell(CONTENT_W, 5.4, title, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(0.4)


def body(pdf: Report, text: str) -> None:
    pdf.set_font("Serif", size=10.5)
    pdf.set_text_color(25, 25, 25)
    pdf.multi_cell(CONTENT_W, 4.55, text, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(0.8)


def draw_table(pdf: Report, metrics: dict[tuple[str, str], dict]) -> None:
    models = [
        "Persistence",
        "Seasonal naive",
        "Holt-Winters",
        "Ridge regression",
        "NLinear",
    ]
    widths = [42, 33.5, 33.5, 33.5, 33.5]
    headers = ["Model", "One-shot MAE", "One-shot RMSE", "Weekly MAE", "Weekly RMSE"]
    pdf.set_fill_color(236, 239, 244)
    pdf.set_draw_color(190, 196, 206)
    pdf.set_text_color(20, 20, 20)
    pdf.set_font("Sans", "B", 8.5)
    for width, header in zip(widths, headers, strict=True):
        pdf.cell(width, 6.2, header, border=1, align="C", fill=True)
    pdf.ln()

    one_shot_maes = [metrics[("one_shot_1990", name)]["mae"] for name in models]
    weekly_maes = [metrics[("refreshed_every_7_days", name)]["mae"] for name in models]
    best_one_shot = min(one_shot_maes)
    best_weekly = min(weekly_maes)

    for name in models:
        one = metrics[("one_shot_1990", name)]
        week = metrics[("refreshed_every_7_days", name)]
        values = [
            name,
            f"{one['mae']:.3f}",
            f"{one['rmse']:.3f}",
            f"{week['mae']:.3f}",
            f"{week['rmse']:.3f}",
        ]
        pdf.set_font("Sans", size=9)
        for index, (width, value) in enumerate(zip(widths, values, strict=True)):
            highlight = (index == 1 and one["mae"] == best_one_shot) or (
                index == 3 and week["mae"] == best_weekly
            )
            if highlight:
                pdf.set_font("Sans", "B", 9)
                pdf.set_fill_color(226, 240, 226)
            else:
                pdf.set_font("Sans", size=9)
                pdf.set_fill_color(255, 255, 255)
            pdf.cell(width, 6.0, value, border=1, align="C" if index else "L", fill=True)
        pdf.ln()
    pdf.ln(1.4)


def build() -> None:
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    metrics = metric_map(summary)
    ridge_year = metrics[("one_shot_1990", "Ridge regression")]
    ridge_week = metrics[("refreshed_every_7_days", "Ridge regression")]
    naive_year = metrics[("one_shot_1990", "Seasonal naive")]
    naive_week = metrics[("refreshed_every_7_days", "Seasonal naive")]
    persist_year = metrics[("one_shot_1990", "Persistence")]
    persist_week = metrics[("refreshed_every_7_days", "Persistence")]
    hw_year = metrics[("one_shot_1990", "Holt-Winters")]
    hw_week = metrics[("refreshed_every_7_days", "Holt-Winters")]
    nlinear_year = metrics[("one_shot_1990", "NLinear")]
    nlinear_week = metrics[("refreshed_every_7_days", "NLinear")]
    naive_gap = summary["seasonal_naive_refresh_max_abs_diff_c"]

    pdf = Report(format="Letter", unit="mm")
    pdf.set_auto_page_break(auto=True, margin=MARGIN_BOTTOM)
    pdf.set_margins(MARGIN_X, MARGIN_TOP, MARGIN_X)
    for style, filename in (("", "LiberationSerif-Regular.ttf"), ("B", "LiberationSerif-Bold.ttf"), ("I", "LiberationSerif-Italic.ttf")):
        pdf.add_font("Serif", style, str(FONT_DIR / filename))
    for style, filename in (("", "LiberationSans-Regular.ttf"), ("B", "LiberationSans-Bold.ttf")):
        pdf.add_font("Sans", style, str(FONT_DIR / filename))

    pdf.add_page()
    pdf.set_font("Sans", "B", 16)
    pdf.set_text_color(15, 15, 15)
    pdf.multi_cell(
        CONTENT_W,
        7.0,
        "Forecasting daily minimum temperature with Darts",
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.set_font("Sans", size=9.5)
    pdf.set_text_color(70, 70, 70)
    pdf.multi_cell(
        CONTENT_W,
        5,
        "Lab 7  ·  Melbourne, 1981–1990  ·  holdout year 1990",
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.ln(1.5)

    section(pdf, "The task")
    body(
        pdf,
        "I used Darts to forecast one daily series and to put a small neural model next to the "
        "baselines it has to beat. The series is the public record of daily minimum temperature "
        "in Melbourne, from 1 January 1981 through 31 December 1990. Every model was fit only "
        "through 31 December 1989. Calendar year 1990 was the test set.",
    )

    section(pdf, "The data")
    body(
        pdf,
        "The published file has 3,650 rows, exactly 365 days in each year. Leap years keep "
        "29 February and drop 31 December, so 31 Dec 1984 and 31 Dec 1988 are absent. I filled "
        "those two days by linear interpolation, which gives Darts a regular daily index. Both "
        "dates sit in the training window. The 1990 scores use observed temperatures only. "
        f"The training series then has {summary['train_length']:,} days and the holdout has "
        f"{summary['test_length']} days.",
    )
    image_w = CONTENT_W
    overview = OUTPUT_DIR / "series_overview.png"
    pdf.image(overview, w=image_w, h=image_height(overview, image_w))
    pdf.set_font("Serif", "I", 8.5)
    pdf.set_text_color(70, 70, 70)
    pdf.multi_cell(
        CONTENT_W,
        3.8,
        "Figure 1. Daily minimum temperature in degrees Celsius. The shaded band is the 1990 holdout.",
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.ln(0.6)

    section(pdf, "The models")
    body(
        pdf,
        "All five models consume a Darts TimeSeries. Persistence (NaiveSeasonal with lag 1) "
        "repeats the latest observation. The seasonal naive forecast repeats the value from "
        "365 days earlier. Holt-Winters is additive exponential smoothing with a 365-day season, "
        "wrapped around statsmodels. That fit reported that the optimizer did not converge. I "
        "kept the forecast it returned and did not change the specification after seeing the "
        "1990 scores. Ridge regression is an SKLearnModel on lags of 1, 2, 3, 7, 14, 28, and "
        "365 days, and it predicts seven days in one shot. NLinear is a PyTorch model that maps "
        "the past 365 days to the next 7. I trained it for 40 epochs on CPU.",
    )
    body(
        pdf,
        "I scored 1990 in two ways. The one-shot forecast is made on 31 Dec 1989 and covers all "
        "365 days. The refreshed forecast issues a new seven-day forecast every week. Ridge and "
        "NLinear keep the weights learned through 1989 and only roll their inputs forward. Darts "
        "refits local models at each origin, so Holt-Winters is re-estimated each week. The naive "
        "forecasts have no weights; refreshing them only changes which past day they copy. Weekly "
        "scores cover 364 days, because 365 is not divisible by 7. The seasonal-naive weekly "
        "forecast matches its one-shot forecast on those same days"
        + (
            " exactly"
            if naive_gap == 0
            else f" within {naive_gap:.3f}°C"
        )
        + ", since a one-week horizon still reads the previous year.",
    )

    pdf.add_page()
    section(pdf, "Results")
    body(
        pdf,
        "Errors are mean absolute error and root mean squared error, in degrees Celsius. "
        "MAPE is a poor fit for this series because winter nights get close to 0°C. The lowest "
        "MAE in each protocol is marked.",
    )
    draw_table(pdf, metrics)
    pdf.set_font("Serif", "I", 8.5)
    pdf.set_text_color(70, 70, 70)
    pdf.multi_cell(
        CONTENT_W,
        3.8,
        "Table 1. Holdout error for 1990. One-shot scores use 365 days. Weekly scores use 364 days.",
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.ln(1.0)

    body(
        pdf,
        f"Ridge regression wins both tests: {ridge_year['mae']:.3f}°C MAE for the year, and "
        f"{ridge_week['mae']:.3f}°C when it can see the latest week. Seasonal naive is the best "
        f"simple year-ahead baseline ({naive_year['mae']:.3f}°C) and stays at {naive_week['mae']:.3f}°C "
        f"when refreshed, because a one-week horizon still reads last year. Persistence improves from "
        f"{persist_year['mae']:.3f}°C to {persist_week['mae']:.3f}°C once it is updated every week. "
        f"Refitting Holt-Winters cuts {hw_year['mae']:.3f}°C to {hw_week['mae']:.3f}°C, still behind "
        f"Ridge. NLinear goes from {nlinear_year['mae']:.3f}°C, worse than copying last year, to "
        f"{nlinear_week['mae']:.3f}°C when it sees the real past week.",
    )

    forecast_path = OUTPUT_DIR / "forecast_1990.png"
    with Image.open(forecast_path) as forecast_image:
        aspect = forecast_image.width / forecast_image.height
    forecast_w = CONTENT_W
    forecast_h = forecast_w / aspect
    # Leave room on this page for the caption and the two reflection sections.
    room = PAGE_H - MARGIN_BOTTOM - pdf.get_y() - 52
    if forecast_h > room:
        forecast_h = max(room, 70.0)
        forecast_w = forecast_h * aspect
    x = MARGIN_X + (CONTENT_W - forecast_w) / 2
    pdf.image(forecast_path, x=x, w=forecast_w, h=forecast_h)
    pdf.set_font("Serif", "I", 8.5)
    pdf.set_text_color(70, 70, 70)
    pdf.multi_cell(
        CONTENT_W,
        3.8,
        "Figure 2. Actual 1990 temperatures in black. Top: one forecast for the year. Bottom: a new "
        "seven-day forecast each week. Persistence is in the table only.",
        new_x="LMARGIN",
        new_y="NEXT",
    )

    # The reflection starts on page 2 if it fits, otherwise it flows to page 3.
    # Two pages is the assignment limit, so the figure height above reserves room.
    section(pdf, "What I learned")
    body(
        pdf,
        "Darts puts a naive baseline, Holt-Winters, a scikit-learn regression, and a PyTorch network "
        "behind one TimeSeries, so the comparison is about the forecasts. Repeating last year is hard "
        "to beat over a long horizon. NLinear helped when the horizon matched the seven days it was "
        "trained to emit and when it could see temperatures that had already happened.",
    )

    section(pdf, "What I want from the next forecasting models")
    body(
        pdf,
        "The gap between NLinear's year-long forecast and the same network run a week at a time is "
        "the result I keep thinking about. I want models that take in what just happened, keep a "
        "memory of the season, and report how wide the uncertainty is, with a baseline beside the "
        "neural net so a more complicated model has to earn its place.",
    )

    pdf.output(PDF_PATH)
    print(f"wrote {PDF_PATH} pages={pdf.pages_count}")


if __name__ == "__main__":
    build()
