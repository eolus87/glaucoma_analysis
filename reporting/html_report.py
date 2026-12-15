"""
Interactive HTML report (single self-contained file, works offline).

Two tabs:
  * Weekly explorer  - per-eye weekly heatmap; click a week to see its days in
                       a detail panel, or open it in a separate window.
  * Medication periods - comparison of the user-defined periods of each eye
                       (stats, time-of-day profile, box plots, linear trend).

Python prepares compact JSON from the raw readings (and the regressions); the
plotting happens in the browser with plotly.js (embedded, no internet needed).
"""

# Standard libraries
import json
import logging
import os

# Third party libraries
import pandas as pd
from plotly.offline import get_plotlyjs
from scipy import stats

# Custom libraries
from preprocessing.preprocessor import (
    drop_days_without_readings,
    include_week_and_year,
    resample_dataframe,
)

logger = logging.getLogger(__name__)

# Time step of the regular, interpolated grid behind the weekly heatmap
# (readings are binned to this step and gaps within a day are interpolated).
GRID_STEP = "20min"

TEMPLATE_PATH = os.path.join(os.path.dirname(__file__), "template.html")
REGRESSION_METRICS = {
    "mean": "mean",
    "median": "median",
    "p95": lambda s: s.quantile(0.95),
    "max": "max",
}


def __grid_payload(df_grid, step_minutes):
    """{week-year: {iso date: [IOP per time slot]}} from the regular-grid (resampled) data."""
    ts = pd.to_datetime(df_grid["Date / Time"])
    slot = (ts.dt.hour * 60 + ts.dt.minute) // step_minutes
    day = ts.dt.strftime("%Y-%m-%d")
    n_slots = 1440 // step_minutes
    out = {}
    for (week, d), idx in df_grid.groupby(["Week-Year", day]).groups.items():
        vals = [None] * n_slots
        for k, v in zip(slot.loc[idx], df_grid.loc[idx, "IOP"]):
            vals[k] = None if pd.isna(v) else float(v)
        out.setdefault(week, {})[d] = vals
    return out


def __weekly_payload(df, annotations):
    """{week-year: {'days': {iso date: {'t': [hour of day], 'v': [IOP]}}}} from raw readings."""
    ts = pd.to_datetime(df["Date / Time"])
    day = ts.dt.strftime("%Y-%m-%d")
    tod = (ts.dt.hour + ts.dt.minute / 60).round(3)
    weeks = {}
    for (week, d), idx in df.groupby(["Week-Year", day]).groups.items():
        weeks.setdefault(week, {"days": {}})["days"][d] = {
            "t": tod.loc[idx].tolist(),
            "v": df.loc[idx, "IOP"].tolist(),
        }
    events = [{"date": pd.to_datetime(d, format="%y%m%d").strftime("%Y-%m-%d"), "label": t}
              for d, t in annotations]
    return {"weeks": weeks, "events": events}


def __period_slice(df, start, end):
    ts = pd.to_datetime(df["Date / Time"])
    return df[(ts >= pd.to_datetime(start)) & (ts <= pd.to_datetime(end))]


def __period_payload(df, periods):
    """Per period: IOP values and time of day (hours) of every reading, and the days with readings."""
    out = []
    for start, end, *_ in periods:
        sub = __period_slice(df, start, end)
        ts = pd.to_datetime(sub["Date / Time"])
        out.append({"iop": sub["IOP"].round(1).tolist(),
                    "tod": (ts.dt.hour + ts.dt.minute / 60).round(3).tolist(),
                    "days": int(ts.dt.normalize().nunique())})
    return out


def __regression_payload(df, periods, min_days=5):
    """
    OLS of the daily statistic vs date, per period and metric.
    Slope is reported in mmHg per 30 days with a 95% confidence interval.
    """
    out = {}
    for metric, agg in REGRESSION_METRICS.items():
        per_period = []
        for start, end, *_ in periods:
            sub = __period_slice(df, start, end)
            daily = sub.groupby(pd.to_datetime(sub["Date / Time"]).dt.normalize())["IOP"].agg(agg)
            if len(daily) < min_days:
                per_period.append(None)
                continue
            x = (daily.index - daily.index[0]).days.to_numpy()
            fit = stats.linregress(x, daily.to_numpy())
            half_ci = stats.t.ppf(0.975, len(x) - 2) * fit.stderr
            per_period.append({
                "dates": daily.index.strftime("%Y-%m-%d").tolist(),
                "y": daily.round(2).tolist(),
                "fit": [round(fit.intercept + fit.slope * x[0], 2), round(fit.intercept + fit.slope * x[-1], 2)],
                "n": len(x),
                "slope30": round(fit.slope * 30, 3),
                "ci30": [round((fit.slope - half_ci) * 30, 3), round((fit.slope + half_ci) * 30, 3)],
                "r2": round(fit.rvalue ** 2, 3),
                "p": float(fit.pvalue),
            })
        out[metric] = per_period
    return out


def __build_grid(df):
    """Regular GRID_STEP grid from the readings, only on days that have real readings."""
    grid = resample_dataframe(df, GRID_STEP, GRID_STEP, True)
    return include_week_and_year(drop_days_without_readings(grid, df))


def build_report(eyes, periods, threshold, output_path, filename="iop_report.html"):
    """
    eyes: {'OD': dict(df=raw readings with Week-Year, annotations=[...]), 'OS': {...}}
    periods: {"OD": [(start, end, label, ...), ...], "OS": [...]}  (fields after the label are ignored)
    """
    step = int(pd.Timedelta(GRID_STEP).total_seconds() // 60)
    for e in eyes.values():
        e["grid"] = __build_grid(e["df"])
    payload = {
        "threshold": threshold,
        "slot": step,
        "eyes": {
            name: {
                "weekly": dict(__weekly_payload(e["df"], e["annotations"]), grid=__grid_payload(e["grid"], step)),
                "periods": [{"start": s, "end": en, "label": c} for s, en, c, *_ in periods[name]],
                "periodData": {
                    "raw": __period_payload(e["df"], periods[name]),
                    "resampled": __period_payload(e["grid"], periods[name]),
                },
                "regression": __regression_payload(e["df"], periods[name]),
            }
            for name, e in eyes.items()
        },
    }
    with open(TEMPLATE_PATH, encoding="utf-8") as f:
        html = f.read()
    # Data first: the plotly bundle is large and must not be scanned for placeholders.
    html = html.replace("__DATA__", json.dumps(payload, separators=(",", ":")))
    html = html.replace("__PLOTLY__", get_plotlyjs())
    path = os.path.join(output_path, filename)
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    logger.info("HTML report written to %s", path)
    return path
