# Standard libraries
import logging
from datetime import date

# Third party libraries
import pandas as pd

# Custom libraries
from definitions import EYES, IOP_SECONDARY_THRESHOLD, IOP_THRESHOLD

logger = logging.getLogger(__name__)


def load_measurements_from_csv(file_path):
    df = pd.read_csv(file_path, sep=';')
    df['Date / Time'] = pd.to_datetime(df['Date / Time'], errors='coerce')
    df = df.drop(columns=[
        'Device type', 
        'Device name', 
        'Patient ID', 
        'First name', 
        'Last name', 
        'National ID', 
        'Quality OD', 
        'OD Comment', 
        'Quality OS', 
        'OS Comment'
        ])
    df[['Posture', 'Angle']] = df['Position'].str.extract(r'^(.+?)\s+([+-]?\d+)')
    df['Angle'] = df['Angle'].astype(int)
    df.drop(columns=['Position'], inplace=True)
    # SPLITTING THE DATAFRAME INTO OD AND OS    
    df_od = df[df['IOP (OD)'].notna()]
    df_od.drop(columns=['IOP (OS)', 'Quality OS raw'], inplace=True)
    df_od.reset_index(drop=True, inplace=True)
    df_os = df[df['IOP (OS)'].notna()]
    df_os.drop(columns=['IOP (OD)', 'Quality OD raw'], inplace=True)
    df_os.reset_index(drop=True, inplace=True)
    # RENAMING COLUMNS WITH DIFFERENT NAMES: IOP AND QUALITY
    df_od.rename(columns={'IOP (OD)': 'IOP'}, inplace=True)
    df_os.rename(columns={'IOP (OS)': 'IOP'}, inplace=True)
    df_od.rename(columns={'Quality OD raw': 'Quality'}, inplace=True)
    df_os.rename(columns={'Quality OS raw': 'Quality'}, inplace=True)
    return df_od, df_os


def filter_iop(df, min_iop=None, max_iop=None, label=""):
    """Keep readings with min_iop <= IOP <= max_iop. A limit of None means no limit."""
    before = len(df)
    if min_iop is not None:
        df = df[df['IOP'] >= min_iop]
    if max_iop is not None:
        df = df[df['IOP'] <= max_iop]
    if before != len(df):
        logger.info("%s: removed %d readings outside [%s, %s] mmHg", label, before - len(df), min_iop, max_iop)
    return df


def exclude_dates(df, dates, label=""):
    """Drop every reading taken on one of `dates` (YYMMDD strings)."""
    excluded = [pd.to_datetime(d, format='%y%m%d').date() for d in dates]
    kept = df[~df['Date / Time'].dt.date.isin(excluded)]
    if len(kept) != len(df):
        logger.info("%s: removed %d readings from excluded dates %s", label, len(df) - len(kept), list(dates))
    return kept


def clean_measurements(df_od, df_os, iop_limits, dates_to_exclude):
    """Apply the cleaning shared by every output: plausibility limits per eye, then excluded days.

    `iop_limits` is {'od': {'min', 'max'}, 'os': {...}} (None = no limit), as built by
    config.load_config. Returns the cleaned (df_od, df_os).
    """
    cleaned = []
    for eye, df in zip(EYES, (df_od, df_os)):
        limits = iop_limits[eye.key]
        df = filter_iop(df, limits["min"], limits["max"], label=eye.short)
        cleaned.append(exclude_dates(df, dates_to_exclude, label=eye.short))
    return tuple(cleaned)


def resample_dataframe(df_sampled, group_by_time, data_resampling_rate, data_resampling_bool):
    df_sampled = df_sampled.groupby([
        df_sampled['Date / Time'].dt.floor(group_by_time)
        ])[['IOP', 'Angle', 'Quality']].mean().reset_index()
    df_sampled[['IOP', 'Angle', 'Quality']] = df_sampled[['IOP', 'Angle', 'Quality']].round(0)
    df_sampled.set_index('Date / Time', inplace=True)
    if data_resampling_bool:
        df_sampled = df_sampled.resample(data_resampling_rate).mean().interpolate(method='linear').reset_index()   
        df_sampled[['IOP']] = df_sampled[['IOP']].round(0)
        df_sampled[['Quality']] = df_sampled[['Quality']].round(0)
        df_sampled[['Angle']] = df_sampled[['Angle']].round(0)
    else:
        df_sampled.reset_index(inplace=True)
    return df_sampled


def drop_days_without_readings(df_grid, df_readings):
    """Keep only grid rows on days with at least one real reading.

    The interpolated grid would otherwise invent values for days with no data
    (including days removed with dates_to_exclude).
    """
    days_with_data = set(df_readings['Date / Time'].dt.date)
    return df_grid[df_grid['Date / Time'].dt.date.isin(days_with_data)]


def include_week_and_year(df_sampled):
    df_sampled['Week'] =  df_sampled['Date / Time'].dt.isocalendar().week
    df_sampled['Year'] =  df_sampled['Date / Time'].dt.isocalendar().year
    df_sampled['Week-Year'] = df_sampled['Date / Time'].dt.isocalendar().year.astype(str).str[2:] + '-W' + df_sampled['Date / Time'].dt.isocalendar().week.astype(str).str.zfill(2)
    return df_sampled


def align_range_to_weeks(start_date, end_date, last_reading=None):
    """
    Widen a date range to whole ISO weeks, without going past the data.

    The start moves back to the Monday (00:00) of its week. The end moves forward to the
    end of the Sunday of its week, or to the end of the day of last_reading if that comes
    first, so the last week is only as long as the data. With last_reading=None the end is
    not capped.

    Returns (start, end) as Timestamps. end is before start when the data ends before the
    week that contains start_date, so a caller can treat that as "no data".
    """
    start = pd.to_datetime(start_date).normalize()
    start = start - pd.Timedelta(days=start.weekday())
    end = pd.to_datetime(end_date).normalize()
    end = end + pd.Timedelta(days=7 - end.weekday()) - pd.Timedelta(microseconds=1)
    if last_reading is not None and not pd.isna(last_reading):
        last_day_end = pd.to_datetime(last_reading).normalize() + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
        end = min(end, last_day_end)
    return start, end


def iso_year_range(year):
    """
    First and last day of an ISO year, as Timestamps: the Monday of its week 1 and the
    Sunday of its last week (52 or 53). Whole weeks only, so no week is shared with
    the neighbouring year.
    """
    first = date.fromisocalendar(year, 1, 1)
    last_week = date(year, 12, 28).isocalendar().week  # 28 December is always in the last ISO week
    return pd.Timestamp(first), pd.Timestamp(date.fromisocalendar(year, last_week, 7))


def period_edge_windows(start_date, end_date, months=2):
    """
    Windows that compare the beginning and the end of a period.

    Returns [(name, start, end), ...]: the first `months` months and the last `months`
    months of the period. When the period is shorter than twice that, the two windows
    would overlap, so it returns the whole period once.
    """
    start = pd.to_datetime(start_date)
    end = pd.to_datetime(end_date)
    first_end = start + pd.DateOffset(months=months)
    last_start = end - pd.DateOffset(months=months)
    if last_start < first_end:
        return [("whole period", start, end)]
    return [(f"first {months} months", start, first_end), (f"last {months} months", last_start, end)]


DEFAULT_THRESHOLDS = (IOP_SECONDARY_THRESHOLD, IOP_THRESHOLD)


def describe(readings, thresholds=DEFAULT_THRESHOLDS):
    """Statistics of the IOP in `readings` (a frame with 'Date / Time' and 'IOP', and 'Quality' if present).

    Returns a dict in the order the summary tables use. Values are full precision floats; an
    empty selection gives zero counts and NaN statistics. This is what the figure legends print.
    """
    has_iop = readings["IOP"].notna()
    iop = readings.loc[has_iop, "IOP"]
    stats = {"samples": len(iop), "days": int(readings.loc[has_iop, "Date / Time"].dt.normalize().nunique())}
    q1, q3 = iop.quantile(0.25), iop.quantile(0.75)
    stats.update({
        "mean": iop.mean(), "median": iop.median(), "std": iop.std(), "min": iop.min(),
        "q1": q1, "q3": q3, "iqr": q3 - q1, "p95": iop.quantile(0.95), "max": iop.max(),
    })
    for threshold in thresholds:
        stats[f"pct_above_{threshold}"] = (iop > threshold).mean() * 100 if len(iop) else float("nan")
    stats["low_quality"] = int((readings["Quality"] > 0).sum()) if "Quality" in readings else 0
    return stats
