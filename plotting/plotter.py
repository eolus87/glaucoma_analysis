# Standard libraries
import logging
import math
import os

# Third party libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns

# Custom libraries
from definitions import IOP_SECONDARY_THRESHOLD, IOP_THRESHOLD, PLOTTED_POSTURES
from preprocessing.preprocessor import align_range_to_weeks, describe

logger = logging.getLogger(__name__)

IMAGE_DPI = 300


def plot_iop_vs_time_both_eyes_raw_between_dates(df_eye_od, df_eye_os, start_date, end_date,
                                                 highlight_postures=False, output_path='.',
                                                 y_limits_od=None, y_limits_os=None):
    """
    Raw IOP readings of both eyes over time between two dates, one line per eye.

    Parameters:
    - df_eye_od / df_eye_os: DataFrames with 'Date / Time' and 'IOP' columns (and 'Posture' if highlighting)
    - start_date / end_date: range to plot ('YYYY-MM-DD' or datetime); an end date without a time covers that whole day
    - highlight_postures: mark the readings taken reclined (green dot) or lying down (purple diamond);
      the readings taken sitting, the rest, are only part of the line
    - output_path: directory where the PNG is saved
    - y_limits_od / y_limits_os: display range of each eye, {'min': float|None, 'max': float|None}.
      Both eyes share one axis, so it spans both ranges; a bound that is None in either fits the data.

    Returns the path of the saved PNG, or None when neither eye has readings in the range.
    """
    start_dt = pd.to_datetime(start_date)
    end_dt = pd.to_datetime(end_date)
    df_eye_od = __between_dates(df_eye_od, start_dt, end_dt)
    df_eye_os = __between_dates(df_eye_os, start_dt, end_dt)

    if df_eye_od.empty and df_eye_os.empty:
        logger.info("No data between %s and %s", start_dt.date(), end_dt.date())
        return None

    fig, ax = plt.subplots(figsize=(15, 8))
    ax.plot(df_eye_od['Date / Time'], df_eye_od['IOP'], label='Right eye (OD)', alpha=0.7)
    ax.plot(df_eye_os['Date / Time'], df_eye_os['IOP'], label='Left eye (OS)', alpha=0.7)

    if highlight_postures:
        for df_eye, eye_label in ((df_eye_od, 'OD'), (df_eye_os, 'OS')):
            for posture in PLOTTED_POSTURES:
                taken = df_eye['Posture'] == posture.name
                if taken.any():
                    ax.scatter(df_eye['Date / Time'][taken], df_eye['IOP'][taken], zorder=3,
                               color=posture.color, marker=posture.marker, s=posture.marker_size,
                               label=f'{posture.name} ({eye_label})')

    # A vertical dashed line for each day with readings in either eye
    days = pd.concat([df_eye_od['Date / Time'], df_eye_os['Date / Time']]).dt.date.unique()
    for day in days:
        ax.axvline(pd.Timestamp(day), color='gray', linestyle='--', alpha=0.5)
    ax.axhline(y=IOP_THRESHOLD, color='red', linestyle='--', alpha=0.7, label=f'{IOP_THRESHOLD} mmHg')
    ax.set_title(f'IOP Over Time\n({start_dt.strftime("%Y-%m-%d")} to {end_dt.strftime("%Y-%m-%d")})')
    ax.set_ylabel('IOP (mmHg)')
    ax.set_xlabel('Date / Time')
    ax.set_ylim(__y_range(pd.concat([df_eye_od['IOP'], df_eye_os['IOP']]),
                          __union_limits(y_limits_od, y_limits_os)))
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    filename = f"iop_vs_time_both_eyes_raw_{start_dt.strftime('%Y%m%d')}_to_{end_dt.strftime('%Y%m%d')}"
    path = os.path.join(output_path, f'{filename}.png')
    fig.savefig(path, format='png', dpi=IMAGE_DPI)
    plt.close(fig)
    return path


def plot_daily_stats_lines_between_dates(df_eye, eye_str, start_date, end_date,
                                          annotations=None, save_prefix="", output_path='.', y_limits=None):
    """
    Three stacked line panels sharing a common date x-axis:
      - Top   : daily median IOP (+ Q25–Q75 shaded band)
      - Middle: daily IQR (Q75 − Q25)
      - Bottom: daily maximum IOP

    Parameters mirror plot_daily_box_plots_between_dates. y_limits is the display range of the
    median and maximum panels (the IQR panel always fits its data).

    Returns the path of the saved PNG, or None when the window has no readings.
    """
    import matplotlib.transforms as mtransforms

    _C_MEDIAN = '#2E7DBF'
    _C_IQR    = '#C97A1A'
    _C_MAX    = '#B03020'
    _C_THRESH = '#C0392B'
    _C_ANN    = '#7D3C98'
    _C_GRID   = '#DEDEDE'

    df_eye = df_eye.copy()
    df_eye['Date / Time'] = pd.to_datetime(df_eye['Date / Time'])
    if isinstance(start_date, str):
        start_date = pd.to_datetime(start_date)
    if isinstance(end_date, str):
        end_date = pd.to_datetime(end_date)
    start_date = start_date.tz_localize(None) if start_date.tzinfo else start_date
    end_date   = end_date.tz_localize(None)   if end_date.tzinfo   else end_date

    df_f = df_eye[
        (df_eye['Date / Time'] >= start_date) & (df_eye['Date / Time'] <= __inclusive_end(end_date))
    ].copy()
    if df_f.empty:
        logger.info("No data between %s and %s for %s", start_date.date(), end_date.date(), eye_str)
        return None

    df_f['_day'] = df_f['Date / Time'].dt.normalize()
    daily = (
        df_f.groupby('_day')['IOP']
        .agg(
            median='median',
            q25=lambda x: float(x.quantile(0.25)),
            q75=lambda x: float(x.quantile(0.75)),
            maximum='max',
        )
        .reset_index()
    )
    daily['IQR'] = daily['q75'] - daily['q25']
    days = daily['_day']
    n_days = len(days)

    fig, axes = plt.subplots(
        3, 1, figsize=(max(14, n_days * 0.18), 10),
        sharex=True,
        gridspec_kw={'height_ratios': [2.2, 1.3, 1.8], 'hspace': 0.06},
    )
    ax_med, ax_iqr, ax_max = axes

    mk = dict(marker='o', markersize=6, markeredgewidth=1.8)

    # --- Top: Median + band ---
    ax_med.fill_between(days, daily['q25'], daily['q75'],
                        color=_C_MEDIAN, alpha=0.10)
    ax_med.plot(days, daily['median'], color=_C_MEDIAN, linewidth=2,
                markerfacecolor='white', markeredgecolor=_C_MEDIAN, **mk)
    ax_med.axhline(IOP_THRESHOLD, color=_C_THRESH, linewidth=1.0,
                   linestyle='--', alpha=0.65)
    ax_med.annotate(f'{IOP_THRESHOLD} mmHg',
                    xy=(end_date, IOP_THRESHOLD),
                    xycoords='data', xytext=(-4, 4),
                    textcoords='offset points',
                    color=_C_THRESH, fontsize=8, ha='right', va='bottom')
    # End-point label
    ax_med.annotate(f'{daily["median"].iloc[-1]:.1f}',
                    xy=(days.iloc[-1], daily['median'].iloc[-1]),
                    xytext=(5, 0), textcoords='offset points',
                    color='#444444', fontsize=8, va='center')
    ax_med.set_ylabel('Median IOP\n(mmHg)', fontsize=10, labelpad=8)
    ax_med.set_title(
        f'Daily IOP summary  —  {eye_str}\n'
        f'{start_date.strftime("%d %b %Y")}  to  {end_date.strftime("%d %b %Y")}',
        fontsize=12, fontweight='bold', pad=10,
    )

    # --- Middle: IQR ---
    ax_iqr.plot(days, daily['IQR'], color=_C_IQR, linewidth=2,
                markerfacecolor='white', markeredgecolor=_C_IQR, **mk)
    ax_iqr.annotate(f'{daily["IQR"].iloc[-1]:.1f}',
                    xy=(days.iloc[-1], daily['IQR'].iloc[-1]),
                    xytext=(5, 0), textcoords='offset points',
                    color='#444444', fontsize=8, va='center')
    ax_iqr.set_ylabel('IQR\n(mmHg)', fontsize=10, labelpad=8)

    # --- Bottom: Max ---
    ax_max.plot(days, daily['maximum'], color=_C_MAX, linewidth=2,
                markerfacecolor='white', markeredgecolor=_C_MAX, **mk)
    ax_max.axhline(IOP_THRESHOLD, color=_C_THRESH, linewidth=1.0,
                   linestyle='--', alpha=0.65)
    ax_max.annotate(f'{IOP_THRESHOLD} mmHg',
                    xy=(end_date, IOP_THRESHOLD),
                    xycoords='data', xytext=(-4, 4),
                    textcoords='offset points',
                    color=_C_THRESH, fontsize=8, ha='right', va='bottom')
    ax_max.annotate(f'{daily["maximum"].iloc[-1]:.0f}',
                    xy=(days.iloc[-1], daily['maximum'].iloc[-1]),
                    xytext=(5, 0), textcoords='offset points',
                    color='#444444', fontsize=8, va='center')
    ax_max.set_ylabel('Max IOP\n(mmHg)', fontsize=10, labelpad=8)
    ax_max.set_xlabel('Date', fontsize=10)
    ax_med.set_ylim(__y_range(pd.concat([daily['q25'], daily['median'], daily['q75']]), y_limits))
    ax_max.set_ylim(__y_range(daily['maximum'], y_limits))

    # Shared style
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(True, color=_C_GRID, linewidth=0.8, linestyle='-')
        ax.spines[['top', 'right']].set_visible(False)
        ax.spines['left'].set_color('#BBBBBB')
        ax.spines['bottom'].set_color('#BBBBBB')
        ax.tick_params(colors='#555555', labelsize=9)

    # X-axis: weekly major ticks, daily minor ticks
    ax_max.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO))
    ax_max.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
    ax_max.xaxis.set_minor_locator(mdates.DayLocator())
    plt.setp(ax_max.xaxis.get_majorticklabels(), rotation=45, ha='right', fontsize=9)

    # Annotations (vertical dotted lines on all panels; text label on top panel only)
    if annotations:
        for item in annotations:
            date_str, text = item[0], item[1]
            try:
                ann_dt = pd.to_datetime(date_str, format='%y%m%d')
                ann_dt = ann_dt.tz_localize(None) if ann_dt.tzinfo else ann_dt
                if not (start_date <= ann_dt <= end_date):
                    continue
                for ax in axes:
                    ax.axvline(ann_dt, color=_C_ANN, linewidth=1.0,
                               linestyle=':', alpha=0.7)
                # Text label blended: x = data coords, y = axes fraction
                trans = mtransforms.blended_transform_factory(
                    ax_med.transData, ax_med.transAxes
                )
                ax_med.text(ann_dt, 0.98, text,
                            transform=trans, rotation=90,
                            ha='right', va='top', fontsize=7.5, color=_C_ANN,
                            bbox=dict(facecolor='white', alpha=0.75,
                                      edgecolor='none', pad=1.5))
            except Exception:
                pass

    fig.align_ylabels(axes)
    path = os.path.join(
        output_path,
        (f"{save_prefix}_" if save_prefix else "") +
        f"daily_stats_lines_{eye_str.replace(' ', '_').lower()}_"
        f"{start_date.strftime('%Y%m%d')}_to_{end_date.strftime('%Y%m%d')}.png"
    )
    fig.savefig(path, dpi=IMAGE_DPI, bbox_inches='tight')
    plt.close(fig)
    logger.info("Saved daily stats line plot for %s", eye_str)
    return path


def plot_daily_box_plots_between_dates(df_eye, eye_str, start_date, end_date, annotations=None, save_prefix="",
                                       output_path='.', y_limits=None):
    """
    Create a box plot of IOP data grouped by day between two specific dates.

    Parameters:
    - df_eye: DataFrame with 'Date / Time' and 'IOP' columns
    - eye_str: String name of the eye (e.g., 'Right Eye (OD)', 'Left Eye (OS)')
    - start_date: Start date for the analysis (string in 'YYYY-MM-DD' format or datetime)
    - end_date: End date for the analysis (string in 'YYYY-MM-DD' format or datetime)
    - annotations: List of annotation tuples (date_str, text) in YYMMDD format - optional
    - save_prefix: Prefix for the saved filename
    - output_path: Directory path where the plot will be saved
    - y_limits: display range {'min': float|None, 'max': float|None}; readings outside it are
      not drawn, and a bound that is None fits the data

    Returns the path of the saved PNG, or None when the window has no readings.
    """
    return __box_plots_by_period(df_eye, eye_str, start_date, end_date, annotations, save_prefix, output_path,
                                 'daily', y_limits)


def plot_weekly_box_plots_between_dates(df_eye, eye_str, start_date, end_date, annotations=None, save_prefix="",
                                        output_path='.', y_limits=None):
    """
    Create a box plot of IOP data grouped by ISO week (labelled YY-Www) between two specific dates.

    The range is widened to whole weeks: it starts on the Monday of the week containing
    start_date and ends on the Sunday of the week containing end_date, or on the last day
    with data if that comes first (see align_range_to_weeks). The title and filename show
    the widened range.

    Parameters:
    - df_eye: DataFrame with 'Date / Time' and 'IOP' columns
    - eye_str: String name of the eye (e.g., 'Right Eye (OD)', 'Left Eye (OS)')
    - start_date: Start date for the analysis (string in 'YYYY-MM-DD' format or datetime)
    - end_date: End date for the analysis (string in 'YYYY-MM-DD' format or datetime)
    - annotations: List of annotation tuples (date_str, text) in YYMMDD format - optional;
      each is drawn at the week that contains its date
    - save_prefix: Prefix for the saved filename
    - output_path: Directory path where the plot will be saved
    - y_limits: display range {'min': float|None, 'max': float|None}; readings outside it are
      not drawn, and a bound that is None fits the data

    Returns the path of the saved PNG, or None when the widened range has no readings.
    """
    times = pd.to_datetime(df_eye['Date / Time'])
    last_reading = times.max() if len(times) else None
    start_date, end_date = align_range_to_weeks(start_date, end_date, last_reading)
    return __box_plots_by_period(df_eye, eye_str, start_date, end_date, annotations, save_prefix, output_path,
                                 'weekly', y_limits)


def plot_distribution_plus_tod_boxplot_between_dates(df_eye, eye_str, start_date, end_date,
                                                     hours_group=2, output_path='.', comments='', y_limits=None):
    """
    Combined figure: horizontal IOP histogram (left) + time-of-day box plot (right),
    sharing a vertical IOP axis in the middle.

    Parameters:
    - df_eye: DataFrame with 'Date / Time' and 'IOP' columns
    - eye_str: String name of the eye (e.g., 'Left Eye (OS)')
    - start_date / end_date: inclusive date range ('YYYY-MM-DD')
    - hours_group: width of each time-of-day bin in hours (default 2)
    - output_path: directory where the PNG is saved
    - comments: optional label appended to title and filename
    - y_limits: display range {'min': float|None, 'max': float|None}; readings outside it are
      not drawn, and a bound that is None fits the data

    Returns the path of the saved PNG, or None when the window has no readings.
    """
    df_eye = df_eye.copy()
    df_eye['Date / Time'] = pd.to_datetime(df_eye['Date / Time'])
    start_dt = pd.to_datetime(start_date)
    end_dt   = pd.to_datetime(end_date)

    df_filtered = df_eye[
        (df_eye['Date / Time'] >= start_dt) & (df_eye['Date / Time'] <= __inclusive_end(end_dt))
    ].copy()

    if df_filtered.empty:
        logger.info("No data for %s between %s and %s", eye_str, start_date, end_date)
        return None

    iop_vals = df_filtered['IOP'].dropna()

    fig, (ax_hist, ax_box) = plt.subplots(
        1, 2, figsize=(16, 7),
        gridspec_kw={'width_ratios': [1, 3], 'wspace': 0.0}
    )
    # ax_hist must render after ax_box so its tick labels (at the centre spine,
    # clip_on=False) are not buried under ax_box's white background patch.
    ax_box.set_zorder(1)
    ax_hist.set_zorder(2)
    ax_box.patch.set_visible(False)   # figure background (white) shows through

    # ---- Left panel: horizontal histogram, bars grow leftward ----
    # One-mmHg bins centred on whole numbers, covering all the readings; the axis shows y_range.
    y_range = __y_range(iop_vals, y_limits)
    bins = np.arange(math.floor(iop_vals.min()) - 0.5, math.ceil(iop_vals.max()) + 1.5, 1)
    ax_hist.hist(iop_vals, bins=bins, alpha=0.70, color='steelblue',
                 edgecolor='white', density=False, orientation='horizontal')
    ax_hist.axhline(IOP_THRESHOLD, color='crimson', linestyle='--', linewidth=1.5, alpha=0.8)
    ax_hist.invert_xaxis()
    ax_hist.set_ylim(y_range)
    ax_hist.yaxis.set_major_locator(plt.MultipleLocator(2))
    ax_hist.yaxis.tick_right()
    ax_hist.set_ylabel('')
    ax_hist.set_xlabel('Count', fontsize=11)
    # Place axis label horizontally above the top of the shared centre spine
    ax_hist.text(1.0, 1.01, 'IOP (mmHg)', transform=ax_hist.transAxes,
                 fontsize=11, ha='center', va='bottom', clip_on=False, zorder=10)
    ax_hist.grid(True, color='#E0E0E0', linewidth=0.8)
    ax_hist.set_axisbelow(True)
    ax_hist.spines['top'].set_visible(False)
    ax_hist.spines['left'].set_visible(False)
    # Tick labels on the right (centre of the figure); unclip so ax_box's frame
    # doesn't hide them, and add a white background so they sit above bar tops.
    ax_hist.tick_params(axis='y', labelright=True, labelleft=False)
    for lbl in ax_hist.yaxis.get_ticklabels():
        lbl.set_clip_on(False)
        lbl.set_zorder(10)
        lbl.set_bbox(dict(facecolor='white', edgecolor='none', alpha=0.85, pad=1))

    stats = describe(df_filtered, (IOP_SECONDARY_THRESHOLD, IOP_THRESHOLD))   # the same numbers the MCP summaries carry
    stats_text = (f'Samples = {stats["samples"]}\n'
                  f'Days    = {stats["days"]}\n'
                  f'Mean   = {stats["mean"]:.1f}\n'
                  f'Median = {stats["median"]:.1f}\n'
                  f'Std    = {stats["std"]:.1f}\n'
                  f'P95    = {stats["p95"]:.1f}\n'
                  f'IQR    = {stats["iqr"]:.1f}\n'
                  f'>{IOP_SECONDARY_THRESHOLD}    = {stats[f"pct_above_{IOP_SECONDARY_THRESHOLD}"]:.1f} %\n'
                  f'>{IOP_THRESHOLD}    = {stats[f"pct_above_{IOP_THRESHOLD}"]:.1f} %')
    ax_hist.text(0.03, 0.97, stats_text, transform=ax_hist.transAxes,
                 fontsize=9, va='top', ha='left',
                 bbox=dict(boxstyle='round,pad=0.4', facecolor='white', alpha=0.85))

    # ---- Right panel: box plot by time of day ----
    df_filtered['Hour'] = df_filtered['Date / Time'].dt.hour

    def get_hour_group(hour):
        base = hour // hours_group * hours_group
        return f"{base:02d}:00 - {base + hours_group:02d}:00"

    group_col = f'{hours_group}-Hour Group'
    df_filtered[group_col] = df_filtered['Hour'].apply(get_hour_group)
    hour_order = [f"{i:02d}:00 - {i + hours_group:02d}:00" for i in range(0, 24, hours_group)]
    df_filtered[group_col] = pd.Categorical(df_filtered[group_col], categories=hour_order, ordered=True)

    sns.boxplot(x=group_col, y='IOP', data=df_filtered, ax=ax_box, color='steelblue')
    ax_box.axhline(IOP_THRESHOLD, color='crimson', linestyle='--', linewidth=1.5,
                   alpha=0.8, label=f'{IOP_THRESHOLD} mmHg')
    ax_box.set_xlabel('')
    ax_box.set_ylabel('')
    ax_box.set_ylim(y_range)
    ax_box.yaxis.set_major_locator(plt.MultipleLocator(2))
    ax_box.tick_params(axis='x', rotation=45)
    ax_box.tick_params(labelleft=False)
    ax_box.legend(fontsize=9, loc='upper right')
    ax_box.grid(True, axis='y', color='#E0E0E0', linewidth=0.8)
    ax_box.set_axisbelow(True)
    ax_box.spines[['top', 'right']].set_visible(False)

    title = (f'IOP Distribution & Time-of-Day Profile — {eye_str}\n'
             f'{start_dt.strftime("%d %b %Y")}  to  {end_dt.strftime("%d %b %Y")}')
    if comments.strip():
        title += f'\n{comments.strip()}'
    fig.suptitle(title, fontsize=12, fontweight='bold')
    plt.tight_layout()

    comment_suffix = f'_{comments.strip().replace(" ", "_")}' if comments.strip() else ''
    date_range = f'{start_dt.strftime("%Y%m%d")}_to_{end_dt.strftime("%Y%m%d")}'
    filename = (f'combined_dist_box_{eye_str.replace(" ", "_").lower()}_'
                f'{date_range}{comment_suffix}')
    path = os.path.join(output_path, f'{filename}.png')
    fig.savefig(path, dpi=IMAGE_DPI, bbox_inches='tight')
    plt.close(fig)
    return path


def __inclusive_end(end_dt):
    """The last instant an end bound covers: an end at exactly midnight, which is what a plain date
    parses to, means the whole of that day; an end with a time of day is taken as given."""
    end_dt = pd.Timestamp(end_dt)
    if end_dt == end_dt.normalize():
        return end_dt + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
    return end_dt


def __between_dates(df, start_dt, end_dt):
    """Copy of df with 'Date / Time' as datetime, keeping start_dt <= time <= end of the end day
    (see __inclusive_end)."""
    df = df.copy()
    df['Date / Time'] = pd.to_datetime(df['Date / Time'])
    return df[(df['Date / Time'] >= start_dt) & (df['Date / Time'] <= __inclusive_end(end_dt))]


def __y_range(values, limits):
    """(bottom, top) of an IOP axis: each configured bound as given, otherwise fitted to the
    values (and the IOP_THRESHOLD line) with one mmHg of margin. limits is {'min', 'max'} or None."""
    limits = limits or {}
    values = pd.Series(values).dropna()
    bottom, top = limits.get('min'), limits.get('max')
    if bottom is None:
        bottom = math.floor(min(values.min(), IOP_THRESHOLD)) - 1
    if top is None:
        top = math.ceil(max(values.max(), IOP_THRESHOLD)) + 1
    return bottom, top


def __union_limits(limits_a, limits_b):
    """The range that covers both: a bound left to fit the data (None) in either stays None."""
    limits_a, limits_b = limits_a or {}, limits_b or {}
    bottoms = [limits.get('min') for limits in (limits_a, limits_b)]
    tops = [limits.get('max') for limits in (limits_a, limits_b)]
    return {'min': None if None in bottoms else min(bottoms),
            'max': None if None in tops else max(tops)}


def __day_labels(timestamps):
    return timestamps.dt.strftime('%y%m%d')


def __week_labels(timestamps):
    # ISO year, not calendar year: 2025-12-29 belongs to week 26-W01.
    iso = timestamps.dt.isocalendar()
    return (iso['year'] % 100).astype(str).str.zfill(2) + '-W' + iso['week'].astype(str).str.zfill(2)


# How each grouping labels, sizes and names its box plot.
__BOX_PLOT_PERIODS = {
    'daily': dict(label=__day_labels, title='Daily', xlabel='Date (YYMMDD)', file_prefix='daily_box_plot',
                  min_width=20, width_per_box=0.45, tick_size=8),
    'weekly': dict(label=__week_labels, title='Weekly', xlabel='ISO week (YY-Www)', file_prefix='weekly_box_plot',
                   min_width=12, width_per_box=0.4, tick_size=9),
}


def __box_plots_by_period(df_eye, eye_str, start_date, end_date, annotations, save_prefix, output_path, period,
                          y_limits):
    spec = __BOX_PLOT_PERIODS[period]
    start_date = pd.to_datetime(start_date)
    end_date = pd.to_datetime(end_date)
    start_date = start_date.tz_localize(None) if start_date.tz else start_date
    end_date = end_date.tz_localize(None) if end_date.tz else end_date

    df_filtered = __between_dates(df_eye, start_date, end_date).copy()

    if len(df_filtered) == 0:
        logger.info("No data found between %s and %s for %s", start_date.date(), end_date.date(), eye_str)
        return None

    df_filtered['Period'] = spec['label'](df_filtered['Date / Time'])
    all_periods = sorted(df_filtered['Period'].unique())
    df_filtered['Period'] = pd.Categorical(df_filtered['Period'], categories=all_periods, ordered=True)

    fig_width = max(spec['min_width'], len(all_periods) * spec['width_per_box'])
    fig, ax = plt.subplots(figsize=(fig_width, 8))

    sns.boxplot(x='Period', y='IOP', data=df_filtered, color='steelblue', ax=ax)

    ax.axhline(y=IOP_THRESHOLD, color='red', linestyle='--', alpha=0.7, label=f'{IOP_THRESHOLD} mmHg')
    ax.set_ylim(__y_range(df_filtered['IOP'], y_limits))  # before the annotations, which sit near the bottom

    if annotations:
        for date_str, text in annotations:
            try:
                date = pd.to_datetime(date_str, format='%y%m%d')
                date = date.tz_localize(None) if date.tz else date
                if start_date <= date <= end_date:
                    label = spec['label'](pd.Series([date])).iloc[0]
                    if label in all_periods:
                        x_pos = all_periods.index(label)
                        ax.axvline(x=x_pos, color='red', linestyle='--', alpha=0.3)
                        ax.text(x_pos, ax.get_ylim()[0] + 1, text, color='red', ha='center', va='bottom',
                                rotation=90, fontsize=8,
                                bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'))
            except Exception as e:
                logger.warning("Could not process annotation %s: %s", date_str, e)

    ax.set_title(
        f'{spec["title"]} IOP Box Plot - {eye_str}\n({start_date.strftime("%Y-%m-%d")} to {end_date.strftime("%Y-%m-%d")})',
        fontsize=14, fontweight='bold'
    )
    ax.set_xlabel(spec['xlabel'], fontsize=12)
    ax.set_ylabel('IOP (mmHg)', fontsize=12)
    ax.tick_params(axis='x', labelrotation=90, labelsize=spec['tick_size'])
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    date_range_str = f"{start_date.strftime('%Y%m%d')}_to_{end_date.strftime('%Y%m%d')}"
    filename = f"{spec['file_prefix']}_{eye_str.replace(' ', '_').lower()}_{date_range_str}"
    if save_prefix:
        filename = f"{save_prefix}_{filename}"
    path = os.path.join(output_path, f'{filename}.png')
    fig.savefig(path, dpi=IMAGE_DPI, bbox_inches='tight')
    plt.close(fig)
    return path
