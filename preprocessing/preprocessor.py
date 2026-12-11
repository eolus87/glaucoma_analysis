# Third party libraries
import pandas as pd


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
        print(f"{label}: removed {before - len(df)} readings outside [{min_iop}, {max_iop}] mmHg")
    return df


def exclude_dates(df, dates, label=""):
    """Drop every reading taken on one of `dates` (YYMMDD strings)."""
    excluded = [pd.to_datetime(d, format='%y%m%d').date() for d in dates]
    kept = df[~df['Date / Time'].dt.date.isin(excluded)]
    if len(kept) != len(df):
        print(f"{label}: removed {len(df) - len(kept)} readings from excluded dates {list(dates)}")
    return kept


def clean_measurements(df_od, df_os, iop_limits, dates_to_exclude):
    """Apply the cleaning shared by every output: plausibility limits per eye, then excluded days.

    `iop_limits` is {'od': {'min', 'max'}, 'os': {...}} (None = no limit), as built by
    config.load_config. Returns the cleaned (df_od, df_os).
    """
    cleaned = []
    for label, df in (("OD", df_od), ("OS", df_os)):
        limits = iop_limits[label.lower()]
        df = filter_iop(df, limits["min"], limits["max"], label=label)
        cleaned.append(exclude_dates(df, dates_to_exclude, label=label))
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


def calculate_weekly_stats(df_eye):
    """
    Calculate weekly statistics for a single eye dataframe.
    
    Parameters:
    - df_eye: DataFrame with 'Date / Time', 'Week', 'Year', and 'IOP' column
    
    Returns:
    - Dictionary with week-year as keys and statistics as values
    """
    weekly_stats = {}
    for year in df_eye['Year'].unique():
        for week in df_eye['Week'].unique():
            week_year = f"{str(year)[2:]}-W{str(week).zfill(2)}"
            eye_stats = df_eye[(df_eye['Week'] == week) & (df_eye['Year'] == year)]['IOP'].agg(['mean', 'std', 'median']).round(1)
            if not eye_stats.isna().any():
                weekly_stats[week_year] = eye_stats
    return weekly_stats


def filter_last_n_months(df_eye, n_months=2):
    """
    Filter dataframe to include only the last n months of data.
    
    Parameters:
    - df_eye: DataFrame with 'Date / Time' column
    - n_months: Number of months to include (default: 2)
    
    Returns:
    - Filtered DataFrame with only the last n months
    """
    # Ensure Date / Time is datetime
    df_eye = df_eye.copy()
    df_eye['Date / Time'] = pd.to_datetime(df_eye['Date / Time'])
    
    # Get the last date and calculate cutoff date
    last_date = df_eye['Date / Time'].max()
    cutoff_date = last_date - pd.DateOffset(months=n_months)
    
    # Filter to last n months
    df_filtered = df_eye[df_eye['Date / Time'] >= cutoff_date].copy()
    
    return df_filtered