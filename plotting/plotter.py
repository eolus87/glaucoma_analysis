# Standard libraries
import os
from datetime import datetime

# Third party libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns

IMAGE_DPI = 300
IOP_THRESHOLD = 21
LAYING_DOWN_ANGLE = -30


def plot_iop_distribution(df_eye, eye_name, n_months=6, output_path='.'):
    """
    Create IOP distribution plots for a specific eye.
    
    Parameters:
    - df_eye: DataFrame with 'Date / Time' and 'IOP' columns
    - eye_name: String name of the eye (e.g., 'OD', 'OS', 'Right Eye', 'Left Eye')
    - n_months: Number of months before last date to include in recent plot
    - output_path: Directory path where the plot will be saved
    
    Returns:
    - matplotlib figure with two subplots
    """

    # Ensure Date / Time is datetime
    df_eye = df_eye.copy()
    df_eye['Date / Time'] = pd.to_datetime(df_eye['Date / Time'])
    # Get data periods
    last_date = df_eye['Date / Time'].max()
    cutoff_date = last_date - pd.DateOffset(months=n_months)
    
    # Data from beginning until n_months before the end
    df_early = df_eye[df_eye['Date / Time'] < cutoff_date]
    # Data from last n_months
    df_recent = df_eye[df_eye['Date / Time'] >= cutoff_date]
    
    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Early period distribution (beginning until n_months before end)
    ax1.hist(df_early['IOP'].dropna(), bins=20, alpha=0.7, color='blue', edgecolor='black')
    ax1.set_xlabel('IOP (mmHg)')
    ax1.set_ylabel('Frequency')
    ax1.set_title(f'IOP Distribution - {eye_name}\n(Beginning until {n_months} months before end)')
    ax1.grid(True, alpha=0.3)
    # Add statistics text
    mean_val = df_early['IOP'].mean()
    std_val = df_early['IOP'].std()
    median_val = df_early['IOP'].median()
    p95_val = df_early['IOP'].quantile(0.95)
    iqr_val = df_early['IOP'].quantile(0.75) - df_early['IOP'].quantile(0.25)
    ax1.text(0.7, 0.8, f'Mean: {mean_val:.1f}\nStd: {std_val:.1f}\nMedian: {median_val:.1f}\n'
                       f'P95: {p95_val:.1f}\nIQR: {iqr_val:.1f}',
             transform=ax1.transAxes, bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    
    # Recent n months distribution
    ax2.hist(df_recent['IOP'].dropna(), bins=20, alpha=0.7, color='red', edgecolor='black')
    ax2.set_xlabel('IOP (mmHg)')
    ax2.set_ylabel('Frequency')
    ax2.set_title(f'IOP Distribution - {eye_name}\n(Last {n_months} Months)')
    ax2.grid(True, alpha=0.3)
    # Add statistics text for recent data
    mean_recent = df_recent['IOP'].mean()
    std_recent = df_recent['IOP'].std()
    median_recent = df_recent['IOP'].median()
    p95_recent = df_recent['IOP'].quantile(0.95)
    iqr_recent = df_recent['IOP'].quantile(0.75) - df_recent['IOP'].quantile(0.25)
    ax2.text(0.7, 0.8, f'Mean: {mean_recent:.1f}\nStd: {std_recent:.1f}\nMedian: {median_recent:.1f}\n'
                       f'P95: {p95_recent:.1f}\nIQR: {iqr_recent:.1f}',
             transform=ax2.transAxes, bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    # Add reference line at IOP_THRESHOLD mmHg (glaucoma threshold)
    ax1.axvline(x=IOP_THRESHOLD, color='red', linestyle='--', alpha=0.7, label=f'{IOP_THRESHOLD} mmHg')
    ax2.axvline(x=IOP_THRESHOLD, color='red', linestyle='--', alpha=0.7, label=f'{IOP_THRESHOLD} mmHg')
    ax1.legend()
    ax2.legend()
    fig.tight_layout()
    # Save the figure
    filename = f'iop_distribution_{eye_name.replace(" ", "_").lower()}_{n_months}months.png'
    fig.savefig(os.path.join(output_path, filename), dpi=IMAGE_DPI, bbox_inches='tight')

    return fig


def plot_iop_distribution_between_dates(df_eye, eye_name, start_date, end_date, output_path='.', comments=''):
    """
    Single-panel IOP histogram for data between two dates.

    Parameters:
    - df_eye: DataFrame with 'Date / Time' and 'IOP' columns
    - eye_name: String name of the eye (e.g., 'Right Eye (OD)', 'Left Eye (OS)')
    - start_date: Start date, inclusive ('YYYY-MM-DD' string or datetime)
    - end_date: End date, inclusive ('YYYY-MM-DD' string or datetime)
    - output_path: Directory path where the plot will be saved

    Returns:
    - matplotlib figure
    """
    df_eye = df_eye.copy()
    df_eye['Date / Time'] = pd.to_datetime(df_eye['Date / Time'])
    start_dt = pd.to_datetime(start_date)
    end_dt   = pd.to_datetime(end_date)

    df_filtered = df_eye[
        (df_eye['Date / Time'] >= start_dt) & (df_eye['Date / Time'] <= end_dt)
    ]['IOP'].dropna()

    if df_filtered.empty:
        print(f"No data for {eye_name} between {start_date} and {end_date}")
        return None

    fig, ax = plt.subplots(figsize=(6, 9))

    bins = np.arange(7.5, 28.5 + 1, 1)  # one bar per integer, 8–28
    ax.hist(df_filtered, bins=bins, alpha=0.70, color='steelblue',
            edgecolor='white', density=False, orientation='horizontal')

    ax.axhline(IOP_THRESHOLD, color='crimson', linestyle='--', linewidth=1.5,
               alpha=0.8, label=f'{IOP_THRESHOLD} mmHg threshold')

    mean_val   = df_filtered.mean()
    std_val    = df_filtered.std()
    median_val = df_filtered.median()
    p95_val    = df_filtered.quantile(0.95)
    iqr_val    = df_filtered.quantile(0.75) - df_filtered.quantile(0.25)
    n          = len(df_filtered)
    pct_gt18   = (df_filtered > 18).mean() * 100
    pct_gt21   = (df_filtered > 21).mean() * 100

    stats_text = (f'n = {n}\n'
                  f'Mean   = {mean_val:.1f} mmHg\n'
                  f'Median = {median_val:.1f} mmHg\n'
                  f'Std    = {std_val:.1f} mmHg\n'
                  f'P95    = {p95_val:.1f} mmHg\n'
                  f'IQR    = {iqr_val:.1f} mmHg\n'
                  f'>18    = {pct_gt18:.1f} %\n'
                  f'>21    = {pct_gt21:.1f} %')
    ax.text(0.97, 0.97, stats_text, transform=ax.transAxes,
            fontsize=9, verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='white', alpha=0.85))

    ax.set_ylabel('IOP (mmHg)', fontsize=11)
    ax.set_xlabel('Count', fontsize=11)
    ax.set_ylim(8, 28)
    ax.set_yticks(np.arange(8, 29, 2))
    ax.yaxis.set_label_position('right')
    ax.yaxis.tick_right()
    ax.invert_xaxis()
    title = (f'IOP Distribution — {eye_name}\n'
             f'{start_dt.strftime("%d %b %Y")}  to  {end_dt.strftime("%d %b %Y")}')
    if comments.strip():
        title += f'\n{comments.strip()}'
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, color='#E0E0E0', linewidth=0.8, linestyle='-')
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
    plt.tight_layout()

    comment_suffix = f'_{comments.strip().replace(" ", "_")}' if comments.strip() else ''
    filename = (f'iop_distribution_{eye_name.replace(" ", "_").lower()}_'
                f'{start_dt.strftime("%Y%m%d")}_to_{end_dt.strftime("%Y%m%d")}{comment_suffix}.png')
    fig.savefig(os.path.join(output_path, filename), dpi=IMAGE_DPI, bbox_inches='tight')
    plt.close(fig)
    return fig


def plot_weekly_heatmap_separate_eyes(df_eye, eye_name, weekly_stats_eye, ylabel, y_pos, annotations, output_path='.', year=None):
    """
    Create weekly heatmap for a single eye dataframe.

    Parameters:
    - df_eye: DataFrame with 'IOP', 'Week-Year' columns
    - eye_name: String name of the eye (e.g., 'OD', 'OS', 'Right Eye', 'Left Eye')
    - weekly_stats_eye: Dictionary with weekly statistics for this eye
    - ylabel: Y-axis label
    - y_pos: Y position for statistics text
    - annotations: List of annotation tuples (date_str, text)
    - output_path: Directory path where the plot will be saved
    - year: Optional 4-digit integer (e.g. 2025) to restrict the plot to a single year
    """
    df_eye = df_eye.copy()
    if year is not None:
        year_str = str(year)[2:]
        df_eye = df_eye[df_eye['Week-Year'].str.startswith(f'{year_str}-')]
        weekly_stats_eye = {k: v for k, v in weekly_stats_eye.items() if k.startswith(f'{year_str}-')}
        if df_eye.empty:
            print(f"No data found for year {year} in {eye_name}")
            return

    plt.figure(figsize=(25, 5))
    eye_pivot = pd.crosstab(df_eye['IOP'], df_eye['Week-Year'], normalize='columns')
    sns.heatmap(eye_pivot, cmap='Greys', cbar_kws={'label': 'Frequency'})
    plt.gca().invert_yaxis()
    plt.ylabel(ylabel)
    plt.xlabel('')  # Remove x-label for top plot
    
    # Modify x-axis labels to use shorter format and center them
    x_labels = [label.replace('20', '', 1) for label in eye_pivot.columns]
    plt.xticks(np.arange(len(x_labels)) + 0.5, x_labels, fontsize=6, rotation=0, ha='center')
    
    # Add horizontal black line at IOP_THRESHOLDmmHg
    if IOP_THRESHOLD in eye_pivot.index:
        y_pos_IOP_THRESHOLD = eye_pivot.index.get_loc(IOP_THRESHOLD) + 0.5
        plt.axhline(y=y_pos_IOP_THRESHOLD, color='black', linewidth=0.5, alpha=1.0)
    
    for ind, week in enumerate(sorted(weekly_stats_eye.keys())):
        stats = weekly_stats_eye[week]
        try:
            plt.text(ind+0.5, y_pos, 
                    f'\n\nμ: {float(stats["mean"]):.1f}\nM: {float(stats["median"]):.1f}\nσ: {float(stats["std"]):.1f}', 
                    ha='center', va='top', fontsize=6)
        except Exception as e:
            print(f"Error for week {week}: {e}")
            
    # Draw vertical lines and add text annotations
    for date_str, text in annotations:
        # Convert date string to a datetime object
        date = pd.to_datetime(date_str, format='%y%m%d')
        iso_year, iso_week, _ = date.isocalendar()  # Get the ISO year, week number, and day

        week_year = f"{str(iso_year)[2:]}-W{str(iso_week).zfill(2)}"  # Format as 'YY-WW' to match new format
        
        if week_year in eye_pivot.columns:  # Check if the week exists in the columns
            week_index = eye_pivot.columns.get_loc(week_year)  # Get the index
            day_of_week = date.dayofweek  # Get the day of the week (0=Monday, 6=Sunday)
            position = week_index + (day_of_week / 7)  # Calculate the position within the week
            
            plt.axvline(x=position, color='red', linestyle='--', alpha=0.2)  # Draw vertical line
            max_y_value = eye_pivot.max().max()
            y_pos = max_y_value + 10
            # Add vertical text annotation with background fill
            plt.text(position, y_pos, text, color='red', ha='center', va='bottom', rotation=90,
                     bbox=dict(facecolor='white', alpha=0.5, edgecolor='none'))  # Add background fill
        else:
            print(f"Warning: {week_year} not found in {eye_name} pivot columns.")
    
    # Add title and save the figure
    year_suffix = f' - {year}' if year is not None else ''
    plt.title(f"IOP pressure (mmHg) {eye_name}{year_suffix}")
    plt.tight_layout()

    # Create filename based on eye name
    eye_short = 'OD' if 'OD' in eye_name or 'Right' in eye_name else 'OS'
    year_tag = f'_{year}' if year is not None else ''
    filename = f'weekly_heatmap_{eye_short}{year_tag}.png'
    plt.savefig(os.path.join(output_path, filename), format='png', dpi=IMAGE_DPI)
    plt.close()


def plot_daily_heatmaps_between_dates(df_eye, eye_str, start_date, end_date, annotations=None, weeks=4, save_prefix="", group_by_time="20min", data_resampling_bool=True, data_resampling_rate="20min", output_path='.'):
    """
    Create multiple daily heatmaps between two specific dates, splitting into chunks of specified weeks.
    Each chunk will generate a separate plot file.
    
    Parameters:
    - df_eye: DataFrame with 'Date / Time' and 'IOP' columns
    - eye_str: String name of the eye (e.g., 'Right eye', 'Left eye')
    - start_date: Start date for the analysis (string in 'YYYY-MM-DD' format or datetime)
    - end_date: End date for the analysis (string in 'YYYY-MM-DD' format or datetime)
    - annotations: List of annotation tuples (date_str, text) - optional
    - weeks: Number of weeks per heatmap chunk (default: 4)
    - save_prefix: Prefix for the saved filename
    - group_by_time: Time grouping parameter for filename
    - data_resampling_bool: Resampling boolean for filename
    - data_resampling_rate: Resampling rate for filename
    - output_path: Directory path where the plot will be saved
    
    Returns:
    - Number of plots created
    """
    # Ensure Date / Time is datetime and set as index
    df_eye = df_eye.copy()
    df_eye['Date / Time'] = pd.to_datetime(df_eye['Date / Time'])
    df_eye.set_index('Date / Time', inplace=True)
    
    # Convert start_date and end_date to datetime if they are strings
    if isinstance(start_date, str):
        start_date = pd.to_datetime(start_date)
    if isinstance(end_date, str):
        end_date = pd.to_datetime(end_date)
    
    # Ensure dates are timezone-naive for comparison
    start_date = start_date.tz_localize(None) if start_date.tz else start_date
    end_date = end_date.tz_localize(None) if end_date.tz else end_date
    
    # Filter data to the specified date range
    df_filtered = df_eye[(df_eye.index >= start_date) & (df_eye.index <= end_date)]
    
    if len(df_filtered) == 0:
        print(f"No data found between {start_date.date()} and {end_date.date()} for {eye_str}")
        return 0
    
    # Calculate total time span and expected number of chunks
    total_days = (end_date - start_date).days
    expected_chunks = max(1, (total_days + (weeks * 7) - 1) // (weeks * 7))
    
    print(f"Creating daily heatmaps for {eye_str} between {start_date.date()} and {end_date.date()}")
    print(f"Total data points: {len(df_filtered)}")
    print(f"Time span: {total_days} days, splitting into ~{expected_chunks} chunks of {weeks} weeks each")
    
    # Create chunks of the specified number of weeks
    current_start = start_date
    chunk_number = 1
    plots_created = 0
    
    while current_start < end_date:
        current_end = min(current_start + pd.DateOffset(weeks=weeks), end_date)
        
        # Check if there's data in this chunk
        chunk_data = df_filtered[(df_filtered.index >= current_start) & (df_filtered.index <= current_end)]
        
        if len(chunk_data) > 0:
            print(f"Creating plot {chunk_number}: {current_start.date()} to {current_end.date()} ({len(chunk_data)} data points)")
            
            # Create filename with chunk information
            chunk_save_prefix = f"{save_prefix}_chunk_{chunk_number:02d}" if save_prefix else f"chunk_{chunk_number:02d}"
            
            # Create the heatmap for this chunk
            __create_single_daily_heatmap(df_eye, eye_str, current_start, current_end, annotations, 
                                       chunk_save_prefix, group_by_time, data_resampling_bool, data_resampling_rate, output_path)
            
            plots_created += 1
            chunk_number += 1
        else:
            print(f"No data in chunk: {current_start.date()} to {current_end.date()}")
        
        current_start = current_end
    
    print(f"✅ Completed creating {plots_created} daily heatmap plots for {eye_str}")
    return plots_created

def __create_single_daily_heatmap(df_eye, eye_str, start_date, end_date, annotations, save_prefix, group_by_time, data_resampling_bool, data_resampling_rate, output_path='.'):
    """
    Helper function to create a single daily heatmap.
    """
    # Filter data for the specified period
    df_recent_period = df_eye[start_date:end_date].copy().reset_index()
    
    # Create day-date column
    df_recent_period['Day-Date'] = df_recent_period['Date / Time'].dt.strftime('%m-%d')
    
    # Create pivot table for daily data
    daily_pivot = pd.crosstab(df_recent_period['IOP'], df_recent_period['Day-Date'], normalize='columns')
    
    # Ensure y-axis shows appropriate range based on eye type
    if 'OD' in eye_str or 'Right' in eye_str:
        valid_y = list(range(5, 15))  # Right eye typically lower IOP
    else:
        valid_y = list(range(9, 30))  # Left eye typically higher IOP
    daily_pivot = daily_pivot.reindex(valid_y, fill_value=0)
    
    # Create the heatmap
    plt.figure(figsize=(20, 5))
    sns.heatmap(daily_pivot, cmap='Greys', cbar_kws={'label': 'Frequency'})
    plt.gca().invert_yaxis()
    plt.ylabel(f'IOP (mmHg) {eye_str}')
    plt.xlabel('')
    
    # Modify x-axis labels to use shorter format and center them (matching weekly heatmap style)
    x_labels = daily_pivot.columns
    plt.xticks(np.arange(len(x_labels)) + 0.5, x_labels, fontsize=6, rotation=0, ha='center')
    
    # Add horizontal black line at IOP_THRESHOLD (matching weekly heatmap style)
    if IOP_THRESHOLD in daily_pivot.index:
        y_pos_IOP_THRESHOLD = daily_pivot.index.get_loc(IOP_THRESHOLD) + 0.5
        plt.axhline(y=y_pos_IOP_THRESHOLD, color='black', linewidth=0.5, alpha=1.0)
    
    # Calculate daily statistics
    daily_stats = {}
    for day in df_recent_period['Day-Date'].unique():
        stats = df_recent_period[df_recent_period['Day-Date'] == day]['IOP'].agg(['mean', 'std', 'median']).round(1)
        if not stats.isna().any():
            daily_stats[day] = stats
    
    # Add statistics text (matching weekly heatmap style)
    for ind, day in enumerate(sorted(daily_stats.keys())):
        stats = daily_stats[day]
        try:
            plt.text(ind+0.5, -0.5, 
                    f'\n\nμ: {float(stats["mean"]):.1f}\nM: {float(stats["median"]):.1f}\nσ: {float(stats["std"]):.1f}', 
                    ha='center', va='top', fontsize=6)
        except Exception as e:
            print(f"Error for day {day}: {e}")
    
    # Process annotations that fall within the current window
    if annotations:
        for date_str, text in annotations:
            date = pd.to_datetime(date_str, format='%y%m%d')
            if start_date <= pd.Timestamp(date) <= end_date:
                day_date = date.strftime('%m-%d')
                if day_date in daily_pivot.columns:
                    day_index = daily_pivot.columns.get_loc(day_date)
                    plt.axvline(x=day_index + 0.5, color='red', linestyle='--', alpha=0.2)
                    max_y_value = daily_pivot.max().max()
                    y_position = max_y_value + 5
                    plt.text(day_index + 0.5, y_position, text, color='red', ha='center', va='bottom', rotation=90,
                             bbox=dict(facecolor='white', alpha=0.5, edgecolor='none'))
    
    # Add title and save
    plt.title(f"Daily IOP distribution (mmHg) {eye_str} - {start_date.date()} to {end_date.date()}")
    plt.tight_layout()
    
    # Create filename with dates to avoid conflicts
    date_str = f"{start_date.strftime('%Y%m%d')}_to_{end_date.strftime('%Y%m%d')}"
    filename = f'daily_heatmap_{eye_str.replace(" ", "_").lower()}_{date_str}_{group_by_time}_resampled_{data_resampling_bool}_{data_resampling_rate}'
    if save_prefix:
        filename = f"{save_prefix}_{filename}"
    plt.savefig(os.path.join(output_path, f'{filename}.png'), format='png', dpi=IMAGE_DPI)
    plt.close()


def plot_daily_line_plots_stacked(df_od, df_os, annotations_right=None, annotations_left=None, group_by_time="20min", data_resampling_bool=True, data_resampling_rate="20min", save_prefix="", output_path='.', start_date=None, end_date=None):
    """
    Create line plots for both eyes with daily statistics (median, max, min) over the entire time period.
    Right eye on top, left eye on bottom, with YYMMDD format labels and IOP threshold reference line.
    
    Parameters:
    - df_od: DataFrame for right eye (OD) with 'Date / Time' and 'IOP' columns
    - df_os: DataFrame for left eye (OS) with 'Date / Time' and 'IOP' columns
    - annotations_right: List of annotation tuples for right eye (date_str, text)
    - annotations_left: List of annotation tuples for left eye (date_str, text)
    - group_by_time: Time grouping parameter for filename
    - data_resampling_bool: Resampling boolean for filename
    - data_resampling_rate: Resampling rate for filename
    - save_prefix: Prefix for the saved filename
    - output_path: Directory path where the plot will be saved
    """
    # Prepare both dataframes
    df_od = df_od.copy()
    df_os = df_os.copy()
    
    # Ensure Date / Time is datetime and set as index
    df_od['Date / Time'] = pd.to_datetime(df_od['Date / Time'])
    df_os['Date / Time'] = pd.to_datetime(df_os['Date / Time'])
    df_od.set_index('Date / Time', inplace=True)
    df_os.set_index('Date / Time', inplace=True)
    
    # Create combined dataframe for analysis
    df_combined = pd.merge(df_od, df_os, left_index=True, right_index=True, how='outer', suffixes=(' (OD)', ' (OS)'))
    df_combined['Date'] = df_combined.index.date
    
    # Group by date and calculate daily statistics
    daily_stats_od = df_combined.groupby('Date')['IOP (OD)'].agg(['median', 'max', 'min']).dropna()
    daily_stats_os = df_combined.groupby('Date')['IOP (OS)'].agg(['median', 'max', 'min']).dropna()
    
    # Find the common date range between both eyes
    common_dates = daily_stats_od.index.intersection(daily_stats_os.index)

    # Optional date filtering
    if start_date is not None:
        sd = pd.to_datetime(start_date).date()
        common_dates = common_dates[common_dates >= sd]
    if end_date is not None:
        ed = pd.to_datetime(end_date).date()
        common_dates = common_dates[common_dates <= ed]

    daily_stats_od = daily_stats_od.loc[common_dates]
    daily_stats_os = daily_stats_os.loc[common_dates]

    if len(common_dates) == 0:
        print("No common dates found between both eyes")
        return
    
    # Convert dates to YYMMDD format for x-axis labels
    date_labels = [date.strftime('%y%m%d') for date in common_dates]
    x_positions = range(len(date_labels))
    
    # Create figure with two subplots stacked vertically
    fig, axes = plt.subplots(2, 1, figsize=(25, 12), sharex=True)
    
    # Plot Right Eye (OD) - Top subplot
    ax1 = axes[0]
    ax1.plot(x_positions, daily_stats_od['median'], 'k-', linewidth=2, label='Median', alpha=0.8)
    ax1.plot(x_positions, daily_stats_od['max'], 'r--', linewidth=1.5, label='Max', alpha=0.7)
    ax1.plot(x_positions, daily_stats_od['min'], 'g--', linewidth=1.5, label='Min', alpha=0.7)
    
    # Add horizontal line at IOP_THRESHOLD for right eye
    ax1.axhline(y=IOP_THRESHOLD, color='red', linestyle='--', alpha=0.7, label=f'{IOP_THRESHOLD} mmHg')
       
    ax1.set_ylabel('IOP [mmHg] Right Eye (OD)', fontsize=12)
    ax1.set_title('Daily IOP Statistics - Right Eye (OD)', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim([5, 12.5])  # Adjusted y-axis range for right eye
    ax1.set_yticks(np.arange(5, 13, 2))  # Y-ticks every 2 mmHg
    
    # Plot Left Eye (OS) - Bottom subplot
    ax2 = axes[1]
    ax2.plot(x_positions, daily_stats_os['median'], 'k-', linewidth=2, label='Median', alpha=0.8)
    ax2.plot(x_positions, daily_stats_os['max'], 'r--', linewidth=1.5, label='Max', alpha=0.7)
    ax2.plot(x_positions, daily_stats_os['min'], 'g--', linewidth=1.5, label='Min', alpha=0.7)
    
    # Add horizontal line at IOP_THRESHOLD for left eye
    ax2.axhline(y=IOP_THRESHOLD, color='red', linestyle='--', alpha=0.7, label=f'{IOP_THRESHOLD} mmHg')
    
    ax2.set_ylabel('IOP [mmHg] Left Eye (OS)', fontsize=12)
    ax2.set_title('Daily IOP Statistics - Left Eye (OS)', fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim([5, 29])  # Same y-axis range as existing plots
    ax2.set_yticks(np.arange(5, 30, 2))  # Y-ticks every 2 mmHg
    
    # Set x-axis labels for both subplots (only bottom one will show them due to sharex=True)
    ax2.set_xlabel('Date', fontsize=12)
    
    # Set x-axis ticks and labels in YYMMDD format, rotated vertically
    ax2.set_xticks(x_positions)
    ax2.set_xticklabels(date_labels, rotation=90, ha='center', fontsize=8)
    
    # Add vertical lines for annotation dates
    if annotations_right:
        for date_str, text in annotations_right:
            try:
                date = pd.to_datetime(date_str, format='%y%m%d').date()
                if date in daily_stats_od.index:
                    x_pos = daily_stats_od.index.get_loc(date)
                    ax1.axvline(x=x_pos, color='red', linestyle='--', alpha=0.3)
                    ax1.text(x_pos, 7, text, color='red', ha='center', va='bottom', rotation=90, fontsize=8,
                             bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'))
            except:
                pass
    
    if annotations_left:
        for date_str, text in annotations_left:
            try:
                date = pd.to_datetime(date_str, format='%y%m%d').date()
                if date in daily_stats_os.index:
                    x_pos = daily_stats_os.index.get_loc(date)
                    ax2.axvline(x=x_pos, color='red', linestyle='--', alpha=0.3)
                    ax2.text(x_pos, 12, text, color='red', ha='center', va='bottom', rotation=90, fontsize=8,
                             bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'))
            except:
                pass
    
    # Add main title (suptitle) with resampling information
    fig.suptitle(f'Daily IOP Statistics - Both Eyes (resampled: {data_resampling_bool})', 
                 fontsize=16, fontweight='bold', y=0.98)
    
    # Adjust layout and save
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])  # Adjust for suptitle

    # Create filename
    date_suffix = ''
    if start_date is not None or end_date is not None:
        sd_str = pd.to_datetime(start_date).strftime('%Y%m%d') if start_date is not None else 'start'
        ed_str = pd.to_datetime(end_date).strftime('%Y%m%d') if end_date is not None else 'end'
        date_suffix = f'_{sd_str}_to_{ed_str}'
    filename = f'daily_line_plots_stacked_{group_by_time}_resampled_{data_resampling_bool}_{data_resampling_rate}{date_suffix}'
    if save_prefix:
        filename = f"{save_prefix}_{filename}"
    fig.savefig(os.path.join(output_path, f'{filename}.png'), format='png', dpi=IMAGE_DPI, bbox_inches='tight')
    plt.close(fig)


def plot_box_plot(df_eye, eye_str, hours_group=2, weeks=4, save_prefix="", output_path='.'):
    """
    Create a box plot for IOP data grouped by time periods.
    
    Parameters:
    - df_eye: DataFrame with 'Date / Time' and 'IOP' columns
    - eye_str: String name of the eye (e.g., 'Right eye', 'Left eye')
    - hours_group: Number of hours to group together (default: 2)
    - weeks: Number of weeks to include from the end (default: 4)
    - save_prefix: Prefix for the saved filename
    - output_path: Directory path where the plot will be saved
    """
    # Ensure Date / Time is datetime and set as index
    df_eye = df_eye.copy()
    df_eye['Date / Time'] = pd.to_datetime(df_eye['Date / Time'])
    df_eye.set_index('Date / Time', inplace=True)
    
    # Filter for last n weeks
    end_date = df_eye.index.max()
    start_date = end_date - pd.DateOffset(weeks=weeks)
    df_filtered = df_eye[start_date:end_date].copy()
    
    # Extract hour from datetime index
    df_filtered['Hour'] = df_filtered.index.hour
    
    # Create hour groups function
    def get_hour_group(hour, group_size):
        return f"{hour // group_size * group_size:02d}:00 - {hour // group_size * group_size + group_size:02d}:00"
    
    # Apply hour grouping
    group_column = f'{hours_group}-Hour Group'
    df_filtered[group_column] = df_filtered['Hour'].apply(lambda x: get_hour_group(x, hours_group))
    
    # Create ordered categories for proper sorting
    hour_groups_order = [f"{i:02d}:00 - {i + hours_group:02d}:00" for i in range(0, 24, hours_group)]
    df_filtered[group_column] = pd.Categorical(df_filtered[group_column], categories=hour_groups_order, ordered=True)
    
    # Create the box plot
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.boxplot(x=group_column, y='IOP', data=df_filtered, ax=ax)
    # Add horizontal line at IOP_THRESHOLD
    ax.axhline(y=IOP_THRESHOLD, color='red', linestyle='--', alpha=0.7, label=f'{IOP_THRESHOLD} mmHg')
    ax.set_title(f'Box Plot of IOP {eye_str}')
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45)
    ax.set_ylabel('IOP (mmHg)')
    ax.set_xlabel(" ")
    ax.set_ylim([5, 28])
    fig.tight_layout()

    # Create filename
    filename = f"Box plot {eye_str} last {weeks} weeks"
    if save_prefix:
        filename = f"{save_prefix}_{filename}"
    fig.savefig(os.path.join(output_path, f"{filename}.png"), dpi=IMAGE_DPI)
    plt.close(fig)


def plot_box_plot_between_dates(df_eye, eye_str, start_date, end_date,
                                hours_group=2, save_prefix="", output_path='.', comments=''):
    """
    Box plot of IOP grouped by time-of-day between two specific dates.

    Parameters:
    - df_eye: DataFrame with 'Date / Time' and 'IOP' columns
    - eye_str: String name of the eye (e.g., 'Right Eye (OD)', 'Left Eye (OS)')
    - start_date: Start date, inclusive ('YYYY-MM-DD' string or datetime)
    - end_date: End date, inclusive ('YYYY-MM-DD' string or datetime)
    - hours_group: Hours per time-of-day bin (default: 2)
    - save_prefix: Prefix for the saved filename
    - output_path: Directory path where the plot will be saved
    """
    df_eye = df_eye.copy()
    df_eye['Date / Time'] = pd.to_datetime(df_eye['Date / Time'])
    start_dt = pd.to_datetime(start_date)
    end_dt   = pd.to_datetime(end_date)

    df_filtered = df_eye[
        (df_eye['Date / Time'] >= start_dt) & (df_eye['Date / Time'] <= end_dt)
    ].copy()

    if df_filtered.empty:
        print(f"No data for {eye_str} between {start_date} and {end_date}")
        return

    df_filtered['Hour'] = df_filtered['Date / Time'].dt.hour

    def get_hour_group(hour):
        base = hour // hours_group * hours_group
        return f"{base:02d}:00 - {base + hours_group:02d}:00"

    group_column = f'{hours_group}-Hour Group'
    df_filtered[group_column] = df_filtered['Hour'].apply(get_hour_group)
    hour_groups_order = [f"{i:02d}:00 - {i + hours_group:02d}:00"
                         for i in range(0, 24, hours_group)]
    df_filtered[group_column] = pd.Categorical(
        df_filtered[group_column], categories=hour_groups_order, ordered=True
    )

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.boxplot(x=group_column, y='IOP', data=df_filtered, ax=ax, color='steelblue')
    ax.axhline(IOP_THRESHOLD, color='crimson', linestyle='--', linewidth=1.5,
               alpha=0.8, label=f'{IOP_THRESHOLD} mmHg')
    title = (f'IOP by Time of Day — {eye_str}\n'
             f'{start_dt.strftime("%d %b %Y")}  to  {end_dt.strftime("%d %b %Y")}')
    if comments.strip():
        title += f'\n{comments.strip()}'
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_xlabel('')
    ax.set_ylabel('IOP (mmHg)', fontsize=11)
    ax.set_ylim(8, 28)
    ax.set_yticks(np.arange(8, 29, 2))
    ax.tick_params(axis='x', rotation=45)
    ax.legend(fontsize=9)
    ax.grid(True, axis='y', color='#E0E0E0', linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
    plt.tight_layout()

    date_range = f'{start_dt.strftime("%Y%m%d")}_to_{end_dt.strftime("%Y%m%d")}'
    comment_suffix = f'_{comments.strip().replace(" ", "_")}' if comments.strip() else ''
    filename = f'box_plot_{eye_str.replace(" ", "_").lower()}_{date_range}{comment_suffix}'
    if save_prefix:
        filename = f'{save_prefix}_{filename}'
    fig.savefig(os.path.join(output_path, f'{filename}.png'), dpi=IMAGE_DPI, bbox_inches='tight')
    plt.close(fig)


def plot_daily_stats_lines_between_dates(df_eye, eye_str, start_date, end_date,
                                          annotations=None, save_prefix="", output_path='.'):
    """
    Three stacked line panels sharing a common date x-axis:
      - Top   : daily median IOP (+ Q25–Q75 shaded band)
      - Middle: daily IQR (Q75 − Q25)
      - Bottom: daily maximum IOP

    Parameters mirror plot_daily_box_plots_between_dates.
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
        (df_eye['Date / Time'] >= start_date) & (df_eye['Date / Time'] <= end_date)
    ].copy()
    if df_f.empty:
        print(f"No data between {start_date.date()} and {end_date.date()} for {eye_str}")
        return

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
    fig.savefig(
        os.path.join(
            output_path,
            (f"{save_prefix}_" if save_prefix else "") +
            f"daily_stats_lines_{eye_str.replace(' ', '_').lower()}_"
            f"{start_date.strftime('%Y%m%d')}_to_{end_date.strftime('%Y%m%d')}.png"
        ),
        dpi=IMAGE_DPI, bbox_inches='tight',
    )
    plt.close(fig)
    print(f"Saved daily stats line plot for {eye_str}")


def plot_daily_box_plots_between_dates(df_eye, eye_str, start_date, end_date, annotations=None, save_prefix="", output_path='.'):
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
    """
    df_eye = df_eye.copy()
    df_eye['Date / Time'] = pd.to_datetime(df_eye['Date / Time'])

    if isinstance(start_date, str):
        start_date = pd.to_datetime(start_date)
    if isinstance(end_date, str):
        end_date = pd.to_datetime(end_date)

    start_date = start_date.tz_localize(None) if start_date.tz else start_date
    end_date = end_date.tz_localize(None) if end_date.tz else end_date

    df_filtered = df_eye[(df_eye['Date / Time'] >= start_date) & (df_eye['Date / Time'] <= end_date)].copy()

    if len(df_filtered) == 0:
        print(f"No data found between {start_date.date()} and {end_date.date()} for {eye_str}")
        return

    # Create date label column in YYMMDD format
    df_filtered['Day'] = df_filtered['Date / Time'].dt.strftime('%y%m%d')
    all_days = sorted(df_filtered['Day'].unique())
    df_filtered['Day'] = pd.Categorical(df_filtered['Day'], categories=all_days, ordered=True)

    fig_width = max(20, len(all_days) * 0.45)
    fig, ax = plt.subplots(figsize=(fig_width, 8))

    sns.boxplot(x='Day', y='IOP', data=df_filtered, color='steelblue', ax=ax)

    ax.axhline(y=IOP_THRESHOLD, color='red', linestyle='--', alpha=0.7, label=f'{IOP_THRESHOLD} mmHg')

    if annotations:
        for date_str, text in annotations:
            try:
                date = pd.to_datetime(date_str, format='%y%m%d')
                date = date.tz_localize(None) if date.tz else date
                if start_date <= date <= end_date:
                    day_label = date.strftime('%y%m%d')
                    if day_label in all_days:
                        x_pos = all_days.index(day_label)
                        ax.axvline(x=x_pos, color='red', linestyle='--', alpha=0.3)
                        ax.text(x_pos, ax.get_ylim()[0] + 1, text, color='red', ha='center', va='bottom',
                                rotation=90, fontsize=8,
                                bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'))
            except Exception as e:
                print(f"Warning: Could not process annotation {date_str}: {e}")

    ax.set_title(
        f'Daily IOP Box Plot - {eye_str}\n({start_date.strftime("%Y-%m-%d")} to {end_date.strftime("%Y-%m-%d")})',
        fontsize=14, fontweight='bold'
    )
    ax.set_xlabel('Date (YYMMDD)', fontsize=12)
    ax.set_ylabel('IOP (mmHg)', fontsize=12)
    ax.set_xticklabels(all_days, rotation=90, ha='center', fontsize=8)
    ax.set_ylim([5, 28])
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    date_range_str = f"{start_date.strftime('%Y%m%d')}_to_{end_date.strftime('%Y%m%d')}"
    filename = f'daily_box_plot_{eye_str.replace(" ", "_").lower()}_{date_range_str}'
    if save_prefix:
        filename = f"{save_prefix}_{filename}"
    fig.savefig(os.path.join(output_path, f'{filename}.png'), dpi=IMAGE_DPI, bbox_inches='tight')
    plt.close(fig)


def time_plot_both_eyes(df_eye_od, df_eye_os, name='time_plot_both_eyes', highlight_laying_down=False, output_path='.'):
    fig, ax = plt.subplots(figsize=(15, 8))
    ax.plot(df_eye_od['Date / Time'], df_eye_od['IOP'], label='Right eye (OD)', alpha=0.7)
    ax.plot(df_eye_os['Date / Time'], df_eye_os['IOP'], label='Left eye (OS)', alpha=0.7)

    # Highlight laying down angle points if requested
    if highlight_laying_down:
        # Check for points where Angle is below the laying down threshold
        below_threshold_od = df_eye_od['Angle'] < LAYING_DOWN_ANGLE
        below_threshold_os = df_eye_os['Angle'] < LAYING_DOWN_ANGLE

        # Scatter plot for OD points
        if below_threshold_od.any():
            ax.scatter(df_eye_od['Date / Time'][below_threshold_od],
                       df_eye_od['IOP'][below_threshold_od],
                       color='red', marker='o', s=10,
                       label=f'Angle < {LAYING_DOWN_ANGLE}° (OD)')

        # Scatter plot for OS points
        if below_threshold_os.any():
            ax.scatter(df_eye_os['Date / Time'][below_threshold_os],
                       df_eye_os['IOP'][below_threshold_os],
                       color='red', marker='o', s=10,
                       label=f'Angle < {LAYING_DOWN_ANGLE}° (OS)')

    # Add vertical dashed lines for each day
    for day in df_eye_od['Date / Time'].dt.date.unique():
        ax.axvline(pd.Timestamp(day), color='gray', linestyle='--', alpha=0.5)
    # Add horizontal line at IOP_THRESHOLD
    ax.axhline(y=IOP_THRESHOLD, color='red', linestyle='--', alpha=0.7, label=f'{IOP_THRESHOLD} mmHg')
    ax.set_title('IOP Over Time')
    ax.set_ylabel('IOP (mmHg)')
    ax.set_xlabel('Date / Time')
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(output_path, f'{name}.png'), format='png', dpi=IMAGE_DPI)
    plt.close(fig)

def plot_combined_distribution_boxplot(df_eye, eye_str, start_date, end_date,
                                        hours_group=2, output_path='.', comments=''):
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
    """
    df_eye = df_eye.copy()
    df_eye['Date / Time'] = pd.to_datetime(df_eye['Date / Time'])
    start_dt = pd.to_datetime(start_date)
    end_dt   = pd.to_datetime(end_date)

    df_filtered = df_eye[
        (df_eye['Date / Time'] >= start_dt) & (df_eye['Date / Time'] <= end_dt)
    ].copy()

    if df_filtered.empty:
        print(f"No data for {eye_str} between {start_date} and {end_date}")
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
    bins = np.arange(7.5, 28.5 + 1, 1)
    ax_hist.hist(iop_vals, bins=bins, alpha=0.70, color='steelblue',
                 edgecolor='white', density=False, orientation='horizontal')
    ax_hist.axhline(IOP_THRESHOLD, color='crimson', linestyle='--', linewidth=1.5, alpha=0.8)
    ax_hist.invert_xaxis()
    ax_hist.set_ylim(8, 28)
    ax_hist.set_yticks(np.arange(8, 29, 2))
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

    mean_val   = iop_vals.mean()
    median_val = iop_vals.median()
    std_val    = iop_vals.std()
    p95_val    = iop_vals.quantile(0.95)
    iqr_val    = iop_vals.quantile(0.75) - iop_vals.quantile(0.25)
    n          = len(iop_vals)
    pct_gt18   = (iop_vals > 18).mean() * 100
    pct_gt21   = (iop_vals > 21).mean() * 100
    stats_text = (f'n = {n}\n'
                  f'Mean   = {mean_val:.1f}\n'
                  f'Median = {median_val:.1f}\n'
                  f'Std    = {std_val:.1f}\n'
                  f'P95    = {p95_val:.1f}\n'
                  f'IQR    = {iqr_val:.1f}\n'
                  f'>18    = {pct_gt18:.1f} %\n'
                  f'>21    = {pct_gt21:.1f} %')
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
    ax_box.set_ylim(8, 28)
    ax_box.set_yticks(np.arange(8, 29, 2))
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
    fig.savefig(os.path.join(output_path, f'{filename}.png'), dpi=IMAGE_DPI, bbox_inches='tight')
    plt.close(fig)