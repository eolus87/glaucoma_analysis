"""Tests for analysis/analysis.py: which figures the workflow draws, progress reporting, and the eye inputs."""
# Standard libraries
import copy
import logging
import os
import threading
import time

# Third party libraries
import matplotlib
import pandas as pd
import pytest
import yaml

matplotlib.use("Agg")  # headless, so the tests also run without a display

# Custom libraries
import analysis.analysis as workflow
from analysis import plot_full_history, plot_period_comparisons, plot_recent, prepare_eyes, run_all
from config import load_config
from preprocessing.preprocessor import clean_measurements
from tests.helpers import CORRUPTED_DAY, LAST_READING_DAY, PLAUSIBLE_LIMITS, VALID_CONFIG

# Three medication periods per eye, all inside the synthetic data (2025-01-01 .. 2026-06-30):
#   "Long"     3 months  -> with 1-month edges: a first-month and a last-month figure
#   "Wash"     1 month   -> a washout: no figure at all
#   "Short"    2 weeks   -> too short for two 1-month windows: one whole-period figure
PERIODS = [
    {"start": "2025-01-01", "end": "2025-04-01", "label": "Long"},
    {"start": "2025-04-01", "end": "2025-05-01", "label": "Wash", "washout": True},
    {"start": "2025-05-01", "end": "2025-05-15", "label": "Short"},
]
ANALYSIS = {"recent_months": 1, "period_edge_months": 1}

# Figures expected for the data above, counted by hand:
FULL_HISTORY = 4          # ISO years 2025 and 2026, for each of the 2 eyes
PERIOD_COMPARISONS = 6    # (first + last month of "Long" + whole "Short") for each of the 2 eyes
RECENT = 5                # IOP over time (both eyes) + daily stats lines and daily box plots per eye
FIGURES = FULL_HISTORY + PERIOD_COMPARISONS + RECENT


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    config = copy.deepcopy(VALID_CONFIG)
    config["medication_periods"] = {"od": PERIODS, "os": PERIODS}
    config["analysis"] = dict(ANALYSIS)
    path = tmp_path_factory.mktemp("config") / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return load_config(str(path))


@pytest.fixture(scope="module")
def clean_od_os(raw_measurements):
    limits = {eye: dict(PLAUSIBLE_LIMITS) for eye in ("od", "os")}
    return clean_measurements(raw_measurements[0].copy(), raw_measurements[1].copy(), limits, [CORRUPTED_DAY])


@pytest.fixture(scope="module")
def eyes(clean_od_os, cfg):
    return prepare_eyes(*clean_od_os, cfg)


@pytest.fixture(scope="module")
def run(eyes, cfg, tmp_path_factory):
    """One full run, with every progress call recorded."""
    root = tmp_path_factory.mktemp("run")
    calls = []
    written = run_all(eyes, cfg["analysis"], str(root / "graphs"), str(root / "report"),
                      on_progress=lambda *args: calls.append(args))
    return written, calls, root


# ----------------------------------------------------------------------
# run_all: the figures and the report
# ----------------------------------------------------------------------
def test_run_all_draws_the_expected_number_of_figures_per_stage(run):
    written, _, _ = run
    assert len(written["full_history"]) == FULL_HISTORY
    assert len(written["period_comparisons"]) == PERIOD_COMPARISONS
    assert len(written["recent"]) == RECENT


def test_every_returned_path_is_a_non_empty_file_in_the_requested_folder(run):
    written, _, root = run
    figures = [path for key, paths in written.items() if key != "report" for path in paths]
    assert len(figures) == FIGURES
    for path in figures:
        assert os.path.dirname(path) == str(root / "graphs")
        assert os.path.getsize(path) > 0
    assert sorted(os.listdir(root / "graphs")) == sorted(os.path.basename(path) for path in figures)  # nothing else


def test_run_all_writes_the_report(run):
    written, _, root = run
    assert written["report"] == os.path.join(str(root / "report"), "iop_report.html")
    assert os.path.getsize(written["report"]) > 0


def test_a_washout_period_gets_no_figure(run):
    written, _, _ = run
    assert not [path for path in written["period_comparisons"] if "Wash" in os.path.basename(path)]


def test_edge_windows_follow_the_period_length(run):
    written, _, _ = run
    names = [os.path.basename(path) for path in written["period_comparisons"]]
    assert sum("Long_first_1_months" in name for name in names) == 2     # one per eye
    assert sum("Long_last_1_months" in name for name in names) == 2
    assert sum("Short_whole_period" in name for name in names) == 2
    assert not [name for name in names if "Short_first" in name or "Short_last" in name]


def test_recent_figures_end_at_the_latest_reading_and_start_one_month_earlier(run):
    written, _, _ = run
    timeline = [os.path.basename(path) for path in written["recent"]
                if os.path.basename(path).startswith("iop_vs_time")]
    assert timeline == [f"iop_vs_time_both_eyes_raw_20260530_to_{LAST_READING_DAY.replace('-', '')}.png"]


def test_the_figures_are_created_in_folders_that_do_not_exist_yet(eyes, cfg, tmp_path):
    graphs, report = tmp_path / "a" / "graphs", tmp_path / "b" / "report"
    run_all(eyes, cfg["analysis"], str(graphs), str(report))
    assert graphs.is_dir() and report.is_dir()


# ----------------------------------------------------------------------
# Progress
# ----------------------------------------------------------------------
def test_progress_is_reported_once_per_figure_and_once_for_the_report(run):
    _, calls, _ = run
    assert [done for done, _, _ in calls] == list(range(1, FIGURES + 2))
    assert {total for _, total, _ in calls} == {FIGURES + 1}   # the total is known from the first call
    assert calls[-1][2] == "Interactive report"
    assert all(isinstance(message, str) and message for _, _, message in calls)


def test_progress_counts_figures_that_have_no_readings(eyes, cfg, tmp_path):
    """A window without readings draws nothing, but still advances the progress."""
    nowhere = [("2020-01-01", "2020-06-01", "Ancient", False)]
    empty_eyes = [dict(eye, periods=nowhere) for eye in eyes]
    calls = []
    written = run_all(empty_eyes, cfg["analysis"], str(tmp_path / "g"), str(tmp_path / "r"),
                      on_progress=lambda *args: calls.append(args))
    assert written["period_comparisons"] == []
    assert len(calls) == FULL_HISTORY + 2 * 2 + RECENT + 1     # 2 windows per eye are tried
    assert calls[-1][0] == calls[-1][1]


# ----------------------------------------------------------------------
# The stages on their own
# ----------------------------------------------------------------------
def test_each_stage_returns_only_the_paths_it_wrote(eyes, tmp_path):
    out = str(tmp_path)
    assert len(plot_full_history(eyes, out)) == FULL_HISTORY
    assert len(os.listdir(tmp_path)) == FULL_HISTORY
    assert len(plot_period_comparisons(eyes, 1, out)) == PERIOD_COMPARISONS
    assert len(plot_recent(eyes, 1, out)) == RECENT
    assert len(os.listdir(tmp_path)) == FULL_HISTORY + PERIOD_COMPARISONS + RECENT


def test_recent_without_any_readings_draws_nothing(eyes, tmp_path):
    no_readings = [dict(eye, df=eye["df"].iloc[0:0]) for eye in eyes]
    assert plot_recent(no_readings, 1, str(tmp_path)) == []
    assert os.listdir(tmp_path) == []


# ----------------------------------------------------------------------
# prepare_eyes
# ----------------------------------------------------------------------
def test_prepare_eyes_returns_the_right_eye_first_with_its_own_settings(clean_od_os, tmp_path):
    config = copy.deepcopy(VALID_CONFIG)
    config["medication_periods"] = {"od": [PERIODS[0]], "os": [PERIODS[2]]}
    config["display_limits"] = {"od": {"min": 4}, "os": {"max": 30}}
    config["events"] = {"od": [["250201", "Event OD"]], "os": []}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")

    od, os_ = prepare_eyes(*clean_od_os, load_config(str(path)))
    assert (od["key"], od["label"]) == ("od", "Right Eye (OD)")
    assert (os_["key"], os_["label"]) == ("os", "Left Eye (OS)")
    assert [period[2] for period in od["periods"]] == ["Long"]
    assert [period[2] for period in os_["periods"]] == ["Short"]
    assert od["limits"] == {"min": 4.0, "max": None} and os_["limits"] == {"min": None, "max": 30.0}
    assert ["250201", "Event OD"] in od["annotations"] and ["250201", "Event OD"] not in os_["annotations"]
    assert len(od["df"]) == len(clean_od_os[0]) and len(os_["df"]) == len(clean_od_os[1])  # each eye its own data


def test_prepare_eyes_adds_week_and_year_without_touching_the_input(cleaned, cfg):
    # `cleaned` is fresh for every test; the module-scoped frames were already passed to prepare_eyes.
    columns_before = [list(df.columns) for df in cleaned]
    od, _ = prepare_eyes(*cleaned, cfg)
    assert {"Week", "Year", "Week-Year"} <= set(od["df"].columns)
    assert not {"Week", "Year", "Week-Year"} & set(columns_before[0])
    assert [list(df.columns) for df in cleaned] == columns_before
    first = od["df"].iloc[0]
    assert first["Week-Year"] == pd.Timestamp(first["Date / Time"]).strftime("%G-W%V")[2:]


# ----------------------------------------------------------------------
# Safe to run inside a server: no stdout, and one figure at a time
# ----------------------------------------------------------------------
def test_run_all_logs_what_it_does_and_prints_nothing(eyes, cfg, tmp_path, caplog, capsys):
    with caplog.at_level(logging.INFO):
        run_all(eyes, cfg["analysis"], str(tmp_path / "g"), str(tmp_path / "r"))
    messages = [record.getMessage() for record in caplog.records]
    assert any(m.startswith("HTML report written to") for m in messages)
    assert any(m.startswith("Saved daily stats line plot") for m in messages)
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == ""


def test_two_runs_at_once_never_draw_two_figures_at_once(eyes, cfg, tmp_path, monkeypatch):
    """matplotlib is not thread-safe: every figure must be drawn under the workflow's lock."""
    guard = threading.Lock()
    inside = {"now": 0, "most": 0}

    def fake_plot(*args, **kwargs):
        with guard:
            inside["now"] += 1
            inside["most"] = max(inside["most"], inside["now"])
        time.sleep(0.005)    # long enough for a second thread to arrive if nothing stops it
        with guard:
            inside["now"] -= 1
        return "figure.png"

    for name in ("plot_weekly_box_plots_between_dates", "plot_distribution_plus_tod_boxplot_between_dates",
                 "plot_iop_vs_time_both_eyes_raw_between_dates", "plot_daily_stats_lines_between_dates",
                 "plot_daily_box_plots_between_dates"):
        monkeypatch.setattr(workflow, name, fake_plot)
    monkeypatch.setattr(workflow, "build_report", lambda **kwargs: "report.html")

    results = []
    start = threading.Barrier(2)

    def run(folder):
        start.wait()
        results.append(run_all(eyes, cfg["analysis"], str(tmp_path / folder / "g"), str(tmp_path / folder / "r")))

    threads = [threading.Thread(target=run, args=(name,)) for name in ("first", "second")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(results) == 2 and results[0] == results[1]
    assert sum(len(paths) for key, paths in results[0].items() if key != "report") == FIGURES
    assert inside["most"] == 1


def test_the_lock_is_released_when_a_figure_fails(eyes, tmp_path, monkeypatch):
    def failing_plot(*args, **kwargs):
        raise RuntimeError("drawing failed")

    monkeypatch.setattr(workflow, "plot_weekly_box_plots_between_dates", failing_plot)
    with pytest.raises(RuntimeError, match="drawing failed"):
        plot_full_history(eyes, str(tmp_path))
    assert workflow.PLOT_LOCK.acquire(blocking=False)    # a failed request must not block the next one
    workflow.PLOT_LOCK.release()


def test_two_real_runs_at_once_give_the_same_figures_as_one_after_the_other(eyes, tmp_path):
    for name in ("alone", "a", "b"):
        os.makedirs(tmp_path / name)    # the stages draw into an existing folder; run_all creates its own
    expected = sorted(os.path.basename(path) for path in plot_recent(eyes, 1, str(tmp_path / "alone")))
    results = {}

    def run(name):
        results[name] = plot_recent(eyes, 1, str(tmp_path / name))

    threads = [threading.Thread(target=run, args=(name,)) for name in ("a", "b")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for name in ("a", "b"):
        assert sorted(os.path.basename(path) for path in results[name]) == expected
        assert all(os.path.getsize(path) > 0 for path in results[name])
