"""Tests for config/config_loader.py: validation errors, the local section, periods, annotations and 'today'."""
# Standard libraries
import os
from datetime import date

# Third party libraries
import pytest

# Custom libraries
from config import load_config
from tests.helpers import DELETE

TODAY = date(2026, 3, 1)


def __load(path):
    return load_config(path, today=TODAY)


def __periods(*periods):
    """Config value for medication_periods with the same periods for both eyes."""
    return {"od": list(periods), "os": list(periods)}


def __period(start="2025-01-01", end="2025-04-01", label="A", **extra):
    return {"start": start, "end": end, "label": label, **extra}


# ----------------------------------------------------------------------
# Config validation: bad input is rejected and the error names the key
# ----------------------------------------------------------------------
def test_valid_config_loads(write_config):
    cfg = __load(write_config())
    assert cfg["dates_to_exclude"] == ["250920"]
    assert set(cfg["iop_limits"]) == {"od", "os"}


def test_missing_config_file_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError, match="config.example.yaml"):
        __load(str(tmp_path / "does_not_exist.yaml"))


@pytest.mark.parametrize("overrides, key", [
    # dates in the wrong format
    ({"dates_to_exclude": ["2025-09-20"]}, "dates_to_exclude"),
    ({"dates_to_exclude": ["25092"]}, "dates_to_exclude"),
    ({"events": {"od": [["2025-04-01", "Drug A +"]], "os": []}}, "events.od"),
    ({"events": {"od": [], "os": [["25-04-01", "Drug A +"]]}}, "events.os"),
    ({"medication_periods": {"od": [__period(start="2025-1-1")], "os": []}}, "medication_periods.od"),
    ({"medication_periods": {"od": [], "os": [__period(end="soon")]}}, "medication_periods.os"),
], ids=lambda v: v if isinstance(v, str) else "")
def test_bad_dates_are_rejected_and_name_the_key(write_config, overrides, key):
    with pytest.raises(ValueError, match=key):
        __load(write_config(**overrides))


@pytest.mark.parametrize("overrides, key", [
    # wrong number of fields in an event
    ({"events": {"od": [["250401"]], "os": []}}, "events.od"),
    ({"events": {"od": [], "os": [["250401", "Drug A +", "extra"]]}}, "events.os"),
    ({"events": {"od": ["250401 Drug A"], "os": []}}, "events.od"),
    # a period must be a mapping with start, end and label, and nothing else
    ({"medication_periods": {"od": [{"start": "2025-01-01", "end": "2025-04-01"}], "os": []}}, "medication_periods.od"),
    ({"medication_periods": {"od": [], "os": [__period(colour="red")]}}, "medication_periods.os"),
    ({"medication_periods": {"od": [["2025-01-01", "2025-04-01", "A"]], "os": []}}, "medication_periods.od"),
    ({"medication_periods": {"od": ["2025-01-01 to 2025-04-01"], "os": []}}, "medication_periods.od"),
], ids=lambda v: v if isinstance(v, str) else "")
def test_malformed_entries_are_rejected_and_name_the_key(write_config, overrides, key):
    with pytest.raises(ValueError, match=key):
        __load(write_config(**overrides))


@pytest.mark.parametrize("overrides, key", [
    ({"dates_to_exclude": ["251301"]}, "dates_to_exclude"),                # month 13
    ({"dates_to_exclude": ["250230"]}, "dates_to_exclude"),                # 30 February
    ({"events": {"od": [["250431", "Drug A +"]], "os": []}}, "events.od"),  # 31 April
    ({"medication_periods": {"od": [__period(start="2025-02-30")], "os": []}}, "medication_periods.od"),
    ({"medication_periods": {"od": [], "os": [__period(end="2025-02-29")]}}, "medication_periods.os"),  # 2025 is not a leap year
], ids=lambda v: v if isinstance(v, str) else "")
def test_impossible_calendar_dates_are_rejected_and_name_the_key(write_config, overrides, key):
    with pytest.raises(ValueError, match=key):
        __load(write_config(**overrides))


def test_real_leap_day_is_accepted(write_config):
    cfg = __load(write_config(dates_to_exclude=["240229"],
                              medication_periods={"od": [__period("2024-01-01", "2024-02-29")], "os": []}))
    assert cfg["dates_to_exclude"] == ["240229"]
    assert cfg["medication_periods"]["OD"] == [("2024-01-01", "2024-02-29", "A", False)]


# ----------------------------------------------------------------------
# The local section: only main_local.py needs it
# ----------------------------------------------------------------------
def test_local_section_is_optional_for_a_server(write_config):
    assert __load(write_config(local=DELETE))["local"] is None


def test_main_py_requires_the_local_section(write_config):
    with pytest.raises(ValueError, match="local"):
        load_config(write_config(local=DELETE), today=TODAY, require_local=True)


@pytest.mark.parametrize("local", [
    {"work_folder": ""},
    {"work_folder": None},
    {"download_fresh_csv": True},
], ids=["empty", "null", "missing"])
def test_work_folder_is_required_inside_the_local_section(write_config, local):
    with pytest.raises(ValueError, match="local.work_folder"):
        __load(write_config(local=local))


def test_local_folders_hang_off_the_work_folder(write_config):
    local = __load(write_config(local={"work_folder": "my_analysis", "download_fresh_csv": True}))["local"]
    assert local["download_fresh_csv"] is True
    assert local["graphs_folder"] == os.path.join("my_analysis", "graphs")
    assert local["derived_folder"] == os.path.join("my_analysis", "derived")
    assert local["report_folder"] == os.path.join("my_analysis", "report")
    assert local["download_file"] == os.path.join("my_analysis", "measurements.csv")


def test_download_is_off_unless_asked_for(write_config):
    assert __load(write_config())["local"]["download_fresh_csv"] is False


# ----------------------------------------------------------------------
# The analysis section: months of data in the figures
# ----------------------------------------------------------------------
def test_analysis_defaults_apply_when_the_section_is_absent(write_config):
    assert __load(write_config())["analysis"] == {"recent_months": 3, "period_edge_months": 2}


def test_analysis_values_can_be_set_one_at_a_time(write_config):
    assert __load(write_config(analysis={"recent_months": 6}))["analysis"] == {
        "recent_months": 6, "period_edge_months": 2}
    assert __load(write_config(analysis={"period_edge_months": 1}))["analysis"] == {
        "recent_months": 3, "period_edge_months": 1}


def test_an_empty_analysis_section_means_defaults(write_config):
    assert __load(write_config(analysis=None))["analysis"] == {"recent_months": 3, "period_edge_months": 2}


@pytest.mark.parametrize("key, value", [
    ("recent_months", 0),
    ("recent_months", -2),
    ("period_edge_months", 2.5),
    ("period_edge_months", "two"),
    ("recent_months", True),   # a bool is not a number of months
    ("period_edge_months", None),
])
def test_invalid_months_are_rejected_and_name_the_key(write_config, key, value):
    with pytest.raises(ValueError, match=f"analysis.{key}"):
        __load(write_config(analysis={key: value}))


def test_unknown_analysis_keys_are_rejected(write_config):
    with pytest.raises(ValueError, match="recent_month"):  # a typo is not silently ignored
        __load(write_config(analysis={"recent_month": 3}))


def test_analysis_must_be_a_mapping(write_config):
    with pytest.raises(ValueError, match="analysis"):
        __load(write_config(analysis=3))


# ----------------------------------------------------------------------
# Plausibility limits: a missing or 0 limit filters nothing
# ----------------------------------------------------------------------
NO_LIMIT = {"min": None, "max": None}


@pytest.mark.parametrize("od_limits", [
    {"min": 0, "max": 0},
    {"min": None, "max": None},
    {},
], ids=["zeros", "nulls", "empty"])
def test_missing_or_zero_limits_mean_no_filtering(write_config, od_limits):
    cfg = __load(write_config(filtering={"od": od_limits, "os": od_limits}))
    assert cfg["iop_limits"]["od"] == NO_LIMIT
    assert cfg["iop_limits"]["os"] == NO_LIMIT


def test_absent_filtering_section_means_no_filtering(write_config):
    cfg = __load(write_config(filtering=DELETE))
    assert cfg["iop_limits"] == {"od": NO_LIMIT, "os": NO_LIMIT}


def test_one_sided_limit_leaves_the_other_open(write_config):
    cfg = __load(write_config(filtering={"od": {"min": 5}, "os": {"max": 40}}))
    assert cfg["iop_limits"]["od"] == {"min": 5.0, "max": None}
    assert cfg["iop_limits"]["os"] == {"min": None, "max": 40.0}


def test_limits_are_per_eye(write_config):
    cfg = __load(write_config(filtering={"od": {"min": 5, "max": 40}, "os": {"min": 8, "max": 35}}))
    assert cfg["iop_limits"]["od"] == {"min": 5.0, "max": 40.0}
    assert cfg["iop_limits"]["os"] == {"min": 8.0, "max": 35.0}


@pytest.mark.parametrize("limits, key", [
    ({"min": 40, "max": 5}, "filtering.od"),       # min above max
    ({"min": 20, "max": 20}, "filtering.od"),      # min equal to max
    ({"min": -3, "max": 40}, "filtering.od.min"),  # negative
    ({"min": 5, "max": "high"}, "filtering.od.max"),
    ({"min": True, "max": 40}, "filtering.od.min"),  # a bool is not a number of mmHg
])
def test_invalid_limits_are_rejected_and_name_the_key(write_config, limits, key):
    with pytest.raises(ValueError, match=key):
        __load(write_config(filtering={"od": limits, "os": {}}))


# ----------------------------------------------------------------------
# Medication periods: washout flag and ordering
# ----------------------------------------------------------------------
def test_periods_keep_their_order_and_default_to_no_washout(write_config):
    cfg = __load(write_config(medication_periods=__periods(
        __period("2025-01-01", "2025-04-01", "A"), __period("2025-04-01", "2025-08-01", "B"))))
    assert cfg["medication_periods"]["OD"] == [
        ("2025-01-01", "2025-04-01", "A", False), ("2025-04-01", "2025-08-01", "B", False)]


def test_a_period_can_be_marked_as_washout(write_config):
    cfg = __load(write_config(medication_periods=__periods(__period(label="Washout", washout=True))))
    assert cfg["medication_periods"]["OS"] == [("2025-01-01", "2025-04-01", "Washout", True)]


@pytest.mark.parametrize("washout", ["yes", 1, None])
def test_washout_must_be_true_or_false(write_config, washout):
    with pytest.raises(ValueError, match="washout"):
        __load(write_config(medication_periods=__periods(__period(washout=washout))))


@pytest.mark.parametrize("start, end", [("2025-04-01", "2025-04-01"), ("2025-05-01", "2025-04-01")])
def test_a_period_must_start_before_it_ends(write_config, start, end):
    with pytest.raises(ValueError, match="must be before"):
        __load(write_config(medication_periods=__periods(__period(start, end))))


# ----------------------------------------------------------------------
# Annotations are the events plus the start of every period
# ----------------------------------------------------------------------
def test_period_starts_become_annotations_and_an_event_on_the_same_day_wins(write_config):
    cfg = __load(write_config())  # event "Drug A +" sits on the start of the period "Drug A"
    assert cfg["annotations"]["od"] == [["250101", "No medication"], ["250401", "Drug A +"]]


def test_an_event_on_another_day_is_kept_alongside_the_period_starts(write_config):
    cfg = __load(write_config(events={"od": [["250215", "Procedure X"]], "os": []}))
    assert cfg["annotations"]["od"] == [["250101", "No medication"], ["250215", "Procedure X"], ["250401", "Drug A"]]


def test_annotations_are_sorted_oldest_first(write_config):
    cfg = __load(write_config(events={"od": [["250901", "Late"], ["250102", "Early"]], "os": []},
                              medication_periods=__periods()))
    assert cfg["annotations"]["od"] == [["250102", "Early"], ["250901", "Late"]]


def test_a_washout_start_is_annotated_too(write_config):
    cfg = __load(write_config(events={"od": [], "os": []},
                              medication_periods=__periods(__period(label="Washout", washout=True))))
    assert cfg["annotations"]["os"] == [["250101", "Washout"]]


def test_annotations_are_per_eye(write_config):
    cfg = __load(write_config(events={"od": [["250215", "Procedure X"]], "os": []},
                              medication_periods={"od": [], "os": [__period(label="B")]}))
    assert cfg["annotations"]["od"] == [["250215", "Procedure X"]]
    assert cfg["annotations"]["os"] == [["250101", "B"]]


def test_no_events_and_no_periods_means_no_annotations(write_config):
    cfg = __load(write_config(events=DELETE, medication_periods=DELETE))
    assert cfg["annotations"] == {"od": [], "os": []}
    assert cfg["medication_periods"] == {"OD": [], "OS": []}


# ----------------------------------------------------------------------
# The 'today' keyword resolves to the END of today (tomorrow's date),
# because dates compare at midnight and would otherwise drop today's readings.
# ----------------------------------------------------------------------
def test_today_resolves_to_tomorrow_in_medication_periods(write_config):
    cfg = __load(write_config())
    assert cfg["medication_periods"]["OD"][-1] == ("2025-04-01", "2026-03-02", "Drug A", False)
    assert cfg["medication_periods"]["OS"][-1] == ("2025-04-01", "2026-03-02", "Drug A", False)


def test_today_keyword_is_case_insensitive(write_config):
    cfg = __load(write_config(medication_periods=__periods(__period(end="Today"))))
    assert cfg["medication_periods"]["OD"][0][1] == "2026-03-02"


def test_today_rolls_over_month_and_year_ends(write_config):
    cfg = load_config(write_config(), today=date(2026, 12, 31))
    assert cfg["medication_periods"]["OD"][-1][1] == "2027-01-01"


def test_explicit_end_dates_are_left_alone(write_config):
    cfg = __load(write_config(medication_periods=__periods(__period(end="2025-06-01"))))
    assert cfg["medication_periods"]["OD"][0][1] == "2025-06-01"


# ----------------------------------------------------------------------
# display_limits: the y-axis range of the figures, which filters nothing
# ----------------------------------------------------------------------
OPEN = {"min": None, "max": None}


def test_absent_display_limits_fit_the_data(write_config):
    cfg = __load(write_config(display_limits=DELETE))
    assert cfg["display_limits"] == {"od": OPEN, "os": OPEN}


def test_display_limits_are_per_eye(write_config):
    cfg = __load(write_config(display_limits={"od": {"min": 5, "max": 28}, "os": {"min": 8.5, "max": 30}}))
    assert cfg["display_limits"] == {"od": {"min": 5.0, "max": 28.0}, "os": {"min": 8.5, "max": 30.0}}


def test_a_one_sided_display_limit_leaves_the_other_open(write_config):
    cfg = __load(write_config(display_limits={"od": {"min": 5}, "os": {"max": 30}}))
    assert cfg["display_limits"]["od"] == {"min": 5.0, "max": None}
    assert cfg["display_limits"]["os"] == {"min": None, "max": 30.0}


def test_zero_is_a_real_display_bound(write_config):
    """Unlike the filtering limits, where 0 means 'no limit'."""
    cfg = __load(write_config(display_limits={"od": {"min": 0, "max": 30}, "os": {}}))
    assert cfg["display_limits"]["od"] == {"min": 0.0, "max": 30.0}


def test_display_limits_do_not_change_the_filtering_limits(write_config):
    cfg = __load(write_config(display_limits={"od": {"min": 1, "max": 2}, "os": {"min": 1, "max": 2}}))
    assert cfg["iop_limits"] == __load(write_config())["iop_limits"]


@pytest.mark.parametrize("display_limits, key", [
    ({"od": {"min": 30, "max": 5}}, "display_limits.od"),        # min above max
    ({"os": {"min": 20, "max": 20}}, "display_limits.os"),       # min equal to max
    ({"od": {"min": "low"}}, "display_limits.od.min"),
    ({"od": {"max": True}}, "display_limits.od.max"),            # a bool is not a number of mmHg
    ({"od": {"lower": 5}}, "display_limits.od"),                 # a misspelt bound must not be ignored
    ({"left": {"min": 5}}, "display_limits"),                    # unknown eye
    ({"od": [5, 28]}, "display_limits.od"),                      # not a mapping
    ([5, 28], "display_limits"),
])
def test_invalid_display_limits_are_rejected_and_name_the_key(write_config, display_limits, key):
    with pytest.raises(ValueError, match=key):
        __load(write_config(display_limits=display_limits))
