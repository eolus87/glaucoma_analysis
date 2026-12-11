"""Tests for config/config_loader.py: validation errors, plausibility limits and the 'today' keyword."""
# Standard libraries
from datetime import date

# Third party libraries
import pytest

# Custom libraries
from config import load_config
from tests.helpers import DELETE

TODAY = date(2026, 3, 1)


def __load(path):
    return load_config(path, today=TODAY)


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


@pytest.mark.parametrize("value", [None, ""])
def test_work_folder_is_required(write_config, value):
    with pytest.raises(ValueError, match="work_folder"):
        __load(write_config(work_folder=value))


@pytest.mark.parametrize("overrides, key", [
    # dates in the wrong format
    ({"dates_to_exclude": ["2025-09-20"]}, "dates_to_exclude"),
    ({"dates_to_exclude": ["25092"]}, "dates_to_exclude"),
    ({"annotations": {"od": [["2025-04-01", "Drug A +"]], "os": []}}, "annotations.od"),
    ({"annotations": {"od": [], "os": [["25-04-01", "Drug A +"]]}}, "annotations.os"),
    ({"stats_lines_periods": [["01/03/2025", "2025-06-01"]]}, "stats_lines_periods"),
    ({"stats_lines_periods": [["2025-03-01", "tomorrow"]]}, "stats_lines_periods"),
    ({"medication_periods": {"od": [["2025-1-1", "2025-04-01", "A"]], "os": []}}, "medication_periods.od"),
    ({"medication_periods": {"od": [], "os": [["2025-01-01", "soon", "A"]]}}, "medication_periods.os"),
], ids=lambda v: v if isinstance(v, str) else "")
def test_bad_dates_are_rejected_and_name_the_key(write_config, overrides, key):
    with pytest.raises(ValueError, match=key):
        __load(write_config(**overrides))


@pytest.mark.parametrize("overrides, key", [
    # wrong number of fields in an entry
    ({"annotations": {"od": [["250401"]], "os": []}}, "annotations.od"),
    ({"annotations": {"od": [], "os": [["250401", "Drug A +", "extra"]]}}, "annotations.os"),
    ({"stats_lines_periods": [["2025-03-01"]]}, "stats_lines_periods"),
    ({"stats_lines_periods": [["2025-03-01", "2025-06-01", "extra"]]}, "stats_lines_periods"),
    ({"medication_periods": {"od": [["2025-01-01", "2025-04-01"]], "os": []}}, "medication_periods.od"),
    ({"medication_periods": {"od": [], "os": [["2025-01-01", "2025-04-01", "A", "x"]]}}, "medication_periods.os"),
    # an entry that is not a list at all
    ({"annotations": {"od": ["250401 Drug A"], "os": []}}, "annotations.od"),
    ({"medication_periods": {"od": ["2025-01-01 to 2025-04-01"], "os": []}}, "medication_periods.od"),
], ids=lambda v: v if isinstance(v, str) else "")
def test_malformed_periods_are_rejected_and_name_the_key(write_config, overrides, key):
    with pytest.raises(ValueError, match=key):
        __load(write_config(**overrides))


@pytest.mark.parametrize("overrides, key", [
    ({"dates_to_exclude": ["251301"]}, "dates_to_exclude"),                # month 13
    ({"dates_to_exclude": ["250230"]}, "dates_to_exclude"),                # 30 February
    ({"annotations": {"od": [["250431", "Drug A +"]], "os": []}}, "annotations.od"),  # 31 April
    ({"stats_lines_periods": [["2025-13-01", "2025-06-01"]]}, "stats_lines_periods"),
    ({"stats_lines_periods": [["2025-03-01", "2025-06-31"]]}, "stats_lines_periods"),
    ({"medication_periods": {"od": [["2025-02-30", "2025-04-01", "A"]], "os": []}}, "medication_periods.od"),
    ({"medication_periods": {"od": [], "os": [["2025-01-01", "2025-02-29", "A"]]}}, "medication_periods.os"),  # 2025 is not a leap year
], ids=lambda v: v if isinstance(v, str) else "")
def test_impossible_calendar_dates_are_rejected_and_name_the_key(write_config, overrides, key):
    with pytest.raises(ValueError, match=key):
        __load(write_config(**overrides))


def test_real_leap_day_is_accepted(write_config):
    cfg = __load(write_config(dates_to_exclude=["240229"],
                              medication_periods={"od": [["2024-01-01", "2024-02-29", "A"]], "os": []}))
    assert cfg["dates_to_exclude"] == ["240229"]
    assert cfg["medication_periods"]["OD"] == [("2024-01-01", "2024-02-29", "A")]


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
# The 'today' keyword resolves to the END of today (tomorrow's date),
# because dates compare at midnight and would otherwise drop today's readings.
# ----------------------------------------------------------------------
def test_today_resolves_to_tomorrow_in_medication_periods(write_config):
    cfg = __load(write_config())
    assert cfg["medication_periods"]["OD"][-1] == ("2025-04-01", "2026-03-02", "Drug A")
    assert cfg["medication_periods"]["OS"][-1] == ("2025-04-01", "2026-03-02", "Drug A")


def test_today_resolves_to_tomorrow_in_stats_lines_periods(write_config):
    cfg = __load(write_config(stats_lines_periods=[["2025-03-01", "today"]]))
    assert cfg["stats_lines_periods"] == [("2025-03-01", "2026-03-02")]


def test_today_keyword_is_case_insensitive(write_config):
    cfg = __load(write_config(stats_lines_periods=[["2025-03-01", "Today"]]))
    assert cfg["stats_lines_periods"] == [("2025-03-01", "2026-03-02")]


def test_today_rolls_over_month_and_year_ends(write_config):
    cfg = load_config(write_config(stats_lines_periods=[["2025-03-01", "today"]]),
                      today=date(2026, 12, 31))
    assert cfg["stats_lines_periods"] == [("2025-03-01", "2027-01-01")]


def test_explicit_end_dates_are_left_alone(write_config):
    cfg = __load(write_config(stats_lines_periods=[["2025-03-01", "2025-06-01"]]))
    assert cfg["stats_lines_periods"] == [("2025-03-01", "2025-06-01")]
