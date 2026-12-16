"""Tests for mcp_server/config_tools.py: reading and changing the analysis config safely.

The config under test is a copy of config/config.example.yaml, so it has the comments and the `local`
section a real one has.
"""
# Standard libraries
import json
import shutil
import threading

# Third party libraries
import pytest
import yaml

# Custom libraries
from config.config_loader import load_config
from mcp_server.config_tools import read_config, update_config
from tests.helpers import REPO_ROOT

EXAMPLE = REPO_ROOT / "config" / "config.example.yaml"


@pytest.fixture
def config_path(tmp_path):
    path = tmp_path / "config" / "config.yaml"
    path.parent.mkdir()
    shutil.copyfile(EXAMPLE, path)
    return path


def on_disk(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def files_next_to(path):
    return sorted(entry.name for entry in path.parent.iterdir())


def test_reading_gives_every_section_but_the_local_one_as_plain_json(config_path):
    config = read_config(config_path)
    assert "local" not in config and "work_folder" not in json.dumps(config)
    assert set(config) == {"analysis", "filtering", "display_limits", "dates_to_exclude", "medication_periods", "events"}
    expected = {key: value for key, value in on_disk(config_path).items() if key != "local"}
    assert config == expected
    assert json.loads(json.dumps(config)) == config


def test_reading_a_config_that_is_not_valid_is_refused(config_path):
    config_path.write_text("filtering:\n  od: {min: 50, max: 10}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="filtering.od"):
        read_config(config_path)


def test_a_change_to_one_value_changes_only_that_value(config_path):
    before = on_disk(config_path)
    result = update_config(config_path, {"filtering": {"od": {"max": 35}}})
    assert result["changed"] == [{"path": "filtering.od.max", "old": 40, "new": 35}]
    assert result["backup_kept"] is True
    after = on_disk(config_path)
    assert after["filtering"]["od"] == {"min": 5, "max": 35}
    before["filtering"]["od"]["max"] = 35
    assert after == before                                   # nothing else moved, `local` included
    assert load_config(config_path)["iop_limits"]["od"]["max"] == 35
    assert result["config"] == read_config(config_path)


def test_the_comments_and_the_local_section_survive_a_change_untouched(config_path):
    original = config_path.read_text(encoding="utf-8")
    update_config(config_path, {"filtering": {"os": {"max": 36}}})
    text = config_path.read_text(encoding="utf-8")
    assert text.startswith(original[:original.index("filtering:")])          # everything above the change, comments too
    local_block = original[original.index("local:"):original.index("# How much data the figures cover")]
    assert local_block in text
    assert "# Days to drop from every analysis and output, YYMMDD" in text


def test_the_previous_file_is_kept_once_as_a_backup(config_path):
    first = config_path.read_text(encoding="utf-8")
    update_config(config_path, {"filtering": {"od": {"max": 35}}})
    backup = config_path.with_name("config.yaml.bak")
    assert backup.read_text(encoding="utf-8") == first
    second = config_path.read_text(encoding="utf-8")
    update_config(config_path, {"filtering": {"od": {"max": 34}}})
    assert backup.read_text(encoding="utf-8") == second          # one backup: the latest previous version
    assert files_next_to(config_path) == ["config.yaml", "config.yaml.bak"]


def test_a_list_is_replaced_as_a_whole_and_codes_stay_text(config_path):
    result = update_config(config_path, {"dates_to_exclude": ["050101", "251001"]})
    assert result["changed"] == [{"path": "dates_to_exclude", "old": ["250920"], "new": ["050101", "251001"]}]
    assert on_disk(config_path)["dates_to_exclude"] == ["050101", "251001"]    # a leading zero must not turn it into a number
    assert load_config(config_path)["dates_to_exclude"] == ["050101", "251001"]


def test_medication_periods_can_be_replaced_with_today_as_the_end(config_path):
    periods = [{"start": "2025-01-01", "end": "2025-06-01", "label": "A"},
               {"start": "2025-06-01", "end": "today", "label": "B", "washout": True}]
    update_config(config_path, {"medication_periods": {"os": periods}})
    loaded = load_config(config_path)["medication_periods"]["OS"]
    assert [(start, label, washout) for start, _, label, washout in loaded] == [("2025-01-01", "A", False), ("2025-06-01", "B", True)]
    assert len(load_config(config_path)["medication_periods"]["OD"]) == 5       # the other eye was not touched


def test_null_removes_a_key(config_path):
    result = update_config(config_path, {"filtering": {"os": {"max": None}}})
    assert result["changed"] == [{"path": "filtering.os.max", "old": 40, "new": None}]
    assert load_config(config_path)["iop_limits"]["os"]["max"] is None


def test_a_section_that_was_removed_can_be_added_back(config_path):
    update_config(config_path, {"display_limits": None})
    assert "display_limits" not in read_config(config_path)
    update_config(config_path, {"display_limits": {"od": {"min": 6, "max": 20}}})
    assert load_config(config_path)["display_limits"]["od"] == {"min": 6.0, "max": 20.0}


def test_a_change_that_changes_nothing_writes_nothing(config_path):
    before = config_path.read_bytes()
    result = update_config(config_path, {"filtering": {"od": {"max": 40}}})
    assert result["changed"] == [] and result["backup_kept"] is False
    assert config_path.read_bytes() == before and files_next_to(config_path) == ["config.yaml"]


@pytest.mark.parametrize("changes, message", [
    ({"local": {"work_folder": "C:/elsewhere"}}, "'local' section cannot be read or changed"),
    ({"local": None}, "'local' section cannot be read or changed"),
    ({"filtering": {"od": {"max": 35}}, "local": {}}, "'local' section cannot be read or changed"),
    ({"filters": {"od": {"max": 35}}}, "Unknown config section 'filters'"),
    (["filtering"], "changes must be an object"),
    ({"filtering": {"od": {"min": 50, "max": 10}}}, "filtering.od"),
    ({"dates_to_exclude": ["2025-10-01"]}, "dates_to_exclude"),
    ({"medication_periods": {"od": [{"start": "2025-06-01", "end": "2025-01-01", "label": "backwards"}]}}, "must be before end"),
    ({"analysis": {"recent_months": 0}}, "recent_months"),
    ({"analysis": {"unknown_setting": 1}}, "unknown key"),
    ({"events": {"od": {"a": 1}}}, "events"),
    ({"filtering": "none"}, "would not be (valid|readable)"),
])
def test_a_refused_change_says_why_and_leaves_the_file_exactly_as_it_was(config_path, changes, message):
    before = config_path.read_bytes()
    with pytest.raises(ValueError, match=message):
        update_config(config_path, changes)
    assert config_path.read_bytes() == before
    assert files_next_to(config_path) == ["config.yaml"]         # no backup, no temporary file


def test_two_changes_at_the_same_time_are_both_applied(config_path):
    errors = []

    def __change(eye, value):
        try:
            update_config(config_path, {"filtering": {eye: {"max": value}}})
        except Exception as error:                               # pragma: no cover - reported below
            errors.append(error)
    threads = [threading.Thread(target=__change, args=(eye, value)) for eye, value in (("od", 31), ("os", 32)) * 5]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    limits = load_config(config_path)["iop_limits"]
    assert (limits["od"]["max"], limits["os"]["max"]) == (31, 32)
    assert files_next_to(config_path) == ["config.yaml", "config.yaml.bak"]
