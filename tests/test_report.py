"""Tests for mcp_server/report.py: what one run_report request produces, with no MCP in the way.

The portal is a fake and the clock is fixed. Most tests share one real run over the synthetic data
(drawing every figure takes seconds); the ones about locking, temporary files and failures use a
stand-in for the drawing so they stay fast.
"""
# Standard libraries
import re
import shutil
import tempfile
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

# Third party libraries
import pytest
import yaml

# Custom libraries
import artifacts
import mcp_server.report as report_module
from mcp_server.report import GALLERY_NAME, REPORT_NAME, run_report
from store import ingest
from tests.helpers import CORRUPTED_DAY, PLAUSIBLE_LIMITS, SYNTHETIC_CSV, VALID_CONFIG

COVERED = datetime(2026, 6, 30, 12, 0)           # the day of the last synthetic reading: no download needed
STALE = datetime(2030, 1, 10, 9, 0)              # long after it: the history has to be refreshed
IDENTITY_VALUES = ["SYN-0000", "synthetic-patient-0001"]
SCRATCH_FIGURES = {"full_history": 4, "period_comparisons": 6, "recent": 5}   # for VALID_CONFIG on the synthetic data


class FakePortal:
    def __init__(self, fail_with=None):
        self.calls = 0
        self.fail_with = fail_with

    def __call__(self, output_path):
        self.calls += 1
        if self.fail_with:
            raise self.fail_with
        shutil.copy(SYNTHETIC_CSV, output_path)


def make_dirs(base, history=True):
    store_dir, artifacts_dir = base / "store", base / "artifacts"
    if history:
        ingest(SYNTHETIC_CSV, store_dir)
    config = base / "config.yaml"
    config.write_text(yaml.safe_dump(VALID_CONFIG), encoding="utf-8")
    return store_dir, artifacts_dir, config


@pytest.fixture(scope="module")
def real_run(tmp_path_factory):
    """One real run over the synthetic data: the result, the progress calls and the artifact folder."""
    base = tmp_path_factory.mktemp("real_run")
    store_dir, artifacts_dir, config = make_dirs(base)
    portal, calls = FakePortal(), []
    result = run_report(store_dir, artifacts_dir, config, download=portal, host="192.168.0.7:8000",
                        now=lambda: COVERED, on_progress=lambda *args: calls.append(args))
    folder = artifacts_dir / result["report"].split("/")[4]
    return {"result": result, "calls": calls, "folder": folder, "portal": portal, "artifacts_dir": artifacts_dir}


@pytest.fixture
def stub_drawing(monkeypatch):
    """Replace the drawing by something that writes tiny files, so a test does not wait for matplotlib."""
    state = {"running": 0, "max_running": 0, "calls": 0, "eyes": None, "analysis": None}
    guard = threading.Lock()

    def __run_all(eyes, analysis, graphs_folder, report_folder, on_progress=None):
        with guard:
            state["running"] += 1
            state["calls"] += 1
            state["max_running"] = max(state["max_running"], state["running"])
        state["eyes"], state["analysis"] = eyes, analysis
        time.sleep(0.05)
        Path(graphs_folder).mkdir(parents=True), Path(report_folder).mkdir(parents=True)
        figure = Path(graphs_folder) / "iop_(od)_a+b.png"
        figure.write_bytes(b"png")
        (Path(report_folder) / "iop_report.html").write_text("<html></html>", encoding="utf-8")
        if on_progress:
            on_progress(1, 2, "One figure")
            on_progress(2, 2, "Interactive report")
        with guard:
            state["running"] -= 1
        return {"full_history": [str(figure)], "period_comparisons": [], "recent": [],
                "report": str(Path(report_folder) / "iop_report.html")}

    monkeypatch.setattr(report_module, "run_all", __run_all)
    return state


def test_the_report_artifact_holds_the_report_the_gallery_and_every_figure(real_run):
    result, folder = real_run["result"], real_run["folder"]
    listed = [name for names in result["figures"]["files"].values() for name in names]
    assert {path.name for path in folder.iterdir() if not path.name.startswith(".")} == {REPORT_NAME, GALLERY_NAME, *listed}
    assert result["figures"]["drawn"] == SCRATCH_FIGURES
    assert len(listed) == sum(SCRATCH_FIGURES.values())
    assert all(path.stat().st_size > 0 for path in folder.iterdir())


def test_every_listed_file_is_served_by_the_artifact_store(real_run):
    result, artifacts_dir = real_run["result"], real_run["artifacts_dir"]
    artifact_id = result["report"].split("/")[4]
    names = [REPORT_NAME, GALLERY_NAME] + [n for names in result["figures"]["files"].values() for n in names]
    assert all(artifacts.resolve(artifacts_dir, artifact_id, name, now=lambda: COVERED) for name in names)


def test_the_gallery_shows_each_figure_and_points_at_files_that_exist(real_run):
    page = (real_run["folder"] / GALLERY_NAME).read_text(encoding="utf-8")
    sources = re.findall(r'<img src="([^"]+)"', page)
    listed = [name for names in real_run["result"]["figures"]["files"].values() for name in names]
    assert sorted(sources) == sorted(listed)
    assert all((real_run["folder"] / source).is_file() for source in sources)
    assert f'href="{REPORT_NAME}"' in page


def test_figure_names_are_plain_even_though_the_figure_titles_are_not(real_run):
    listed = [name for names in real_run["result"]["figures"]["files"].values() for name in names]
    assert all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*\.png", name) for name in listed)
    assert any("os" in name for name in listed) and not any("(" in name or "+" in name for name in listed)


def test_progress_counts_every_figure_and_the_report_and_only_goes_up(real_run):
    calls = real_run["calls"]
    planned = sum(SCRATCH_FIGURES.values()) + 1
    assert [done for done, _, _ in calls] == list(range(1, planned + 1))
    assert {total for _, total, _ in calls} == {planned}
    assert calls[-1][2] == "Interactive report"


def test_a_covered_history_does_not_contact_the_portal_and_says_so(real_run):
    result = real_run["result"]
    assert real_run["portal"].calls == 0
    assert result["refresh"]["status"] == "covered" and result["warnings"] == []
    assert result["data_as_of"] == "2026-06-30"


def test_the_result_carries_links_counts_and_the_windows_but_no_images_or_report(real_run):
    result = real_run["result"]
    artifact_id = result["report"].split("/")[4]
    assert result["report"] == f"http://192.168.0.7:8000/artifacts/{artifact_id}/report.html"
    assert result["gallery"] == f"http://192.168.0.7:8000/artifacts/{artifact_id}/gallery.html"
    assert result["figures"]["base"] == f"http://192.168.0.7:8000/artifacts/{artifact_id}/"
    assert result["figures"]["skipped_for_lack_of_readings"] == 0
    assert result["windows"] == {"recent_months": 3, "period_edge_months": 2, "last_reading": "2026-06-30"}
    assert len(str(result)) < 6000
    assert result["expires"] == (COVERED + artifacts.DEFAULT_RETENTION).isoformat()


def test_no_identity_value_is_in_the_result_or_in_any_published_file(real_run):
    everything = str(real_run["result"]).encode() + b"".join(
        path.read_bytes() for path in real_run["folder"].iterdir())
    assert not any(value.encode() in everything for value in IDENTITY_VALUES)


def test_without_a_host_header_the_links_are_relative(tmp_path, stub_drawing):
    store_dir, artifacts_dir, config = make_dirs(tmp_path)
    result = run_report(store_dir, artifacts_dir, config, download=FakePortal(), now=lambda: COVERED)
    assert result["report"].startswith("/artifacts/") and result["gallery"].startswith("/artifacts/")
    assert result["figures"]["base"].startswith("/artifacts/") and result["figures"]["base"].endswith("/")


def test_a_bad_host_header_gives_relative_links_instead_of_injecting_into_them(tmp_path, stub_drawing):
    store_dir, artifacts_dir, config = make_dirs(tmp_path)
    result = run_report(store_dir, artifacts_dir, config, download=FakePortal(), now=lambda: COVERED,
                        host='evil.example/"><script>')
    assert result["report"].startswith("/artifacts/") and "evil" not in str(result)


def test_a_stale_history_is_refreshed_first_and_the_progress_keeps_counting_up(tmp_path, stub_drawing):
    store_dir, artifacts_dir, config = make_dirs(tmp_path, history=False)
    portal, calls = FakePortal(), []
    result = run_report(store_dir, artifacts_dir, config, download=portal, now=lambda: STALE,
                        on_progress=lambda *args: calls.append(args))
    assert portal.calls == 1 and result["refresh"]["status"] == "refreshed"
    assert [total for _, total, _ in calls[:3]] == [None, None, None]          # the portal steps: no total yet
    values = [done for done, _, _ in calls]
    assert values == sorted(values) and len(set(values)) == len(values)       # strictly rising across both phases
    assert calls[-1][0] == calls[-1][1]                                       # ends complete
    assert calls[0][2].startswith("Downloading")


def test_a_failed_portal_still_reports_from_the_local_history_with_a_warning(tmp_path, stub_drawing):
    store_dir, artifacts_dir, config = make_dirs(tmp_path)
    result = run_report(store_dir, artifacts_dir, config, download=FakePortal(fail_with=RuntimeError("secret detail")),
                        now=lambda: STALE)
    assert result["refresh"]["status"] == "failed"
    assert "RuntimeError" in result["warnings"][0] and "secret detail" not in str(result)
    assert result["data_as_of"] == "2026-06-30" and result["report"]


def test_the_figures_are_drawn_from_the_cleaned_readings_with_the_configured_windows(tmp_path, stub_drawing):
    store_dir, artifacts_dir, config = make_dirs(tmp_path)
    run_report(store_dir, artifacts_dir, config, download=FakePortal(), now=lambda: COVERED)
    assert [eye["key"] for eye in stub_drawing["eyes"]] == ["od", "os"]
    for eye in stub_drawing["eyes"]:
        readings = eye["df"]
        assert CORRUPTED_DAY not in readings["Date / Time"].dt.strftime("%y%m%d").unique()     # excluded day dropped
        assert readings["IOP"].between(PLAUSIBLE_LIMITS["min"], PLAUSIBLE_LIMITS["max"]).all()  # implausible readings dropped
        assert len(readings) > 0
    assert stub_drawing["analysis"] == {"recent_months": 3, "period_edge_months": 2}


def test_an_empty_history_is_refused_with_a_reason_and_publishes_nothing(tmp_path, stub_drawing):
    store_dir, artifacts_dir, config = make_dirs(tmp_path, history=False)
    with pytest.raises(ValueError, match="no readings"):
        run_report(store_dir, artifacts_dir, config, download=FakePortal(fail_with=RuntimeError("down")), now=lambda: STALE)
    assert stub_drawing["calls"] == 0 and not artifacts_dir.exists()


def test_two_simultaneous_reports_run_one_after_the_other(tmp_path, stub_drawing):
    store_dir, artifacts_dir, config = make_dirs(tmp_path)
    results = []
    threads = [threading.Thread(target=lambda: results.append(
        run_report(store_dir, artifacts_dir, config, download=FakePortal(), now=lambda: COVERED))) for _ in range(3)]
    [thread.start() for thread in threads]
    [thread.join() for thread in threads]
    assert stub_drawing["calls"] == 3 and stub_drawing["max_running"] == 1
    assert len({result["report"] for result in results}) == 3       # each got its own artifact


def test_the_working_folder_is_removed_after_the_report(tmp_path, stub_drawing, monkeypatch):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    store_dir, artifacts_dir, config = make_dirs(tmp_path)
    run_report(store_dir, artifacts_dir, config, download=FakePortal(), now=lambda: COVERED)
    assert list(scratch.iterdir()) == []


def test_a_failure_while_drawing_leaves_no_artifact_and_releases_the_lock(tmp_path, monkeypatch):
    def __broken(*args, **kwargs):
        raise RuntimeError("drawing failed")
    monkeypatch.setattr(report_module, "run_all", __broken)
    store_dir, artifacts_dir, config = make_dirs(tmp_path)
    with pytest.raises(RuntimeError):
        run_report(store_dir, artifacts_dir, config, download=FakePortal(), now=lambda: COVERED)
    assert not artifacts_dir.exists()
    assert report_module.REPORT_LOCK.acquire(blocking=False)
    report_module.REPORT_LOCK.release()


def test_figure_names_that_collapse_to_the_same_plain_name_stay_apart():
    written = {"full_history": ["a/x_(od).png", "a/x__od_.png", "a/x+od.png"], "period_comparisons": [], "recent": []}
    names = report_module.__artifact_names(written)
    assert len(set(names.values())) == 3 and all(name.endswith(".png") for name in names.values())
    assert REPORT_NAME not in names.values()


def test_long_figure_names_are_cut_to_what_the_artifact_store_accepts():
    path = "graphs/" + "very_long_label_" * 12 + ".png"
    name = report_module.__artifact_names({"full_history": [path], "period_comparisons": [], "recent": []})[path]
    assert len(name) <= 100 and artifacts.artifacts.NAME_PATTERN.match(name)


def test_the_gallery_escapes_text_that_comes_from_figure_titles():
    path = 'graphs/<script>alert(1)_"x".png'
    page = report_module.__gallery_page({"full_history": [path], "period_comparisons": [], "recent": []},
                                        {path: "x.png"}, "2026-06-30")
    assert "<script>" not in page and "&lt;script&gt;" in page


def test_an_empty_stage_is_said_so_in_the_gallery_instead_of_leaving_a_blank_heading():
    page = report_module.__gallery_page({"full_history": [], "period_comparisons": [], "recent": []}, {}, "2026-06-30")
    assert page.count("No figure") == 3
