"""Tests for mcp_server/server.py through a real MCP client talking to the server in memory.

They check what a client sees: the tool list and its schema, the result, the progress notifications,
errors, and that the blocking download runs off the event loop. The portal is a fake.
"""
# Standard libraries
import shutil
import threading
from pathlib import Path
from datetime import datetime

# Third party libraries
import anyio
import pandas as pd
import pytest
from mcp.client import Client

# Custom libraries
import download_measurements as portal_module
import mcp_server.report as report_module
from mcp_server.server import create_server
from store import ingest
from tests.helpers import LAST_READING_DAY, SYNTHETIC_CSV

NOW = datetime(2030, 1, 10, 9, 0)
ARGS = {"start_date": "2025-03-01", "end_date": "2025-04-15"}


class FakePortal:
    def __init__(self, fail_with=None):
        self.threads = []
        self.fail_with = fail_with

    def __call__(self, output_path):
        self.threads.append(threading.get_ident())
        if self.fail_with:
            raise self.fail_with
        shutil.copy(SYNTHETIC_CSV, output_path)


@pytest.fixture
def make_server(tmp_path, write_config):
    """make_server(history='full'|'part'|'none', **create_server options) -> (server, store_dir)."""
    def __make(history="full", **options):
        store_dir = tmp_path / "store"
        if history == "full":
            ingest(SYNTHETIC_CSV, store_dir)
        elif history == "part":
            export = pd.read_csv(SYNTHETIC_CSV, sep=";", dtype=str, keep_default_na=False)
            export.iloc[:5000].to_csv(tmp_path / "part.csv", sep=";", index=False)
            ingest(tmp_path / "part.csv", store_dir)
        options.setdefault("download", FakePortal())
        return create_server(store_dir, tmp_path / "artifacts", write_config(), now=lambda: NOW, **options), store_dir
    return __make


def call(server, arguments, progress=None, tool="get_measurements"):
    async def __run():
        async with Client(server) as client:
            return await client.call_tool(tool, arguments, progress_callback=progress)
    return anyio.run(__run)


def test_the_server_offers_its_tools_with_schemas_and_descriptions_for_the_model(make_server):
    server, _ = make_server()

    async def __run():
        async with Client(server) as client:
            return (await client.list_tools()).tools
    tools = anyio.run(__run)
    assert sorted(tool.name for tool in tools) == ["get_config", "get_measurements", "run_report", "update_config"]
    tool = next(tool for tool in tools if tool.name == "get_measurements")
    assert set(tool.input_schema["required"]) == {"start_date", "end_date"}          # eye is optional
    assert tool.input_schema["properties"]["eye"]["enum"] == ["both", "od", "os"]
    assert tool.input_schema["properties"]["eye"]["default"] == "both"
    assert "ctx" not in tool.input_schema["properties"]
    for fact in ("YYYY-MM-DD", "90 days", "data_as_of", "warnings", "readings.csv", "dictionaries"):
        assert fact in tool.description


def test_a_call_returns_the_summary_as_structured_content(make_server):
    server, _ = make_server()
    result = call(server, ARGS)
    assert not result.is_error
    data = result.structured_content
    assert data["window"]["granularity"] == "day"
    assert data["data_as_of"] == LAST_READING_DAY
    assert data["summary"]["os"] and data["totals"]["od"]["samples"] > 0
    assert list(data["files"]["links"]) == ["readings.csv", "readings.html", "readings.json"]


def test_in_memory_there_is_no_host_so_links_are_relative(make_server):
    link = call(make_server()[0], ARGS).structured_content["files"]["links"]["readings.csv"]
    assert link.startswith("/artifacts/")


def test_progress_of_a_portal_download_reaches_the_client(make_server):
    server, _ = make_server(history="part")
    events = []

    async def __on_progress(progress, total, message):
        events.append((progress, total, message))
    result = call(server, {"start_date": "2025-03-01", "end_date": "2025-12-01"}, progress=__on_progress)
    assert not result.is_error and result.structured_content["refresh"]["status"] == "refreshed"
    assert [(done, total) for done, total, _ in events] == [(0, 2), (1, 2), (2, 2)]
    assert "portal" in events[0][2].lower()


def test_a_covered_request_sends_no_progress_and_works_without_a_callback(make_server):
    server, _ = make_server()
    events = []

    async def __on_progress(progress, total, message):
        events.append(progress)
    assert not call(server, ARGS, progress=__on_progress).is_error
    assert events == []
    assert not call(server, ARGS).is_error


def test_the_blocking_download_runs_in_a_worker_thread_not_on_the_event_loop(make_server):
    portal = FakePortal()
    server, _ = make_server(history="part", download=portal)
    loop_thread = []

    async def __run():
        loop_thread.append(threading.get_ident())
        async with Client(server) as client:
            return await client.call_tool("get_measurements", {"start_date": "2025-03-01", "end_date": "2025-12-01"})
    anyio.run(__run)
    assert len(portal.threads) == 1 and portal.threads[0] != loop_thread[0]


def test_a_bad_request_is_an_error_result_that_says_why(make_server):
    result = call(make_server()[0], {"start_date": "2025-04-15", "end_date": "2025-03-01"})
    assert result.is_error
    assert "end_date" in result.content[0].text and "before start_date" in result.content[0].text


def test_an_unknown_eye_is_refused_by_the_schema(make_server):
    result = call(make_server()[0], {**ARGS, "eye": "left"})
    assert result.is_error


def test_the_real_downloader_is_wired_with_a_screenshot_folder_on_the_server_volume(make_server, monkeypatch):
    seen = {}

    def __fake_download(output_path, headless=True, screenshot_dir=None):
        seen["screenshot_dir"] = screenshot_dir
        raise portal_module.DownloadError("The portal said no (password ***).")
    monkeypatch.setattr(portal_module, "download_measurements", __fake_download)
    server, store_dir = make_server(history="part", download=None)
    data = call(server, {"start_date": "2025-03-01", "end_date": "2025-12-01"}).structured_content
    assert seen["screenshot_dir"] == str(store_dir / "failures")
    assert data["refresh"]["status"] == "failed"
    assert any("The portal said no (password ***)." in warning for warning in data["warnings"])   # a DownloadError is scrubbed already


def test_the_text_of_an_unexpected_download_error_is_never_shown(make_server):
    server, _ = make_server(history="part", download=FakePortal(fail_with=RuntimeError("token abc123 expired")))
    data = call(server, {"start_date": "2025-03-01", "end_date": "2025-12-01"}).structured_content
    assert "abc123" not in str(data) and "RuntimeError" in str(data["warnings"])


def test_get_config_shows_the_config_without_the_local_section(make_server):
    data = call(make_server()[0], {}, tool="get_config").structured_content
    assert "local" not in data and "work_folder" not in str(data)
    assert data["filtering"]["od"] == {"min": 5, "max": 40} and data["dates_to_exclude"] == ["250920"]


def test_a_config_change_made_through_the_server_changes_what_the_next_request_returns(make_server, tmp_path):
    server, _ = make_server()
    day = "2025-03-10"
    one_day = {"start_date": day, "end_date": day}
    assert call(server, one_day).structured_content["totals"]["os"]["samples"] > 0
    changed = call(server, {"changes": {"dates_to_exclude": ["250310"]}}, tool="update_config").structured_content
    assert changed["changed"] == [{"path": "dates_to_exclude", "old": ["250920"], "new": ["250310"]}]
    assert (tmp_path / "config.yaml.bak").exists()
    after = call(server, one_day).structured_content
    assert after["totals"]["os"]["samples"] == 0 and after["cleaning"]["excluded_days"] == ["250310"]


def test_a_refused_config_change_is_an_error_result_with_the_reason_and_changes_nothing(make_server, tmp_path):
    server, _ = make_server()
    before = (tmp_path / "config.yaml").read_bytes()
    for changes, reason in (({"local": {"work_folder": "C:/x"}}, "'local' section cannot"),
                            ({"filtering": {"od": {"min": 50, "max": 10}}}, "filtering.od")):
        result = call(server, {"changes": changes}, tool="update_config")
        assert result.is_error and reason in result.content[0].text
    assert (tmp_path / "config.yaml").read_bytes() == before


@pytest.fixture
def stub_drawing(monkeypatch):
    """Replace the drawing of run_report by tiny files, so these tests do not wait for matplotlib."""
    def __run_all(eyes, analysis, graphs_folder, report_folder, on_progress=None):
        Path(graphs_folder).mkdir(parents=True), Path(report_folder).mkdir(parents=True)
        figure = Path(graphs_folder) / "iop_over_time.png"
        figure.write_bytes(b"png")
        (Path(report_folder) / "iop_report.html").write_text("<html></html>", encoding="utf-8")
        if on_progress:
            on_progress(1, 2, "IOP over time, both eyes")
            on_progress(2, 2, "Interactive report")
        return {"full_history": [], "period_comparisons": [], "recent": [str(figure)],
                "report": str(Path(report_folder) / "iop_report.html")}
    monkeypatch.setattr(report_module, "run_all", __run_all)


def test_run_report_takes_no_arguments_and_its_description_tells_the_model_what_it_gets(make_server):
    async def __run():
        async with Client(make_server()[0]) as client:
            return (await client.list_tools()).tools
    tool = next(tool for tool in anyio.run(__run) if tool.name == "run_report")
    assert tool.input_schema.get("properties", {}) == {} and not tool.input_schema.get("required")
    for fact in ("whole history", "links", "gallery", "expires", "get_measurements", "only one report runs"):
        assert fact in tool.description


def test_run_report_returns_links_and_counts_as_structured_content(make_server, stub_drawing):
    server, _ = make_server()
    result = call(server, {}, tool="run_report")
    assert not result.is_error
    data = result.structured_content
    assert data["report"].endswith("/report.html") and data["gallery"].endswith("/gallery.html")
    assert data["report"].startswith("/artifacts/")                 # in memory there is no Host header
    assert data["figures"]["drawn"] == {"full_history": 0, "period_comparisons": 0, "recent": 1}
    assert data["figures"]["files"]["recent"] == ["iop_over_time.png"]


def test_run_report_progress_reaches_the_client_with_a_total_once_the_figures_start(make_server, stub_drawing):
    server, _ = make_server(history="part")
    events = []

    async def __on_progress(progress, total, message):
        events.append((progress, total, message))
    result = call(server, {}, tool="run_report", progress=__on_progress)
    assert not result.is_error
    assert [done for done, _, _ in events] == sorted(done for done, _, _ in events)
    assert events[-1][0] == events[-1][1] and events[-1][2] == "Interactive report"
    assert "portal" in events[0][2].lower()


def test_run_report_on_an_empty_history_is_an_error_result_that_says_why(make_server, stub_drawing):
    server, _ = make_server(history="none", download=FakePortal(fail_with=RuntimeError("down")))
    result = call(server, {}, tool="run_report")
    assert result.is_error and "nothing to report" in result.content[0].text


def test_run_report_contacts_the_portal_from_a_worker_thread_not_on_the_event_loop(make_server, stub_drawing):
    portal = FakePortal()
    server, _ = make_server(history="part", download=portal)
    loop_thread = []

    async def __run():
        loop_thread.append(threading.get_ident())
        async with Client(server) as client:
            return await client.call_tool("run_report", {})
    anyio.run(__run)
    assert len(portal.threads) == 1 and portal.threads[0] != loop_thread[0]
