"""The MCP server: tool registration and the bridge between the async protocol and the blocking code.

The tools themselves are in `mcp_server/measurements.py`, `mcp_server/report.py` and `mcp_server/config_tools.py`. This module gives them names and
descriptions (the model's only manual), runs them in a worker thread (Playwright's sync API cannot
run on the event loop), and forwards the progress of a portal download to the client.
"""
# Standard libraries
import functools
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

# Third party libraries
import anyio
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError

# Custom libraries
from artifacts import DEFAULT_RETENTION
from mcp_server import config_tools, measurements, report

logger = logging.getLogger(__name__)

INSTRUCTIONS = (
    "Home-tonometry (intraocular pressure, IOP) readings of one patient, both eyes: od = right, os = left. "
    "The server keeps the full history locally and contacts the measuring device's portal by itself when a "
    "request needs data it does not have. Tools return summary numbers and links to files; fetch a link and "
    "process the file with code when you need the individual readings."
)


def create_server(store_dir, artifacts_dir, config_path, download=None, retention=DEFAULT_RETENTION, now=datetime.now):
    """Build the MCP server.

    `store_dir` holds the local history, `artifacts_dir` the files the tools hand out by link, and
    `config_path` the analysis config. `download(output_path)` fetches the portal export; by default it is
    the Playwright downloader, which reads the portal credentials from the server's own environment, and
    its failure screenshots stay under `store_dir`. `now` is the clock.
    """
    if download is None:
        download, safe_errors = __portal_download(store_dir)
    else:
        safe_errors = ()
    server = MCPServer("glaucoma-iop", instructions=INSTRUCTIONS)

    @server.tool()
    async def get_measurements(ctx: Context, start_date: str, end_date: str,
                               eye: Literal["both", "od", "os"] = "both") -> dict[str, Any]:
        """Summarise the patient's IOP readings between two dates and link to the readings behind them.

        Dates are written YYYY-MM-DD and both are included. An end date in the future is moved back to
        today (the result says so). If the local history does not reach end_date the server updates it from
        the portal first, which can take a minute; if that fails it answers from the history it has and
        puts the reason in `warnings`. Check `data_as_of`, the last day with readings.

        The summary is one row per day for windows of up to 90 days, one row per week (Monday to Sunday,
        labelled by its Monday) for longer ones; `window.granularity` says which. Rows follow
        `summary.columns`, for each requested eye (`summary.od`, `summary.os`). Days or weeks without
        readings have no row. Statistics are rounded to one decimal; `totals` covers the whole window.

        `files.links` points to the readings of the window as readings.csv and readings.json (for code:
        download them and use pandas or json) and readings.html (a table for a person). Codes in them
        (posture, quality) are decoded by `dictionaries`. Quality 0 is the best. The readings are never in
        this reply, so you can look at them only by fetching the link.

        eye: "both" (default), "od" (right eye) or "os" (left eye).
        """
        headers = ctx.headers
        host = headers.get("host") if headers else None
        loop_progress = functools.partial(__send_progress, ctx)
        call = functools.partial(
            measurements.get_measurements, store_dir, artifacts_dir, config_path, start_date, end_date, eye,
            download=download, host=host, now=now, retention=retention, on_progress=loop_progress,
            safe_errors=safe_errors,
        )
        try:
            return await anyio.to_thread.run_sync(call)
        except ValueError as error:      # a request that cannot be answered: its message is written for the model
            raise ToolError(str(error)) from error

    @server.tool()
    async def run_report(ctx: Context) -> dict[str, Any]:
        """Draw every figure of the analysis and the interactive report, and link to them for the user.

        Takes no arguments: it covers the whole history with the current config, like running the analysis
        locally. It first updates the history from the portal if it does not reach today (a failure there
        becomes a warning and the local history is used), then draws the full history as weekly box plots,
        the first and last months of every medication period, and the most recent months. It takes from a
        few seconds to a few minutes and reports progress per figure; only one report runs at a time.

        The reply holds counts and links only, never the images or the report. `report` is the interactive
        report and `gallery` a page with every figure; both are for the user to open in a browser. The PNGs
        are listed by name in `figures.files` and can be fetched from `figures.base`. The links expire on
        `expires`. For numbers you can reason about use get_measurements instead.
        """
        headers = ctx.headers
        host = headers.get("host") if headers else None
        call = functools.partial(
            report.run_report, store_dir, artifacts_dir, config_path, download=download, host=host, now=now,
            retention=retention, on_progress=functools.partial(__send_progress, ctx), safe_errors=safe_errors,
        )
        try:
            return await anyio.to_thread.run_sync(call)
        except ValueError as error:
            raise ToolError(str(error)) from error

    @server.tool()
    async def get_config() -> dict[str, Any]:
        """Read the analysis configuration that every other tool uses.

        Sections: `filtering` (plausibility limits per eye in mmHg; readings outside them are dropped from every
        result), `display_limits` (y-axis range of figures only, nothing is removed), `dates_to_exclude`
        (days dropped from everything, as YYMMDD), `medication_periods` (treatment history per eye: start,
        end, label, optional washout; "today" as an end means the ongoing period), `events` (one-off dated
        events per eye, [YYMMDD, label]) and `analysis` (how many months the figures cover). Eyes are
        `od` (right) and `os` (left). The server's own settings (the `local` section) are not shown.
        """
        return await __run_config(config_tools.read_config, config_path)

    @server.tool()
    async def update_config(changes: dict[str, Any]) -> dict[str, Any]:
        """Change the analysis configuration, only when the user asks for it.

        `changes` is a partial update whose top-level keys are config sections (see get_config). A mapping is
        merged into the existing one key by key, so {"filtering": {"od": {"max": 35}}} changes only that limit;
        a list (periods, events, excluded days) is replaced as a whole, so send the complete list; null removes
        a key. The change is checked first and refused with the reason if the config would not be valid; the
        previous file is kept as a backup. It takes effect for every later request, and it changes what the
        tools return: for example the plausibility limits and excluded days decide which readings are counted.
        Returns what changed (path, old, new) and the config as it is now.
        """
        return await __run_config(config_tools.update_config, config_path, changes)

    return server


async def __run_config(function, *arguments):
    """Run a blocking config function off the event loop; a refusal is shown to the model, other errors are not."""
    try:
        return await anyio.to_thread.run_sync(function, *arguments)
    except ValueError as error:
        raise ToolError(str(error)) from error


def __send_progress(ctx, done, total, message):
    """Called from the worker thread: pass a progress step to the client. A failure to report never stops the work."""
    try:
        anyio.from_thread.run(ctx.report_progress, done, total, message)
    except Exception:
        logger.debug("Progress notification not delivered", exc_info=True)


def __portal_download(store_dir):
    """The real portal downloader and the exception type whose message is safe to show (it is scrubbed)."""
    from download_measurements import DownloadError, download_measurements   # loads the credentials from .env
    return functools.partial(download_measurements, screenshot_dir=str(Path(store_dir) / "failures")), (DownloadError,)
