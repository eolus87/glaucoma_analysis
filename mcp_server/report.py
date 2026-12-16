"""The logic behind the `run_report` tool: plain Python, no MCP, so it can be tested directly.

It is the server's version of `main_local.py`. One request goes through these steps:
1. make sure the local history reaches today, going to the portal only if it must
2. apply the cleaning from the config and draw every figure plus the interactive report (`analysis.run_all`)
3. publish the figures, the report and a gallery page as one artifact and return links to them

The result holds counts and links only: neither the figures nor the report are ever in it.
"""
# Standard libraries
import html
import tempfile
import threading
from datetime import datetime
from pathlib import Path

# Third party libraries
import pandas as pd

# Custom libraries
from analysis import prepare_eyes, run_all
from artifacts import DEFAULT_RETENTION, create, safe_name, url
from config.config_loader import load_config
from definitions import EYE_KEYS
from preprocessing.preprocessor import clean_measurements
from store import ensure_fresh, load, read_metadata

REPORT_NAME = "report.html"
GALLERY_NAME = "gallery.html"
STAGES = (
    ("full_history", "Full history: weekly box plots, one figure per eye and year"),
    ("period_comparisons", "Medication periods: first and last months compared"),
    ("recent", "Recent months"),
)
REPORT_LOCK = threading.Lock()   # one report at a time: a second call waits and then draws its own


def run_report(store_dir, artifacts_dir, config_path, *, download, host=None, now=datetime.now,
               retention=DEFAULT_RETENTION, on_progress=None, safe_errors=()):
    """Draw every figure of the analysis and the interactive report, and return links to them.

    `download(output_path)` fetches the portal export; it is called only if the local history does not
    reach today. `host` is the Host header of the request, used to build the links (a relative path is
    returned without it). `on_progress(done, total, message)` is called while the portal is used (total
    is None then) and after every figure. Raises ValueError for a request that cannot be answered, with
    a message meant for the model.
    """
    today = now().date()
    cfg = load_config(config_path, today=today)
    with REPORT_LOCK:
        steps = {"refresh": 0}
        refresh = ensure_fresh(store_dir, today, download, now=now, safe_errors=safe_errors,
                               on_progress=__refresh_progress(on_progress, steps))
        metadata = read_metadata(store_dir)
        df_od, df_os = clean_measurements(*load(store_dir), cfg["iop_limits"], cfg["dates_to_exclude"])
        if df_od.empty and df_os.empty:
            raise ValueError("There are no readings after cleaning, so there is nothing to report.")
        eyes = prepare_eyes(df_od, df_os, cfg)

        figure_total = []
        with tempfile.TemporaryDirectory() as folder:
            written = run_all(eyes, cfg["analysis"], Path(folder) / "graphs", Path(folder) / "report",
                              on_progress=__figure_progress(on_progress, steps, figure_total))
            names = __artifact_names(written)
            gallery = __gallery_page(written, names, metadata["last_reading"])
            files = {names[path]: Path(path) for path in names}
            files[REPORT_NAME] = Path(written["report"])
            files[GALLERY_NAME] = gallery
            artifact = create(artifacts_dir, files, retention, now)

    drawn = {stage: len(written[stage]) for stage, _ in STAGES}
    planned = figure_total[0] - 1 if figure_total else sum(drawn.values())
    return {
        "report": __link(host, artifact["id"], REPORT_NAME),
        "gallery": __link(host, artifact["id"], GALLERY_NAME),
        "expires": artifact["expires"],
        "figures": {
            "drawn": drawn,
            "skipped_for_lack_of_readings": planned - sum(drawn.values()),
            "base": __link(host, artifact["id"], ""),     # ends with "/": base + file name is the link of a figure
            "files": {stage: [names[path] for path in written[stage]] for stage, _ in STAGES},
        },
        "windows": {
            "recent_months": cfg["analysis"]["recent_months"],
            "period_edge_months": cfg["analysis"]["period_edge_months"],
            "last_reading": pd.Timestamp(metadata["last_reading"]).date().isoformat(),
        },
        "data_as_of": refresh["data_as_of"],
        "refresh": {"status": refresh["status"], "next_attempt_after": refresh["next_attempt_after"]},
        "warnings": [refresh["warning"]] if refresh["warning"] else [],
        "note": "Open `report` (interactive) and `gallery` (every figure) in a browser. `figures.files` lists the "
                "PNGs by name, to be fetched from `figures.base`. None of it is in this reply; for numbers use get_measurements.",
    }


def __refresh_progress(on_progress, steps):
    """Pass the portal steps on without a total: the figures that follow have not been counted yet."""
    def __report(done, total, message):
        steps["refresh"] = max(steps["refresh"], done)
        if on_progress:
            on_progress(done, None, message)
    return __report


def __figure_progress(on_progress, steps, figure_total):
    """Continue the progress count after the portal steps so it only ever goes up."""
    def __report(done, total, message):
        if not figure_total:
            figure_total.append(total)
        if on_progress:
            on_progress(steps["refresh"] + done, steps["refresh"] + total, message)
    return __report


def __artifact_names(written):
    """Map every figure path to a file name the artifact store accepts, with no two the same."""
    names, used = {}, {REPORT_NAME, GALLERY_NAME}
    for stage, _ in STAGES:
        for path in written[stage]:
            stem = safe_name(Path(path).stem)[:90]
            name, count = f"{stem}.png", 1
            while name in used:
                count += 1
                name = f"{stem}_{count}.png"
            used.add(name)
            names[path] = name
    return names


def __gallery_page(written, names, last_reading):
    """A page with every figure, grouped by stage. The images are separate files next to it."""
    sections = []
    for stage, heading in STAGES:
        figures = "\n".join(
            f'<figure><figcaption>{html.escape(Path(path).stem.replace("_", " "))}</figcaption>'
            f'<img src="{html.escape(names[path])}" loading="lazy" alt="{html.escape(Path(path).stem)}"></figure>'
            for path in written[stage]
        )
        sections.append(f"<h2>{html.escape(heading)}</h2>\n{figures or '<p>No figure: no readings in these windows.</p>'}")
    return (
        '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8"><title>IOP figures</title>'
        "<style>body{font-family:sans-serif;margin:1.5rem;max-width:1400px}figure{margin:0 0 2rem}"
        "figcaption{font-size:.9rem;color:#444;margin-bottom:.3rem}img{max-width:100%;height:auto}</style></head>"
        f"<body><h1>IOP figures</h1><p>Last reading: {html.escape(str(pd.Timestamp(last_reading).date()))}. "
        f'<a href="{REPORT_NAME}">Interactive report</a></p>\n' + "\n".join(sections) + "\n</body></html>\n"
    )


def __link(host, artifact_id, name):
    """An absolute link built from the Host header the client used, or a relative path if there is none."""
    try:
        return url(host, artifact_id, name)
    except ValueError:
        return f"/artifacts/{artifact_id}/{name}"
