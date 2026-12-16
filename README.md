# Home-tonometry (IOP) analysis pipeline

[![Tests](https://github.com/eolus87/glaucoma_analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/eolus87/glaucoma_analysis/actions/workflows/ci.yml)

**[Live demo](https://eolus87.github.io/glaucoma_analysis/)**: the interactive report, built from synthetic data and opened in your browser. · **[Discovery note](docs/discovery-note.md)**: the problem, constraints and decisions.

A config-driven Python pipeline that turns a clinic portal's raw home-tonometry
export into a folder of figures and an interactive report a clinician can read.
It logs in to the portal, downloads the data, cleans it, and compares
intra-ocular pressure (IOP) across treatment periods for each eye.

**Tested with the [iCare HOME2 tonometer](https://www.icare-world.com/us/product/icare-home2/)** and the export from its iCare clinic portal. Other devices or portals are untested and would need changes to the
parser and the download step. This project is independent and not affiliated
with or endorsed by iCare.

> **Licence:** [MIT](LICENSE). **Not a medical device.** This tool visualises measurements; it makes no
> diagnosis and gives no treatment advice. Any example data in this repository
> is synthetic. Real data stays on the owner's machine.

## Result

One command takes the portal export (or a fresh download) and writes, into one
folder per analysis:

- PNG figures: IOP over time for both eyes, daily median/IQR/max lines, and
  per-period distribution and time-of-day box plots.
- A single self-contained HTML report (works offline): a weekly explorer
  and a comparison of user-defined medication periods for each eye.

All figures below come from the bundled **synthetic** dataset (invented
readings, fictional "Drug A" / "Drug B" treatments), not from real patient data.

**Daily summary**: daily median with its IQR band, daily IQR and daily maximum,
with treatment events marked. Here the pressure drops when Drug A starts, rises
during a washout and drops again on the combination.

![Daily median, IQR and maximum IOP](docs/images/daily_stats_lines_left_eye.png)

**Distribution and time of day** for one treatment period.

![IOP distribution and time-of-day box plots for the Drug A period](docs/images/distribution_and_time_of_day_drug_a.png)

**Interactive report** (a single HTML file, works offline): a weekly explorer and
a side-by-side comparison of treatment periods with per-period statistics and trend.

![Report: medication period comparison](docs/images/report_medication_periods.png)

![Report: weekly explorer](docs/images/report_weekly_explorer.png)

## Problem and constraints

The source is the iCare HOME2 home tonometer, whose readings reach the clinic
through a vendor portal, not an API. The data it produces is not analysis-ready:

- **No API.** The only way to get the data is to log in and click through the
  portal, so the download is automated with a headless browser (Playwright).
- **Awkward export format.** Semicolon-separated CSV; both eyes in one row with
  separate pressure and quality columns; the patient's posture and angle packed
  into one text field; identifying columns that must never reach an output.
- **Imperfect measurements.** Implausible readings, days that are known to be
  corrupted, and irregular timing between readings.
- **Sensitive data.** Health data and portal credentials. Nothing personal may
  live in the repository: credentials come from a git-ignored `.env`, and
  personal settings from a git-ignored `config/config.yaml`.
- **Reusable by someone else.** The person running it should only ever edit a
  config file, never the code.

## Architecture

```mermaid
flowchart LR
    Portal["Clinic portal<br/>(no API)"] -->|"Playwright download<br/>(optional)"| Raw["local.work_folder/*.csv<br/>raw export"]
    Manual["Manual export"] --> Raw
    Cfg["config.yaml + .env<br/>(git-ignored)"] --> Main
    Raw --> Main["main_local.py<br/>local entry point"]
    Main --> Pre["preprocessing<br/>parse, split eyes,<br/>limits, excluded days"]
    Pre --> Der["derived/<br/>cleaned CSVs"]
    Pre --> An["analysis<br/>which figures, in which order"]
    An --> Plot["plotting<br/>matplotlib / seaborn"]
    An --> Rep["reporting<br/>plotly.js, single HTML"]
    Plot --> G["graphs/<br/>PNG figures"]
    Rep --> R["report/<br/>iop_report.html"]
```

One folder per analysis (`local.work_folder`): the raw export sits in its root, and
everything generated goes into `graphs/`, `derived/` and `report/`.

## Implementation

| Part | What it does |
| --- | --- |
| `download_measurements.py` | Logs in to the portal with Playwright and saves the CSV. On failure it saves a screenshot next to the data to make selector breakage easy to diagnose. |
| `config/` | `config_loader.py` loads and validates the YAML. Bad dates, malformed periods and inconsistent limits are rejected at startup with a message that names the key. |
| `preprocessing/` | Parses the export, splits the two eyes, applies plausibility limits and excluded days once, so every output uses the same cleaned data. |
| `definitions/` | What several modules must agree on, in one place: the 21 mmHg threshold (and the secondary 18 shown in the distribution figure), the two eyes, and the device's three postures with their colour and marker on the figures, and its three reading qualities (code and label). It imports nothing from the rest of the project. |
| `store/` | The local history of the readings, for the server. A portal export is anonymised as it is ingested (identity, serial and comment columns never reach the store) and merged into one time-ordered file without duplicates, with a small metadata file beside it (device type, posture dictionary with the angle range seen so far, quality dictionary, counts, first and last reading). Both files are replaced atomically. `store/refresh.py` decides when the portal must be contacted again: only when the store holds nothing as recent as the requested end date, never within 24 hours of a successful download or 1 hour of a failed one, one download at a time, and with the local data served (and a warning) if the portal fails. |
| `analysis/summaries.py` | Built on the shared `describe` statistics (in `preprocessing/`: samples, days, mean, median, std, min, quartiles, IQR, P95, max, share above 18 and 21 mmHg, low-quality count), which the figure legends use too, so figures and server summaries can never disagree. Builds the per-day (up to 90 days) or per-week summary tables and the readings files (CSV, JSON, HTML). |
| `artifacts/` | Files the server hands to the user by link, outside the model's context: a folder per random 128-bit id, a manifest that lists what may be served, and deletion after a retention period (15 days by default). |
| `mcp_server/` | The server's web layer. `access.py` checks every request (Host header always, optional client-address filter); `files.py` serves artifact files under a strict content policy. `measurements.py` is the logic of the `get_measurements` tool (dates, refresh, cleaning, per-day or per-week summary, links to the readings files); `report.py` is the logic of the `run_report` tool (refresh if needed, clean, draw every figure and the report, publish the report, a gallery page and the PNGs as one artifact; one report at a time); `server.py` registers the tools with their descriptions for the model, runs them off the event loop and forwards progress. `config_tools.py` reads and changes the config for the `get_config` / `update_config` tools: the `local` section is never shown or changed, a change is checked by the normal loader on a copy before anything is written, one backup is kept and the file's comments stay. |
| `analysis/` | The workflow shared by every entry point: which figures are drawn for the full history, the medication periods and the most recent months, plus the report. It takes loaded, cleaned readings and returns the files it wrote, with optional progress callbacks. `main_local.py` is a thin caller of it. |
| `plotting/` | All static figures. Each returns the path of the PNG it saved, or `None` when the window has no readings. |
| `reporting/` | The interactive HTML report: Python prepares compact JSON, plotly.js draws it in the browser (embedded, no internet needed). |

Design choices worth knowing:

- **Everything is configuration.** Thresholds, treatment periods, one-off events and
  excluded days are data, not code. A period is defined once; its start is annotated
  on the plots automatically.
- **One cleaning step.** Filtering and day exclusion happen once, up front, rather
  than separately inside each plot.
- **Reproducible install.** Dependencies are locked with `uv`.

## Failures and fixes

Problems found while preparing this repository for handover, and what was done:

- **Personal values in code.** Early versions hardcoded file paths, clinical
  thresholds and dates. They moved into a validated config with a documented
  example file.
- **Excluded days leaked into the report.** The "drop corrupted days" setting was
  not applied to every output, and the report's interpolated grid invented values
  for days with no readings. Cleaning now happens once up front, and the grid
  only covers days that have real readings.
- **Midnight boundary.** An analysis ending "today" silently dropped today's
  readings because dates compare at midnight. The `today` keyword now includes
  the whole day.
- **Browser dependency.** A fresh machine fails at the download step until the
  Playwright browser is installed; this is now an explicit step in the runbook.

The first three are covered by regression tests (see [Tests](#tests)).

## Limitations and next steps

- **One device, one portal.** It is tested only with the iCare HOME2 export. The parser
  expects that export's columns, and the download step drives that portal's pages. Another
  device or portal needs a new parser and a new download step.
- **The download is the fragile part.** Playwright finds elements by their labels and a
  few element ids (the country selector and the chart's export button). A redesign of the
  portal can break it. It saves a screenshot on failure, and putting the CSV in
  `local.work_folder` by hand bypasses it. It cannot be tested in CI, because it needs real
  credentials, so only the analysis is covered by tests.
- **Descriptive statistics only.** The report gives per-period statistics and a linear
  trend with a 95% confidence interval. It runs no significance test between treatment
  periods, so a visible difference between two periods is not tested for chance.
- **Cleaning is rule-based.** Fixed plausibility limits and a hand-written list of
  corrupted days. Nothing detects new outliers on its own.
- **Next:** replace the pandas `inplace=True` calls in `preprocessing/` (pandas has
  deprecated them, and the test configuration currently silences the warning); add a
  parser test against a second, deliberately changed export so a column change fails
  loudly; add a significance test between treatment periods; put a parser interface in front of the export
  format so another device is a new class, not a rewrite.

## Runbook

Requirements: Python 3.11 or newer and [uv](https://docs.astral.sh/uv/).

### First run: the synthetic demo

No portal account and no data needed. The repository ships a synthetic export, and
`config/config.example.yaml` points at it:

```bash
uv sync                                            # install locked dependencies
cp config/config.example.yaml config/config.yaml
uv run python main_local.py                              # analyses the bundled synthetic data
```

Outputs appear in `examples/synthetic/{graphs,derived,report}/`. To regenerate the
data (or change the seed), run `uv run python examples/generate_synthetic_data.py`.
The generator uses a simple model (baseline, daily cycle, treatment effect, posture
effect, noise) and deliberately includes sensor glitches and one corrupted day, so
the plausibility limits and `dates_to_exclude` have something to catch.

### Your own data

1. In `config/config.yaml`, set `local.work_folder` to a new folder for this analysis and
   replace the filter limits, treatment periods and events with your own.
2. Get the export into that folder, either:
   - **by hand:** put the CSV from the portal in `local.work_folder`; or
   - **automatically:** set `local.download_fresh_csv: true`, then do this once per machine:

     ```bash
     uv run playwright install chromium   # the browser the download drives
     cp .env.example .env                 # then fill in the portal login
     ```
3. `uv run python main_local.py`

`config/config.yaml` and `.env` are git-ignored; the `*.example` files are
tracked. To use another config: `uv run python main_local.py --config path/to/config.yaml`.

**One folder per analysis.** Create a new `local.work_folder` for each analysis:

```
<work_folder>/
  *.csv      raw export (downloaded, or placed here by hand);
             if there are several, the most recently modified is analysed;
             none is an error
  graphs/    PNG figures
  derived/   cleaned CSVs
  report/    iop_report.html
```

**When something breaks**

| Symptom | Likely cause and fix |
| --- | --- |
| `No .csv file found in ...` | Put an export in `local.work_folder`, or set `local.download_fresh_csv: true`. |
| Download step fails | The portal changed or login failed. Check `download_failure.png` next to the data, and run `uv run python download_measurements.py <path> --headed` to watch it. |
| `Executable doesn't exist` | Run `uv run playwright install chromium`. |
| Config error at startup | The message names the offending key. Compare with `config/config.example.yaml`. A config from before the `local:` section is rejected with a hint on where each old key went. |

## Configuration reference

Quote all dates in the YAML so they are not parsed as numbers.

| Key | Purpose |
| --- | --- |
| `local.work_folder` | One folder per analysis (see above). Only `main_local.py` reads the `local` section. |
| `local.download_fresh_csv` | If `true`, downloads the latest CSV into `<work_folder>/measurements.csv` before analysing. Needs `ICARE_EMAIL`, `ICARE_PASSWORD` and `ICARE_COUNTRY` (the country chosen on the portal login page) in `.env`. |
| `analysis.recent_months` | Months back from the latest reading covered by the "most recent" figures: IOP over time (both eyes), daily stats lines and daily box plots. Default 3. Not part of `local`, so other tools can share it. |
| `analysis.period_edge_months` | For every medication period that is not a washout, the first and the last N months are compared as a histogram + time-of-day box plot. A period too short for both windows (under 2N months) is plotted once, whole. Default 2. |
| `filtering.od` / `filtering.os` | Plausibility limits per eye, each with `min` and `max` (mmHg). Readings outside them are dropped; a limit that is missing or `0` filters nothing. |
| `display_limits.od` / `display_limits.os` | Y-axis range of the figures per eye, each with `min` and `max` (mmHg). Display only: nothing is removed from the data, the statistics or the report, so a reading outside the range is just not drawn. A missing bound fits the data. The IOP-over-time figure shares one axis, so it spans both eyes' ranges. |
| `dates_to_exclude` | Days to drop from every analysis and output, `YYMMDD`. |
| `medication_periods.od` / `.os` | Treatment periods, each `{start, end, label}` with an optional `washout: true`. Use `today` as the end of the ongoing period; gaps between periods are allowed. The start of each period is drawn on the plots with its label, the HTML report compares the periods, and `main_local.py` plots the first and last `analysis.period_edge_months` months of every period that is not a washout. |
| `events.od` / `events.os` | One-off clinical events `[YYMMDD, label]` drawn as vertical markers per eye (a surgery, a laser session, a trip). An event on the day a period starts replaces that period's automatic label. |

## Outputs

- **`derived/`**: `measurements_od_filtered.csv`, `measurements_os_filtered.csv`
  (the cleaned, eye-split data).
- **`graphs/`**:
  - `weekly_box_plot_<eye>_<start>_to_<end>.png`: the full history as one box per ISO
    week, one figure per eye and ISO year (whole weeks, Monday to Sunday; the current
    year stops at the last day with data).
  - `combined_dist_box_<eye>_<start>_to_<end>_<period>_<window>.png`: histogram and
    time-of-day box plot, with the 21 mmHg threshold marked, for the first and last
    `analysis.period_edge_months` months of every medication period (a period too short
    for both windows is plotted once, whole). Periods marked `washout: true` are skipped.
  - The last `analysis.recent_months` months of data: `iop_vs_time_both_eyes_raw_<start>_to_<end>.png` (both
    eyes), and per eye `daily_stats_lines_<eye>_...png` (daily median with its IQR
    band, daily IQR, daily maximum) and `daily_box_plot_<eye>_...png` (one box per day).
- **`report/iop_report.html`**: weekly explorer and medication-period comparison
  (statistics, time-of-day profile, box plots, linear trend) for both eyes.

## Tests

The suite uses [pytest](https://docs.pytest.org/) and runs entirely on the bundled
synthetic data, so it needs no portal access, no credentials and no real health data.
`uv run` installs the test dependency (the `dev` group) automatically.

```sh
uv run pytest                              # the whole suite, a couple of seconds
uv run pytest tests/test_config_loader.py  # one file
uv run pytest -k today -v                  # tests whose name contains "today"
```

The same suite runs on every push and pull request through GitHub Actions (Python 3.11
and 3.13), followed by an end-to-end run of the whole pipeline on the synthetic data.

The first three entries under [Failures and fixes](#failures-and-fixes) have tests that
fail if the problem comes back (the browser dependency is an install step, so it
cannot be unit-tested):

| Bug | What is asserted | Tests |
|---|---|---|
| Bad configuration reaches the pipeline | Malformed or impossible dates (such as `2025-02-30`), malformed periods and inconsistent limits are rejected, and the error names the offending key. | `test_config_loader.py` |
| Plausibility limits | A missing or `0` limit filters nothing, limits are inclusive, and the known glitches in the synthetic export are removed exactly. | `test_config_loader.py`, `test_preprocessor.py` |
| Excluded days leaked into the report | An excluded day is gone from the cleaned data of both eyes, the report grid, the weekly payload and the period statistics. | `test_preprocessor.py`, `test_html_report.py` |
| The grid invented values | The grid has no rows on days without readings or on excluded days, and every grid day has a real reading. | `test_html_report.py` |
| Midnight boundary | `today` resolves to the end of today, and a reading late on the last day survives a period that ends `today`. | `test_config_loader.py`, `test_html_report.py` |

How the tests are built:

- **One fixture dataset.** `tests/helpers.py` records the facts about the synthetic
  export (how many glitches it contains, which day is corrupted, which days have no
  readings). If the generator changes, the tests fail loudly instead of drifting.
- **Real files, no mocks.** Config tests write a small YAML to a temporary folder
  (the `write_config` fixture in `tests/conftest.py`) and run the real loader.
- **Fixed clock.** `load_config(path, today=...)` takes the date as a parameter, so
  the `today` tests give the same answer on any day.
- **Tests that can fail.** Several tests exist only to show the bug is real, for
  example that the raw interpolated grid does invent rows on the gap days. Each guard
  was also checked by reintroducing its bug and confirming the suite went red.

## Repository layout

```
main_local.py                  Local entry point: config, optional download, load, clean, then analysis.run_all.
definitions/definitions.py       Shared definitions: IOP thresholds, eyes, postures (with their figure style), qualities.
analysis/summaries.py          Per-day/per-week tables and readings files (statistics: preprocessing.describe).
artifacts/artifacts.py         Artifact folders: random ids, listed files only, expiry and cleanup, links.
mcp_server/access.py           Host check and optional client-IP filter for every request.
mcp_server/files.py            The GET /artifacts/{id}/{file} route.
mcp_server/config_tools.py       Read and safely change the config (get_config / update_config).
mcp_server/measurements.py     Logic of the get_measurements tool.
mcp_server/report.py           Logic of the run_report tool (report + gallery + figures as one artifact).
mcp_server/server.py           MCP server: tool registration, worker thread, progress.
store/store.py                 Anonymising ingestion and merge of portal exports, load, metadata.
store/refresh.py               When to re-download from the portal: date coverage, waits, failure fallback.
analysis/analysis.py           Shared workflow: the figures and the report, with progress callbacks.
config/config_loader.py        Loads and validates the YAML configuration.
config/config.example.yaml     Documented example configuration (copy it).
download_measurements.py             Downloads the CSV from the portal (Playwright).
preprocessing/preprocessor.py  Parsing, plausibility limits, excluded days.
plotting/plotter.py            Static figure generation.
reporting/                     Interactive HTML report (Python + template).
examples/                      Synthetic demo data and its generator.
docs/images/                   Figures used in this README.
docs/discovery-note.md         Problem, constraints, decisions and what was not built.
docs/demo/index.html           Landing page of the live demo (explains the data is synthetic).
.github/workflows/ci.yml       Continuous integration: tests, a pipeline run and output checks.
.github/workflows/pages.yml    Builds the report from synthetic data and publishes the live demo.
tests/                         pytest suite and its shared fixtures (synthetic data only).
pyproject.toml / uv.lock       Dependencies and lockfile (uv).
LICENSE                        MIT.
```

The `# %%` comments in `main_local.py` are
[Spyder cell separators](https://docs.spyder-ide.org/current/panes/editor.html#code-cells),
so the script can be run cell by cell as well as end to end.

## Links and licence

- [iCare HOME2 tonometer](https://www.icare-world.com/us/product/icare-home2/): the device this was tested with (manufacturer page).
- Source: [github.com/eolus87/glaucoma_analysis](https://github.com/eolus87/glaucoma_analysis).
- Licence: MIT, see [LICENSE](LICENSE).
