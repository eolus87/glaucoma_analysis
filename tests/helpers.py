"""Facts about the synthetic data and small helpers shared by the tests.

Import from here, never from conftest.py (pytest loads conftest.py itself, so
importing it again would create a second copy of everything defined in it).
"""
# Standard libraries
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SYNTHETIC_CSV = REPO_ROOT / "examples" / "synthetic" / "measurements.csv"

DELETE = object()  # sentinel for write_config: remove this key from the config

# Facts about the synthetic export (examples/generate_synthetic_data.py, seed 42).
# Tests assert against these, so if the generator changes they fail loudly.
PLAUSIBLE_LIMITS = {"min": 5, "max": 40}                # mmHg, as in config.example.yaml
GLITCHES_OUTSIDE_LIMITS = {"od": 5, "os": 10}           # readings outside PLAUSIBLE_LIMITS
CORRUPTED_DAY = "250920"                                # YYMMDD, the day to exclude
CORRUPTED_DAY_READINGS = {"od": 6, "os": 6}             # raw readings taken that day
CLEANED_READINGS = {"od": 4324, "os": 4320}             # readings left after limits + excluded day
LAST_READING_DAY = "2026-06-30"                         # last day in the export (7 readings per eye)
DAYS_WITHOUT_READINGS = ["2025-02-14", "2025-06-03", "2025-06-04", "2025-06-05",
                         "2025-06-06", "2025-06-07", "2025-11-23"]

# Smallest config that passes validation. Tests copy it and change one thing.
# The event on 2025-04-01 sits on the start of the "Drug A" period on purpose: it must win.
VALID_PERIODS = [
    {"start": "2025-01-01", "end": "2025-04-01", "label": "No medication"},
    {"start": "2025-04-01", "end": "today", "label": "Drug A"},
]
VALID_CONFIG = {
    "local": {"work_folder": "examples/synthetic"},
    "filtering": {"od": dict(PLAUSIBLE_LIMITS), "os": dict(PLAUSIBLE_LIMITS)},
    "dates_to_exclude": [CORRUPTED_DAY],
    "events": {"od": [["250401", "Drug A +"]], "os": [["250401", "Drug A +"]]},
    "medication_periods": {"od": VALID_PERIODS, "os": VALID_PERIODS},
}
