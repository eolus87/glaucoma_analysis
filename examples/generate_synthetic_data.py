"""
Generate a fully synthetic home-tonometry export for demos and the README.

The file mimics the structure of the real portal export (semicolon-separated,
one eye per row, a quick right-eye + left-eye pair per measurement session,
posture and angle in one text field) but every value is invented: pressures
come from a simple model, the identity columns are dummies, and the
"medications" are fictional.

Model (per eye): baseline + diurnal cycle + medication effect + slow daily
variation + posture effect + measurement noise. The treatment timeline is the
one described in config/config.example.yaml.

Usage:
    uv run python examples/generate_synthetic_data.py
    uv run python examples/generate_synthetic_data.py --out some/folder/measurements.csv --seed 7
"""
# Standard libraries
import argparse
import os

# Third party libraries
import numpy as np
import pandas as pd

START, END = "2025-01-01", "2026-06-30"

# Share of measurement sessions that start in each hour of the day (0-23).
HOUR_WEIGHTS = np.array([1, 1, 1, 1, 1, 2, 5, 7, 6, 5, 5, 4,
                         4, 6, 5, 4, 5, 5, 5, 7, 7, 7, 6, 3], dtype=float)

# Fictional treatment timeline: (first day, target change in mmHg for the left eye).
# The right eye responds with RIGHT_EYE_SCALE of the effect.
TIMELINE = [
    ("2025-01-01", 0.0),    # no medication
    ("2025-04-01", -4.0),   # Drug A
    ("2025-08-01", 0.0),    # no medication (washout)
    ("2025-09-16", -6.0),   # Drug A + Drug B
    ("2026-02-01", -3.5),   # Drug B
]
PROCEDURE_DAY, PROCEDURE_EFFECT = "2026-01-15", -1.5   # one-off procedure, left eye only
RIGHT_EYE_SCALE = 0.75
ONSET_DAYS = 4.0        # medication effects build up exponentially over a few days

BASELINE = {"OD": 16.0, "OS": 19.5}
POSTURE = {  # name: (share, angle range, mmHg added)
    "Sitting": (0.70, (-10, 9), 0.0),
    "Reclined": (0.26, (-74, -11), 1.0),
    "Lying down": (0.04, (-88, -75), 3.0),
}
CORRUPTED_DAY = "2025-09-20"          # a day with garbage readings (use dates_to_exclude)
MISSING_DAYS = ["2025-02-14", "2025-06-03", "2025-06-04", "2025-06-05", "2025-06-06", "2025-06-07", "2025-11-23"]
N_OUTLIERS = 14                       # implausible readings (use filtering limits)

COLUMNS = ["Date / Time", "Device type", "Device name", "Patient ID", "First name", "Last name",
           "National ID", "IOP (OD)", "Quality OD", "Quality OD raw", "OD Comment", "IOP (OS)",
           "Quality OS", "Quality OS raw", "OS Comment", "Position"]
QUALITY_LABELS = {0: "Excellent", 1: "Good", 2: "Satisfactory"}


def medication_effect(days):
    """Smoothed medication effect (left-eye scale) for each day in `days`."""
    target = np.zeros(len(days))
    for first_day, value in TIMELINE:
        target[days >= pd.Timestamp(first_day)] = value
    alpha = 1 - np.exp(-1 / ONSET_DAYS)
    effect = np.zeros(len(days))
    for i in range(1, len(days)):
        effect[i] = effect[i - 1] + (target[i] - effect[i - 1]) * alpha
    effect[days >= pd.Timestamp(PROCEDURE_DAY)] += PROCEDURE_EFFECT
    return effect


def daily_variation(rng, n, phi=0.7, sd=1.0):
    """Slow day-to-day drift (AR(1))."""
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + rng.normal(0, sd * np.sqrt(1 - phi ** 2))
    return x


def sample_posture(rng):
    names = list(POSTURE)
    name = rng.choice(names, p=[POSTURE[n][0] for n in names])
    low, high = POSTURE[name][1]
    if name == "Reclined":      # most reclined readings sit near the shallow end
        angle = int(np.clip(rng.normal(-18, 12), low, high))
    else:
        angle = int(rng.integers(low, high + 1))
    return name, angle


def generate(seed=42):
    rng = np.random.default_rng(seed)
    days = pd.date_range(START, END)
    drug = medication_effect(days)
    drift = {eye: daily_variation(rng, len(days)) for eye in ("OD", "OS")}
    hour_p = HOUR_WEIGHTS / HOUR_WEIGHTS.sum()
    rows = []

    for i, day in enumerate(days):
        if day.strftime("%Y-%m-%d") in MISSING_DAYS:
            continue
        corrupted = day.strftime("%Y-%m-%d") == CORRUPTED_DAY
        n_sessions = int(np.clip(round(rng.normal(8, 2.5)), 3, 14))
        for _ in range(n_sessions):
            hour = int(rng.choice(24, p=hour_p))
            start = day + pd.Timedelta(hours=hour, minutes=int(rng.integers(0, 60)), seconds=int(rng.integers(0, 60)))
            posture, angle = sample_posture(rng)
            for eye, offset in (("OD", 0), ("OS", int(rng.integers(8, 40)))):
                if offset and rng.random() < 0.11:           # posture occasionally changes mid-session
                    posture, angle = sample_posture(rng)
                scale = RIGHT_EYE_SCALE if eye == "OD" else 1.0
                diurnal = 1.5 * np.cos(2 * np.pi * (hour - 5) / 24)
                iop = (BASELINE[eye] + diurnal + scale * drug[i] + drift[eye][i]
                       + scale * POSTURE[posture][2] + rng.normal(0, 0.8))
                if corrupted:
                    iop = iop + 12 + rng.normal(0, 6)
                quality = int(rng.choice([0, 1, 2], p=[0.96, 0.035, 0.005]))
                rows.append({
                    "t": start + pd.Timedelta(seconds=offset), "eye": eye,
                    "iop": int(round(max(iop, 4))), "quality": quality,
                    "position": f"{posture} {angle}°",
                })

    df = pd.DataFrame(rows).sort_values("t").reset_index(drop=True)

    # Implausible readings (sensor glitches) to demonstrate the plausibility limits.
    glitch = rng.choice(df.index, size=N_OUTLIERS, replace=False)
    df.loc[glitch, "iop"] = rng.choice([0, 1, 2, 58, 63, 71], size=N_OUTLIERS)
    return df


def to_export_format(df):
    """Lay the readings out like the portal export: one eye per row, identity columns dummy."""
    out = pd.DataFrame(index=df.index, columns=COLUMNS)
    out["Date / Time"] = df["t"].dt.strftime("%Y-%m-%dT%H:%M:%S")
    out["Device type"] = "SYNTHETIC"
    out["Device name"] = "SYN-0000"
    out["Patient ID"] = "synthetic-patient-0001"
    out["First name"] = "Synthetic"
    out["Last name"] = "Patient"
    out["Position"] = df["position"]
    for eye in ("OD", "OS"):
        mask = df["eye"] == eye
        out.loc[mask, f"IOP ({eye})"] = df.loc[mask, "iop"].astype(int).astype(str)
        out.loc[mask, f"Quality {eye}"] = df.loc[mask, "quality"].map(QUALITY_LABELS)
        out.loc[mask, f"Quality {eye} raw"] = df.loc[mask, "quality"].astype(str)
    return out.fillna("")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    default_out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "synthetic", "measurements.csv")
    parser.add_argument("--out", default=default_out, help="Where to write the CSV")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    export = to_export_format(generate(args.seed))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    # Same encoding as the portal export: UTF-8 with BOM, Windows line endings.
    export.to_csv(args.out, sep=";", index=False, encoding="utf-8-sig", lineterminator="\r\n")
    print(f"Wrote {len(export)} synthetic readings to {args.out}")
