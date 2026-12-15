"""
Definitions shared by the whole project: the clinical reference levels, the two eyes and
the body postures and reading qualities the device reports.

This module imports nothing from the rest of the project, so every other package can
import it. Anything several modules must agree on belongs here (a value defined in two
places drifts apart); details that belong to a single module (figure sizes, the report's
time grid, date formats) stay in that module.
"""
# Standard libraries
from dataclasses import dataclass

# IOP (mmHg) above which a reading is flagged: the line drawn on every figure and the
# "% above" statistic of the report. Commonly accepted clinical threshold.
IOP_THRESHOLD = 21

# A second reference level, shown only as an extra "% above" line in the distribution figure.
IOP_SECONDARY_THRESHOLD = 18


@dataclass(frozen=True)
class Eye:
    """One eye: `key` is how the config and the data frames name it, `label` is for figures and tables."""
    key: str      # 'od' / 'os'
    label: str    # 'Right Eye (OD)' / 'Left Eye (OS)'
    short: str    # 'OD' / 'OS'


EYES = (
    Eye(key="od", label="Right Eye (OD)", short="OD"),
    Eye(key="os", label="Left Eye (OS)", short="OS"),
)
EYE_KEYS = tuple(eye.key for eye in EYES)


@dataclass(frozen=True)
class Posture:
    """
    A posture as the device reports it (the first part of its `Position` field).

    The device derives the label from the head angle, so the angle range of each posture is
    not defined here: it is observed in the data and kept with the stored readings.
    """
    name: str         # the device's own label, exactly as in the export
    code: str         # one letter, for compact results
    description: str  # what to tell a reader of the data
    color: str        # figure colour, chosen to stand out from the eye lines and the threshold line
    marker: str       # matplotlib marker
    marker_size: int  # matplotlib scatter size
    plotted: bool     # whether the IOP-over-time figure marks it (False: the unmarked rest)


# In the order the device's angle runs, from upright to flat.
POSTURES = (
    Posture(name="Sitting", code="S", description="Seated, upright", color="#5D6D7E",
            marker="o", marker_size=14, plotted=False),
    Posture(name="Reclined", code="R", description="Leaning back", color="#2E8B57",
            marker="o", marker_size=14, plotted=True),
    Posture(name="Lying down", code="L", description="Lying down", color="#7D3C98",
            marker="D", marker_size=26, plotted=True),
)
PLOTTED_POSTURES = tuple(posture for posture in POSTURES if posture.plotted)


@dataclass(frozen=True)
class Quality:
    """
    A reading quality as the device reports it. The export carries it twice, as a label
    ('Excellent') and as a number (`Quality ... raw`); the two always pair one to one. The
    pipeline keeps only the number, and the label is looked up here.
    """
    code: int    # the number in `Quality ... raw`; the smaller, the better
    name: str    # the device's own label, exactly as in the export


QUALITIES = (
    Quality(code=0, name="Excellent"),
    Quality(code=1, name="Good"),
    Quality(code=2, name="Satisfactory"),
)
