"""Tests for definitions/definitions.py, and that the rest of the project reads its values from there."""
# Standard libraries
import dataclasses

# Third party libraries
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import pytest
from matplotlib.colors import is_color_like

matplotlib.use("Agg")  # headless, so the tests also run without a display

# Custom libraries
import plotting.plotter as plotter
from definitions import (
    EYE_KEYS,
    EYES,
    IOP_SECONDARY_THRESHOLD,
    IOP_THRESHOLD,
    PLOTTED_POSTURES,
    POSTURES,
    QUALITIES,
    Posture,
)
from plotting.plotter import plot_distribution_plus_tod_boxplot_between_dates

from tests.helpers import SYNTHETIC_CSV

OS = "Left Eye (OS)"
START, END = "2025-03-01", "2025-06-01"   # inside the synthetic data


# ----------------------------------------------------------------------
# The definitions themselves
# ----------------------------------------------------------------------
def test_the_threshold_is_the_commonly_accepted_21_with_a_lower_secondary_level():
    assert IOP_THRESHOLD == 21
    assert IOP_SECONDARY_THRESHOLD == 18


def test_the_two_eyes_are_right_then_left():
    assert EYE_KEYS == ("od", "os")
    assert [(eye.label, eye.short) for eye in EYES] == [("Right Eye (OD)", "OD"), ("Left Eye (OS)", "OS")]


def test_the_postures_are_the_devices_three_labels_from_upright_to_flat():
    assert [posture.name for posture in POSTURES] == ["Sitting", "Reclined", "Lying down"]
    assert [posture.code for posture in POSTURES] == ["S", "R", "L"]


def test_names_and_codes_are_unique_so_a_code_can_stand_for_a_posture():
    assert len({posture.name for posture in POSTURES}) == len(POSTURES)
    assert len({posture.code for posture in POSTURES}) == len(POSTURES)


def test_every_posture_has_a_usable_colour_and_marker():
    figure, ax = plt.subplots()
    for posture in POSTURES:
        assert is_color_like(posture.color)
        ax.scatter([0], [0], color=posture.color, marker=posture.marker, s=posture.marker_size)  # raises if invalid
    plt.close(figure)


def test_sitting_is_the_only_posture_left_unmarked_on_the_timeline():
    assert [posture.name for posture in POSTURES if not posture.plotted] == ["Sitting"]
    assert [posture.name for posture in PLOTTED_POSTURES] == ["Reclined", "Lying down"]


def test_the_marked_postures_can_be_told_apart():
    assert len({posture.color for posture in PLOTTED_POSTURES}) == len(PLOTTED_POSTURES)
    assert len({posture.marker for posture in PLOTTED_POSTURES}) == len(PLOTTED_POSTURES)


@pytest.mark.parametrize("record, field", [(EYES[0], "label"), (POSTURES[0], "color")])
def test_the_definitions_cannot_be_changed_by_accident(record, field):
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(record, field, "other")


def test_every_posture_in_the_data_has_a_definition(raw_od, raw_os):
    defined = {posture.name for posture in POSTURES}
    assert set(raw_od["Posture"]) <= defined and set(raw_os["Posture"]) <= defined
    assert set(raw_od["Posture"]) == defined      # the synthetic data exercises all three


def test_the_qualities_are_the_devices_three_labels_from_best_to_worst():
    assert [(quality.code, quality.name) for quality in QUALITIES] == [(0, "Excellent"), (1, "Good"), (2, "Satisfactory")]


def test_quality_codes_and_names_are_unique():
    assert len({quality.code for quality in QUALITIES}) == len(QUALITIES)
    assert len({quality.name for quality in QUALITIES}) == len(QUALITIES)


def test_every_quality_in_the_data_has_a_definition_and_the_label_pairs_with_the_code():
    export = pd.read_csv(SYNTHETIC_CSV, sep=";", dtype=str)
    names = {str(quality.code): quality.name for quality in QUALITIES}
    for eye in ("OD", "OS"):
        pairs = export[[f"Quality {eye} raw", f"Quality {eye}"]].dropna().drop_duplicates()
        assert {(code.split(".")[0], label) for code, label in pairs.itertuples(index=False)} == set(names.items())


def test_a_posture_is_a_posture_record():
    assert all(isinstance(posture, Posture) for posture in POSTURES)


# ----------------------------------------------------------------------
# The rest of the project reads them from here
# ----------------------------------------------------------------------
def test_the_distribution_statistics_follow_the_definitions_not_hard_coded_levels(cleaned, tmp_path, monkeypatch):
    _, os_ = cleaned
    monkeypatch.setattr(plotter, "IOP_THRESHOLD", 15)
    monkeypatch.setattr(plotter, "IOP_SECONDARY_THRESHOLD", 12)
    captured = []
    real_close = plt.close
    monkeypatch.setattr(plt, "close", lambda fig=None: (captured.append(fig), real_close(fig)))

    plot_distribution_plus_tod_boxplot_between_dates(os_, OS, START, END, output_path=str(tmp_path))

    window = os_[(os_["Date / Time"] >= START) & (os_["Date / Time"] < pd.Timestamp(END) + pd.Timedelta(days=1))]["IOP"]
    lines = next(t.get_text() for t in captured[0].axes[0].texts if t.get_text().startswith("Samples")).splitlines()
    assert f">12    = {(window > 12).mean() * 100:.1f} %" in lines
    assert f">15    = {(window > 15).mean() * 100:.1f} %" in lines
    assert not [line for line in lines if line.startswith((">18", ">21"))]
    # and the threshold line is drawn where the definition says
    assert 15 in [line.get_ydata()[0] for line in captured[0].axes[1].lines if len(set(line.get_ydata())) == 1]
