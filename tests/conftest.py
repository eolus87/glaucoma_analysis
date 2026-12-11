"""Shared fixtures for the test suite.

Every test runs against the bundled synthetic data, never real health data.
"""
# Standard libraries
import copy

# Third party libraries
import pytest
import yaml

# Custom libraries
from preprocessing.preprocessor import clean_measurements, load_measurements_from_csv
from tests.helpers import CORRUPTED_DAY, DELETE, PLAUSIBLE_LIMITS, SYNTHETIC_CSV, VALID_CONFIG


@pytest.fixture
def write_config(tmp_path):
    """Return a function that writes a config YAML to a temp file and returns its path.

    The config is VALID_CONFIG with `overrides` applied on top (top-level keys are
    replaced). Pass a key with the value `DELETE` to remove it.

        path = write_config(filtering={"od": {"min": 50, "max": 10}})
        with pytest.raises(ValueError, match="filtering.od"):
            load_config(path)
    """
    def __write(**overrides):
        cfg = copy.deepcopy(VALID_CONFIG)
        for key, value in overrides.items():
            if value is DELETE:
                cfg.pop(key, None)
            else:
                cfg[key] = value
        path = tmp_path / "config.yaml"
        path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        return str(path)

    return __write


@pytest.fixture(scope="session")
def raw_measurements():
    """The synthetic export parsed once: (df_od, df_os), before any cleaning."""
    return load_measurements_from_csv(str(SYNTHETIC_CSV))


@pytest.fixture
def raw_od(raw_measurements):
    return raw_measurements[0].copy()


@pytest.fixture
def raw_os(raw_measurements):
    return raw_measurements[1].copy()


@pytest.fixture
def cleaned(raw_od, raw_os):
    """The synthetic export after the pipeline's cleaning step: (df_od, df_os)."""
    limits = {eye: dict(PLAUSIBLE_LIMITS) for eye in ("od", "os")}
    return clean_measurements(raw_od, raw_os, limits, [CORRUPTED_DAY])
