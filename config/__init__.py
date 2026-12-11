"""Configuration package: YAML loading and validation (see config_loader.py).

`config.example.yaml` in this folder is the documented template; copy it to
`config.yaml` (git-ignored) for your own settings.
"""
from config.config_loader import DOWNLOAD_FILENAME, EYES, find_input_csv, load_config

__all__ = ["DOWNLOAD_FILENAME", "EYES", "find_input_csv", "load_config"]
