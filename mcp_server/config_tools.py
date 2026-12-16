"""Reading and changing the analysis config through the server.

The agent can read and change every section except `local:` (folders and the portal download switch,
which belong to whoever runs `main_local.py`): it never sees `local:` and a change that mentions it is
refused. A change is a partial update in the style of JSON Merge Patch:
- a mapping is merged into the one in the file, key by key;
- a list (the medication periods, the events, the excluded days) is replaced as a whole;
- null removes the key.

A change is checked by the same loader that runs the analysis, on a copy, before anything is written.
If the result is not a valid config nothing changes. When it is valid, the previous file is kept once as
`<name>.bak`, and the file is replaced in one step. The file is edited in place, so its comments stay.
"""
# Standard libraries
import io
import os
import shutil
import tempfile
import threading
from pathlib import Path

# Third party libraries
from ruamel.yaml import YAML

# Custom libraries
from config.config_loader import load_config

HIDDEN_SECTION = "local"
EDITABLE_SECTIONS = ("analysis", "filtering", "display_limits", "dates_to_exclude", "medication_periods", "events")
CONFIG_LOCK = threading.Lock()


def read_config(config_path):
    """The config as plain data, without the `local` section. Raises ValueError if the file is not valid."""
    with CONFIG_LOCK:
        text = Path(config_path).read_text(encoding="utf-8")
    __validate_text(text, config_path)
    return __visible(__plain(__yaml().load(text)))


def update_config(config_path, changes, today=None):
    """Apply `changes` (a partial update, see the module docstring) to the config file.

    Returns {'changed': [{'path', 'old', 'new'}], 'config': the config after, 'backup_kept': bool}.
    Raises ValueError, with the reason in words, if the change is refused; the file is then untouched.
    """
    __check_shape(changes)
    yaml = __yaml()
    config_path = Path(config_path)
    with CONFIG_LOCK:
        document = yaml.load(config_path.read_text(encoding="utf-8")) or yaml.map()
        before = __visible(__plain(document))
        for key, value in changes.items():
            __merge(document, key, value)
        after = __visible(__plain(document))
        changed = __differences(before, after)
        if not changed:
            return {"changed": [], "config": after, "backup_kept": False}
        new_text = __dump(yaml, document)
        __validate_text(new_text, config_path, today)
        __replace(config_path, new_text)
    return {"changed": changed, "config": after, "backup_kept": True}


def __yaml():
    yaml = YAML()                    # round-trip mode: comments and quoting of the untouched parts stay
    yaml.preserve_quotes = True
    yaml.indent(mapping=2, sequence=4, offset=2)
    yaml.width = 120
    return yaml


def __check_shape(changes):
    if not isinstance(changes, dict):
        raise ValueError("changes must be an object whose keys are config sections.")
    for key in changes:
        if key == HIDDEN_SECTION:
            raise ValueError(f"The '{HIDDEN_SECTION}' section cannot be read or changed through the server.")
        if key not in EDITABLE_SECTIONS:
            raise ValueError(f"Unknown config section {key!r}; the sections are {', '.join(EDITABLE_SECTIONS)}.")


def __merge(target, key, value):
    """Set target[key] to value: merge mappings, replace everything else, delete on None."""
    if value is None:
        target.pop(key, None)
    elif isinstance(value, dict) and isinstance(target.get(key), dict):
        for sub_key, sub_value in value.items():
            __merge(target[key], sub_key, sub_value)
    elif isinstance(value, dict):
        target[key] = {}
        for sub_key, sub_value in value.items():
            __merge(target[key], sub_key, sub_value)
    else:
        target[key] = value


def __validate_text(text, config_path, today=None):
    """Run `text` through the analysis config loader (on a temporary copy next to the real file)."""
    folder = Path(config_path).parent
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", dir=folder, delete=False, encoding="utf-8", newline="") as handle:
        handle.write(text)
    try:
        load_config(handle.name, today=today)
    except ValueError as error:
        raise ValueError(f"The config would not be valid, nothing was changed: {error}") from None
    except Exception as error:       # a value of the wrong kind can break the loader in ways it did not plan for
        raise ValueError(f"The config would not be readable ({type(error).__name__}), nothing was changed.") from None
    finally:
        os.unlink(handle.name)


def __replace(config_path, new_text):
    """Keep the current file as <name>.bak, then replace it with `new_text` in one step."""
    backup = config_path.with_name(config_path.name + ".bak")
    shutil.copyfile(config_path, backup)
    with tempfile.NamedTemporaryFile("w", dir=config_path.parent, delete=False, encoding="utf-8", newline="") as handle:
        handle.write(new_text)
    try:
        os.replace(handle.name, config_path)
    except BaseException:
        os.unlink(handle.name)
        raise


def __dump(yaml, document):
    buffer = io.StringIO()
    yaml.dump(document, buffer)
    return buffer.getvalue()


def __visible(config):
    return {key: value for key, value in config.items() if key != HIDDEN_SECTION}


def __plain(node):
    """Ruamel's containers as ordinary dicts, lists and scalars, so results are plain JSON."""
    if isinstance(node, dict):
        return {str(key): __plain(value) for key, value in node.items()}
    if isinstance(node, (list, tuple)):
        return [__plain(value) for value in node]
    if isinstance(node, bool) or node is None:
        return node
    if isinstance(node, int):
        return int(node)
    if isinstance(node, float):
        return float(node)
    return str(node)


def __differences(before, after, prefix=""):
    """[{'path', 'old', 'new'}] for every leaf that differs; a list is one leaf. Absent values are None."""
    changes = []
    for key in list(before) + [key for key in after if key not in before]:
        path = f"{prefix}{key}"
        old, new = before.get(key), after.get(key)
        if isinstance(old, dict) and isinstance(new, dict):
            changes += __differences(old, new, path + ".")
        elif old != new:
            changes.append({"path": path, "old": old, "new": new})
    return changes
