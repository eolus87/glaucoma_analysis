"""Tests for artifacts/artifacts.py: random ids, listed files only, expiry and cleanup."""
# Standard libraries
import json
import os
import re
from datetime import datetime, timedelta
from pathlib import Path

# Third party libraries
import pytest

# Custom libraries
import artifacts.artifacts as artifacts_module
from artifacts import DEFAULT_RETENTION, cleanup, create, resolve, safe_name, url

T0 = datetime(2030, 1, 10, 9, 0)
WEEK = timedelta(days=7)               # the agreed retention, written out so the tests do not read it from the code


def at(moment):
    return lambda: moment


@pytest.fixture
def folder(tmp_path):
    return tmp_path / "artifacts"


def new_artifact(folder, files=None, moment=T0):
    return create(folder, files or {"report.html": b"<html></html>", "data.csv": "a,b\n1,2\n"}, retention=WEEK, now=at(moment))


# ----------------------------------------------------------------------
# create
# ----------------------------------------------------------------------
def test_an_artifact_holds_the_given_content_under_a_random_id(folder):
    made = new_artifact(folder)
    assert re.fullmatch(r"[A-Za-z0-9_-]{22}", made["id"])
    assert made["files"] == ["data.csv", "report.html"]
    assert made["expires"] == (T0 + WEEK).isoformat()
    assert (folder / made["id"] / "report.html").read_bytes() == b"<html></html>"
    assert (folder / made["id"] / "data.csv").read_text(encoding="utf-8") == "a,b\n1,2\n"


def test_a_path_given_as_content_is_copied(folder, tmp_path):
    source = tmp_path / "figure.png"
    source.write_bytes(b"\x89PNG-bytes")
    made = create(folder, {"figure.png": source}, retention=WEEK, now=at(T0))
    assert (folder / made["id"] / "figure.png").read_bytes() == b"\x89PNG-bytes"
    assert source.exists()


def test_ids_are_not_guessable(folder):
    ids = {new_artifact(folder, {"a.txt": b"x"})["id"] for _ in range(300)}
    assert len(ids) == 300
    assert len({identifier[:6] for identifier in ids}) > 250       # no common prefix or counter


def test_every_position_of_an_id_is_random(folder):
    ids = [new_artifact(folder, {"a.txt": b"x"})["id"] for _ in range(300)]
    for position in range(22):                                     # a fixed or low-entropy stretch would show here
        distinct = len({identifier[position] for identifier in ids})
        assert distinct >= (3 if position == 21 else 8)            # 128 bits fill 21 characters and 2 bits of the last


@pytest.mark.parametrize("name", ["../x.png", "a/b.png", "a\\b.png", ".hidden", ".manifest.json", "", "x" * 101, "sp ace.png", "q?.png"])
def test_a_name_that_is_not_a_plain_file_name_is_refused_and_nothing_is_stored(folder, name):
    with pytest.raises(ValueError):
        create(folder, {"ok.png": b"1", name: b"2"}, retention=WEEK, now=at(T0))
    assert not folder.exists() or list(folder.iterdir()) == []


def test_an_artifact_without_files_is_refused(folder):
    with pytest.raises(ValueError):
        create(folder, {}, retention=WEEK, now=at(T0))


def test_a_crash_while_building_leaves_nothing_visible(folder, monkeypatch):
    def crash(source, destination):
        raise OSError("disk went away")
    monkeypatch.setattr(artifacts_module.os, "rename", crash)
    with pytest.raises(OSError):
        new_artifact(folder)
    assert list(folder.iterdir()) == []


# ----------------------------------------------------------------------
# resolve
# ----------------------------------------------------------------------
def test_a_listed_file_resolves_to_its_path(folder):
    made = new_artifact(folder)
    path = resolve(folder, made["id"], "report.html", retention=WEEK, now=at(T0))
    assert path == folder / made["id"] / "report.html"


def test_unknown_malformed_and_traversing_requests_resolve_to_nothing(folder):
    made = new_artifact(folder)
    other = "A" * 22
    for artifact_id, name in [(other, "report.html"), ("short", "report.html"), ("../" + made["id"][:19], "report.html"),
                              (made["id"], "nope.html"), (made["id"], "../report.html"),
                              (made["id"], "..%2freport.html"), (made["id"], ""), (None, "report.html")]:
        assert resolve(folder, artifact_id, name, retention=WEEK, now=at(T0)) is None


def test_only_listed_files_are_served(folder):
    made = new_artifact(folder)
    (folder / made["id"] / "planted.txt").write_text("not listed", encoding="utf-8")
    assert resolve(folder, made["id"], "planted.txt", retention=WEEK, now=at(T0)) is None
    assert resolve(folder, made["id"], ".manifest.json", retention=WEEK, now=at(T0)) is None


def test_a_symlink_in_place_of_a_listed_file_is_not_served(folder, tmp_path):
    made = new_artifact(folder)
    secret = tmp_path / "secret.txt"
    secret.write_text("secret", encoding="utf-8")
    target = folder / made["id"] / "data.csv"
    target.unlink()
    try:
        os.symlink(secret, target)
    except OSError:
        pytest.skip("symlinks need privileges on this machine")
    assert resolve(folder, made["id"], "data.csv", retention=WEEK, now=at(T0)) is None


def test_an_artifact_expires_exactly_at_the_retention_even_before_any_cleanup(folder):
    made = new_artifact(folder)
    assert resolve(folder, made["id"], "report.html", retention=WEEK, now=at(T0 + WEEK - timedelta(seconds=1))) is not None
    assert resolve(folder, made["id"], "report.html", retention=WEEK, now=at(T0 + WEEK)) is None


def test_a_folder_with_a_damaged_manifest_is_not_served(folder):
    made = new_artifact(folder)
    (folder / made["id"] / ".manifest.json").write_text("{not json", encoding="utf-8")
    assert resolve(folder, made["id"], "report.html", retention=WEEK, now=at(T0)) is None


# ----------------------------------------------------------------------
# cleanup
# ----------------------------------------------------------------------
def test_cleanup_removes_only_the_expired_artifacts(folder):
    old = new_artifact(folder, moment=T0)
    recent = new_artifact(folder, moment=T0 + timedelta(days=3))
    assert cleanup(folder, retention=WEEK, now=at(T0 + WEEK)) == 1
    assert not (folder / old["id"]).exists() and (folder / recent["id"]).exists()


def test_creating_an_artifact_sweeps_the_expired_ones(folder):
    old = new_artifact(folder, moment=T0)
    new_artifact(folder, moment=T0 + WEEK + timedelta(hours=1))
    assert not (folder / old["id"]).exists()


def test_cleanup_removes_an_old_interrupted_creation_but_not_a_fresh_one(folder):
    folder.mkdir()
    old_leftover, fresh_leftover = folder / ".tmp-old", folder / ".tmp-fresh"
    for leftover in (old_leftover, fresh_leftover):
        leftover.mkdir()
        (leftover / "half.png").write_bytes(b"x")
    long_ago = (datetime.now() - 2 * WEEK).timestamp()
    os.utime(old_leftover, (long_ago, long_ago))
    cleanup(folder, retention=WEEK, now=datetime.now)
    assert not old_leftover.exists() and fresh_leftover.exists()


def test_cleanup_of_a_missing_folder_is_a_no_op(folder):
    assert cleanup(folder, retention=WEEK, now=at(T0)) == 0


def test_the_default_retention_is_15_days():
    assert DEFAULT_RETENTION == timedelta(days=15)


# ----------------------------------------------------------------------
# links and names
# ----------------------------------------------------------------------
def test_a_link_is_built_from_the_host_the_client_used():
    assert url("192.168.0.7:8000", "I" * 22, "report.html") == f"http://192.168.0.7:8000/artifacts/{'I' * 22}/report.html"
    assert url("[::1]:8000", "I" * 22, "a.png").startswith("http://[::1]:8000/")
    assert url("nas.lan", "I" * 22, "a.png").startswith("http://nas.lan/")


@pytest.mark.parametrize("host", [None, "", "evil.example/x", "a b", "user@evil.example", "evil.example#", "x" * 5 + "\r\nSet-Cookie: a=b", "host:port"])
def test_a_host_that_is_not_plain_is_refused(host):
    with pytest.raises(ValueError):
        url(host, "I" * 22, "a.png")


def test_safe_name_always_gives_a_name_create_accepts(folder):
    for text in ["Daily stats lines, Left Eye (OS)", "../../etc/passwd", "Pre-Flight +/- washout", "  ", "é ü ñ", "x" * 300, ".hidden"]:
        name = safe_name(text)
        assert re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}", name)
        create(folder, {name: b"1"}, retention=WEEK, now=at(T0))
    assert safe_name("Daily stats lines, Left Eye (OS)") == "Daily_stats_lines_Left_Eye_OS"
