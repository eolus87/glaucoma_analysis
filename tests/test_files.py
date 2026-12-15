"""Tests for mcp_server/files.py: serving artifact files, and that the route sits behind the access check."""
# Standard libraries
from datetime import datetime, timedelta

# Third party libraries
import pytest
from starlette.applications import Starlette
from starlette.testclient import TestClient

# Custom libraries
from artifacts import create
from mcp_server.access import access_control, parse_allowed_client_ips
from mcp_server.files import artifact_route

T0 = datetime(2030, 1, 10, 9, 0)
WEEK = timedelta(days=7)
PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 50
PAGE = b"<html><body>report</body></html>"


@pytest.fixture
def folder(tmp_path):
    return tmp_path / "artifacts"


@pytest.fixture
def made(folder):
    return create(folder, {"report.html": PAGE, "figure.png": PNG, "data.csv": b"a,b\n1,2\n", "data.json": b'{"a": 1}', "notes.bin": b"\x00\x01"},
                  retention=WEEK, now=lambda: T0)


def client(folder, clock=T0, allowed_ips="", host="192.168.0.7:8000", source=("192.168.0.50", 1)):
    app = Starlette(routes=[artifact_route(folder, retention=WEEK, now=lambda: clock)])
    guarded = access_control(app, parse_allowed_client_ips(allowed_ips))
    return TestClient(guarded, base_url=f"http://{host}", client=source)


# ----------------------------------------------------------------------
# serving
# ----------------------------------------------------------------------
@pytest.mark.parametrize("name, media_type, body", [
    ("report.html", "text/html; charset=utf-8", PAGE),
    ("figure.png", "image/png", PNG),
    ("data.csv", "text/csv; charset=utf-8", b"a,b\n1,2\n"),
    ("data.json", "application/json", b'{"a": 1}'),
    ("notes.bin", "application/octet-stream", b"\x00\x01"),
])
def test_each_file_is_served_with_its_content_and_type(folder, made, name, media_type, body):
    response = client(folder).get(f"/artifacts/{made['id']}/{name}")
    assert (response.status_code, response.headers["content-type"], response.content) == (200, media_type, body)


def test_files_are_never_sniffed_and_only_cached_privately(folder, made):
    headers = client(folder).get(f"/artifacts/{made['id']}/figure.png").headers
    assert headers["x-content-type-options"] == "nosniff"
    assert headers["cache-control"] == "private, max-age=3600"


def test_html_is_served_under_a_policy_that_allows_only_its_own_inline_code(folder, made):
    html = client(folder).get(f"/artifacts/{made['id']}/report.html").headers["content-security-policy"]
    assert "default-src 'none'" in html and "connect-src" not in html and "http" not in html
    assert "content-security-policy" not in client(folder).get(f"/artifacts/{made['id']}/figure.png").headers


def test_a_head_request_works_and_other_methods_are_refused(folder, made):
    web = client(folder)
    assert web.head(f"/artifacts/{made['id']}/figure.png").status_code == 200
    assert web.post(f"/artifacts/{made['id']}/figure.png").status_code == 405
    assert web.delete(f"/artifacts/{made['id']}/figure.png").status_code == 405


# ----------------------------------------------------------------------
# what is not served
# ----------------------------------------------------------------------
def test_every_kind_of_miss_gets_the_same_404(folder, made):
    web = client(folder)
    misses = [f"/artifacts/{'A' * 22}/report.html",                 # unknown id
              f"/artifacts/{made['id']}/nope.html",                 # unlisted name
              f"/artifacts/{made['id']}/.manifest.json",            # the manifest
              f"/artifacts/{made['id']}/..%2freport.html",          # encoded traversal
              f"/artifacts/{made['id']}/%2e%2e/report.html",
              "/artifacts/short/report.html"]
    answers = {(r.status_code, r.text) for r in (web.get(path) for path in misses)}
    assert answers == {(404, "Not Found")}


def test_an_expired_artifact_is_gone_even_though_its_folder_still_exists(folder, made):
    assert (folder / made["id"]).exists()
    assert client(folder, clock=T0 + WEEK - timedelta(seconds=1)).get(f"/artifacts/{made['id']}/report.html").status_code == 200
    assert client(folder, clock=T0 + WEEK).get(f"/artifacts/{made['id']}/report.html").status_code == 404


def test_the_artifact_listing_is_not_exposed(folder, made):
    web = client(folder)
    assert web.get("/artifacts/").status_code == 404
    assert web.get(f"/artifacts/{made['id']}/").status_code == 404
    assert web.get(f"/artifacts/{made['id']}").status_code == 404


# ----------------------------------------------------------------------
# behind the access check
# ----------------------------------------------------------------------
def test_a_forged_host_is_refused_on_the_file_route(folder, made):
    response = client(folder, host="evil.example").get(f"/artifacts/{made['id']}/report.html")
    assert response.status_code == 421 and PAGE not in response.content


def test_a_client_outside_the_filter_cannot_fetch_a_file_it_has_the_link_to(folder, made):
    response = client(folder, allowed_ips="192.168.0.51").get(f"/artifacts/{made['id']}/report.html")
    assert response.status_code == 403 and PAGE not in response.content
