"""Tests for mcp_server/access.py: the Host check and the optional client filter."""
# Standard libraries
import logging

# Third party libraries
import pytest
from starlette.applications import Starlette
from starlette.responses import PlainTextResponse
from starlette.routing import Route
from starlette.testclient import TestClient

# Custom libraries
from mcp_server.access import access_control, parse_allowed_client_ips, parse_allowed_hosts

LAN_CLIENT = ("192.168.0.50", 51000)


def inner_app():
    async def hello(request):
        return PlainTextResponse("reached the app")
    return Starlette(routes=[Route("/anything", hello)])


def client(allowed_ips="", allowed_hosts="", source=LAN_CLIENT, host="192.168.0.7:8000"):
    guarded = access_control(inner_app(), parse_allowed_client_ips(allowed_ips), parse_allowed_hosts(allowed_hosts))
    return TestClient(guarded, base_url=f"http://{host}", client=source)


def get(test_client, **headers):
    return test_client.get("/anything", headers=headers)


# ----------------------------------------------------------------------
# parsing
# ----------------------------------------------------------------------
def test_an_empty_client_list_means_no_filter():
    assert parse_allowed_client_ips("") == () and parse_allowed_client_ips(None) == () and parse_allowed_client_ips(" , ") == ()


def test_the_client_list_accepts_addresses_ranges_and_ipv6_with_spaces():
    networks = parse_allowed_client_ips("192.168.0.10, 192.168.0.0/28 ,fd00::/8")
    assert [str(network) for network in networks] == ["192.168.0.10/32", "192.168.0.0/28", "fd00::/8"]


def test_a_bad_client_entry_is_refused_at_startup_naming_the_entry():
    with pytest.raises(ValueError, match="'192.168.0.300'"):
        parse_allowed_client_ips("192.168.0.1,192.168.0.300")


def test_host_names_are_lowercased_and_trimmed():
    assert parse_allowed_hosts(" NAS.lan , glaucoma.home ,") == ("nas.lan", "glaucoma.home")
    assert parse_allowed_hosts("") == ()


# ----------------------------------------------------------------------
# the client filter
# ----------------------------------------------------------------------
def test_with_no_filter_every_client_is_served():
    assert get(client(source=("203.0.113.9", 1))).text == "reached the app"


def test_a_listed_address_is_served_and_any_other_is_refused_with_a_403():
    assert get(client("192.168.0.50")).status_code == 200
    refused = get(client("192.168.0.51"))
    assert refused.status_code == 403 and refused.text == "Forbidden"


def test_a_range_includes_its_last_address_and_excludes_the_next():
    assert get(client("192.168.0.0/28", source=("192.168.0.15", 1))).status_code == 200
    assert get(client("192.168.0.0/28", source=("192.168.0.16", 1))).status_code == 403


def test_an_ipv4_address_in_ipv6_notation_is_recognised():
    assert get(client("192.168.0.50", source=("::ffff:192.168.0.50", 1))).status_code == 200
    assert get(client("192.168.0.51", source=("::ffff:192.168.0.50", 1))).status_code == 403


def test_ipv6_ranges_are_matched_too():
    assert get(client("fd00::/8", source=("fd12::1", 1))).status_code == 200
    assert get(client("fd00::/8", source=("fe80::1", 1))).status_code == 403


def test_a_forged_forwarded_for_header_changes_nothing():
    assert get(client("192.168.0.51"), **{"X-Forwarded-For": "192.168.0.51"}).status_code == 403
    assert get(client("192.168.0.50"), **{"X-Forwarded-For": "203.0.113.9"}).status_code == 200


def test_a_connection_without_an_address_is_refused_when_a_filter_is_set():
    guarded = access_control(inner_app(), parse_allowed_client_ips("192.168.0.50"))
    assert TestClient(guarded, client=None).get("/anything").status_code == 403


def test_a_refusal_is_logged_with_the_address_that_was_seen(caplog):
    with caplog.at_level(logging.WARNING):
        get(client("192.168.0.51"))
    assert "192.168.0.50" in caplog.text and "ALLOWED_CLIENT_IPS" in caplog.text


def test_the_address_of_the_first_request_is_logged_once(caplog):
    test_client = client()
    with caplog.at_level(logging.INFO):
        get(test_client)
        get(test_client)
    assert caplog.text.count("First request seen from 192.168.0.50") == 1


# ----------------------------------------------------------------------
# the Host check
# ----------------------------------------------------------------------
@pytest.mark.parametrize("host", ["192.168.0.7", "192.168.0.7:8000", "10.0.0.2:9", "[::1]:8000", "[fd00::7]", "localhost", "localhost:8000", "LOCALHOST"])
def test_an_ip_address_or_localhost_is_always_accepted(host):
    assert get(client(), host=host).status_code == 200


@pytest.mark.parametrize("host", ["evil.example", "evil.example:8000", "localhost.evil.example", "192.168.0.7.evil.example", "",
                                  "192.168.0.7:abc", "[::1", "nas.lan"])
def test_any_other_host_is_refused_with_a_421(host):
    refused = get(client(), host=host)
    assert refused.status_code == 421 and refused.text == "Invalid Host header"


def test_a_listed_name_is_accepted_whatever_its_case_and_port():
    assert get(client(allowed_hosts="nas.lan"), host="NAS.lan:8000").status_code == 200
    assert get(client(allowed_hosts="nas.lan"), host="other.lan").status_code == 421


def test_a_refused_host_is_logged(caplog):
    with caplog.at_level(logging.WARNING):
        get(client(), host="evil.example")
    assert "evil.example" in caplog.text


def test_the_client_filter_is_applied_before_the_host_check():
    assert get(client("192.168.0.51"), host="evil.example").status_code == 403


# ----------------------------------------------------------------------
# what is wrapped
# ----------------------------------------------------------------------
def test_the_app_lifespan_still_runs_through_the_wrapper():
    started = []

    async def lifespan(app):
        started.append("up")
        yield
        started.append("down")
    guarded = access_control(Starlette(lifespan=lifespan, routes=[]))
    with TestClient(guarded):
        assert started == ["up"]
    assert started == ["up", "down"]


def test_the_sdks_mcp_endpoint_is_protected_by_the_same_check():
    from mcp.server.mcpserver import MCPServer
    from mcp.server.transport_security import TransportSecuritySettings
    server = MCPServer("test")
    app = server.streamable_http_app(transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False))
    guarded = TestClient(access_control(app, parse_allowed_client_ips("192.168.0.51")), base_url="http://192.168.0.7:8000", client=LAN_CLIENT)
    assert guarded.post("/mcp", json={}).status_code == 403
    open_guard = TestClient(access_control(app), base_url="http://evil.example", client=LAN_CLIENT)
    assert open_guard.post("/mcp", json={}).status_code == 421
    with TestClient(access_control(app), base_url="http://192.168.0.7:8000", client=LAN_CLIENT) as allowed:
        assert allowed.post("/mcp", json={}).status_code not in (403, 421)     # reaches the SDK, which has its own opinion
