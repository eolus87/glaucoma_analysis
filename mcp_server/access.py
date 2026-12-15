"""Who may reach the server: a filter on the client's address and a check of the Host header.

`access_control` wraps the whole ASGI app, so it covers `/mcp` and the artifact route alike.
(The SDK's own Host check covers only `/mcp`; the artifact route would be unprotected.)

- **Host check, always on.** The Host header must be an IP address, `localhost`, or a name listed
  in ALLOWED_HOSTS. A web page that tricks a browser into talking to the server through a
  made-up domain (DNS rebinding) sends that domain as Host, so it is refused. Nothing needs
  configuring for a server reached by IP address.
- **Client filter, optional.** ALLOWED_CLIENT_IPS (IPs or CIDR ranges); empty accepts everyone.
  It looks at the address of the connection itself and never at `X-Forwarded-For`, which any
  client can forge. Behind a reverse proxy the connection is the proxy's, so this filter would
  need the proxy to do the filtering instead.

This is a convenience filter, not authentication: on a shared network addresses can be spoofed.
"""
# Standard libraries
import ipaddress
import logging

# Third party libraries
from starlette.responses import PlainTextResponse

logger = logging.getLogger(__name__)


def parse_allowed_client_ips(text):
    """Parse 'ip, cidr, ...' into network objects; an empty text means no filter. Raises ValueError naming a bad entry."""
    networks = []
    for entry in (text or "").split(","):
        entry = entry.strip()
        if not entry:
            continue
        try:
            networks.append(ipaddress.ip_network(entry, strict=False))
        except ValueError:
            raise ValueError(f"ALLOWED_CLIENT_IPS: {entry!r} is not an IP address or a CIDR range") from None
    return tuple(networks)


def parse_allowed_hosts(text):
    """Parse 'name, name, ...' into lowercase host names (IP addresses and localhost never need listing)."""
    return tuple(name.strip().lower() for name in (text or "").split(",") if name.strip())


def access_control(app, client_networks=(), allowed_hosts=()):
    """Return `app` wrapped so that every request passes the client filter and the Host check."""
    first_request = []

    async def guarded(scope, receive, send):
        if scope["type"] == "lifespan":
            return await app(scope, receive, send)
        if scope["type"] != "http":                       # no websockets are served
            if scope["type"] == "websocket":
                await send({"type": "websocket.close", "code": 1008})
            return
        source = (scope.get("client") or (None,))[0]
        if not first_request:
            first_request.append(True)
            logger.info("First request seen from %s (the address the client filter compares against)", source)
        if not __client_allowed(source, client_networks):
            logger.warning("Refused a request from %s: not in ALLOWED_CLIENT_IPS", source)
            return await PlainTextResponse("Forbidden", status_code=403)(scope, receive, send)
        host = dict(scope["headers"]).get(b"host", b"").decode("latin-1")
        if not __host_allowed(host, allowed_hosts):
            logger.warning("Refused a request from %s: Host header %r is not allowed", source, host)
            return await PlainTextResponse("Invalid Host header", status_code=421)(scope, receive, send)
        await app(scope, receive, send)

    return guarded


def __client_allowed(source, networks):
    if not networks:
        return True
    try:
        address = ipaddress.ip_address(source)
    except ValueError:
        return False
    address = getattr(address, "ipv4_mapped", None) or address     # ::ffff:1.2.3.4 is 1.2.3.4
    return any(address in network for network in networks if network.version == address.version)


def __host_allowed(header, allowed_hosts):
    header = header.strip().lower()
    if header.startswith("["):                                     # [IPv6]:port
        name, closed, port = header[1:].partition("]")
        if not closed:
            return False
        port = port.removeprefix(":")
    else:
        name, _, port = header.partition(":")
    if not name or (port and not port.isdigit()):
        return False
    if name == "localhost" or name in allowed_hosts:
        return True
    try:
        ipaddress.ip_address(name)
        return True
    except ValueError:
        return False
