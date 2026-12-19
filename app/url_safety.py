# Copyright (c) 2026 Suriya C K (github.com/Suriya-CK). All rights reserved.
# Part of College AI Voice Assistant. Unauthorized copying or reuse is prohibited. See LICENSE.
"""Stop the crawler from being used to reach internal addresses (SSRF, CWE-918).

The server fetches whatever URL a visitor types in, then shows the page text back through the pages and chat
endpoints. Without this check, a visitor could make the server fetch addresses only the server can reach, e.g.
the cloud metadata service (http://169.254.169.254/, which hands out cloud credentials), the router admin page
(192.168.x.x), or other services on the same machine (127.0.0.1, ::1).

Checking the hostname as text is not enough: "2130706433", "0x7f.1" and "[::ffff:127.0.0.1]" all mean 127.0.0.1,
and a normal-looking domain can point at a private IP. So the host is resolved with DNS and every IP it resolves
to must be a public internet address.
"""
import ipaddress
import socket
from typing import Optional
from urllib.parse import urlparse

from app.config import Config

ALLOWED_SCHEMES = ("http", "https")


def _ip_is_public(ip: "ipaddress.IPv4Address | ipaddress.IPv6Address") -> bool:
    # An IPv6 address can wrap an IPv4 one (::ffff:127.0.0.1); judge the IPv4 address inside
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        elif ip.sixtofour is not None:
            ip = ip.sixtofour
    # is_global is False for private, loopback, link-local (169.254.x.x, fe80::), reserved,
    # unspecified (0.0.0.0) and carrier-grade NAT (100.64.0.0/10) addresses
    return ip.is_global and not ip.is_multicast


def unsafe_url_reason(url: str) -> Optional[str]:
    """None if the URL is safe to fetch, otherwise a short reason why it is not."""
    try:
        parsed = urlparse(url)
        host = parsed.hostname
        port = parsed.port
    except ValueError:
        return "the URL is malformed"
    if parsed.scheme.lower() not in ALLOWED_SCHEMES:
        return "only http:// and https:// URLs can be crawled"
    if not host:
        return "the URL has no hostname"
    if Config.ALLOW_PRIVATE_URLS:
        return None

    try:
        infos = socket.getaddrinfo(host, port or (443 if parsed.scheme == "https" else 80),
                                   proto=socket.IPPROTO_TCP)
    except (socket.gaierror, UnicodeError, OSError):
        return f"the host {host} could not be found"

    for info in infos:
        try:
            ip = ipaddress.ip_address(info[4][0].split("%", 1)[0])   # strip an IPv6 zone like %eth0
        except ValueError:
            return f"the host {host} resolved to an unrecognised address"
        if not _ip_is_public(ip):
            return f"{host} points to a private or internal address"
    return None


def is_safe_url(url: str) -> bool:
    return unsafe_url_reason(url) is None
