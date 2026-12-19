# Copyright (c) 2026 Suriya C K (github.com/Suriya-CK). All rights reserved.
# Part of College AI Voice Assistant. Unauthorized copying or reuse is prohibited. See LICENSE.
"""The crawler must never fetch private/internal addresses (SSRF, CWE-918)."""
import socket
import unittest
from unittest import mock

from app.config import Config
from app.crawler import CollegeCrawler
from app.url_safety import is_safe_url, unsafe_url_reason


def fake_dns(mapping):
    """getaddrinfo replacement: hostname -> list of IPs."""
    real = socket.getaddrinfo

    def resolve(host, port, *args, **kwargs):
        if host in mapping:
            return [(socket.AF_INET6 if ":" in ip else socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port))
                    for ip in mapping[host]]
        return real(host, port, *args, **kwargs)
    return mock.patch("app.url_safety.socket.getaddrinfo", side_effect=resolve)


class TestUrlSafety(unittest.TestCase):
    def test_blocks_internal_ip_literals(self):
        for url in [
            "http://127.0.0.1/", "http://localhost:8000/", "http://0.0.0.0/",
            "http://169.254.169.254/latest/meta-data/iam/security-credentials/",   # cloud metadata
            "http://10.0.0.5/", "http://172.16.3.4/", "http://192.168.1.1/admin",
            "http://100.64.0.1/",                                                  # carrier-grade NAT
            "http://[::1]/", "http://[fe80::1]/", "http://[::ffff:127.0.0.1]/", "http://[::ffff:169.254.169.254]/",
            "http://2130706433/", "http://0x7f.1/",                                # 127.0.0.1 in disguise
            "http://user@127.0.0.1/",
        ]:
            with self.subTest(url=url):
                self.assertFalse(is_safe_url(url))

    def test_blocks_public_name_pointing_at_private_ip(self):
        with fake_dns({"evil.example": ["169.254.169.254"]}):
            self.assertIn("private or internal", unsafe_url_reason("https://evil.example/"))
        # One internal answer among public ones is enough to refuse
        with fake_dns({"mixed.example": ["93.184.216.34", "10.0.0.1"]}):
            self.assertFalse(is_safe_url("https://mixed.example/"))

    def test_allows_public_sites(self):
        with fake_dns({"www.annauniv.edu": ["14.139.161.2"], "v6.example": ["2606:4700::1111"]}):
            self.assertTrue(is_safe_url("https://www.annauniv.edu/admissions"))
            self.assertTrue(is_safe_url("http://v6.example/"))
        self.assertTrue(is_safe_url("http://8.8.8.8/"))

    def test_only_http_and_https(self):
        for url in ["file:///etc/passwd", "ftp://8.8.8.8/", "gopher://8.8.8.8/", "javascript:alert(1)"]:
            with self.subTest(url=url):
                self.assertIn("http", unsafe_url_reason(url))

    def test_unresolvable_host_is_refused(self):
        with mock.patch("app.url_safety.socket.getaddrinfo", side_effect=socket.gaierror("nope")):
            self.assertIn("could not be found", unsafe_url_reason("https://no-such-college.example/"))

    def test_opt_in_for_private_networks(self):
        with mock.patch.object(Config, "ALLOW_PRIVATE_URLS", True):
            self.assertTrue(is_safe_url("http://192.168.1.10/"))
            self.assertFalse(is_safe_url("file:///etc/passwd"))


class TestCrawlerRedirects(unittest.TestCase):
    def test_safe_get_refuses_redirect_to_internal_address(self):
        crawler = CollegeCrawler()
        redirect = mock.Mock(is_redirect=True, headers={"location": "http://169.254.169.254/latest/meta-data/"})
        with fake_dns({"college.example": ["93.184.216.34"]}), \
                mock.patch.object(crawler.session, "get", return_value=redirect) as get:
            with self.assertRaises(Exception):
                crawler.safe_get("https://college.example/sitemap.xml")
            self.assertEqual(get.call_count, 1)   # the internal address was never requested

    def test_fetch_pdf_never_requests_internal_address(self):
        crawler = CollegeCrawler()
        with mock.patch.object(crawler.session, "get") as get:
            self.assertEqual(crawler.fetch_pdf("http://10.0.0.1/brochure.pdf"), (None, ""))
            get.assert_not_called()


class TestBrowserGuard(unittest.TestCase):
    def test_browser_requests_to_internal_addresses_are_aborted(self):
        """Iframes, scripts and redirects the headless browser starts go through the same check."""
        import asyncio
        crawler = CollegeCrawler()
        page = mock.Mock()
        page.route = mock.AsyncMock()

        async def run():
            await crawler._block_unsafe_requests(page, context=None, config=None)
            guard = page.route.call_args.args[1]
            results = {}
            for url in ["http://169.254.169.254/latest/meta-data/", "https://college.example/page",
                        "data:text/plain,hi"]:
                route = mock.Mock(request=mock.Mock(url=url))
                route.abort, route.fallback = mock.AsyncMock(), mock.AsyncMock()
                await guard(route)
                results[url] = "aborted" if route.abort.called else "allowed"
            return results

        with fake_dns({"college.example": ["93.184.216.34"]}):
            results = asyncio.run(run())
        self.assertEqual(results["http://169.254.169.254/latest/meta-data/"], "aborted")
        self.assertEqual(results["https://college.example/page"], "allowed")
        self.assertEqual(results["data:text/plain,hi"], "allowed")


class TestCrawlEndpoint(unittest.TestCase):
    def test_crawl_endpoint_rejects_metadata_address(self):
        try:
            from fastapi.testclient import TestClient
            from app import server
        except Exception as exc:   # optional heavy dependencies missing
            self.skipTest(f"server not importable here: {exc}")
        client = TestClient(server.app)
        with mock.patch.object(server, "run_crawler_task") as task:
            for url in ["http://169.254.169.254/latest/meta-data/", "192.168.0.1", "http://[::1]:8000/"]:
                with self.subTest(url=url):
                    resp = client.post("/api/crawl", json={"url": url})
                    self.assertEqual(resp.status_code, 400)
            task.assert_not_called()


if __name__ == "__main__":
    unittest.main()
