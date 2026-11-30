"""Read-only static report route: /reports/<name>/<path> serves only files under <root>/reports/<name>/."""
import asyncio
import tempfile
import unittest
from pathlib import Path

from aiohttp import ClientSession, web

from auriga.apps.library.service import Library


async def raw_get(port, target, host="127.0.0.1"):
    """Send an unnormalised request line so dot segments reach the server verbatim."""
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(f"GET {target} HTTP/1.1\r\nHost: {host}:{port}\r\nConnection: close\r\n\r\n".encode())
    await writer.drain()
    status = int((await reader.readline()).split()[1])
    writer.close()
    return status


class ReportRoute(unittest.IsolatedAsyncioTestCase):
    async def test_serves_report_files_and_rejects_escape(self):
        with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryDirectory() as outside:
            root = Path(directory)
            report = root / "reports" / "s2-compare"
            (report / "media").mkdir(parents=True)
            (report / "index.html").write_text("<title>report</title>")
            (report / "data.json").write_text('{"ok": true}')
            (report / "media" / "clip.mp4").write_bytes(b"\x00" * 64)
            (report / ".hidden").write_text("secret")
            (root / "reports" / "other.txt").write_text("sibling")
            (root / "experiment-secret.json").write_text("{}")
            Path(outside, "escape.txt").write_text("outside")
            (report / "link.txt").symlink_to(Path(outside, "escape.txt"))
            runner = web.AppRunner(Library(directory).app(), shutdown_timeout=.2)
            await runner.setup()
            try:
                site = web.TCPSite(runner, "127.0.0.1", 0)
                await site.start()
                port = site._server.sockets[0].getsockname()[1]
                local = f"http://127.0.0.1:{port}"
                async with ClientSession() as client:
                    async with client.get(local + "/reports/s2-compare/") as response:
                        self.assertEqual(response.status, 200)
                        self.assertIn("<title>report</title>", await response.text())
                    async with client.get(local + "/reports/s2-compare/data.json") as response:
                        self.assertEqual(response.status, 200)
                        self.assertEqual(await response.json(), {"ok": True})
                    async with client.get(local + "/reports/s2-compare/media/clip.mp4",
                                          headers={"Range": "bytes=0-9"}) as response:
                        self.assertEqual(response.status, 206)
                        self.assertEqual(len(await response.read()), 10)
                    async with client.get(local + "/reports/s2-compare", allow_redirects=False) as response:
                        self.assertEqual(response.status, 302)
                        self.assertEqual(response.headers["Location"], "/reports/s2-compare/")
                    for path in ("/reports/s2-compare/.hidden", "/reports/s2-compare/link.txt",
                                 "/reports/s2-compare/missing.json", "/reports/missing/",
                                 "/reports/s2-compare/media", "/reports/missing", "/reports/-bad"):
                        async with client.get(local + path, allow_redirects=False) as response:
                            self.assertEqual(response.status, 404, path)
                    async with client.post(local + "/reports/s2-compare/data.json") as response:
                        self.assertEqual(response.status, 405)
                    async with client.get(local + "/reports/s2-compare/", headers={"Host": "example.org"}) as response:
                        self.assertEqual(response.status, 403)
                for target in ("/reports/s2-compare/../other.txt", "/reports/s2-compare/../../experiment-secret.json",
                               "/reports/s2-compare/%2e%2e/other.txt", "/reports/s2-compare/media/..%2f..%2fother.txt",
                               "/reports/../experiment-secret.json", "/reports/s2-compare/..%5c..%5cother.txt",
                               "/reports/s2-compare/./data.json"):
                    self.assertEqual(await raw_get(port, target), 404, target)
            finally:
                await runner.cleanup()

    def test_report_file_resolution(self):
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / "reports" / "r1"
            report.mkdir(parents=True)
            (report / "index.html").write_text("x")
            library = Library(directory)
            self.assertEqual(library.report_file("r1", ""), (report / "index.html").resolve())
            for name, tail in (("..", "index.html"), (".r1", "index.html"), ("r1", "../r1/index.html"),
                               ("r1", "a\\b"), ("r1", "x\x00"), ("r1", "nope")):
                self.assertIsNone(library.report_file(name, tail), (name, tail))


if __name__ == "__main__": unittest.main()
