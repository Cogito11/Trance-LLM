"""A tiny local stand-in for huggingface.co, so the Find models code can be tested without the internet.

It serves the three endpoints gui/huggingface.py uses: the model search, a repository's file tree (with LFS hashes),
and file downloads (through a redirect, with Range support, like the real CDN). Pass ``base=hub.base`` wherever the
code takes a base URL.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse


class FakeHub:
    """``repos`` maps "owner/name" to {"downloads": n, "likes": n, "files": {path: bytes}}.

    ``reported`` maps (repo, path) to the size the tree should claim, for screenshots with realistic sizes.
    ``cut_after`` makes the first download of a path drop the connection after that many bytes (a flaky network).
    """

    def __init__(self, repos: dict, *, reported: dict | None = None, cut_after: dict | None = None):
        self.repos, self.reported, self.cut_after = repos, reported or {}, dict(cut_after or {})
        self.log: list[tuple[str, dict]] = []
        hub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args): pass

            def _send(self, code, body=b"", headers=None):
                self.send_response(code)
                for key, value in (headers or {}).items(): self.send_header(key, value)
                self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

            def do_GET(self):
                url = urlparse(self.path); path = unquote(url.path); hub.log.append((path, dict(self.headers)))
                query = parse_qs(url.query)
                if path == "/api/models":
                    return self._send(200, json.dumps(hub.search(query)).encode(), {"Content-Type": "application/json"})
                tree = re.match(r"^/api/models/([^/]+/[^/]+)/tree/main$", path)
                if tree:
                    repo = tree.group(1)
                    if "gated" in repo: return self._send(401)
                    if repo not in hub.repos: return self._send(404)
                    return self._send(200, json.dumps(hub.tree(repo)).encode(), {"Content-Type": "application/json"})
                resolve = re.match(r"^/([^/]+/[^/]+)/resolve/main/(.+)$", path)
                if resolve:                                   # like the real site, hand off to a CDN address
                    return self._send(302, headers={"Location": f"/cdn/{resolve.group(1)}/{resolve.group(2)}"})
                cdn = re.match(r"^/cdn/([^/]+/[^/]+)/(.+)$", path)
                if cdn and cdn.group(1) in hub.repos and cdn.group(2) in hub.repos[cdn.group(1)]["files"]:
                    return self._file(cdn.group(1), cdn.group(2))
                self._send(404)

            def _file(self, repo, name):
                data = hub.repos[repo]["files"][name]
                start = 0
                found = re.match(r"bytes=(\d+)-", self.headers.get("Range", ""))
                if found: start = int(found.group(1))
                if start >= len(data) > 0: return self._send(416)
                body, code = data[start:], 206 if found else 200
                headers = {"Content-Type": "application/octet-stream"}
                if found: headers["Content-Range"] = f"bytes {start}-{len(data) - 1}/{len(data)}"
                limit = hub.cut_after.pop(name, None)
                self.send_response(code)
                for key, value in headers.items(): self.send_header(key, value)
                self.send_header("Content-Length", str(len(body))); self.end_headers()
                self.wfile.write(body if limit is None else body[:limit])
                self.wfile.flush()
                if limit is not None: self.connection.close()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def search(self, query: dict) -> list[dict]:
        text = (query.get("search") or [""])[0].lower()
        key = (query.get("sort") or ["downloads"])[0]
        items = [{"id": repo, "downloads": meta.get("downloads", 0), "likes": meta.get("likes", 0), "lastModified": meta.get("updated", "2025-01-01T00:00:00.000Z"),
                  "tags": ["gguf", "text-generation"]} for repo, meta in self.repos.items() if text in repo.lower()]
        return sorted(items, key=lambda i: i.get({"likes": "likes", "lastModified": "lastModified"}.get(key, "downloads"), 0), reverse=True)

    def tree(self, repo: str) -> list[dict]:
        out = [{"type": "directory", "path": "docs"}]
        for path, data in self.repos[repo]["files"].items():
            size = self.reported.get((repo, path), len(data))
            out.append({"type": "file", "path": path, "size": size, "lfs": {"oid": hashlib.sha256(data).hexdigest(), "size": size}})
        return out

    def start(self): self.thread.start(); return self

    def stop(self): self.server.shutdown(); self.server.server_close()

    def __enter__(self): return self.start()

    def __exit__(self, *exc): self.stop()
