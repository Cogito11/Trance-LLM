"""A tiny local stand-in for huggingface.co, so the Find models code can be tested without the internet.

It serves the endpoints gui/huggingface.py uses: the model search (with its filters and paging), one repository's
description, a repository's file tree (with LFS hashes), and file downloads (through a redirect, with Range support, like the real CDN). Pass ``base=hub.base`` wherever the
code takes a base URL.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlencode, urlparse


class FakeHub:
    """``repos`` maps "owner/name" to {"downloads": n, "likes": n, "files": {path: bytes}}. Optional extras: "updated",
    "trending", "params" (parameter count), "arch", "context", "pipeline", "license" and "gated".

    ``reject_expand`` answers HTTP 400 to ``expand[]``, standing in for a server that will not take it.

    ``reported`` maps (repo, path) to the size the tree should claim, for screenshots with realistic sizes.
    ``cut_after`` makes the first download of a path drop the connection after that many bytes (a flaky network).
    """

    def __init__(self, repos: dict, *, reported: dict | None = None, cut_after: dict | None = None):
        self.repos, self.reported, self.cut_after = repos, reported or {}, dict(cut_after or {})
        self.log: list[tuple[str, dict]] = []
        self.queries: list[dict] = []                  # the query string of every search, parsed
        self.reject_expand = False
        self.range_from_wrong_place = False            # answer a Range request from five bytes too early, and say so
        self.huge_reply = 0                             # a search reply padded to this many bytes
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
                    hub.queries.append(query)
                    if hub.reject_expand and "expand[]" in query: return self._send(400)
                    found = hub.search(query)
                    start, limit = int((query.get("cursor") or ["0"])[0]), int((query.get("limit") or ["1000"])[0])
                    headers = {"Content-Type": "application/json"}
                    if start + limit < len(found):
                        following = {**query, "cursor": [str(start + limit)]}
                        headers["Link"] = f'<{hub.base}/api/models?{urlencode(following, doseq=True)}>; rel="next"'
                    payload = json.dumps(found[start:start + limit]).encode()
                    if hub.huge_reply: payload = payload[:-1] + b" " * hub.huge_reply + b"]"
                    return self._send(200, payload, headers)
                one = re.match(r"^/api/models/([^/]+/[^/]+)$", path)
                if one:
                    if one.group(1) not in hub.repos: return self._send(401)         # as the real site answers
                    if hub.reject_expand and "expand[]" in query: return self._send(400)
                    return self._send(200, json.dumps(hub.describe(one.group(1))).encode(), {"Content-Type": "application/json"})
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
                if found and hub.range_from_wrong_place and start > 5: start -= 5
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

    def describe(self, repo: str) -> dict:
        meta = self.repos[repo]
        item = {"id": repo, "downloads": meta.get("downloads", 0), "likes": meta.get("likes", 0),
                "lastModified": meta.get("updated", "2025-01-01T00:00:00.000Z"), "trendingScore": meta.get("trending", 0),
                "tags": ["gguf"] + ([f"license:{meta['license']}"] if meta.get("license") else []),
                "pipeline_tag": meta.get("pipeline", "text-generation"), "gated": meta.get("gated", False)}
        if meta.get("params"):
            item["gguf"] = {"total": meta["params"], "architecture": meta.get("arch", ""), "context_length": meta.get("context", 0)}
        return item

    def search(self, query: dict) -> list[dict]:
        first = lambda key: (query.get(key) or [""])[0]
        text, author, key = first("search").lower(), first("author").lower(), first("sort") or "downloads"
        sizes = {}
        for part in filter(None, first("num_parameters").split(",")):
            label, value = part.split(":")
            sizes[label] = float(value[:-1]) * {"B": 1e9, "M": 1e6}[value[-1]]
        items = []
        for repo, meta in self.repos.items():
            if text not in repo.lower() or (author and repo.split("/")[0].lower() != author): continue
            if first("pipeline_tag") and meta.get("pipeline") != first("pipeline_tag"): continue
            if first("gated") == "false" and meta.get("gated"): continue
            params = meta.get("params", 0)
            if sizes and not (params and sizes.get("min", 0) <= params <= sizes.get("max", float("inf"))): continue
            items.append(self.describe(repo))
        order = key if key in ("likes", "lastModified", "trendingScore") else "downloads"
        return sorted(items, key=lambda i: i[order], reverse=True)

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
