"""Local web server for the demo. Standard library only.

  python -m fraud.server
"""
from __future__ import annotations

import argparse
import json
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from .view import SCENARIOS, evidence, options, scenario

STATIC = Path(__file__).resolve().parent / "static"
TYPES = {".html": "text/html", ".css": "text/css", ".js": "text/javascript"}
ROUTES = {
    "/api/options.json": options,
    "/api/evidence.json": evidence,
    **{f"/api/{name}.json": lambda name=name: scenario(name) for name in SCENARIOS},
}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        path = urlparse(self.path).path
        file = STATIC / (path.lstrip("/") or "index.html")
        if path in ROUTES:
            self.reply(200, "application/json", as_json(ROUTES[path]()))
        elif file.parent == STATIC and file.suffix in TYPES and file.is_file():
            self.reply(200, TYPES[file.suffix], file.read_bytes())
        else:
            self.reply(404, "application/json", as_json({"error": "Not found."}))

    def reply(self, status: int, kind: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", f"{kind}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args) -> None:
        pass


def as_json(value) -> bytes:
    return json.dumps(value, separators=(",", ":")).encode()


def start(port: int = 0) -> ThreadingHTTPServer:
    """Port 0 picks a free one. The socket is already listening when this returns."""
    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main() -> None:
    parser = argparse.ArgumentParser(description="Open Fraud Engine in your browser.")
    parser.add_argument("--port", type=int, default=0, help="default: any free port")
    parser.add_argument("--no-open", action="store_true", help="do not open a browser")
    args = parser.parse_args()
    server = start(args.port)
    link = f"http://127.0.0.1:{server.server_port}/"
    print(f"Fraud Engine is running at {link}  (Ctrl+C to stop)", flush=True)
    if not args.no_open:
        webbrowser.open(link)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
