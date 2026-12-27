"""Local, read-only dashboard for the exploratory DriftGuard reports."""
import csv
import json
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
FRONTEND = ROOT / "frontend"
FILES = {"replay": "validation_replay.csv", "errors": "validation_window_errors.csv", "nearest": "validation_nearest_prior.csv"}

class Handler(SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/api/reports":
            try:
                data = {}
                for name, filename in FILES.items():
                    with (REPORTS / filename).open(newline="", encoding="utf-8-sig") as f:
                        data[name] = list(csv.DictReader(f))
                body = json.dumps(data).encode("utf-8")
                self.send_response(200)
            except (OSError, ValueError) as exc:
                body = json.dumps({"error": str(exc)}).encode("utf-8")
                self.send_response(500)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        else:
            super().do_GET()

if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", 8000), partial(Handler, directory=str(FRONTEND)))
    print("DriftGuard: http://127.0.0.1:8000")
    server.serve_forever()
    