"""Local, read-only dashboard for the exploratory DriftGuard reports."""
import csv
import json
import math
from datetime import datetime
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
FRONTEND = ROOT / "frontend"
FILES = {"replay": "validation_replay.csv", "errors": "validation_window_errors.csv", "nearest": "validation_nearest_prior.csv"}

# Keep this standard-library service runnable as python backend/server.py.
METRICS = ("ks_trip_distance", "ks_passenger_count", "tv_PULocationID",
           "tv_DOLocationID", "tv_pickup_hour", "tv_pickup_weekday")
REGENERATE = "Inconsistent validation reports; regenerate all three CSVs together."


def validate_reports(data):
    """Reject mixed replay/error/fingerprint CSV snapshots before serving them."""
    def require(condition):
        if not condition:
            raise ValueError(REGENERATE)

    def identity(row):
        window, count = int(row["window"]), int(row["n"])
        start, end = datetime.fromisoformat(row["start"]), datetime.fromisoformat(row["end"])
        require(window > 0 and count > 0 and start <= end)
        return window, count, start, end

    def eligible(row):
        if "eligible" not in row:  # Legacy reports used the count threshold only.
            return int(row["n"]) >= 5000
        flag = row["eligible"].lower()
        require(flag in ("true", "false"))
        return flag == "true" and int(row["n"]) >= 5000

    def scores(row):
        result = tuple(float(row[k]) for k in METRICS)
        require(all(math.isfinite(x) and 0 <= x <= 1 for x in result))
        return result

    try:
        replay, errors, nearest = (data[name] for name in ("replay", "errors", "nearest"))
        require(bool(replay) and len(replay) == len(errors))
        new_format = "eligible" in replay[0]
        eligible_rows = []
        previous = None
        for row, err in zip(replay, errors):
            ident = identity(row)
            require(ident == identity(err))
            require(("eligible" in row) == new_format == ("eligible" in err))
            if new_format:
                require(row["eligible"].lower() == err["eligible"].lower())
            if previous:
                require(ident[0] > previous[0])
                require(ident[2] > previous[3] if new_format else ident[2] >= previous[3])
            previous = ident
            vector = scores(row)
            require(all(math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
                        for a, b in zip(vector, scores(err))))
            require(all(math.isfinite(float(err[k])) and float(err[k]) >= 0
                        for k in ("mae", "rmse")))
            if eligible(row):
                eligible_rows.append((ident, vector))
        require(len(nearest) == len(eligible_rows))
        for i, (row, (ident, vector)) in enumerate(zip(nearest, eligible_rows)):
            require(identity(row) == ident)
            if i == 0:
                require(row["nearest_prior"] == "" and row["distance"] == "")
            else:
                prior = float(row["nearest_prior"])
                distances = {key[0]: math.sqrt(sum((a-b)**2 for a,b in zip(vector, other)) / len(METRICS))
                             for key, other in eligible_rows[:i]}
                require(prior in distances)
                require(math.isclose(float(row["distance"]), distances[prior], rel_tol=1e-12, abs_tol=1e-12)
                        and math.isclose(distances[prior], min(distances.values()), rel_tol=1e-12, abs_tol=1e-12))
    except (KeyError, TypeError, ValueError, OverflowError, AttributeError) as exc:
        raise ValueError(REGENERATE) from exc


class Handler(SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/api/reports":
            try:
                data = {}
                for name, filename in FILES.items():
                    with (REPORTS / filename).open(newline="", encoding="utf-8-sig") as f:
                        data[name] = list(csv.DictReader(f))
                validate_reports(data)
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
    