import csv
import json
import tempfile
import threading
import unittest
from copy import deepcopy
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import urlopen
from backend import server as app


def sample_reports():
    first = dict(window="1", n="5001", eligible="True",
                 start="2025-01-02 00:00:00", end="2025-01-02 01:00:00",
                 **{k: "0.1" for k in app.METRICS})
    second = dict(first, window="2", n="5000", start="2025-01-02 01:00:01",
                  end="2025-01-02 02:00:00", **{k: "0.2" for k in app.METRICS})
    replay = [first, second]
    errors = [dict(r, mae="1.0", rmse="2.0") for r in replay]
    nearest = [{k: r[k] for k in ("window", "n", "start", "end")} for r in replay]
    nearest[0].update(nearest_prior="", distance="")
    nearest[1].update(nearest_prior="1.0", distance="0.1")
    return dict(replay=replay, errors=errors, nearest=nearest)


def write_reports(folder, data):
    for name, rows in data.items():
        with (folder / app.FILES[name]).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


class DashboardTests(unittest.TestCase):
    def test_reports_and_missing_file(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(app, "REPORTS", Path(tmp)):
            data = sample_reports()
            write_reports(Path(tmp), data)
            server = ThreadingHTTPServer(("127.0.0.1", 0), partial(app.Handler, directory=str(app.FRONTEND)))
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                url = f"http://127.0.0.1:{server.server_port}/api/reports"
                with urlopen(url) as response:
                    self.assertEqual(response.status, 200)
                    self.assertEqual(json.load(response), data)
                stale = deepcopy(data)
                stale["errors"][0]["n"] = "5000"
                write_reports(Path(tmp), stale)
                with self.assertRaises(HTTPError) as mismatch:
                    urlopen(url)
                self.assertEqual(mismatch.exception.code, 500)
                self.assertIn("regenerate", json.load(mismatch.exception)["error"])
                (Path(tmp) / app.FILES["errors"]).unlink()
                with self.assertRaises(HTTPError) as error:
                    urlopen(url)
                self.assertEqual(error.exception.code, 500)
            finally:
                server.shutdown()
                server.server_close()
                thread.join()

    def test_mixed_metrics_boundaries_and_eligibility(self):
        for field, value in (("start", "2025-01-01"), ("eligible", "False"),
                             (app.METRICS[0], "0.3")):
            data = sample_reports()
            data["errors"][0][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "regenerate"):
                app.validate_reports(data)
        data = sample_reports()
        data["nearest"][1]["distance"] = "0.5"
        with self.assertRaisesRegex(ValueError, "regenerate"):
            app.validate_reports(data)

    def test_legacy_and_ineligible_reports(self):
        data = sample_reports()
        for row in data["replay"] + data["errors"]:
            del row["eligible"]
        app.validate_reports(data)
        data = sample_reports()
        for name in ("replay", "errors"):
            data[name][0].update(n="2", eligible="False")
            data[name] = data[name][:1]
        data["nearest"] = []
        app.validate_reports(data)
