import json
import tempfile
import threading
import unittest
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import urlopen
from backend import server as app

class DashboardTests(unittest.TestCase):
    def test_reports_and_missing_file(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(app, "REPORTS", Path(tmp)):
            for filename in app.FILES.values():
                (Path(tmp) / filename).write_text("window,n\n1,5\n", encoding="utf-8")
            server = ThreadingHTTPServer(("127.0.0.1", 0), partial(app.Handler, directory=str(app.FRONTEND)))
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                url = f"http://127.0.0.1:{server.server_port}/api/reports"
                with urlopen(url) as response:
                    self.assertEqual(response.status, 200)
                    data = json.load(response)
                self.assertEqual(set(data), set(app.FILES))
                self.assertEqual(data["replay"], [{"window": "1", "n": "5"}])
                (Path(tmp) / app.FILES["errors"]).unlink()
                with self.assertRaises(HTTPError) as error:
                    urlopen(url)
                self.assertEqual(error.exception.code, 500)
            finally:
                server.shutdown()
                server.server_close()
                thread.join()
                