import json
from pathlib import Path
import threading
import unittest
from urllib.request import urlopen, Request
from urllib.error import HTTPError
from triage import tokenize, load_model, TicketClassifier, evaluate
from server import make_server

class ClassifierTests(unittest.TestCase):
    def setUp(self):
        self.model = load_model()

    def test_classifies_billing(self):
        self.assertEqual(self.model.predict("duplicate payment charge refund").category, "billing")

    def test_classifies_account(self):
        self.assertEqual(self.model.predict("account password reset login").category, "account")

    def test_classifies_order(self):
        self.assertEqual(self.model.predict("order shipment tracking delivery").category, "orders")

    def test_classifies_technical(self):
        self.assertEqual(self.model.predict("dashboard browser crash server error").category, "technical")

    def test_unknown_routes_to_review(self):
        result = self.model.predict("quantum nebula telescope")
        self.assertEqual(result.category, "unknown")
        self.assertEqual(result.route, "human-review")

    def test_low_coverage_routes_to_review(self):
        result = self.model.predict("refund planetary telescope waterfall nebula")
        self.assertEqual(result.route, "human-review")

    def test_invalid_input(self):
        for value in ("", None, "x"*5001):
            with self.assertRaises(ValueError):
                self.model.predict(value)

    def test_email_not_tokenized(self):
        self.assertEqual(tokenize("alice@example.com refund"), ["refund"])

    def test_fit_validation(self):
        with self.assertRaises(ValueError):
            TicketClassifier().fit([{"category":"billing","text":"invoice"}])

    def test_synthetic_holdout(self):
        records = json.loads((Path(__file__).parents[1] / "data/evaluation.json").read_text())
        report = evaluate(self.model, records)
        self.assertEqual(report["examples"], 12)
        self.assertGreaterEqual(report["top_label_accuracy"], .75)
        self.assertGreater(report["auto_route_coverage"], 0)
        self.assertEqual(report["auto_route_accuracy"], 1.0)

class APITests(unittest.TestCase):
    def setUp(self):
        self.server = make_server(0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = "http://127.0.0.1:" + str(self.server.server_port)

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def test_health_and_triage(self):
        self.assertEqual(json.load(urlopen(self.url+"/health"))["status"], "ok")
        req = Request(self.url+"/triage", data=b'{"text":"invoice payment refund"}', headers={"Content-Type":"application/json"})
        result = json.load(urlopen(req))
        self.assertEqual(result["category"], "billing")

    def test_malformed_request(self):
        req = Request(self.url+"/triage", data=b'{}', headers={"Content-Type":"application/json"})
        with self.assertRaises(HTTPError) as err:
            urlopen(req)
        self.assertEqual(err.exception.code, 400)

if __name__ == "__main__":
    unittest.main()
