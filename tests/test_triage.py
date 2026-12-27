import json
from pathlib import Path
import threading
import unittest
from urllib.request import urlopen, Request
from urllib.error import HTTPError
from triage import tokenize, load_model, TicketClassifier, evaluate
from server import make_server, MAX_BATCH_BYTES, MAX_BATCH_TICKETS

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

    def post_batch(self, payload):
        req = Request(self.url + "/triage/batch", data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
        with urlopen(req) as response:
            self.assertEqual(response.headers["Cache-Control"], "no-store")
            return json.load(response)

    def test_batch_routes_and_summary(self):
        tickets = [{"text": "duplicate payment charge refund"},
                   {"text": "quantum nebula telescope"},
                   {"text": "order shipment tracking delivery"}]
        report = self.post_batch({"tickets": tickets})
        self.assertEqual([r["index"] for r in report["results"]], [0, 1, 2])
        self.assertEqual([r["route"] for r in report["results"]],
                         ["billing", "human-review", "orders"])
        self.assertEqual(report["summary"], {"total": 3, "auto_routed": 2,
                         "human_review": 1, "routes": {"billing": 1, "human-review": 1, "orders": 1}})
        self.assertNotIn("duplicate payment", json.dumps(report))
        self.assertTrue(all("text" not in result for result in report["results"]))

    def test_batch_matches_single_predictions(self):
        texts = ["dashboard browser crash server error", "quantum nebula telescope"]
        report = self.post_batch({"tickets": [{"text": text} for text in texts]})
        for index, text in enumerate(texts):
            req = Request(self.url + "/triage", data=json.dumps({"text": text}).encode())
            with urlopen(req) as response:
                expected = json.load(response)
            self.assertEqual(report["results"][index], {"index": index, **expected})

    def test_batch_boundary_size(self):
        report = self.post_batch({"tickets": [{"text": "invoice payment refund"}] * MAX_BATCH_TICKETS})
        self.assertEqual(report["summary"]["total"], MAX_BATCH_TICKETS)
        for tickets in ([], [{"text": "invoice"}] * (MAX_BATCH_TICKETS + 1), "invoice", None):
            with self.subTest(tickets=type(tickets).__name__):
                with self.assertRaises(HTTPError) as err:
                    self.post_batch({"tickets": tickets})
                self.assertEqual(err.exception.code, 400)
                err.exception.close()

    def test_batch_rejects_invalid_ticket_without_partial_results(self):
        for invalid in ({}, {"text": ""}, {"text": "x" * 5001}, {"text": 42}, "not-an-object"):
            with self.subTest(invalid=type(invalid).__name__):
                with self.assertRaises(HTTPError) as err:
                    self.post_batch({"tickets": [{"text": "invoice payment refund"}, invalid]})
                self.assertEqual(err.exception.code, 400)
                with err.exception as response:
                    body = json.load(response)
                self.assertIn("index 1", body["error"])
                self.assertNotIn("results", body)

    def test_batch_rejects_oversized_body(self):
        req = Request(self.url + "/triage/batch", data=b" " * (MAX_BATCH_BYTES + 1))
        with self.assertRaises(HTTPError) as err:
            urlopen(req)
        self.assertEqual(err.exception.code, 413)
        err.exception.close()

    def test_batch_rejects_malformed_json_and_non_objects(self):
        for payload in (b"{", b"[]", b"null"):
            req = Request(self.url + "/triage/batch", data=payload)
            with self.assertRaises(HTTPError) as err:
                urlopen(req)
            self.assertEqual(err.exception.code, 400)
            err.exception.close()

if __name__ == "__main__":
    unittest.main()
