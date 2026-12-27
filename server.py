"""Local-only JSON API for the ticket classifier; no external service or API keys."""
from collections import Counter
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from triage import load_model

MAX_BATCH_TICKETS = 50
MAX_BATCH_BYTES = 512_000

def batch_triage(model, value):
    """Classify a bounded batch in input order without returning ticket text."""
    tickets = value.get("tickets")
    if not isinstance(tickets, list) or not 1 <= len(tickets) <= MAX_BATCH_TICKETS:
        raise ValueError("Provide 1–50 tickets")
    results = []
    for index, ticket in enumerate(tickets):
        if not isinstance(ticket, dict):
            raise ValueError(f"Ticket at index {index} must be an object")
        try:
            result = model.predict(ticket.get("text"))
        except ValueError:
            raise ValueError(f"Ticket at index {index} requires text (1–5000 characters)") from None
        results.append({"index": index, **asdict(result)})
    routes = Counter(result["route"] for result in results)
    review = routes.get("human-review", 0)
    return {"results": results, "summary": {"total": len(results),
            "auto_routed": len(results) - review, "human_review": review,
            "routes": dict(sorted(routes.items()))}}

def make_server(port=8000):
    model = load_model()
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass  # Never log ticket content.
        def respond(self, status, data):
            body = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        def do_GET(self):
            if self.path == "/health":
                return self.respond(200, {"status": "ok"})
            self.respond(404, {"error": "Not found"})
        def do_POST(self):
            if self.path not in ("/triage", "/triage/batch"):
                return self.respond(404, {"error": "Not found"})
            batch = self.path == "/triage/batch"
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= (MAX_BATCH_BYTES if batch else 32000):
                    return self.respond(413, {"error": "Invalid body size"})
                value = json.loads(self.rfile.read(length))
                if not isinstance(value, dict):
                    raise ValueError("Expected object")
                if batch:
                    try:
                        result = batch_triage(model, value)
                    except ValueError as exc:
                        return self.respond(400, {"error": str(exc)})
                    return self.respond(200, result)
                result = model.predict(value.get("text"))
                self.respond(200, asdict(result))
            except (ValueError, TypeError, UnicodeError):
                self.respond(400, {"error": ("Provide a JSON object with a tickets array" if batch else
                    "Provide JSON with non-empty text (max 5000 characters)")})
    return ThreadingHTTPServer(("127.0.0.1", port), Handler)

if __name__ == "__main__":
    server = make_server()
    print("Ticket triage running at http://127.0.0.1:8000")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
