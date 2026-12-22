"""Local-only JSON API for the ticket classifier; no external service or API keys."""
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from triage import load_model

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
            if self.path != "/triage":
                return self.respond(404, {"error": "Not found"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 32000:
                    return self.respond(413, {"error": "Invalid body size"})
                value = json.loads(self.rfile.read(length))
                if not isinstance(value, dict):
                    raise ValueError("Expected object")
                result = model.predict(value.get("text"))
                self.respond(200, asdict(result))
            except (ValueError, TypeError, UnicodeError):
                self.respond(400, {"error": "Provide JSON with non-empty text (max 5000 characters)"})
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
