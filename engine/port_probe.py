"""Can CPython inside a-Shell listen on a TCP port? Serves GET / for N seconds on 127.0.0.1:PORT."""
import http.server
import json
import sys
import threading
import time

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8080
SECS = float(sys.argv[2]) if len(sys.argv) > 2 else 60


class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps({"ok": True, "t": time.time()}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


srv = http.server.HTTPServer(("127.0.0.1", PORT), H)
print("listening", PORT, flush=True)
threading.Timer(SECS, srv.shutdown).start()
srv.serve_forever()
print("stopped", flush=True)
