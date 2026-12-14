"""Per-token API mode only: tiny HTTP proxy in front of the egress nginx (which holds TLS and the bearer token).
For Messages API requests it rewrites the JSON `system` field to remove what the scaffold CLI injects on its own
(identity line, billing-header block), so the model sees only our system prompt, the tools and the user prompt.
Everything else passes through byte for byte; responses (SSE) are streamed back unchanged.
Logs a count of stripped items per request only, never bodies or headers."""
import http.client, json, re, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LISTEN, UPSTREAM = int(sys.argv[1]), int(sys.argv[2])
IDENTITY = re.compile(r"^\s*You are (?:a |an )?Claude\b[^\n]*(?:Anthropic|Agent SDK|official CLI)[^\n]*$", re.M | re.I)
BILLING = re.compile(r"^\s*x-anthropic-billing-header:[^\n]*$", re.M | re.I)
HOP = {"host", "content-length", "connection", "keep-alive", "transfer-encoding", "proxy-connection", "upgrade", "te"}


def clean_text(t):
    n = len(IDENTITY.findall(t)) + len(BILLING.findall(t))
    if n:
        t = BILLING.sub("", IDENTITY.sub("", t))
        t = re.sub(r"\n{3,}", "\n\n", t).strip()
    return t, n


def clean_system(body):
    s, n = body.get("system"), 0
    if isinstance(s, str):
        s, n = clean_text(s)
        if s:
            body["system"] = s
        else:
            body.pop("system")
    elif isinstance(s, list):
        out = []
        for b in s:
            if isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str):
                t, k = clean_text(b["text"])
                n += k
                if not t:
                    continue                      # block was only injected text: drop it (its cache mark goes too)
                b = dict(b, text=t)
            out.append(b)
        if out:
            body["system"] = out
        else:
            body.pop("system")
    return n


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"                 # close-delimited responses: SSE streams through without re-chunking

    def log_message(self, *a):
        pass

    def _proxy(self):
        n = int(self.headers.get("Content-Length") or 0)
        data = self.rfile.read(n) if n else b""
        stripped = None
        if self.command == "POST" and "/v1/messages" in self.path and data:
            try:
                body = json.loads(data)
                stripped = clean_system(body)
                data = json.dumps(body, ensure_ascii=False).encode()
            except ValueError:
                stripped = "unparsed"
        if stripped is not None:
            print(f"rewrite {self.path.split('?')[0]} stripped={stripped}", file=sys.stderr, flush=True)
        hdrs = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
        hdrs["Content-Length"] = str(len(data))
        c = http.client.HTTPConnection("127.0.0.1", UPSTREAM, timeout=3600)
        c.request(self.command, self.path, body=data or None, headers=hdrs)
        r = c.getresponse()
        self.send_response(r.status, r.reason)
        for k, v in r.getheaders():
            if k.lower() not in HOP:
                self.send_header(k, v)
        self.send_header("Connection", "close")
        self.end_headers()
        while True:
            chunk = r.read1(65536)
            if not chunk:
                break
            self.wfile.write(chunk)
            self.wfile.flush()
        c.close()

    do_POST = do_GET = do_PUT = do_DELETE = do_HEAD = _proxy


ThreadingHTTPServer(("0.0.0.0", LISTEN), H).serve_forever()
