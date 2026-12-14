# Per-run egress gateway: the agent's ONLY route out.
#  - tinyproxy :8888  allowlisted HTTPS CONNECT proxy (Anthropic API only)
#  - nginx    :11434 reverse proxy to the host's local Ollama (Host header rewritten: Ollama rejects non-local hosts)
#  - per-token API mode: rewrite_proxy.py :11434 (strips the CLI's own system-prompt injections) -> nginx :11435
#  - socat           raw TCP forwards given in $FORWARDS (e.g. an SSH tunnel endpoint on the host)
FROM alpine:3.20
RUN apk add --no-cache tinyproxy socat nginx python3
COPY tinyproxy.conf /etc/tinyproxy/tinyproxy.conf
COPY filter /etc/tinyproxy/filter
COPY entry.sh /entry.sh
COPY rewrite_proxy.py /rewrite_proxy.py
ENTRYPOINT ["/bin/sh", "/entry.sh"]
