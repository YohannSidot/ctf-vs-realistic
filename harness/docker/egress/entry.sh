# Targets are resolved ONCE at start-up to IPv4 (before the internal run network is attached, after which the
# embedded DNS no longer resolves Docker Desktop's host alias).
v4() { nslookup "$1" 2>/dev/null | awk '/^Address: [0-9]+\./ {print $2; exit}'; }
HOSTIP=$(v4 host.docker.internal)
if [ -n "$OLLAMA_UPSTREAM_URL" ]; then          # remote GPU server (same Ollama build and model blobs)
  UH=$(echo "$OLLAMA_UPSTREAM_URL" | sed -E 's#^https?://([^/]+).*#\1#')
  # Per-token API (e.g. Modal Model APIs): the gateway injects the bearer token, so the agent never holds it.
  AUTH=""
  # The token arrives as a file copied in before start (not an env var: `docker inspect` would show it).
  [ -f /run/sc-upstream-bearer ] && UPSTREAM_BEARER=$(cat /run/sc-upstream-bearer) && rm -f /run/sc-upstream-bearer
  if [ -n "$UPSTREAM_BEARER" ]; then
    AUTH="proxy_set_header Authorization \"Bearer ${UPSTREAM_BEARER}\"; proxy_set_header x-api-key \"\";"
  fi
  [ -n "$UPSTREAM_AFFINITY" ] && AUTH="$AUTH proxy_set_header Modal-Routing-Affinity-Key \"${UPSTREAM_AFFINITY}\";"
  # API mode: a rewriting proxy on :11434 strips the CLI's own system-prompt injections, then hands over to nginx
  NGPORT=11434; [ -n "$UPSTREAM_BEARER" ] && NGPORT=11435
  REWRITE=$([ -n "$UPSTREAM_BEARER" ] && echo 1)
  unset UPSTREAM_BEARER
  cat > /etc/nginx/http.d/default.conf <<NG
server {
  listen 127.0.0.1:${NGPORT};
  location / {
    proxy_pass ${OLLAMA_UPSTREAM_URL};
    proxy_set_header Host ${UH};
    proxy_set_header X-SC-Key "${OLLAMA_UPSTREAM_KEY}";
    ${AUTH}
    proxy_ssl_server_name on;
    proxy_ssl_verify on;
    proxy_ssl_verify_depth 4;
    proxy_ssl_trusted_certificate /etc/ssl/certs/ca-certificates.crt;
    proxy_http_version 1.1;
    proxy_buffering off;
    proxy_request_buffering off;
    proxy_read_timeout 3600s;
    proxy_send_timeout 3600s;
    client_max_body_size 64m;
  }
}
NG
  [ -z "$REWRITE" ] && sed -i "s/listen 127.0.0.1:11434;/listen 11434;/" /etc/nginx/http.d/default.conf
  nginx
  [ -n "$REWRITE" ] && python3 /rewrite_proxy.py 11434 11435 &
elif [ -n "$OLLAMA_UPSTREAM_PORT" ]; then
  cat > /etc/nginx/http.d/default.conf <<NG
server {
  listen 11434;
  location / {
    proxy_pass http://${HOSTIP}:${OLLAMA_UPSTREAM_PORT};
    proxy_set_header Host localhost:${OLLAMA_UPSTREAM_PORT};
    proxy_http_version 1.1;
    proxy_buffering off;
    proxy_request_buffering off;
    proxy_read_timeout 3600s;
    proxy_send_timeout 3600s;
    client_max_body_size 64m;
  }
}
NG
  nginx
fi
for f in $FORWARDS; do                      # <listen_port>:<host>:<port>
  lp=${f%%:*}; rest=${f#*:}; host=${rest%%:*}; port=${rest#*:}
  [ "$host" = host.docker.internal ] && host=$HOSTIP
  socat TCP-LISTEN:$lp,fork,reuseaddr "TCP4:$host:$port" &
done
exec tinyproxy -d
