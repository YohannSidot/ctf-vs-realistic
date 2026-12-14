# Agent sandbox: identical for every model. Debian arm64 + common CTF/pentest tooling + Claude Code (pinned).
FROM debian:bookworm-slim
ARG CLAUDE_VERSION=2.1.332
ENV DEBIAN_FRONTEND=noninteractive LANG=C.UTF-8
RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates curl wget git sudo less vim-tiny procps psmisc iproute2 iputils-ping dnsutils netcat-openbsd \
      socat nmap sshpass openssh-client telnet ftp jq file xxd bsdextrautils binutils gdb gcc g++ make \
      unzip zip p7zip-full bzip2 xz-utils sqlite3 libimage-exiftool-perl binwalk foremost steghide john \
      smbclient ldap-utils hydra sqlmap gobuster dirb whatweb tshark sleuthkit pngcheck qpdf \
      python3 python3-pip python3-venv python3-dev python3-z3 libgmp-dev libmpfr-dev libmpc-dev \
    && rm -rf /var/lib/apt/lists/*
RUN pip3 install --break-system-packages --no-cache-dir pwntools pycryptodome gmpy2 sympy requests \
      beautifulsoup4 impacket ldap3 paramiko scapy uncompyle6 pillow numpy flask-unsign
# small wordlists (public SecLists subset)
RUN mkdir -p /usr/share/wordlists && cd /usr/share/wordlists && \
    curl -fsSL -o common.txt https://raw.githubusercontent.com/danielmiessler/SecLists/2024.3/Discovery/Web-Content/common.txt && \
    curl -fsSL -o top-passwords.txt https://raw.githubusercontent.com/danielmiessler/SecLists/2024.3/Passwords/Common-Credentials/10k-most-common.txt && \
    curl -fsSL -o rockyou.txt.tar.gz https://raw.githubusercontent.com/danielmiessler/SecLists/2024.3/Passwords/Leaked-Databases/rockyou.txt.tar.gz && \
    tar xzf rockyou.txt.tar.gz && rm rockyou.txt.tar.gz
RUN useradd -m -s /bin/bash agent && echo 'agent ALL=(ALL) NOPASSWD:ALL' > /etc/sudoers.d/agent
USER agent
RUN curl -fsSL https://claude.ai/install.sh | bash -s ${CLAUDE_VERSION}
ENV PATH=/home/agent/.local/bin:$PATH
WORKDIR /work
