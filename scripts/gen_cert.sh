#!/usr/bin/env bash
# Self-signed certificate so the console can be served over HTTPS (needed by some
# browsers before they expose a Bluetooth gamepad). Browsers show a one-time warning.
set -euo pipefail
cd "$(dirname "$0")/../pi"
mkdir -p certs
IP="$(hostname -I | awk '{print $1}')"
openssl req -x509 -newkey rsa:2048 -nodes -days 825 \
  -keyout certs/key.pem -out certs/cert.pem -subj "/CN=$(hostname).local" \
  -addext "subjectAltName=DNS:$(hostname).local,DNS:$(hostname),IP:${IP}"
echo "Created pi/certs. Start with: scripts/run.sh --https  ->  https://${IP}:8000"
