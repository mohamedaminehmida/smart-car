#!/usr/bin/env bash
# One-time setup on the Raspberry Pi (Raspberry Pi OS Bookworm, 64-bit recommended).
set -euo pipefail

sudo apt update
sudo apt install -y python3-venv python3-opencv python3-picamera2 python3-numpy i2c-tools openssl
sudo raspi-config nonint do_i2c 0        # the motor/servo shield is on I2C

cd "$(dirname "$0")/../pi"
# --system-site-packages: reuse apt's opencv, numpy and picamera2 (they are not on PyPI for the Pi)
python3 -m venv --system-site-packages .venv
.venv/bin/pip install -r requirements.txt

echo
echo "Done. Check the shield answers on I2C (expect 18):  i2cdetect -y 1"
echo "Start the console:  scripts/run.sh   then open http://<pi-address>:8000"
