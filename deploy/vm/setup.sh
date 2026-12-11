#!/usr/bin/env bash
# One-time setup and redeploy on an Ubuntu VM. Run from the repository root:
#   bash deploy/vm/setup.sh [domain]
# Installs Docker, opens ports 80/443 in the VM firewall, and starts the app.
# The cloud firewall (Oracle security list) must also allow TCP 80 and 443.
set -euo pipefail
cd "$(dirname "$0")/../.."

if ! command -v docker >/dev/null; then
  curl -fsSL https://get.docker.com | sudo sh
  sudo usermod -aG docker "$USER"
fi

# Oracle Ubuntu images reject everything except SSH in iptables.
for port in 80 443; do
  sudo iptables -C INPUT -p tcp --dport "$port" -j ACCEPT 2>/dev/null \
    || sudo iptables -I INPUT 1 -p tcp --dport "$port" -j ACCEPT
done
if command -v netfilter-persistent >/dev/null; then sudo netfilter-persistent save; fi

ip="$(curl -fsS https://api.ipify.org)"
domain="${1:-${ip//./-}.sslip.io}"
printf 'DOMAIN=%s\nLLAMA_THREADS=%s\n' "$domain" "$(nproc)" > deploy/vm/.env
sudo docker compose -f deploy/vm/compose.yaml --env-file deploy/vm/.env up -d --build
echo "Building can take 20-30 minutes the first time. Then open: https://$domain"
