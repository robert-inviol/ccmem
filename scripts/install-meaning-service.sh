#!/usr/bin/env bash
# Installs, enables and starts the meaning-search service as a systemd user unit
# (ccm.d.service), started at login and restarted when it fails. It holds the
# embedding model and the meaning vectors in memory and answers the recall hook on a unix
# socket in ~/.local/state/ccmem/.
#
#   scripts/install-meaning-service.sh            install (or reinstall) and start
#   scripts/install-meaning-service.sh --remove   stop, disable and delete the unit
set -euo pipefail

unit_name="ccm.d.service"
unit_dir="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
unit_file="$unit_dir/$unit_name"
repo="$(cd "$(dirname "$0")/.." && pwd)"

if [[ "${1:-}" == "--remove" ]]; then
  systemctl --user disable --now "$unit_name" 2>/dev/null || true
  rm -f "$unit_file"
  systemctl --user daemon-reload
  echo "removed $unit_file"
  exit 0
fi

mkdir -p "$unit_dir"
cat > "$unit_file" <<EOF
[Unit]
Description=ccmem meaning search (embedding model and vectors for the recall hook)

[Service]
Type=simple
WorkingDirectory=$repo
ExecStart=$repo/.venv/bin/python -m ccmem.meaning_service
Environment=PYTHONUNBUFFERED=1
Environment=HF_HUB_OFFLINE=1
Environment=TOKENIZERS_PARALLELISM=false
Restart=on-failure
RestartSec=5
MemoryMax=3G
CPUQuota=200%
Nice=5

[Install]
WantedBy=default.target
EOF
systemctl --user daemon-reload
systemctl --user enable "$unit_name"
systemctl --user restart "$unit_name"
systemctl --user --no-pager status "$unit_name" | head -5
echo "installed $unit_file"
