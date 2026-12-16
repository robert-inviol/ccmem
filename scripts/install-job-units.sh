#!/usr/bin/env bash
# Installs the systemd user units that run ccmem's background jobs (ccmem.jobs): the
# index rebuild, the card run with its note checks, the session-end transcript scrub and
# the session summary, which the hook starts; and the count of repeated corrections
# (ccmem.repeats), which a timer starts once a day. All run in the ccm-jobs slice, which
# caps their CPU and memory together. Logs: journalctl --user -u 'ccm-*'.
#
#   scripts/install-job-units.sh            install (or reinstall)
#   scripts/install-job-units.sh --remove   stop and delete the units
set -euo pipefail

unit_dir="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
repo="$(cd "$(dirname "$0")/.." && pwd)"
units=(ccm-jobs.slice ccm-index.service ccm-cards.service ccm-session-end@.service
       ccm-summarise@.service ccm-repeats.service ccm-repeats.timer)

if [[ "${1:-}" == "--remove" ]]; then
  systemctl --user stop 'ccm-index.service' 'ccm-cards.service' 'ccm-session-end@*.service' \
    'ccm-summarise@*.service' 'ccm-repeats.service' 'ccm-repeats.timer' 2>/dev/null || true
  systemctl --user disable ccm-repeats.timer 2>/dev/null || true
  for unit in "${units[@]}"; do rm -f "$unit_dir/$unit"; done
  systemctl --user daemon-reload
  echo "removed the ccmem job units from $unit_dir"
  exit 0
fi

mkdir -p "$unit_dir"

cat > "$unit_dir/ccm-jobs.slice" <<EOT
[Unit]
Description=ccmem background jobs

[Slice]
CPUQuota=400%
MemoryMax=8G
EOT

# job <unit file> <description> <python -m arguments> <memory cap> <time limit>
job() {
  cat > "$unit_dir/$1" <<EOT
[Unit]
Description=ccmem: $2

[Service]
Type=oneshot
Slice=ccm-jobs.slice
WorkingDirectory=$repo
ExecStart=$repo/.venv/bin/python -m $3
# claude (Haiku calls) and gitleaks live in ~/.local/bin, which the user manager's PATH lacks.
Environment=PATH=%h/.local/bin:/usr/local/bin:/usr/bin:/bin
Environment=PYTHONUNBUFFERED=1
MemoryMax=$4
Nice=10
TimeoutStartSec=$5
EOT
}

job ccm-index.service "rebuild the search indexes" "ccmem.jobs ccm-index" 4G 30min
job ccm-cards.service "note cards, repeat and restatement checks" "ccmem.jobs ccm-cards" 4G 60min
job ccm-session-end@.service "scrub the transcript of session %i" "ccmem.jobs ccm-session-end %i" 2G 30min
job ccm-summarise@.service "summarise session %i and judge its pastes" "ccmem.jobs ccm-summarise %i" 2G 30min
job ccm-repeats.service "count repeated corrections" "ccmem.repeats" 3G 30min

cat > "$unit_dir/ccm-repeats.timer" <<EOT
[Unit]
Description=ccmem: count repeated corrections once a day

[Timer]
OnCalendar=*-*-* 07:30
Persistent=true

[Install]
WantedBy=timers.target
EOT

systemctl --user daemon-reload
systemctl --user enable --now ccm-repeats.timer
for unit in "${units[@]}"; do systemd-analyze --user verify "$unit_dir/$unit" 2>&1 | grep -v '^$' || true; done
echo "installed ${units[*]} in $unit_dir"
