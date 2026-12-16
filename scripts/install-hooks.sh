#!/usr/bin/env bash
# Installs the ccmem hooks into ~/.claude/settings.json, replacing any earlier
# ccmem.hook or memsc.hook entries and keeping every other hook. Prompt and tool hooks run synchronously
# so Claude Code reads their recall output and reminders; CCM_INJECT=0 in the environment makes them
# log only.
#
#   scripts/install-hooks.sh            install
#   scripts/install-hooks.sh --remove   remove the ccmem.hook and memsc.hook entries only
set -euo pipefail

settings="$HOME/.claude/settings.json"
repo="$(cd "$(dirname "$0")/.." && pwd)"
hooks="$repo/data/hooks.json"
backup="$settings.bak-ccmem-$(date +%Y%m%dT%H%M%S)"

without_ccmem='.hooks |= with_entries(.value |= map(select(all(.hooks[]; .command | (contains("ccmem.hook") or contains("memsc.hook")) | not)))) | .hooks |= with_entries(select(.value | length > 0))'

command="$repo/.venv/bin/python -m ccmem.hook"
mkdir -p "$repo/data"
jq -n --arg c "$command" '{hooks: {
  SessionStart: [{hooks: [{type: "command", command: $c, timeout: 10}]}],
  UserPromptSubmit: [{hooks: [{type: "command", command: $c, timeout: 5}]}],
  PreToolUse: [{matcher: "Bash|mcp__.*", hooks: [{type: "command", command: $c, timeout: 5}]}],
  PostToolUse: [{matcher: "*", hooks: [{type: "command", command: $c, timeout: 5}]}],
  SessionEnd: [{hooks: [{type: "command", command: $c, timeout: 10}]}]
}}' > "$hooks"

cp "$settings" "$backup"
if [[ "${1:-}" == "--remove" ]]; then
  jq "$without_ccmem" "$backup" > "$settings.tmp"
else
  jq --slurpfile add "$hooks" "$without_ccmem"' | reduce ($add[0].hooks | to_entries[]) as $e (.; .hooks[$e.key] = ((.hooks[$e.key] // []) + $e.value))' "$backup" > "$settings.tmp"
fi
jq -e . "$settings.tmp" > /dev/null
mv "$settings.tmp" "$settings"
jq -c '.hooks | to_entries[] | {event: .key, ccmem: [.value[].hooks[] | select(.command | contains("ccmem.hook")) | {timeout, async}]}' "$settings"
echo "backup: $backup"
