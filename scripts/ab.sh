#!/usr/bin/env bash
# Run one prompt headless twice from the same directory, once with memory injection
# (CCM_INJECT=1) and once without (CCM_INJECT=0), and print for each run the tool
# calls, tokens, duration, notes injected and final answer.
#
#   scripts/ab.sh [--headless-ab] <cwd> <prompt> [extra claude args...]
#
# Both runs use the installed hooks (scripts/install-hooks.sh); CCM_INJECT=0 makes the
# first run log only. Raw stream-json output is kept in a temporary directory printed at
# the end.
set -euo pipefail

if [[ "${1:-}" == "--headless-ab" ]]; then
  shift
fi
if [[ $# -lt 2 ]]; then
  echo "usage: $0 [--headless-ab] <cwd> <prompt> [extra claude args...]" >&2
  exit 2
fi

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
workdir="$1"
prompt="$2"
shift 2
python="$repo/.venv/bin/python"
shadow_log="${HOME}/.local/state/ccmem/shadow.jsonl"
out_dir="$(mktemp -d -t ccmem-ab-XXXXXX)"

run_arm() {
  local label="$1" inject="$2"
  local out="$out_dir/$label.jsonl"
  (cd "$workdir" && CCM_INJECT="$inject" claude -p "$prompt" \
    --no-session-persistence --output-format stream-json --verbose \
    "$@" < /dev/null > "$out")
  "$python" - "$label" "$out" "$shadow_log" <<'PY'
import json
import sys
from pathlib import Path

label, out_path, shadow_path = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
tool_calls = 0
main_tool_calls = 0
result = None
for line in out_path.read_text().splitlines():
    if not line.strip():
        continue
    message = json.loads(line)
    if message.get("type") == "assistant":
        for block in message["message"].get("content", []):
            if block.get("type") == "tool_use":
                tool_calls += 1
                main_tool_calls += message.get("parent_tool_use_id") is None
    elif message.get("type") == "result":
        result = message
if result is None:
    sys.exit(f"{label}: no result message in {out_path}")
usage = result.get("usage", {})
fresh = usage.get("input_tokens", 0) + usage.get("output_tokens", 0)
cached = usage.get("cache_creation_input_tokens", 0) + usage.get("cache_read_input_tokens", 0)
session_id = result.get("session_id")
shadow_rows = []
if shadow_path.exists():
    for line in shadow_path.read_text().splitlines():
        if session_id and f'"{session_id}"' in line:
            shadow_rows.append(json.loads(line))
injected = [n for row in shadow_rows for n in row.get("injected", [])]
print(f"== {label} (session {session_id})")
print(f"tool calls: {tool_calls} ({main_tool_calls} in the main session)")
print(f"tokens: {fresh + cached} total = {usage.get('input_tokens', 0)} in + "
      f"{usage.get('output_tokens', 0)} out + {cached} cache "
      f"(cost ${result.get('total_cost_usd', 0):.4f})")
print(f"duration: {result.get('duration_ms', 0) / 1000:.1f} s, turns: {result.get('num_turns')}")
print(f"shadow log rows: {len(shadow_rows)}, notes injected: {len(injected)}")
for note_id in injected:
    print(f"  {note_id}")
print("final answer:")
print(result.get("result", "").strip())
print()
PY
}

run_arm without-injection 0 "$@"
run_arm with-injection 1 "$@"
echo "raw output: $out_dir"
