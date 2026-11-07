#!/usr/bin/env bash
# Separate public-only Pi MCP image from verified, root-owned public inputs.
set -euo pipefail
umask 077
export PATH=/usr/sbin:/usr/bin:/sbin:/bin
[[ $EUID == 0 ]] || { printf 'Root-owned trusted staging and execution required\n' >&2; exit 1; }
candidate=false
if [[ ${1:-} == --npm-candidate ]]; then candidate=true; shift; fi
runtime_inputs=${1:?Usage: prepare-full-agent-runtime.sh [--npm-candidate] HISTORICAL_RUNTIME_INPUTS HISTORICAL_LOCKED_PI_PACKAGES PINNED_NATIVE_GWS_BINARY}
pi_packages=${2:?Locked public Pi dependency directory required}
gws_binary=${3:?Pinned native GWS binary required}
script_dir=$(cd -- "$(dirname -- "$0")" && pwd)
build_dir=$(mktemp -d /tmp/full-agent-runtime.XXXXXXXX)
trap 'rm -rf -- "$build_dir"' ERR
/usr/bin/python3 -I "$script_dir/verify_pi_mcp_runtime_inputs.py" "$runtime_inputs" "$pi_packages" "$build_dir/image"
if [[ $candidate == true ]]; then
  /usr/bin/python3 -I "$script_dir/stage_pi_npm_candidate.py" "$build_dir/image"
else
  cmp "$build_dir/image/pi-pkgs/package-lock.json" "$script_dir/../../pi/pi-pkgs/package-lock.json"
  cmp "$build_dir/image/pi-pkgs/package.json" "$script_dir/../../pi/pi-pkgs/package.json"
fi
# Use the same native manifest verifier as the reproducible deployment builder.
/usr/bin/python3 -I - "$script_dir" "$gws_binary" "$build_dir/image/gws" <<'PY_GWS'
from pathlib import Path
import runpy
import shutil
import sys
repo = Path(sys.argv[1]).resolve().parents[2]
api = runpy.run_path(str(repo / 'src/gmail_search/deploy/image.py'))
source, target = Path(sys.argv[2]), Path(sys.argv[3])
api['verify_gws_input'](repo, source)
shutil.copyfile(source, target)
target.chmod(0o755)
api['verify_gws_input'](repo, target)
PY_GWS
for name in guest-agent-vsock-bridge.py guest_run_bootstrap.py guest_tool_config.py guest_mail_tools.py guest_mail_tool_cli.py guest_mail_mcp.py guest_attachment_transport.py guest_attachment_download.py guest_agent_bootstrap.py guest_agent_pi.py guest_agent_claude.py guest_agent.py guest-agent-mail-mcp.ts guest-mail-server.ts guest-agent-workflow.ts guest-agent-subagent-mail-mcp.ts; do
  cp "$script_dir/$name" "$build_dir/image/"
done
cp -r "$script_dir/workflow-agents" "$build_dir/image/"
# Precompiled Pi extensions (guest_agent_pi seeds /tmp/jiti from these).
"$script_dir/warm-jiti-cache.sh" "$build_dir/image"
chmod -R a+rX "$build_dir/image"
mksquashfs "$build_dir/image" "$build_dir/agent-full.squashfs" -all-root -noappend -comp zstd -processors 2 -mem 256M -no-progress
sha256sum "$build_dir/agent-full.squashfs" > "$build_dir/SHA256SUMS"
printf 'Prepared immutable synthetic full-agent runtime: %s\n' "$build_dir"
