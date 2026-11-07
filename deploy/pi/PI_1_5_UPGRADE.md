PI is pinned to 1.5.0 (npm stable checked 2026-11-07). Its Node requirement is
>=22.19.0; the Docker Node 24 base and historical guest Node 24.20.0 satisfy it.
The reviewed lock includes the complete PI 1.5.0 family, pi-mcp-adapter 7.0.1,
and pi-subagents 0.87.0. The container CLI and extensions use the same locked
installation. No model IDs or provider selection changed.

The [upstream PI changelog](https://github.com/earendil-works/pi/blob/v1.5.0/packages/coding-agent/CHANGELOG.md)
describes the switch to pi-schema argument validation and extension TypeBox
compatibility. Our tools use JSON schemas. The
[adapter migration notes](https://github.com/nicobailon/pi-mcp-adapter/blob/main/CHANGELOG.md)
require `mcp-adapter.json` for agent-directory discovery and remove `scriptMode`
and `mcpScript`. Explicit config paths retain their names. The
[subagent package notes](https://github.com/nicobailon/pi-subagents/blob/main/CHANGELOG.md)
cover the newer PI compatibility; its published imports are JavaScript. The
workflow liveness and control contracts remain version 1. Built-in MCP is
disabled so the reviewed adapter owns mail tool connections. `--offline`
disables startup catalogs while allowing calls to the configured gateway.

Run synthetic qualification from the repository root, using Node >=22.19:

```sh
npm ci --ignore-scripts --prefix deploy/pi/pi-pkgs
PYTHONPATH=src .venv/bin/python scripts/qualify_pi_runtime.py deploy/pi/pi-pkgs
node scripts/qualify_pi_images.mjs deploy/pi/pi-pkgs/node_modules
# Container lifecycle, async completion, cancellation, and session-scoped cleanup:
docker build -t gmail-search-pi:upgrade-candidate deploy/pi
PYTHONPATH=src .venv/bin/python scripts/smoke_pi_workflow.py --image gmail-search-pi:upgrade-candidate
```

`qualify_pi_runtime.py` exercises the actual published CLI, RPC stats, foreground
and background delegation, a native-written two-child workflow file, authenticated synthetic MCP tools, child usage
accounting, complete lifecycle traces, and workflow settlement. It supplies only
synthetic keys to a local mock server and makes no billed provider calls.

The actual invited deployment builder (`gmail_search.deploy.image`) selects
`deploy/public/worker/pi-1.5-runtime-inputs.json`; it verifies every input tree
and the reviewed package/lock files on each build. Prepare its cache input
without changing the historical cache:

```sh
PYTHONPATH=src .venv/bin/python scripts/prepare_pi_runtime_inputs.py \
  /HISTORICAL/EXTRACTED_INPUTS /NEW/PI_1_5_INPUTS \
  --manifest-output /tmp/pi-1.5-runtime-inputs.json
# Compare the regenerated manifest to the checked-in current manifest.
# Then seed using the existing deployer's --seed-image-inputs option.
```

A complete candidate image was built through that actual `image.build` path:
`d885fd70564b1a161ccb673068f3a55fe418d24817437c2be6dfc2c77a1dbe1f`
(188 MiB). Its guest Jiti cache initialized successfully. The working-tree
`AGENT_FULL_PIN` records these actual built bytes. Jailed VM qualification and
rollout remain separate; no deployed artifact or service was changed.

The production subagent workflow argument is now `workflow: "./script.js"`;
`workflowScript` was removed upstream. Guidance writes the local workflow with
the native write tool and runs the same `runs.all` fanout in the foreground.
Every captured request in runtime qualification also passes the strict
OpenRouter gateway compiler, including the subagent schemas.

Historical `deploy/public/worker/cli-runtime-inputs.json`,
`pi-mcp-runtime-inputs.json`, and VM qualification reports describe the old
0.84.4 image. Their digests remain unchanged. They do **not** qualify 1.5.0.
To prepare a fresh full guest candidate, use trusted root-owned historical
runtime and package inputs with the existing full-runtime packaging path:

```sh
sudo deploy/public/worker/prepare-full-agent-runtime.sh --npm-candidate \
  /TRUSTED/HISTORICAL_RUNTIME /TRUSTED/HISTORICAL_PI_PACKAGES
```

The builder first verifies and snapshots the historical executable trees, then
uses their Node binary with root-owned `/usr/bin/npm` to install the current
reviewed lock (`npm ci --ignore-scripts`). Only PI is replaced; Node and Claude
retain their verified bytes. It writes `candidate-runtime-inputs.json` beside
the image, fingerprinting the actual installed dependency tree and marking it
`candidate-not-vm-qualified`. No new qualified-image digest is invented. The
immutable guest image must still pass jailed VM RPC/MCP/subagent/image and live
gateway qualification before deployment; update deployment image digests only
from that actual build. No release symlink or service is changed by these steps.
