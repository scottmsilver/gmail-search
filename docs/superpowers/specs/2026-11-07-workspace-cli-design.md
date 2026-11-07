# Native read-only GWS in the agent VM

User direction: run the real GWS CLI inside the existing VM, with an expiring read-only Google access token. The agent chooses commands, APIs, fields, links, exports and pagination. Remove the abandoned command gateway/shim and bespoke live-Doc reader.

## Runtime

Stage the pinned native GWS 0.22.5 executable in the immutable guest runtime. A full-agent bootstrap version 2 carries only an access token, actual expiry and actual verified read-only scopes; legacy version 1 and ordinary mail tools remain supported. Never provide a refresh token or broker bearer. The launcher is a symlink to the native executable, not a command wrapper. GWS uses its standard JSON/binary output and ordinary flags.

Before launch, the host obtains the current owner's existing Google grant and verifies actual read-only scopes, principal and expiry. Private guest configuration and token environment are removed during cleanup and token values are redacted from run events. Google controls the token's expiry; stopping a run destroys its VM access but does not revoke a copied bearer before that expiry.

## Network

The VM retains its existing no-NIC isolation. Native GWS uses standard HTTPS_PROXY through the existing vsock byte bridge. A transport-only CONNECT proxy admits Google API TLS destinations on port443, with public-address DNS checks and bounded sockets/traffic. TLS stays between native GWS and Google. No command parsing, endpoint-specific API policy, document processing or host Google data-read service is involved.

The outer worker has no public network/DNS. Forward its CONNECT transport through one additional fixed loopback SSH port to a host loopback egress proxy. Own the listener and sockets with runtime lifetime. Preserve existing inference/mail HTTP routing.

## Removal and verification

Delete the abandoned Workspace HTTP/compiler/provider/shim files and the bespoke linked-document MCP/API implementation. Keep existing mail ingestion, cached attachment text, OCR, search, and inference services.

Tests cover token scope/identity/expiry, exact bootstrap versions, no refresh credential, native binary/environment, redaction and failed-start cleanup, Google CONNECT destination/framing/connection cleanup, and old mail compatibility. Pin the public executable and rebuilt image, qualify all required tests, and prove the actual jailed native GWS binary reads the known transcript before deployment. No Cloud API enabling, alternate login or Drive write is needed.
