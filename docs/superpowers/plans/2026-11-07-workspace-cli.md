# Native Workspace CLI implementation

User explicitly rejected command gateway/shim and directed native GWS in the VM. This supersedes the earlier compilation/proxy design. Existing authorization permits release commits/deployment when ready; never push. Preserve original checkout's dirty test.

- [x] Remove abandoned uncommitted Workspace gateway/shim files and retire bespoke live-Doc host/MCP code.
- [x] Supply a small host credential issuer: verify current owner's actual readonly scopes, principal and expiry; no refresh credential supplied.
- [x] Support exact full-agent bootstrap v2 credential descriptor; secure private configuration, native GWS symlink/environment, redaction and cleanup. Preserve v1 and mail tooling.
- [x] Add transport-only Google HTTPS CONNECT over existing VM vsock; host loopback proxy and fixed additional SSH reverse forward, with no command/API interpretation.
- [x] Stage/pin native GWS executable and rebuilt guest image with verified inputs.
- [ ] Review and test credential, native-runtime, network and removal contracts; run full required qualification.
- [ ] Create authorized human-authored release commit with README update/Codex attribution, deploy while idle, prove native GWS reads the known transcript from inside the jail, verify health and retain rollback evidence.

Targeted verification:274 tests passed; native binary reached Google through the host proxy with an invalid test token (expected401). Independent review found streamed credential redaction needed prefix buffering; fixed and included in final image. Full committed-release qualification and jailed real-document canary remain deployment gates.
