# Live document relay correction

The reported attachment 4609792 is readable through the run-bound host endpoint with the existing owner Drive grant. The jailed tool failed before Google access because the worker relay did not admit POST /v1/documents/read. The relay also discarded fixed document error reasons by replacing every non-200 upstream response with a generic rejection.

- [x] Reproduce the reported generic failure in recorded guest tool output; verify the same document returns text through the live owner-bound host route.
- [x] Admit only the exact document-read POST path. Preserve credential normalization, fixed upstream, framing limits and denied routing variants.
- [x] Forward only bounded canonical document failures for known reason/status pairs; strip provider details and upstream headers. Add socket-level red/green regression tests.
- [x] Strengthen acceptance to require successful document content from the actual jailed MCP tool, rather than host-route proof alone.
- [ ] Independently review and run required release qualification, commit using the existing release authorization, deploy only the worker change while idle, and verify this exact document from the jailed tool.
- [ ] Record live acceptance and health evidence in deploy state. No OAuth changes, guest-image rebuild or Drive writes are required.
