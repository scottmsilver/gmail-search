# Gmail Search Manifest Routing Implementation Plan

> For agentic workers: use superpowers:subagent-driven-development to execute the independent host-generation and isolated-runtime work, with review before release.

**Goal:** Route Gmail Search generation and Jev requests through its own Manifest Harness using the canonical api-router-instance/docs/USING_THE_ROUTER.md instructions. Keep upstream keys out of generation clients and the VM.

**Architecture:** A shared environment-configured Manifest client owns the Harness URL/key, default model `auto`, per-role tiers, safe errors, and OpenAI-compatible buffered generation. The invited VM keeps run-scoped capabilities; the trusted host forwards native Anthropic Messages to Manifest with Bearer authentication and a server-owned session key. Manifest serves all routed model choices, including Google models, through that one native Messages boundary. Explicit model selections remain explicit. Embeddings remain direct because the existing gateway has no embeddings endpoint.

**Tech stack:** Existing Python/httpx, existing pinned Pi 1.5, native Anthropic Messages, Manifest mnfst CLI, existing deployment and private configuration.

## Task 1: Router provisioning and integration contract

- [x] Read the repo mnfst-cli skill and canonical home-install handoff guide.
- [x] Complete normal CLI authentication; inspect existing providers before creating connections.
- [x] Create the gmail-search Harness and keep its key in the private CLI keystore.
- [x] Configure and read back default, fast, and explicit model routes using discovered models; verify with `mnfst routing test`.
- [x] Common client contract in `src/gmail_search/manifest.py`: `ManifestConfig(base_url, api_key)` with validated HTTPS/loopback-only URLs, `manifest_config_from_env()`, `manifest_complete(messages, *, max_tokens, json_format=False, schema=None, tier='fast', model=None, client=None) -> str`, and a matching async helper. No built-in server URL; use MANIFEST_AGENT_URL and MANIFEST_AGENT_KEY. Default model auto; optional MANIFEST_MODEL preserves an operator override. Harness credentials never appear in exceptions, reprs, arguments, or logs. Recognize Manifest synthetic HTTP-200 errors as errors.

## Task 2: Host generation clients (independent implementation scope)

- [x] Add red tests and the shared Manifest configuration/completion helpers.
- [x] Route summarization/facts backend, invitation classifier, OCR/description, term expansion, and search reranking through the shared client whenever configured. Preserve direct legacy behavior when no Manifest configuration exists; malformed partial configuration must fail closed.
- [x] Route Jev configuration to the same Harness origin's /v1/systemone while preserving native TypeSafe request bodies and parsing.
- [x] Inspect all direct generation call sites, including store/db.py, search/engine.py, agents/runtime_public.py and agents/runtime_pi.py; cover active paths and document any retired or unsupported path honestly.
- [x] Leave embedding creation, dimensions, indexes and direct embedding credentials unchanged.
- [x] Run focused meaningful regression tests; update README with configuration and the embedding exception.

## Task 3: Invited native Messages routing (parent implementation scope)

- [x] Add failing tests for Manifest HTTP Bearer auth, fixed configured endpoint, per-run sessions, actual routed-model validation, synthetic-200 errors, and standard streaming/tool usage.
- [x] Add a Manifest profile/service/transport reusing the existing closed Anthropic request and SSE boundaries. Only a trusted routed Pi client profile may normalize the VM's fixed local auto model to its server-owned selection. Preserve tool history, images, thinking signatures, cancellation, leases, budgets and sanitized errors.
- [x] Add one fixed guest Manifest profile using native Anthropic Messages. Its key remains the run capability. Add routed runtime aliases and automatic default discovery without silently changing explicit picker choices.
- [x] Add provider.use_manifest opt-in for the private runtime config. With it enabled, require Manifest environment configuration and allow removal of raw generation credentials. Keep gemini_key for embeddings.
- [x] Disable direct generation provider construction in this mode; route the native Claude Code option through Manifest too.
- [x] Preserve Google Workspace native gws credentials and all mail tools.

## Task 4: Qualification and controlled deployment

- [x] Review independent changes and integration contracts; fix blockers before release.
- [ ] Verify native Pi multi-turn tools and selected models through the real router; run CLI routing test and confirm requests in the Gmail Search Harness ledger.
- [ ] Rebuild/pin the worker image; run the required Python suite, lint, web type checks and web tests on disposable PostgreSQL.
- [ ] Create a Scott Silver-authored release commit with Codex co-author attribution and README update. Do not push.
- [ ] Stage mode-0600 Harness environment and runtime config updates; retain private backups. Apply only after idle candidate verification, with admission closed; guard internal and outer rollback before restoring assets/credentials or restarting services.
- [ ] Qualify the jailed runtime, Google Doc read, and router request attribution; activate and verify both release tracks. Report scope and the unchanged embedding path accurately.

## Reviewed selection, validation, and scope decisions

- Buffered calls use explicit caller model, then MANIFEST_MODEL, then auto. Apply default fast tier only to auto; an explicit model is never silently overridden by fast. Validate stop/length/refusal/content/synthetic-error outcomes before returning text. /v1 is normalized by ManifestConfig once.
- VM local model and server wire model are auto. Explicit picker choices use trusted custom tiers with exact primary models configured in the Harness; no provider-qualified ID or arbitrary guest effort enters the existing strict compiler. Claude Code still compiles its local4.6 body before the trusted transport selects its configured4.6tier. Legacy non-Manifest validators remain unchanged.
- A ManifestProfile records a trusted per-run session ID, requested tier, bounded eligible actual models from MANIFEST_ALLOWED_MODELS, and optional Gemini ladder step. ManifestRunService preserves RunEscalation and Jev planning/hold behavior by translating the existing five ladder steps to gemini-lite/low/medium/high/argon server tiers. The same host-owned run/session ID is sent on every turn; guests never receive the Harness key.
- Establish the eligible-model envelope before dispatch: declared concrete models are configured both in private app policy and Harness routes/fallbacks; input/output ceilings and conservative rates reserve before calling the router. Reject actual routed headers/models outside that policy. Validate header/SSE model agreement. Do not infer allowed models or reservation rates from an unvalidated response. Preserve output caps, malformed-stream full charging and cancellation. Router-only cache reads are counted conservatively as full input. Live qualification revealed that Manifest automatically creates Anthropic caches: qualify standard five-minute and one-hour cache writes, count them at 2x input, and reserve 2x physical context before dispatch. Other unqualified billing stays fail-closed. Do not relax native direct-provider behavior.
- Native Gemini choices are migrated to the fixed Manifest Messages guest profile, not pointed at Manifest with Google-native bytes. Keep explicit picker names while aliasing their served runtime to routed profiles. Configure native model effort on the router, not in the app.
- Host-generation work must retain OCR completion checks, reranker permutations and reservation/deadline/cancellation, and existing stored model tags. Embeddings are excluded explicitly. Inventory legacy native Google public tool loop and container Pi separately; do not pretend a string helper supports their protocol. Preserve existing paths until fully migrated or clearly gated in Manifest mode; never delete credentials while an active path still needs them.
- Live TypeSafe verification uses sidecar headers/logs; its traffic is not in the ordinary Manifest request ledger. Normal generation is verified through CLI routing test plus the Harness ledger.
