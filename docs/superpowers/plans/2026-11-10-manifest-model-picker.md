# Manifest Model Picker Implementation Plan

> For agentic workers: use superpowers:subagent-driven-development for the independent catalog/transport, worker, and picker tasks, then review integration before release.

**Goal:** Offer the Manifest Harness's available agent-capable text models in Gmail Search, with Auto first, provider grouping, persistent selections, and exact explicit routing.

**Architecture:** A private host catalog snapshot comes from the official `mnfst models gmail-search --cost --capabilities` read. It contains identities, capabilities, context and conservative prices without management credentials in the app. Deduplicate authentication routes by identity using maximum known context/prices. Expose tool-capable streaming text models with at least 32,768 context tokens to the picker. Client context is the minimum across authentication routes; reservations use their maximum. Each gets a server-owned deterministic runtime ID and exact native Messages route; guests retain model auto and run capabilities. Bound context/output/vision/reasoning metadata travels in a validated v3 bootstrap. Existing Auto/tier behavior remains available; no snapshot preserves legacy behavior.

**Tech stack:** Existing Python/httpx, native Messages transport, Pi 1.5 VM, React/TypeScript picker, official Manifest CLI.

## Contracts

- New `gmail_search.manifest_catalog`: immutable `CatalogModel` with `id`, `runtime`, `context_window`, `max_output_tokens`, `input_units_per_token`, `output_units_per_token`, `reasoning`, `input_modalities`; `load_catalog_from_env()` returns tuple or empty when MANIFEST_MODEL_CATALOG unset. Read mode0600 absolute owned regular file; bound bytes/rows, reject malformed/ambiguous data. CLI JSON root models rows use provider/model/auth_type/context_window/capabilities/input_modalities and prices-per-token. Require text+tools+stream and known valid rates/context; dedupe duplicate auth routes at max cost/context. Runtime IDs `pi_manifest_model_` + sha256(identity)[:24]. `model_choices` is backend -> tuple((model_id,runtime_id),...) with Auto first; expose no keys or internal snapshot paths.
- ManifestRunService gains optional catalog tuple. `manifest_binders` adds each exact catalog profile with `route_model`, allowed_models=(id,), no tier/escalation, full weighted input reservation2*context, model-specific output/rates. Default profiles unchanged. Adapter `for_profile` accepts optional route_model; explicit route must be approved and sends qualified model without tier. Native local compiler stays auto.
- `guest_profile_for(runtime)` in full_agent_remote resolves static known runtime or strictly bounded hashed-model runtime to the fixed Manifest guest profile. No global dictionary mutation. BrowserRuns gains optional immutable runtimes allowlist, threaded through compose_browser_runs; unknown runtime rejected before admission. Parent passes envelope.runtimes.
- v3 bootstrap is only for Manifest Pi profiles: exact extra `inference_limits` fields `context_window` positive <=16777216, `max_output_tokens` positive<=16384 and <=context, `reasoning` bool, `adaptive_thinking` bool, `input_modalities` list text with optional image. v3 also includes existing workspace_credential only when present (keys exact). Guest uses limits solely for fixed auto model metadata and thinking configuration; host profile still owns real route and hard caps. Existing v1/v2 remain unchanged.
- Parent envelope_factory obtains matching selected-model profile and emits v3 limits for catalog runtimes; otherwise unchanged.
- `model_choices=None` optional param threads through invited app/auth/run routes; when present replaces model/runtime table with trusted supplied choices filtered by allowed runtimes. Preserve old saved model aliases via canonical IDs, refuse unknown model. Owner auth can expose catalog Pi choices for existing full-runtime users; Claude choices retain existing supported modes. Owner Pi and inherited child providers receive bounded nonsecret catalog inference limits; compaction uses catalog context.
- Frontend groups by provider, labels generic IDs, keeps Auto first and preserves selected catalog IDs in storage and request forwarding. Legacy fallback behavior remains supported; browser never obtains Harness credentials.
- Provision approved identity union in MANIFEST_ALLOWED_MODELS and MANIFEST_MODEL_CATALOG env for all app services. Catalog prices govern each new selected VM model; roles' existing routes remain unchanged.

## Tasks

1. Catalog and exact native transport (independent): red parser/bounds/dedup tests, catalog loader, model profiles, transport route tests, focused verification.
2. Worker/runtime envelope (independent): hashed runtime resolver, explicit BrowserRuns allowlist, v3 bounded guest inference metadata and tests. Rebuild/pin image.
3. Picker/auth (independent): trusted model choices in routes, owner catalog exposure, provider grouping, canonical settings persistence and request forwarding; unit/web tests.
4. Parent integration: load catalog before runtime resources, approval identity validation, pass service catalog and choices, emit v3 envelopes, provision catalog from official CLI, update README, review complete diff.
5. Release: meaningful focused checks plus required suite/type/web checks, exact selected-model real two-turn tools including OpenAI, jailed model choice and Docs proof, guarded credential/config cutover with rollback. Scott-authored commits with Codex trailer and README updates; never push. Preserve pre-existing dirty test file.
