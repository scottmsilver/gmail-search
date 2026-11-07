# Screenshot Reading Implementation Plan

> **For agentic workers:** Use superpowers:subagent-driven-development for focused implementation and independent review. The user authorized deployment when ready and explicitly authorized the release commit with password 1234. No push is authorized.

**Goal:** Make screenshot attachments readable and searchable through persistent OCR, and enable bounded native image input for the existing PI profiles.

**Architecture:** Share the existing ZDR OCR transport between scanned PDFs and images. Preserve original images for embeddings. Add an owner-scoped, bounded backfill for images with absent text even when image embeddings already exist. Extend the existing inference boundaries to accept only bounded inline image bytes; never allow provider-side URL fetching. Advertise image capability to PI and teach it to download and read images when OCR is absent or visual layout matters.

**Tech Stack:** Python, Click, httpx, Pillow, existing Postgres persistence and PI providers.

**Approved additions:** Generate a separate factual image description in the same vision request, persist it separately, and index it as labeled semantic content. Upgrade PI to the latest verified stable release (npm currently 1.5.0), qualifying its RPC/MCP/subagent/image contracts before rollout.

## Task 1: OCR and backfill (priority)

- [x] Add failing tests for PNG/JPEG OCR, disabled/missing credentials, empty transcription versus failure, and preservation of image paths.
- [x] Extract the existing PDF OCR helper into `src/gmail_search/extract/ocr.py`; normalize supported formats for vision with bounded dimensions, preserving centralized model/endpoint and ZDR settings. Keep PDF tests passing and reject truncated provider output as complete OCR.
- [x] Route standard images and converted HEIC through the shared helper. Keep failure nonfatal to image embedding, and keep failures distinguishable from successful empty text.
- [x] Add an explicit owner-scoped `ocr-images` CLI command with ID/limit filters and dry-run support. Include already-image-indexed rows lacking text. Persist successful text/empty results, leave errors retryable, avoid overwriting existing text, and report outcomes. Test scope, idempotence, and persistence with a disposable database.
- [x] Update all ingestion writers to preserve successful empty OCR (`text is not None`), require explicit complete provider output, and do not store partially successful PDF OCR as complete. Backfill writes must compare-and-set `extracted_text IS NULL` and use bounded ordered selection. Verify BM25 visibility and explicitly handle existing image-only embedding eligibility.

## Task 2: Native visual fallback

- [x] Confirm the installed PI SDK wire format for image read tool results for Anthropic, Gemini, and OpenRouter.
- [x] Add failing tests accepting valid inline images and rejecting remote URLs, malformed bytes, excess images/bytes, and images in disallowed roles.
- [x] Share image envelope validation across inference boundaries; retain aggregate request limits and provider-owned settings.
- [x] Keep image decoding in the existing guest/native read sandbox; inference gateways inspect only MIME signatures and bounded base64, consistent with the existing Anthropic boundary. Do not add host-side image codecs.
- [x] Advertise text+image capability for supported PI profiles; add guidance to download raw attachment bytes and use native read for visual questions or absent OCR, preserving attachment citations.
- [x] Exercise the PI read-to-provider path with a generated image fixture, without credentials or private email.

## Task 3: Integration and review

- [x] Run focused extraction, persistence, provider boundary, PI, tool contract, and lint checks using the project venv; report database skips explicitly.
- [x] Update README with OCR behavior, configuration, backfill command, and image fallback limits.
- [x] Obtain independent spec compliance and code quality reviews; fix findings and reverify.
- [x] Review the tested implementation; follow the separately authorized release process below.

## Task 4: PI upgrade

- [x] Read latest package release/migration notes and determine required Node and extension changes.
- [x] Pin the full PI dependency family consistently, update lockfile/Docker/runtime input versions and digests, preserve MCP/subagent extensions, and regenerate synthetic wire fixtures.
- [x] Run RPC, workflow, MCP, runtime-input verification and native-read qualification with the upgraded packages. Fix only upgrade-related failures and report any runtime image rebuild required.

## Task 5: Search deadlines and coverage

- [x] Reproduce shared five-second queue starvation and confirm production timings.
- [x] Give each started read ten seconds, retain a thirty-second batch deadline, bound gateway work to nine seconds plus publication, and preserve cancellation ownership.
- [x] Return explicit incomplete coverage and retryability; guide PI to retry transient failed reads once in smaller batches.
- [x] Add owner/filter-bound signed inventory cursors with missing-summary coverage carried across pages.

## Task 6: Linked Workspace documents

- [x] Verify the existing owner broker has Drive permission and repair credential scope propagation.
- [x] Add a run-bound, owner-verified document reader for mail-linked Docs, Slides and Sheets; retain credentials on the host and report source scope and truncation.
- [x] Expose the reader through the Pi harness and verify a real owner-linked Google Doc.

## Task 7: Authorized rollout

- [x] Independently review source, owner Pi lifecycle, additive schema and exact reader grants.
- [x] Build reproducible candidate SHA-256 `d885fd70564b1a161ccb673068f3a55fe418d24817437c2be6dfc2c77a1dbe1f`; verify packed source and Pi 1.5.0 dependencies.
- [x] Qualify real Pi foreground/background/two-child workflows against all ten strict gateway tool schemas, native image fixture and Docker completion/cancellation.
- [x] Complete focused verification, independent reviews, lint and web checks. The initial broad run found a current-schema test fixture gap (fixed) and rejected the wrong disposable endpoint.
- [ ] Create the authorized release commit with human authorship and Codex attribution; run the required full suite again in release qualification against the approved disposable endpoint.
- [ ] Package and qualify both release tracks, seed reviewed image inputs, pause public admission and confirm no active work.
- [ ] Apply the additive caption column and exact analytical-reader column grants; stage trusted broker configuration with rollback backup.
- [ ] Install the candidate worker, prove real jailed shell execution/version and the live document/inventory routes while public admission remains closed.
- [ ] Activate both release tracks and owner Pi, verify health, backfill the three reported screenshots, and verify persistence/search visibility.
- [ ] Remove only disposable test resources and report the deployed release and any remaining scope limits.

## Verification evidence before rollout

Focused extraction, owner isolation, gateway, timeout, pagination, document, PI and deployment suites pass against disposable PostgreSQL. The three reported screenshots returned nonempty transcription and separate captions in read-only vision checks. A real linked Google Doc returned 2,803 characters with the owner account verified. The first release qualification passed 3,866 tests plus lint and web checks. Its real jailed run executed Pi 1.5.0 and computed 42, but acceptance exposed concatenated answers across an advisory follow-up. The service, worker and reader grants were rolled back; the additive nullable caption column remains. An explicit follow-up boundary now replaces the prior draft, including without another tool call. Regression tests and a rebuilt image pass. The updated candidate still requires full release qualification and jailed acceptance. Later deployment outcomes are recorded in deploy state and the operational ledger.
