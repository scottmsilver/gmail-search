# Native Pi recovery for interrupted research

Observed run773b12f8 asked whether to continue; its normal fulfillment follow-up resumed and native GWS accessed the three Docs. The next model request returned gateway503, but the relay converted it to400 and the guest runner aborts on Pi's intermediate error message before native automatic recovery can run. The formatted MCP judge result also contains an additional structured-content text block, which the current concatenating parser cannot decode.

1. Add failing relay tests for sanitized model-service5xx statuses, keeping mail routes and response-body/header filtering unchanged.
2. Add failing Pi transcript tests for error/agent_end(willRetry=true)/automatic retry/success, exhausted errors after earlier text, abort and deadline cleanup; parse judge JSON blocks independently.
3. Make the minimal protocol fixes and verify them through the pinned real Pi runtime with a synthetic503. Keep retry policy in Pi; do not add a host retry loop or replay tools.
4. Review, rebuild the pinned VM image, and run required release checks.
5. Commit with human attribution, qualify the actual jailed runtime, deploy while idle, and verify service/worker health. Preserve original checkout's existing dirty test and never push.

The real pinned SDK recovered with3model requests and1tool execution; substituting either prior relay or prior guest runner reproduced failure. The original upstream cause cannot be recovered from existing logs (gateway503 collapsed all provider errors); added status-only rejection logging for future diagnosis without request/response content.

The real Sonnet canary exposed HTTP402: The provider account was depleted while the key spending cap still had headroom. Prior rollout safely restored oldrelease. Preserve provider402 as a terminal, sanitized browser refusal instead of generic503; do not purchasecredits or silently switchthe user's model. The independent Gemini canary can qualify sharedVM/GWSbehavior whileSonnetbillingis unavailable.
