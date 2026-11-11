export const pythonApiUrl = (): string => {
  const url = process.env.PYTHON_API_URL;
  if (!url) {
    throw new Error("PYTHON_API_URL is not set — see .env.local.example");
  }
  return url.replace(/\/$/, "");
};

// Picker choices when the deep-mode backend is set to Claude Code.
// These are the alias names accepted by the Claude Code runtime.
export const CLAUDE_AVAILABLE_MODELS = [
  "sonnet",
  "opus",
  "haiku",
  "opusplan",
] as const;

export const PI_AVAILABLE_MODELS = [
  "google/gemini-3.8-flash",
  "google/gemini-4-argon",
  "openrouter/meta/muse-spark-1.3",
  "anthropic/claude-opus-5",
  "anthropic/claude-sonnet-5-5",
  "anthropic/claude-sonnet-4-6",
] as const;

export const piModelForRequest = (model: unknown): string => {
  const aliases: Record<string, string> = {
    "openrouter/google/gemini-3.8-flash": "google/gemini-3.8-flash",
    "openrouter/google/gemini-4-argon": "google/gemini-4-argon",
    "openrouter/anthropic/claude-opus-5": "anthropic/claude-opus-5",
    "openrouter/anthropic/claude-sonnet-5.5": "anthropic/claude-sonnet-5-5",
    "anthropic/claude-sonnet-5.5": "anthropic/claude-sonnet-5-5",
    "openrouter/anthropic/claude-sonnet-4.6": "anthropic/claude-sonnet-4-6",
    "anthropic/claude-sonnet-4.6": "anthropic/claude-sonnet-4-6",
  };
  const selected = typeof model === "string" ? aliases[model] ?? model : "";
  return (PI_AVAILABLE_MODELS as readonly string[]).includes(selected) ? selected : PI_AVAILABLE_MODELS[0];
};

// Catalog choices are validated against the authenticated server's list. Keep
// their identity here instead of clamping them to the legacy fallback list.
export const catalogModelForRequest = (model: unknown): string | undefined => {
  if (typeof model !== "string") return undefined;
  if (model === "auto") return model;
  let selected = model.replace(/^openrouter\/(anthropic|google)\//, "$1/");
  selected = selected.replace(/^google\//, "gemini/");
  selected = selected.replace(/^anthropic\/claude-sonnet-5\.5$/, "anthropic/claude-sonnet-5-5")
    .replace(/^anthropic\/claude-sonnet-4\.6$/, "anthropic/claude-sonnet-4-6");
  return selected.length <= 256 && !selected.includes("..")
    && /^[a-z][a-z0-9_-]*\/[A-Za-z0-9][A-Za-z0-9_./:-]*$/.test(selected)
    ? selected : undefined;
};

export const piModelForStorage = (model: unknown): string => {
  const canonical = catalogModelForRequest(model);
  if (!canonical) return PI_AVAILABLE_MODELS[0];
  const legacy = piModelForRequest(model);
  // Preserve old spellings when they name an actual legacy choice. The server
  // capability normalizes those aliases when a catalog is active.
  return catalogModelForRequest(legacy) === canonical ? legacy : canonical;
};

export type DeepBackend = "claude_code" | "pi";

export const availableModelsFor = (backend: DeepBackend): readonly string[] =>
  backend === "pi" ? PI_AVAILABLE_MODELS : CLAUDE_AVAILABLE_MODELS;

// Retained for labels on historical battles.
export type ThinkingLevel = "minimal" | "low" | "medium" | "high";
