"use client";

import { useAuth } from "./AuthContext";
import { useEffect, useRef, useState, useSyncExternalStore } from "react";

import {
  availableModelsFor,
  type DeepBackend,
} from "@/lib/config";
import { servedChoice } from "@/lib/deepModels";
import {modelLabel,modelOptionGroups} from "@/lib/modelOptions";
import {
  getChatSettings,
  getServerChatSettings,
  setChatSettings,
  subscribeChatSettings,
  THEMES,
  type ChatSettings,
  type Theme,
} from "@/lib/chatSettings";

const useChatSettings = (): ChatSettings =>
  useSyncExternalStore(subscribeChatSettings, getChatSettings, getServerChatSettings);

export const ModelPicker = () => {
  const { publicMode, fullRuntime, fullWorkerMode, deepModels } = useAuth();
  const settings = useChatSettings();
  const [open, setOpen] = useState(false);
  const rootRef = useRef<HTMLDivElement>(null);

  // Click outside → close
  useEffect(() => {
    if (!open) return;
    const onClick = (e: MouseEvent) => {
      if (!rootRef.current?.contains(e.target as Node)) setOpen(false);
    };
    const onEsc = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpen(false);
    };
    window.addEventListener("mousedown", onClick);
    window.addEventListener("keydown", onEsc);
    return () => {
      window.removeEventListener("mousedown", onClick);
      window.removeEventListener("keydown", onEsc);
    };
  }, [open]);

  // Capability, not deployment: an allowlisted owner gets the full picker on
  // the public origin, and everyone else keeps the bounded retrieval loop.
  if (publicMode && !fullRuntime && !deepModels) return <span className="text-xs text-muted-foreground" title="Gemini searches your Gmail archive with retrieval tools. Shell execution and model battles are unavailable.">Gemini · Gmail retrieval only</span>;

  // When the server reports what it runs, offer exactly that. The isolated
  // worker runs one VM at a time; full-runtime owners retain battles.
  const served = deepModels;
  const modelsFor = (backend: DeepBackend): readonly string[] =>
    served ? served[backend] ?? [] : availableModelsFor(backend);
  const choice = served
    ? servedChoice(served, settings.deepBackend, settings.model)
    : { backend: settings.deepBackend, model: settings.model as string };
  const battlesAllowed = !served || (fullRuntime === true && !fullWorkerMode);
  const battleOn = battlesAllowed && settings.battleMode;
  const deepBackend = choice.backend;
  const modelOptions = modelsFor(deepBackend);
  const triggerLabel = battleOn
    ? "⚔ deep analysis battle"
    : `${deepBackend} · ${modelLabel(choice.model)}`;

  const switchDeepBackend = (next: DeepBackend) => {
    const nextModels = modelsFor(next);
    const patch: Partial<ChatSettings> = { deepBackend: next };
    if (!(nextModels as readonly string[]).includes(settings.model)) {
      patch.model = nextModels[0] as ChatSettings["model"];
    }
    setChatSettings(patch);
  };

  return (
    <div ref={rootRef} className="relative shrink-0 min-w-0 max-w-[min(60vw,24rem)]">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="block w-full truncate text-[11px] text-neutral-400 hover:text-neutral-700 font-mono px-1.5 py-0.5 rounded hover:bg-neutral-100 transition-colors"
        title={`${triggerLabel} — change analysis backend, model, or battle mode`}
      >
        {triggerLabel} <span className="ml-0.5 opacity-60">▾</span>
      </button>

      {open && (
        <div className="absolute bottom-full left-0 mb-2 z-10 rounded-lg border border-neutral-200 bg-white shadow-lg p-3 w-80 max-w-[calc(100vw-2rem)] text-xs text-neutral-600 flex flex-col gap-3">
          <div className={battleOn ? "opacity-40 pointer-events-none" : ""}>
            <div className="text-[10px] uppercase tracking-wide text-neutral-400 mb-1">
              Model
            </div>
            <select
              value={choice.model}
              onChange={(e) => setChatSettings({ model: e.target.value as ChatSettings["model"] })}
              disabled={battleOn}
              className="w-full bg-neutral-50 border border-neutral-200 rounded px-2 py-1 text-neutral-800 font-medium focus:outline-none focus:border-neutral-400"
            >
              {modelOptionGroups(modelOptions).map(group => group.label === null
                ? group.models.map(model=><option key={model} value={model}>{modelLabel(model)}</option>)
                : <optgroup key={group.label} label={group.label}>{group.models.map(model=>
                  <option key={model} value={model}>{modelLabel(model)}</option>)}</optgroup>)}
            </select>
          </div>

          {(
            <div>
              <div className="text-[10px] uppercase tracking-wide text-neutral-400 mb-1">
                Deep backend
              </div>
              <div className="flex items-center gap-1">

                {(!served || served.claude_code) && <button
                  type="button"
                  onClick={() => switchDeepBackend("claude_code")}
                  className={
                    deepBackend === "claude_code"
                      ? "flex-1 rounded bg-blue-700 text-white px-2 py-1 font-medium hover:bg-blue-600"
                      : "flex-1 rounded bg-neutral-100 text-neutral-700 px-2 py-1 hover:bg-neutral-200"
                  }
                  title="Use the Claude Code agent."
                >
                  Claude Code
                </button>}

                {(!served || served.pi) && <button
                  type="button"
                  onClick={() => switchDeepBackend("pi")}
                  className={
                    deepBackend === "pi"
                      ? "flex-1 rounded bg-teal-700 text-white px-2 py-1 font-medium hover:bg-teal-600"
                      : "flex-1 rounded bg-neutral-100 text-neutral-700 px-2 py-1 hover:bg-neutral-200"
                  }
                  title="Use Pi with the selected model."
                >
                  Pi
                </button>}
              </div>
            </div>
          )}

          {battlesAllowed && <div>
            <div className="text-[10px] uppercase tracking-wide text-neutral-400 mb-1">
              Deep analysis battle
            </div>
            <button
              type="button"
              onClick={() => setChatSettings({ battleMode: !battleOn })}
              className={
                battleOn
                  ? "w-full rounded bg-neutral-900 text-white px-2 py-1 font-medium hover:bg-neutral-700"
                  : "w-full rounded bg-neutral-100 text-neutral-700 px-2 py-1 hover:bg-neutral-200"
              }
            >
              ⚔ {battleOn ? "on — two independent deep analyses" : "off — one deep analysis"}
            </button>
          </div>}

          <div>
            <div className="text-[10px] uppercase tracking-wide text-neutral-400 mb-1">
              Theme
            </div>
            <div className="grid grid-cols-2 gap-1">
              {THEMES.map((t) => (
                <button
                  key={t}
                  type="button"
                  onClick={() => setChatSettings({ theme: t as Theme })}
                  className={
                    t === settings.theme
                      ? "rounded px-2 py-1 bg-neutral-900 text-white text-[11px] font-medium capitalize"
                      : "rounded px-2 py-1 bg-neutral-100 text-neutral-700 hover:bg-neutral-200 text-[11px] capitalize"
                  }
                >
                  {t}
                </button>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
