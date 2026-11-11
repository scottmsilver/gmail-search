"use client";

import { useCallback, useEffect, useMemo, useRef, useState, useSyncExternalStore } from "react";
import { usePathname, useRouter, useSearchParams } from "next/navigation";

import { AssistantRuntimeProvider } from "@assistant-ui/react";
import { AssistantChatTransport, useChatRuntime } from "@assistant-ui/react-ai-sdk";

import { useAuth } from "@/components/AuthContext";
import { conversationIdFromPath, conversationPath, legacyConversationUrl } from "@/lib/conversationUrl";
import { ConversationSidebar } from "@/components/ConversationSidebar";
import { SyncProgressCard } from "@/components/SyncProgressCard";
import { ThemeEffect } from "@/components/ThemeEffect";
import { Thread } from "@/components/Thread";
import { ThreadDrawer } from "@/components/ThreadDrawer";
import { ThreadDrawerProvider, useThreadDrawer } from "@/components/ThreadDrawerContext";
import {
  getChatSettings,
  getServerChatSettings,
  setChatSettings,
  subscribeChatSettings,
} from "@/lib/chatSettings";

import { stopAgentRun, type AgentRun } from "@/lib/agentRunControl";

import { workerChatHistory } from "@/lib/workerChatHistory";
import { servedChoice } from "@/lib/deepModels";

const PYTHON_UI_URL = process.env.NEXT_PUBLIC_PYTHON_UI_URL ?? "";

const DrawerHost = () => {
  const { openThreadId, setOpenThreadId } = useThreadDrawer();
  return (
    <ThreadDrawer
      threadId={openThreadId}
      onClose={() => setOpenThreadId(null)}
      pythonBaseUrl={PYTHON_UI_URL}
    />
  );
};

const newConversationId = () =>
  // Short url-safe ID, 12 hex chars — 48 bits, plenty for personal use.
  [...crypto.getRandomValues(new Uint8Array(6))]
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");

export default function Page() {
  const { publicMode, fullWorkerMode, fullRuntime, deepModels } = useAuth();
  // Send the same catalog choice the picker displays. Isolated workers still
  // run one VM at a time; full-runtime owners retain their existing battles.
  const deepModelsRef = useRef(deepModels);
  deepModelsRef.current = deepModels;
  const fullWorkerModeRef = useRef(fullWorkerMode);
  fullWorkerModeRef.current = fullWorkerMode;
  const fullRuntimeRef = useRef(fullRuntime);
  fullRuntimeRef.current = fullRuntime;
  // Restricted only when the deployment is public AND the server has not
  // reported this user as capable.
  const publicModeRef = useRef(publicMode && !fullRuntime && !deepModels);
  publicModeRef.current = publicMode && !fullRuntime && !deepModels;
  const router = useRouter();
  const params = useSearchParams();
  const urlC = conversationIdFromPath(usePathname());
  // Old links (`/?c=<id>&thread=…`) move to `/c/<id>?thread=…`.
  const legacyUrl = urlC ? null : legacyConversationUrl(params);

  // Current conversation id: URL wins. Null until we mint one or pick
  // one up from the URL. Minting happens in an effect (not in useState
  // initializer) so server and client agree on the initial render.
  const [conversationId, setConversationId] = useState<string | null>(urlC ?? null);

  useEffect(() => {
    if (legacyUrl) {
      router.replace(legacyUrl);
      return;
    }
    if (urlC) {
      if (urlC !== conversationId) setConversationId(urlC);
      return;
    }
    if (!conversationId) {
      const id = newConversationId();
      setConversationId(id);
      router.replace(conversationPath(id));
    }
  }, [legacyUrl, urlC, conversationId, router]);

  // Transport is stable across the component's lifetime; it reads the
  // latest conversation id from a ref so a change doesn't rebuild the
  // runtime (which would wipe the thread).
  const conversationIdRef = useRef<string | null>(conversationId);
  conversationIdRef.current = conversationId;
  const transport = useMemo(
    () =>
      new AssistantChatTransport({
        api: "/api/chat",
        prepareSendMessagesRequest: options => ({body: {
          ...options.body, id: options.id, trigger: options.trigger, messageId: options.messageId,
          messages: fullWorkerModeRef.current ? workerChatHistory(options.messages) : options.messages,
          metadata: options.requestMetadata,
        }}),
        body: () => {
          const s = getChatSettings();
          const served = deepModelsRef.current && servedChoice(deepModelsRef.current, s.deepBackend, s.model);
          if (served) return {
            model: served.model, battle: fullRuntimeRef.current === true && !fullWorkerModeRef.current && s.battleMode,
            deep_backend: served.backend,
            conversation_id: conversationIdRef.current,
          };
          return {
            model: publicModeRef.current ? undefined : s.model,
            battle: publicModeRef.current ? false : s.battleMode,
            deep_backend: publicModeRef.current ? "pi" : s.deepBackend,
            conversation_id: conversationIdRef.current,
          };
        },
      }),
    [],
  );
  const [activeRuns, setActiveRuns] = useState<Record<string, AgentRun>>({});
  const activeRun = conversationId ? activeRuns[conversationId] ?? null : null;
  const [stopping, setStopping] = useState(false);
  const [stopError, setStopError] = useState<string | null>(null);
  const runtime = useChatRuntime({ transport,
    onData: part => {
      if (part.type === "data-agent-run-finished") {
        const runId = (part.data as {runId?: unknown})?.runId;
        setActiveRuns(current => Object.fromEntries(
          Object.entries(current).filter(([,run]) => run.runId !== runId)));
        return;
      }
      if (part.type !== "data-agent-run") return;
      const data = part.data as Partial<AgentRun>;
      if (typeof data.runId === "string" && typeof data.conversationId === "string") {
        const run = {runId: data.runId, conversationId: data.conversationId};
        setActiveRuns(current => ({...current, [run.conversationId]: run}));
        setStopError(null);
      }
    },
  });
  const runtimeRef = useRef(runtime);
  runtimeRef.current = runtime;

  const stopWorker = async () => {
    if (!activeRun || stopping) return;
    setStopping(true);
    setStopError(null);
    try {
      await stopAgentRun(activeRun);
      if (activeRun.conversationId === conversationIdRef.current) runtimeRef.current.thread.cancelRun();
      setActiveRuns(current => Object.fromEntries(
        Object.entries(current).filter(([,run]) => run.runId !== activeRun.runId)));
    } catch {
      setStopError("Stopping is not confirmed. Please retry Stop.");
    } finally {
      setStopping(false);
    }
  };

  // Load persisted messages when switching conversations.
  const loadedId = useRef<string | null>(null);
  useEffect(() => {
    if (!conversationId) return;
    if (loadedId.current === conversationId) return;
    loadedId.current = conversationId;
    void (async () => {
      try {
        const res = await fetch(`/api/conversations/${conversationId}`);
        if (!res.ok) {
          // New conversation — reset to empty.
          runtimeRef.current.thread.reset();
          return;
        }
        const data = (await res.json()) as {
          messages: Array<{ seq: number; role: string; parts: unknown[] }>;
        };
        const serverMessages = data.messages ?? [];
        if (serverMessages.length === 0) {
          runtimeRef.current.thread.reset();
          return;
        }
        // AI SDK runtime expects a MessageFormatRepository — a linked
        // list of {parentId, message} entries, not a bare UIMessage
        // array. Build the chain so each message's parent is the prior
        // one's id.
        const uiMessages = serverMessages.map((m, idx) => ({
          id: `${conversationId}-${idx}`,
          role: m.role as "user" | "assistant",
          parts: m.parts,
        }));
        const repo = {
          messages: uiMessages.map((msg, idx) => ({
            parentId: idx === 0 ? null : uiMessages[idx - 1].id,
            message: msg,
          })),
          headId: uiMessages[uiMessages.length - 1].id,
        };
        runtimeRef.current.thread.importExternalState(repo);
      } catch (err) {
        console.error("load conversation failed", err);
      }
    })();
  }, [conversationId]);

  const startNew = useCallback(() => {
    const id = newConversationId();
    setConversationId(id);
    loadedId.current = null;
    runtimeRef.current.thread.reset();
    router.replace(conversationPath(id));
  }, [router]);

  return (
    <div className="flex h-full relative">
      <ThemeEffect />
      <SidebarToggle />
      <ConversationSidebarHost activeId={conversationId} onNew={startNew} />
      <div className="flex-1 min-w-0 flex flex-col">
        <SyncProgressCard banner />
        <div className="flex-1 min-h-0">
          <AssistantRuntimeProvider runtime={runtime}>
            <ThreadDrawerProvider>
              <Thread onStop={activeRun?.conversationId === conversationId ? stopWorker : undefined}
                stopping={stopping} stopError={stopError} />
              <DrawerHost />
            </ThreadDrawerProvider>
          </AssistantRuntimeProvider>
        </div>
      </div>
    </div>
  );
}

const useSidebarOpen = () =>
  useSyncExternalStore(
    subscribeChatSettings,
    () => getChatSettings().sidebarOpen,
    () => getServerChatSettings().sidebarOpen,
  );

// Matches Tailwind's `sm` breakpoint, where ConversationSidebar stops
// being an overlay and becomes a static column.
const SM_BREAKPOINT = "(min-width: 640px)";

const closeSidebarOnMobile = () => {
  if (typeof window === "undefined") return;
  if (!window.matchMedia(SM_BREAKPOINT).matches) setChatSettings({ sidebarOpen: false });
};

const ConversationSidebarHost = ({
  activeId,
  onNew,
}: {
  activeId: string | null;
  onNew: () => void;
}) => {
  const open = useSidebarOpen();
  if (!open) return null;
  return (
    <>
      {/* Tap-to-dismiss scrim, mobile only — the sidebar covers most of
          a phone screen there, so it needs a way out that isn't the
          hamburger hidden underneath it. */}
      <div
        aria-hidden
        onClick={() => setChatSettings({ sidebarOpen: false })}
        className="fixed inset-0 z-20 bg-black/30 sm:hidden"
      />
      <ConversationSidebar activeId={activeId} onNew={onNew} onSelect={closeSidebarOnMobile} />
    </>
  );
};

// z-40 keeps the toggle above the mobile sidebar overlay (z-30) and its
// scrim (z-20), so it can always close what it opened.
const SidebarToggle = () => {
  const open = useSidebarOpen();
  return (
    <button
      type="button"
      onClick={() => setChatSettings({ sidebarOpen: !open })}
      className="absolute top-3 left-3 z-40 w-11 h-11 flex items-center justify-center rounded-md transition-colors theme-hover"
      style={{ color: "var(--fg-secondary)" }}
      title={open ? "Hide conversations" : "Show conversations"}
      aria-label={open ? "Hide conversations" : "Show conversations"}
    >
      <svg className="w-5 h-5" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={2}>
        <path strokeLinecap="round" strokeLinejoin="round" d="M4 6h16M4 12h16M4 18h16" />
      </svg>
    </button>
  );
};
