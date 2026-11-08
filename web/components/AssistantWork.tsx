"use client";

import { useState } from "react";
import { useMessage } from "@assistant-ui/react";
import { PassiveMarkdown } from "@/lib/markdownSecurity";
import remarkGfm from "remark-gfm";

import { AttachmentInlineViewer } from "./AttachmentInlineViewer";
import { JsonView } from "./JsonView";
import {
  type DeepStagePart,
  type ReasoningPart,
  type ToolPart,
  type WorkPart,
  isDeepStagePart,
  isReasoningPart,
  isToolPart,
  hasPendingWork,
} from "@/lib/messageParts";

const Caret = ({ open }: { open: boolean }) => (
  <svg
    className={`w-3 h-3 shrink-0 transition-transform ${open ? "rotate-90" : ""}`}
    fill="none"
    stroke="currentColor"
    viewBox="0 0 24 24"
    aria-hidden="true"
  >
    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 5l7 7-7 7" />
  </svg>
);

const Spinner = () => (
  <svg className="w-3 h-3 animate-spin shrink-0" viewBox="0 0 24 24" fill="none">
    <circle cx="12" cy="12" r="10" stroke="currentColor" strokeWidth={3} opacity={0.25} />
    <path d="M22 12a10 10 0 0 1-10 10" stroke="currentColor" strokeWidth={3} strokeLinecap="round" />
  </svg>
);

const stripBinary = (value: unknown): unknown => {
  if (Array.isArray(value)) return value.map(stripBinary);
  if (value && typeof value === "object") {
    const out: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(value as Record<string, unknown>)) {
      if (k === "base64" && typeof v === "string") {
        out[k] = `<${v.length} chars base64>`;
      } else {
        out[k] = stripBinary(v);
      }
    }
    return out;
  }
  return value;
};

const summarizeArgs = (args: unknown): string => {
  if (!args || typeof args !== "object") return "";
  const entries = Object.entries(args as Record<string, unknown>).filter(
    ([, v]) => v !== undefined && v !== null && v !== "",
  );
  if (entries.length === 0) return "";
  return entries.map(([k, v]) => `${k}=${JSON.stringify(v)}`).join(", ");
};

const summarizeResult = (toolName: string, result: unknown): string => {
  if (result === undefined) return "running…";
  if (result === null || typeof result !== "object") return "done";
  const o = result as Record<string, unknown>;
  if ("error" in o && !("results" in o)) return `error: ${String(o.error).slice(0, 60)}`;
  if (Array.isArray(o.results)) {
    const items = o.results as Record<string, unknown>[];
    const errs = items.filter((r) => "error" in r).length;
    // Attachment-specific summary: show "file.pdf (as=text, 5.4k chars)"
    // etc. so the collapsed header conveys what the model actually got.
    if (toolName === "get_attachment") {
      const parts = items.map((it) => {
        if (it.error) return `${String(it.attachment_id)} err`;
        const as = String(it.as ?? "?");
        const name = String(it.filename ?? `#${it.attachment_id}`);
        if (as === "text") return `${name} (text, ${String(it.text_chars ?? 0)} chars)`;
        if (as === "rendered_pages") {
          const pages = Array.isArray(it.pages) ? it.pages.length : 0;
          return `${name} (${pages} pages)`;
        }
        const kb = it.size_bytes ? ` ${((Number(it.size_bytes) || 0) / 1024).toFixed(0)}KB` : "";
        return `${name} (${as}${kb})`;
      });
      return parts.join(" · ");
    }
    return `${items.length} items${errs ? ` (${errs} failed)` : ""}`;
  }
  if (Array.isArray(o.threads)) return `${o.threads.length} threads`;
  if (Array.isArray(o.messages)) return `${o.messages.length} msgs`;
  if ("valid" in o) return o.valid ? "✓ valid" : `✗ ${String(o.error ?? "invalid")}`;
  return "done";
};

const toolSummary = (tools: ToolPart[]): string => {
  if (tools.length === 0) return "";
  const counts = new Map<string, number>();
  for (const t of tools) counts.set(t.toolName, (counts.get(t.toolName) ?? 0) + 1);
  return Array.from(counts.entries())
    .map(([name, n]) => (n > 1 ? `${n}× ${name}` : name))
    .join(", ");
};

const stripMarkdownForPreview = (raw: string): string =>
  raw
    .replace(/```[\s\S]*?```/g, " ")
    .replace(/[#*_`>~|]/g, "")
    .replace(/\[(.*?)\]\(.*?\)/g, "$1")
    .replace(/\s+/g, " ")
    .trim();

const ToolBlock = ({ part }: { part: ToolPart }) => {
  const [open, setOpen] = useState(!!part.isError);
  const errored = part.isError;
  const argSummary = summarizeArgs(part.args);
  const summary = summarizeResult(part.toolName, part.result);
  const headerCls = errored
    ? "w-full text-left flex items-start gap-1.5 text-red-700 font-mono hover:text-red-900"
    : "w-full text-left flex items-start gap-1.5 text-neutral-500 font-mono hover:text-neutral-800";
  const nameCls = errored ? "text-red-800 font-semibold" : "text-neutral-700";
  const argCls = errored ? "text-red-500" : "text-neutral-400";

  return (
    <div className="text-xs">
      <button type="button" onClick={() => setOpen((v) => !v)} className={headerCls}>
        <Caret open={open} />
        <span className="truncate flex-1">
          <span className={nameCls}>{part.toolName}</span>
          {argSummary && <span className={argCls}>({argSummary})</span>}
          <span className={argCls}> → {summary}</span>
        </span>
      </button>
      {open && (
        <div className="mt-1 ml-4 border-l-2 border-neutral-200 pl-3 space-y-2">
          <div>
            <div className="text-[11px] uppercase tracking-wide text-neutral-400 mb-0.5">Arguments</div>
            <JsonView value={stripBinary(part.args)} />
          </div>
          {/* For get_attachment, show the model's exact view (text block,
              PDF iframe, image, or page rasters) BEFORE the raw JSON so
              the human user can see what the agent saw without mentally
              decoding a base64 payload. Raw JSON stays below as a
              debug fallback but has binary fields stripped. */}
          {part.toolName === "get_attachment" && part.result !== undefined && (
            <div>
              <div className="text-[11px] uppercase tracking-wide text-neutral-400 mb-0.5">What the model saw</div>
              <AttachmentInlineViewer result={part.result} />
            </div>
          )}
          <div>
            <div className="text-[11px] uppercase tracking-wide text-neutral-400 mb-0.5">Result (raw)</div>
            {part.result === undefined ? (
              <pre className="bg-neutral-50 border border-neutral-200 rounded p-2 text-[11px] leading-relaxed font-mono text-neutral-400">
                (running…)
              </pre>
            ) : (
              <JsonView value={stripBinary(part.result)} />
            )}
          </div>
        </div>
      )}
    </div>
  );
};

// Deep-mode stage summaries. Matched shape to ToolBlock so the whole
// disclosure reads uniformly: gray text, monospace, caret, expand to
// see the raw JSON. No colors, no emoji — stages look like "tool
// calls from the orchestrator" because effectively they are.
const STAGE_LABELS: Record<string, string> = {
  plan: "planner",
  evidence: "retriever",
  tool_call: "tool",
  analysis: "analyst",
  skipped: "analyst (skipped)",
  code_run: "analyst.code",
  draft: "writer",
  critique: "critic",
  revision: "writer (revision)",
  cost: "cost",
  assistant: "model",
};

const summarizeDeepStage = (kind: string, payload: unknown): string => {
  if (!payload || typeof payload !== "object") return "";
  const p = payload as Record<string, unknown>;
  if (kind === "plan") {
    const plan = p.plan as Record<string, unknown> | undefined;
    if (plan) {
      const qt = plan.question_type as string | undefined;
      const r = Array.isArray(plan.retrieval) ? (plan.retrieval as unknown[]).length : 0;
      const a = Array.isArray(plan.analysis) ? (plan.analysis as unknown[]).length : 0;
      return `${qt ?? ""}${qt ? " · " : ""}${r}r ${a}a`;
    }
  }
  if (kind === "evidence") {
    const s = p.summary as string | undefined;
    return s ? s.split("\n")[0].slice(0, 100) : "";
  }
  if (kind === "tool_call") {
    const name = p.name as string | undefined;
    const args = p.args as Record<string, unknown> | undefined;
    if (args) {
      const argStr = Object.entries(args)
        .map(([k, v]) => `${k}=${JSON.stringify(v).slice(0, 40)}`)
        .join(", ");
      return `${name ?? ""}(${argStr})`.slice(0, 140);
    }
    return name ?? "";
  }
  if (kind === "critique") {
    const accepted = p.accepted as boolean | undefined;
    const n = Array.isArray(p.violations) ? (p.violations as unknown[]).length : 0;
    return accepted ? "accepted" : `rejected · ${n} violation${n === 1 ? "" : "s"}`;
  }
  if (kind === "cost") {
    const usd = p.usd as number | undefined;
    const total = p.turn_total_usd as number | undefined;
    const agent = typeof (p as { agent?: unknown }).agent === "string" ? (p.agent as string) : "";
    const suffix = usd !== undefined ? `$${usd.toFixed(5)} (turn $${(total ?? 0).toFixed(5)})` : "";
    return agent ? `${agent} · ${suffix}` : suffix;
  }
  if (kind === "skipped") {
    return (p.reason as string) ?? "";
  }
  if (kind === "draft" || kind === "revision") {
    const t = p.text as string | undefined;
    return t ? t.slice(0, 80) + (t.length > 80 ? "…" : "") : "";
  }
  if (kind === "assistant" || kind === "writer") {
    const t = p.text as string | undefined;
    if (!t) return "";
    const oneLine = t.replace(/\s+/g, " ").trim();
    return oneLine.slice(0, 100) + (oneLine.length > 100 ? "…" : "");
  }
  return "";
};

// Guest-measured latency: model_ms = the model deciding before this step,
// elapsed_ms = the tool running.
const seconds = (ms: unknown) => (typeof ms === "number" && ms >= 0 ? `${(ms / 1000).toFixed(1)}s` : "");

export const stageTiming = (payload: unknown): string => {
  if (!payload || typeof payload !== "object") return "";
  const p = payload as { model_ms?: unknown; elapsed_ms?: unknown };
  return [seconds(p.model_ms) && `model ${seconds(p.model_ms)}`, seconds(p.elapsed_ms)].filter(Boolean).join(" · ");
};

const DeepStageBlock = ({ part }: { part: DeepStagePart }) => {
  const [open, setOpen] = useState(false);
  const kind = part.data.kind;
  const label = STAGE_LABELS[kind] ?? kind;
  const summary = summarizeDeepStage(kind, part.data.payload);
  const timing = stageTiming(part.data.payload);
  return (
    <div className="text-xs">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="w-full text-left flex items-start gap-1.5 text-neutral-500 font-mono hover:text-neutral-800"
      >
        <Caret open={open} />
        <span className="truncate flex-1">
          <span className="text-neutral-700">{label}</span>
          {summary && <span className="text-neutral-400"> → {summary}</span>}
        </span>
        {timing && <span className="shrink-0 text-neutral-400 tabular-nums">{timing}</span>}
      </button>
      {open && (
        <div className="mt-1 ml-4 border-l-2 border-neutral-200 pl-3 space-y-2">
          <div>
            <div className="text-[11px] uppercase tracking-wide text-neutral-400 mb-0.5">Payload</div>
            <JsonView value={stripBinary(part.data.payload)} />
          </div>
        </div>
      )}
    </div>
  );
};

const ReasoningBlock = ({ part }: { part: ReasoningPart }) => (
  <div className="text-xs text-neutral-500">
    <div className="flex items-center gap-1.5 italic">
      <span className="text-neutral-400">thoughts</span>
    </div>
    <div className="mt-1 ml-4 border-l-2 border-neutral-200 pl-3 text-[12px] leading-relaxed text-neutral-600 prose prose-sm max-w-none prose-p:my-1 prose-headings:my-1.5 prose-headings:text-neutral-700 prose-strong:text-neutral-700 prose-li:my-0 prose-ul:my-1 prose-ol:my-1">
      <PassiveMarkdown remarkPlugins={[remarkGfm]}>{part.text}</PassiveMarkdown>
    </div>
  </div>
);

// Single disclosure that collapses all tool calls + reasoning for an
// assistant turn into one "Worked for N steps" summary. Keeps vertical
// space small when many tools are called (MAX_TOOL_STEPS=15).
export const AssistantWork = () => {
  const parts = useMessage((m) => m.content) as readonly { type: string }[];
  const isRunning = useMessage((m) => m.status?.type === "running");
  const [open, setOpen] = useState(false);

  const work: WorkPart[] = [];
  for (const p of parts) {
    if (isToolPart(p) || isReasoningPart(p) || isDeepStagePart(p)) work.push(p);
  }
  if (work.length === 0) return null;

  const tools = work.filter(isToolPart);
  const reasoning = work.filter(isReasoningPart);
  const stages = work.filter(isDeepStagePart);
  const lastReasoning = reasoning[reasoning.length - 1];
  const anyPending = hasPendingWork(isRunning,work);
  const isDeepTurn = stages.length > 0;

  let label: string;
  if (isDeepTurn) {
    // Deep-mode turns get their own header so the user can tell at a
    // glance this was the multi-agent path (vs. regular chat).
    label = anyPending
      ? `Deep analysis running (${stages.length} step${stages.length === 1 ? "" : "s"})`
      : `Deep analysis (${stages.length} step${stages.length === 1 ? "" : "s"})`;
  } else if (anyPending) {
    label = `Working (${tools.length} tool call${tools.length === 1 ? "" : "s"}${reasoning.length ? ", thinking" : ""})`;
  } else if (tools.length === 0) {
    label = "Thoughts";
  } else {
    label = `Worked (${tools.length} tool call${tools.length === 1 ? "" : "s"})`;
  }

  const preview = !open && !anyPending && lastReasoning?.text
    ? stripMarkdownForPreview(lastReasoning.text).slice(0, 70)
    : !open && tools.length > 0
    ? toolSummary(tools)
    : "";

  return (
    <div className="my-1 text-xs text-neutral-500">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="flex items-center gap-1.5 hover:text-neutral-800 max-w-full"
      >
        {anyPending ? <Spinner /> : <Caret open={open} />}
        <span className="italic">{label}</span>
        {preview && (
          <span className="text-neutral-400 truncate max-w-[60ch]">— {preview}{preview.length >= 70 ? "…" : ""}</span>
        )}
      </button>
      {open && (
        <div className="mt-2 ml-4 border-l-2 border-neutral-200 pl-3 space-y-2">
          {work.map((p, i) =>
            isToolPart(p) ? (
              <ToolBlock key={`t-${i}`} part={p} />
            ) : isReasoningPart(p) ? (
              <ReasoningBlock key={`r-${i}`} part={p} />
            ) : (
              <DeepStageBlock key={`d-${i}`} part={p} />
            ),
          )}
        </div>
      )}
    </div>
  );
};
