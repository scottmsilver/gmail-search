"use client";

import { useCallback, useEffect, useState } from "react";

import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { SyncProgressCard } from "@/components/SyncProgressCard";
import type { CorpusStatus, JobsRunningResponse, RunningJob } from "@/lib/backend";
import { formatSmartDate } from "@/lib/datetime";
import { useShowSearchDebug } from "@/lib/prefs";

const formatBytes = (n: number): string => {
  if (n >= 1024 ** 3) return `${(n / 1024 ** 3).toFixed(1)} GiB`;
  if (n >= 1024 ** 2) return `${(n / 1024 ** 2).toFixed(1)} MiB`;
  return `${(n / 1024).toFixed(1)} KiB`;
};

// What a job card offers: start/stop, status only (the public site has no
// controls), or nothing until the backend has said which.
type JobControls = "full" | "status" | "unknown";

// Shared card for frontfill + backfill — both have the same shape
// (start/stop + one numeric input). Rendering in one place keeps their
// affordances identical.
const JobControlCard = ({
  title,
  description,
  extra,
  running,
  pid,
  starting,
  stopping,
  onStart,
  onStop,
  inputId,
  inputLabel,
  inputUnit,
  inputMin,
  inputMax,
  inputStep,
  inputValue,
  onInputChange,
  alwaysShowInput = false,
  controls,
}: {
  title: string;
  description: string;
  // Optional extra node rendered under the description — used by
  // Backfill to surface crawl_urls sub-job state, since the crawler
  // runs inline during each update cycle rather than as its own
  // long-lived daemon.
  extra?: React.ReactNode;
  running: boolean;
  pid: number | null;
  starting: boolean;
  stopping: boolean;
  onStart: () => void;
  onStop: () => void;
  inputId: string;
  inputLabel: string;
  inputUnit: string;
  inputMin: number;
  inputMax: number;
  inputStep: number;
  inputValue: number;
  onInputChange: (v: number) => void;
  alwaysShowInput?: boolean;
  controls: JobControls;
}) => (
  <Card>
    <CardHeader className="flex-row items-start justify-between gap-4 space-y-0 pb-4">
      <div className="space-y-1">
        <CardTitle className="text-sm">{title}</CardTitle>
        <CardDescription>
          {description}
          {running && pid !== null && (
            <span className="ml-1 font-medium text-foreground">Running (pid {pid}).</span>
          )}
        </CardDescription>
        {extra && <div className="text-xs text-muted-foreground">{extra}</div>}
      </div>
      {controls === "unknown" ? null : controls === "status" ? (
        <span className="text-xs text-muted-foreground">{running ? "Running" : "Not running"}</span>
      ) : running ? (
        <Button variant="outline" size="sm" disabled={stopping} onClick={onStop}>
          {stopping ? "Stopping…" : "Stop"}
        </Button>
      ) : (
        <Button size="sm" disabled={starting} onClick={onStart}>
          {starting ? "Starting…" : "Start"}
        </Button>
      )}
    </CardHeader>
    {controls === "full" && (alwaysShowInput || !running) && (
      <CardContent className="pt-0">
        <div className="flex items-center gap-3">
          <Label htmlFor={inputId} className="whitespace-nowrap text-xs text-muted-foreground">
            {inputLabel}
          </Label>
          <Input
            id={inputId}
            type="number"
            min={inputMin}
            max={inputMax}
            step={inputStep}
            value={inputValue}
            onChange={(e) => onInputChange(Number(e.target.value))}
            className="w-24 text-right tabular-nums"
          />
          <span className="text-xs text-muted-foreground">{inputUnit}</span>
        </div>
      </CardContent>
    )}
  </Card>
);

// Broker-based per-user Gmail connection (multi-tenant Phase 3b).
// Shown only when the server reports `multi_tenant: true`. Lets each
// invited user grant Gmail access to the silver-oauth broker so the
// sync daemon can fetch their mail with their own credentials.
type GmailStatus = { multi_tenant: boolean; connected: boolean; scope_problem?: boolean; connect_method?: "POST" };

const BrokerGmailCard = () => {
  const [status, setStatus] = useState<GmailStatus | null>(null);

  const refresh = useCallback(async () => {
    try {
      const res = await fetch("/api/auth/gmail-status", { cache: "no-store", credentials: "include" });
      if (!res.ok) return;
      setStatus((await res.json()) as GmailStatus);
    } catch {
      // Server down — leave status null so the card renders neutrally.
    }
  }, []);

  useEffect(() => {
    void refresh();
    // Slow heartbeat so a connect-Gmail flow completing in another
    // tab updates the status here without a hard refresh.
    const id = setInterval(refresh, 8_000);
    return () => clearInterval(id);
  }, [refresh]);

  // Only meaningful in multi-tenant mode (broker-backed per-user Gmail).
  if (!status || !status.multi_tenant) return null;

  // Top-level <a> nav (not fetch) so the broker round-trip happens
  // via real browser navigation. SameSite=Lax cookies survive the
  // top-level redirect chain; XHR/fetch wouldn't.
  const here = typeof window !== "undefined" ? window.location.pathname : "/settings";
  const connectHref = `/api/auth/connect-gmail?return_url=${encodeURIComponent(here)}`;

  return (
    <Card>
      <CardHeader>
        <CardTitle className="text-sm">Gmail connection</CardTitle>
        <CardDescription>
          Connect your Gmail account to search and analyze your messages.
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-3 text-sm">
        <div className="flex items-center justify-between gap-3">
          <span className="text-muted-foreground">Status</span>
          {status.connected ? (
            <span className="rounded-full bg-emerald-500/15 px-2 py-0.5 text-xs text-emerald-600">
              connected
            </span>
          ) : status.scope_problem ? (
            <span className="rounded-full bg-amber-500/15 px-2 py-0.5 text-xs text-amber-600">
              missing scope
            </span>
          ) : (
            <span className="rounded-full bg-muted px-2 py-0.5 text-xs text-muted-foreground">
              not connected
            </span>
          )}
        </div>
        <div className="flex items-center justify-between gap-3 pt-1">
          <span className="text-xs text-muted-foreground">
            {status.connected
              ? "Re-connect to refresh granted scopes."
              : "Connect using Google."}
          </span>
          {status.connect_method === "POST" ? (
            <form method="post" action="/api/auth/connect-gmail">
              <button type="submit" className="inline-flex items-center rounded-md border border-border bg-foreground px-3 py-1.5 text-xs font-medium text-background hover:opacity-90">
                {status.connected ? "Reconnect" : "Connect Gmail"}
              </button>
            </form>
          ) : (
            <a href={connectHref} className="inline-flex items-center rounded-md border border-border bg-foreground px-3 py-1.5 text-xs font-medium text-background hover:opacity-90">
              {status.connected ? "Reconnect" : "Connect Gmail"}
            </a>
          )}
        </div>
      </CardContent>
    </Card>
  );
};


// Local-only display preferences that don't need server round-trips.
// Kept inline (vs. a separate file) because it's genuinely tiny and
// every option will live here.
const DisplayPrefsCard = () => {
  const [showDebug, setShowDebug] = useShowSearchDebug();
  return (
    <Card>
      <CardHeader>
        <CardTitle className="text-sm">Display</CardTitle>
        <CardDescription>Client-only preferences. Stored in your browser.</CardDescription>
      </CardHeader>
      <CardContent className="space-y-3 text-sm">
        <label className="flex cursor-pointer items-start gap-3">
          <input
            type="checkbox"
            checked={showDebug}
            onChange={(e) => setShowDebug(e.target.checked)}
            className="mt-0.5 h-4 w-4 shrink-0 rounded border-muted-foreground/40 text-primary focus:ring-primary"
          />
          <div className="min-w-0">
            <div className="font-medium text-foreground">Show search debug row</div>
            <div className="text-xs text-muted-foreground">
              Adds a per-row footer with summary source, match type, score, and message ID
              beneath every search / inbox result. Off by default.
            </div>
          </div>
        </label>
      </CardContent>
    </Card>
  );
};

// Small summary of the v-current summarize backlog, shown inside the
// Summarize JobControlCard. Data comes from /api/status (same shape
// used elsewhere). Polls every 10s — this view is already refreshing
// jobs/running every 3s so one more cheap call is fine.
const SummaryBacklog = () => {
  const [status, setStatus] = useState<CorpusStatus | null>(null);
  useEffect(() => {
    let cancelled = false;
    const load = async () => {
      try {
        const res = await fetch("/api/status", { cache: "no-store" });
        if (!res.ok) return;
        const d = (await res.json()) as CorpusStatus;
        if (!cancelled) setStatus(d);
      } catch {
        // ignore transient failure
      }
    };
    void load();
    const id = setInterval(load, 10_000);
    return () => {
      cancelled = true;
      clearInterval(id);
    };
  }, []);
  if (!status) return null;
  const pending = status.summary_pending ?? 0;
  if (pending <= 0) return <div>Summary queue: empty.</div>;
  const rate = status.summary_rate_per_sec ?? 0;
  const etaSec = status.summary_eta_seconds ?? null;
  const fmtCount = (n: number): string =>
    n >= 1_000_000 ? `${(n / 1_000_000).toFixed(1)}M` : n >= 1000 ? `${(n / 1000).toFixed(0)}k` : `${n}`;
  const fmtEta = (s: number): string => {
    if (s < 60) return `${Math.round(s)}s`;
    if (s < 3600) return `${Math.round(s / 60)}m`;
    if (s < 86400) return `${Math.round(s / 3600)}h`;
    return `${(s / 86400).toFixed(1)}d`;
  };
  return (
    <div title={status.summary_model_key ? `Under ${status.summary_model_key}` : undefined}>
      Queue: <span className="font-medium text-foreground">{fmtCount(pending)}</span> pending
      {rate > 0 && (
        <>
          {" · "}
          <span className="font-medium text-foreground">{rate.toFixed(1)}/s</span>
        </>
      )}
      {etaSec !== null && (
        <>
          {" · eta "}
          <span className="font-medium text-foreground">{fmtEta(etaSec)}</span>
        </>
      )}
    </div>
  );
};

export const SettingsView = () => {
  const [data, setData] = useState<JobsRunningResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [minFreeGb, setMinFreeGb] = useState(5);
  const [intervalSec, setIntervalSec] = useState(120);
  const [summarizeConcurrency, setSummarizeConcurrency] = useState(12);
  const [busy, setBusy] = useState<string | null>(null);
  const [toast, setToast] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    try {
      const res = await fetch("/api/jobs/running", { cache: "no-store" });
      if (!res.ok) throw new Error(`status ${res.status}`);
      setData((await res.json()) as JobsRunningResponse);
      setError(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }, []);

  useEffect(() => {
    void refresh();
    const id = setInterval(refresh, 3_000);
    return () => clearInterval(id);
  }, [refresh]);

  type Kick =
    | "frontfill"
    | "frontfill-stop"
    | "backfill"
    | "backfill-stop"
    | "summarize"
    | "summarize-stop";

  const kickoff = useCallback(
    async (kind: Kick) => {
      const urls: Record<Kick, string> = {
        frontfill: `/api/jobs/frontfill?interval=${encodeURIComponent(String(intervalSec))}`,
        "frontfill-stop": "/api/jobs/frontfill/stop",
        backfill: `/api/jobs/backfill?min_free_gb=${encodeURIComponent(String(minFreeGb))}`,
        "backfill-stop": "/api/jobs/backfill/stop",
        summarize: `/api/jobs/summarize?concurrency=${encodeURIComponent(String(summarizeConcurrency))}`,
        "summarize-stop": "/api/jobs/summarize/stop",
      };
      setBusy(kind);
      setToast(null);
      try {
        const res = await fetch(urls[kind], { method: "POST" });
        const body = (await res.json()) as { ok: boolean; pid?: number; error?: string };
        if (!body.ok) {
          setToast(body.error ?? `failed: ${kind}`);
        } else {
          setToast(kind.endsWith("-stop") ? `${kind.split("-")[0]} stopped` : `${kind} started (pid ${body.pid})`);
          await refresh();
        }
      } catch (e) {
        setToast(e instanceof Error ? e.message : String(e));
      } finally {
        setBusy(null);
      }
    },
    [intervalSec, minFreeGb, summarizeConcurrency, refresh],
  );

  const recent = data?.recent ?? [];
  const running = data?.running ?? [];
  const disk = data?.disk;
  const controls: JobControls = !data ? "unknown" : data.read_only ? "status" : "full";
  const frontfillRunning = data?.frontfill?.running ?? false;
  const frontfillPid = data?.frontfill?.pid ?? null;
  const backfillRunning = data?.backfill?.running ?? false;
  const backfillPid = data?.backfill?.pid ?? null;
  // The URL crawler runs as a sub-step inside each `update --loop`
  // cycle (between extract and embed). It's not a separate daemon,
  // so it has no card of its own — we surface it here so you can
  // see "Crawling: X of Y" when the inline step fires.
  const crawlJob = running.find((j) => j.job_id === "crawl_urls");
  const summarizeRunning = data?.summarize?.running ?? false;
  const summarizePid = data?.summarize?.pid ?? null;

  return (
    <div className="mx-auto max-w-2xl space-y-6 px-6 py-8">
      <div>
        <h1 className="text-xl font-semibold tracking-tight text-foreground">Settings</h1>
        <p className="text-sm text-muted-foreground">Background jobs and disk usage.</p>
      </div>

      {error && (
        <div className="rounded-md border border-destructive/50 bg-destructive/10 px-3 py-2 text-sm text-destructive">
          {error}
        </div>
      )}

      <SyncProgressCard />

      <BrokerGmailCard />

      <DisplayPrefsCard />

      <Card>
        <CardHeader>
          <CardTitle className="text-sm">Disk</CardTitle>
        </CardHeader>
        <CardContent className="space-y-1.5 text-sm">
          {disk ? (
            <>
              <div className="flex justify-between">
                <span className="text-muted-foreground">Free</span>
                <span className="tabular-nums">{formatBytes(disk.free_bytes)}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-muted-foreground">Used</span>
                <span className="tabular-nums">{formatBytes(disk.used_bytes)}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-muted-foreground">Total</span>
                <span className="tabular-nums">{formatBytes(disk.total_bytes)}</span>
              </div>
            </>
          ) : (
            <div className="text-muted-foreground">loading…</div>
          )}
        </CardContent>
      </Card>

      <JobControlCard
        title="Frontfill"
        description="Continuously watch Gmail for new messages — sync, extract, embed, reindex every N seconds."
        running={frontfillRunning}
        pid={frontfillPid}
        starting={busy === "frontfill"}
        stopping={busy === "frontfill-stop"}
        controls={controls}
        onStart={() => void kickoff("frontfill")}
        onStop={() => void kickoff("frontfill-stop")}
        inputId="frontfill-interval"
        inputLabel="Check every"
        inputUnit="seconds"
        inputMin={10}
        inputMax={86400}
        inputStep={30}
        inputValue={intervalSec}
        onInputChange={(v) => setIntervalSec(Math.max(10, v || 120))}
      />

      <JobControlCard
        title="Backfill"
        description="Pull older messages in batches. Stops automatically when free disk hits the floor below."
        extra={
          crawlJob ? (
            <span>
              Crawling URLs: {crawlJob.completed}/{crawlJob.total} · {crawlJob.detail}
            </span>
          ) : undefined
        }
        running={backfillRunning}
        pid={backfillPid}
        starting={busy === "backfill"}
        stopping={busy === "backfill-stop"}
        controls={controls}
        onStart={() => void kickoff("backfill")}
        onStop={() => void kickoff("backfill-stop")}
        inputId="backfill-min-free"
        inputLabel="Stop when free disk <"
        inputUnit="GiB"
        inputMin={1}
        inputMax={10000}
        inputStep={1}
        inputValue={minFreeGb}
        onInputChange={(v) => setMinFreeGb(Math.max(1, v || 1))}
        alwaysShowInput
      />

      <JobControlCard
        title="Summarize"
        description="Generate per-message summaries via local Ollama (gemma4). Live rate + ETA below."
        extra={<SummaryBacklog />}
        running={summarizeRunning}
        pid={summarizePid}
        starting={busy === "summarize"}
        stopping={busy === "summarize-stop"}
        controls={controls}
        onStart={() => void kickoff("summarize")}
        onStop={() => void kickoff("summarize-stop")}
        inputId="summarize-concurrency"
        inputLabel="Concurrency"
        inputUnit="parallel"
        inputMin={1}
        inputMax={64}
        inputStep={1}
        inputValue={summarizeConcurrency}
        onInputChange={(v) => setSummarizeConcurrency(Math.max(1, v || 12))}
      />

      {toast && <div className="text-xs text-muted-foreground">{toast}</div>}

      <Card>
        <CardHeader>
          <CardTitle className="text-sm">Recent jobs</CardTitle>
          <CardDescription>Most recent runs from the job_progress log.</CardDescription>
        </CardHeader>
        <CardContent className="p-0">
          {recent.length === 0 ? (
            <div className="p-6 pt-0 text-sm text-muted-foreground">No job history yet.</div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-xs">
                <thead>
                  <tr className="border-b text-left text-muted-foreground">
                    <th className="px-3 py-2 font-medium">Job</th>
                    <th className="px-3 py-2 font-medium">Stage</th>
                    <th className="px-3 py-2 font-medium">Status</th>
                    <th className="px-3 py-2 text-right font-medium">Progress</th>
                    <th className="px-3 py-2 font-medium">Detail</th>
                    <th className="px-3 py-2 text-right font-medium">Updated</th>
                  </tr>
                </thead>
                <tbody>
                  {recent.map((j) => (
                    <JobTableRow key={`${j.job_id}-${j.started_at}`} j={j} />
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </CardContent>
      </Card>
    </div>
  );
};

const STATUS_BADGE: Record<string, string> = {
  running: "bg-primary/15 text-primary",
  done: "bg-muted text-foreground",
  stopped: "bg-muted text-muted-foreground",
  error: "bg-destructive/15 text-destructive",
};

const formatDuration = (seconds: number): string => {
  if (!Number.isFinite(seconds) || seconds < 0) return "—";
  if (seconds < 60) return `${Math.round(seconds)}s`;
  if (seconds < 3600) return `${Math.round(seconds / 60)}m`;
  if (seconds < 86400) {
    const h = Math.floor(seconds / 3600);
    const m = Math.round((seconds % 3600) / 60);
    return m === 0 ? `${h}h` : `${h}h ${m}m`;
  }
  const d = Math.floor(seconds / 86400);
  const h = Math.round((seconds % 86400) / 3600);
  return h === 0 ? `${d}d` : `${d}d ${h}h`;
};


const JobTableRow = ({ j }: { j: RunningJob }) => {
  const pct = j.total > 0 ? Math.min(100, Math.round((j.completed / j.total) * 100)) : null;
  const statusClass = STATUS_BADGE[j.status] ?? "bg-muted text-muted-foreground";
  const eta = j.eta_seconds !== undefined ? formatDuration(j.eta_seconds) : null;
  const rate = j.rate_per_sec !== undefined ? j.rate_per_sec : null;
  return (
    <tr className="border-b last:border-0">
      <td className="whitespace-nowrap px-3 py-2 font-medium text-foreground">{j.job_id}</td>
      <td className="whitespace-nowrap px-3 py-2 text-muted-foreground">{j.stage}</td>
      <td className="whitespace-nowrap px-3 py-2">
        <span className={`inline-flex rounded-full px-2 py-0.5 text-[10px] font-medium ${statusClass}`}>
          {j.status}
        </span>
      </td>
      <td className="whitespace-nowrap px-3 py-2 text-right tabular-nums">
        <div className="text-muted-foreground">
          {pct === null ? "—" : `${j.completed.toLocaleString()}/${j.total.toLocaleString()} (${pct}%)`}
        </div>
        {eta && (
          <div className="text-[10px] text-foreground">
            ~{eta} left
            {rate !== null && <span className="text-muted-foreground"> · {Math.round(rate * 60)}/min</span>}
          </div>
        )}
      </td>
      <td className="max-w-[200px] truncate px-3 py-2 text-muted-foreground" title={j.detail}>
        {j.detail || "—"}
      </td>
      <td className="whitespace-nowrap px-3 py-2 text-right text-muted-foreground">
        {formatSmartDate(j.updated_at)}
      </td>
    </tr>
  );
};
