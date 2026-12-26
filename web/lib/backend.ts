import { pythonApiUrl } from "./config";

export type ThreadMatch = {
  message_id: string;
  score: number;
  from_addr: string;
  date: string;
  snippet: string;
  match_type: string;
  attachment_filename: string | null;
  summary?: string;
  // Debug metadata so the search UI can show where each summary
  // came from (which prompt version, how stale).
  summary_model?: string | null;
  summary_created_at?: string | null;
};

export type SearchThread = {
  thread_id: string;
  score: number;
  similarity: number;
  subject: string;
  participants: string[];
  message_count: number;
  date_first: string;
  date_last: string;
  user_replied: boolean;
  matches: ThreadMatch[];
  topic_ids?: string[];
};

export type SearchFacet = {
  topic_id: string;
  label: string;
  count: number;
};

export type SearchResponse = {
  results: SearchThread[];
  facets?: SearchFacet[];
};

export type QueryThread = {
  thread_id: string;
  subject: string;
  participants: string[];
  message_count: number;
  date_first: string;
  date_last: string;
  snippet: string;
  // Optional: `/api/inbox` populates these so the row can render the
  // LLM-written summary instead of the raw snippet. `/api/query` does
  // not (for now) — both responses deserialise fine either way.
  summary?: string;
  summary_model?: string | null;
  summary_created_at?: string | null;
  latest_message_id?: string;
  // `from_addr` of the thread's latest-dated message — avoids showing
  // the user's own name when they were the first participant of a
  // thread but a reply came in later.
  latest_from_addr?: string;
};

export const searchEmailsBackend = async (args: {
  query: string;
  top_k?: number;
  date_from?: string;
  date_to?: string;
}): Promise<SearchThread[]> => {
  const url = new URL(`${pythonApiUrl()}/api/search`);
  url.searchParams.set("q", args.query);
  url.searchParams.set("k", String(args.top_k ?? 10));
  // The assistant uses the per-match summary to answer without get_thread; the
  // API default is snippet-only, so opt into the summary detail level here.
  url.searchParams.set("match_detail", "summary");
  if (args.date_from) url.searchParams.set("date_from", args.date_from);
  if (args.date_to) url.searchParams.set("date_to", args.date_to);
  const res = await fetch(url.toString());
  if (!res.ok) {
    throw new Error(`search_emails backend failed: ${res.status}`);
  }
  const data = await res.json();
  return data.results ?? [];
};

export type QueryArgs = {
  sender?: string;
  subject_contains?: string;
  date_from?: string;
  date_to?: string;
  label?: string;
  has_attachment?: boolean;
  order_by?: "date_desc" | "date_asc";
  limit?: number;
};

export const queryEmailsBackend = async (args: QueryArgs): Promise<QueryThread[]> => {
  const url = new URL(`${pythonApiUrl()}/api/query`);
  for (const [key, value] of Object.entries(args)) {
    if (value === undefined || value === null || value === "") continue;
    url.searchParams.set(key, String(value));
  }
  const res = await fetch(url.toString());
  if (!res.ok) {
    throw new Error(`query_emails backend failed: ${res.status}`);
  }
  const data = await res.json();
  return data.results ?? [];
};

// Priority inbox = threads with IMPORTANT + INBOX labels, newest first.
// Same row shape as queryEmailsBackend so the UI components are reusable.
export const getInboxBackend = async (args: {
  limit?: number;
  offset?: number;
}): Promise<QueryThread[]> => {
  const url = new URL(`${pythonApiUrl()}/api/inbox`);
  if (args.limit !== undefined) url.searchParams.set("limit", String(args.limit));
  if (args.offset !== undefined) url.searchParams.set("offset", String(args.offset));
  const res = await fetch(url.toString());
  if (!res.ok) {
    throw new Error(`inbox backend failed: ${res.status}`);
  }
  const data = await res.json();
  return data.results ?? [];
};

// Gmail-style Priority Inbox — three sections, each the same row shape
// as `getInboxBackend` so the UI can reuse `ResultRow` unchanged.
export type PriorityInboxSectionKey = "important_unread" | "starred" | "everything_else";

export type PriorityInboxSection = {
  title: string;
  key: PriorityInboxSectionKey;
  threads: QueryThread[];
};

export type PriorityInboxResponse = {
  sections: PriorityInboxSection[];
};

export const getPriorityInboxBackend = async (args: {
  limit?: number;
  offset?: number;
}): Promise<PriorityInboxResponse> => {
  const url = new URL(`${pythonApiUrl()}/api/priority-inbox`);
  if (args.limit !== undefined) url.searchParams.set("limit", String(args.limit));
  if (args.offset !== undefined) url.searchParams.set("offset", String(args.offset));
  const res = await fetch(url.toString());
  if (!res.ok) {
    throw new Error(`priority-inbox backend failed: ${res.status}`);
  }
  return (await res.json()) as PriorityInboxResponse;
};

// Manifest row carried on every attachment the API returns — the model
// uses it to pick a representation without guessing. Keep the field
// names in lockstep with `_attachment_manifest_dict` in
// src/gmail_search/server.py.
export type AttachmentMeta = {
  id: number;
  filename: string;
  mime_type: string;
  size_bytes: number;
  text_chars: number;
  can_inline_pdf: boolean;
  can_inline_image: boolean;
  can_render_pages: boolean;
  suggested_as: "text" | "inline_pdf" | "inline_image" | "rendered_pages";
};

export type ThreadMessage = {
  id: string;
  from_addr: string;
  to_addr: string;
  subject: string;
  body_text: string;
  body_text_truncated?: boolean;
  // Raw HTML body (may be empty). Thread drawer falls back to this
  // when body_text is blank — a LOT of transactional / marketing
  // email is HTML-only and stores nothing in the text/plain part.
  body_html?: string;
  date: string;
  labels: string[];
  attachments: AttachmentMeta[];
};

export type ThreadDetail = {
  thread_id: string;
  complete?: boolean;
  messages: ThreadMessage[];
};

export const getThreadBackend = async (threadId: string): Promise<ThreadDetail> => {
  const res = await fetch(`${pythonApiUrl()}/api/thread/${encodeURIComponent(threadId)}`);
  if (!res.ok) {
    throw new Error(`get_thread backend failed: ${res.status}`);
  }
  return (await res.json()) as ThreadDetail;
};

export type ThreadLookupHit = { thread_id: string; subject: string };
export type ThreadLookupResult =
  | { ok: true; hit: ThreadLookupHit }
  | { ok: false; status: number; error: string; candidates?: ThreadLookupHit[] };

export const lookupThreadByCiteRef = async (citeRef: string): Promise<ThreadLookupResult> => {
  const url = new URL(`${pythonApiUrl()}/api/thread_lookup`);
  url.searchParams.set("cite_ref", citeRef);
  const res = await fetch(url.toString());
  if (res.ok) {
    const hit = (await res.json()) as ThreadLookupHit;
    return { ok: true, hit };
  }
  let body: { error?: string; candidates?: ThreadLookupHit[] } = {};
  try {
    body = (await res.json()) as typeof body;
  } catch {
    body = { error: `lookup failed (${res.status})` };
  }
  return {
    ok: false,
    status: res.status,
    error: body.error ?? `lookup failed (${res.status})`,
    candidates: body.candidates,
  };
};

export type SqlResult = {
  columns: string[];
  rows: unknown[][];
  row_count: number;
  truncated: boolean;
};

export const runSqlBackend = async (query: string): Promise<SqlResult> => {
  const res = await fetch(`${pythonApiUrl()}/api/sql`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query }),
  });
  if (!res.ok) {
    let msg = `sql_query backend ${res.status}`;
    try {
      const body = (await res.json()) as { error?: string };
      if (body.error) msg = body.error;
    } catch {
      // ignore
    }
    throw new Error(msg);
  }
  return (await res.json()) as SqlResult;
};

export type AttachmentText = {
  attachment_id: number;
  filename: string;
  mime_type: string;
  extracted_text: string;
};

export type MessageDetail = {
  id: string;
  thread_id: string;
  from_addr: string;
  to_addr: string;
  subject: string;
  body_text: string;
  date: string;
  labels: string[];
  attachments: AttachmentMeta[];
};

export const getMessageBackend = async (messageId: string): Promise<MessageDetail> => {
  const res = await fetch(`${pythonApiUrl()}/api/message/${encodeURIComponent(messageId)}`);
  if (!res.ok) {
    throw new Error(`get_message backend failed: ${res.status}`);
  }
  return (await res.json()) as MessageDetail;
};

export const getAttachmentTextBackend = async (attachmentId: number): Promise<AttachmentText> => {
  const res = await fetch(`${pythonApiUrl()}/api/attachment/${attachmentId}/text`);
  if (!res.ok) {
    throw new Error(`get_attachment_text backend failed: ${res.status}`);
  }
  return (await res.json()) as AttachmentText;
};

// Cheap metadata-only lookup used by the AttachmentChip in chat
// citations — enough to render the chip and wire its click to the
// thread drawer without fetching bytes or text.
export type AttachmentMetaFull = {
  attachment_id: number;
  filename: string;
  mime_type: string;
  size_bytes: number;
  message_id: string;
  thread_id: string;
};

export const getAttachmentMetaBackend = async (attachmentId: number): Promise<AttachmentMetaFull> => {
  const res = await fetch(`${pythonApiUrl()}/api/attachment/${attachmentId}/meta`);
  if (!res.ok) {
    throw new Error(`get_attachment_meta backend failed: ${res.status}`);
  }
  return (await res.json()) as AttachmentMetaFull;
};

// Rasterized PDF pages — used by `get_attachment({as: "rendered_pages"})`.
export type RenderedPage = {
  page: number;
  base64: string;
  mime_type: string;
};

export type RenderedPagesResponse = {
  pages: RenderedPage[];
  total_pages: number;
  requested: number[];
};

export const getAttachmentRenderedPagesBackend = async (
  attachmentId: number,
  pages?: number[],
  maxPages?: number,
): Promise<RenderedPagesResponse> => {
  const url = new URL(`${pythonApiUrl()}/api/attachment/${attachmentId}/render_pages`);
  if (pages && pages.length > 0) {
    url.searchParams.set("pages", pages.join(","));
  }
  if (maxPages !== undefined) {
    url.searchParams.set("max_pages", String(maxPages));
  }
  const res = await fetch(url.toString());
  if (!res.ok) {
    throw new Error(`render_pages backend failed: ${res.status}`);
  }
  return (await res.json()) as RenderedPagesResponse;
};

export type AttachmentBytes = {
  filename: string;
  mimeType: string;
  base64: string;
  sizeBytes: number;
};

export type CorpusStatus = {
  messages: number;
  embeddings: number;
  date_oldest: string | null;
  date_newest: string | null;
  total_cost_usd: number;
  budget_remaining_usd: number;
  // Search-side spend. `query_embeds` = distinct query texts cached,
  // `query_embed_cost_usd` = sum of Gemini charges for those embeds
  // (search-as-you-type pays per debounce-boundary keystroke).
  query_embeds?: number;
  query_embed_cost_usd?: number;
  // Summarization backlog against the CURRENT prompt version. During a
  // version bump the daemon re-summarizes every message; this surfaces
  // how many are still pending and how fast the queue is draining.
  summary_pending?: number;
  summary_rate_per_sec?: number;
  summary_eta_seconds?: number | null;
  summary_model_key?: string;
  running_job: { stage?: string } | null;
};

export const getCorpusStatusBackend = async (): Promise<CorpusStatus> => {
  const res = await fetch(`${pythonApiUrl()}/api/status`);
  if (!res.ok) throw new Error(`status backend failed: ${res.status}`);
  return (await res.json()) as CorpusStatus;
};

export type RunningJob = {
  job_id: string;
  stage: string;
  status: string;
  total: number;
  completed: number;
  start_completed?: number;
  detail: string;
  started_at: string;
  updated_at: string;
  rate_per_sec?: number; // server-computed — present only for running rows with enough signal
  eta_seconds?: number;
};

export type JobsRunningResponse = {
  // Set by the public backend, which reports job status but has no job controls.
  read_only?: boolean;
  running: RunningJob[];
  recent: RunningJob[];
  disk: { total_bytes: number; used_bytes: number; free_bytes: number };
  frontfill: { running: boolean; pid: number | null };
  backfill: { running: boolean; pid: number | null };
  summarize: { running: boolean; pid: number | null };
};

export const getJobsRunningBackend = async (): Promise<JobsRunningResponse> => {
  const res = await fetch(`${pythonApiUrl()}/api/jobs/running`, { cache: "no-store" });
  if (!res.ok) throw new Error(`jobs running backend failed: ${res.status}`);
  return (await res.json()) as JobsRunningResponse;
};

export const postFrontfillBackend = async (): Promise<{ ok: boolean; pid?: number; error?: string }> => {
  const res = await fetch(`${pythonApiUrl()}/api/jobs/frontfill`, { method: "POST" });
  return (await res.json()) as { ok: boolean; pid?: number; error?: string };
};

export const postBackfillBackend = async (minFreeGb: number): Promise<{ ok: boolean; pid?: number; error?: string }> => {
  const url = new URL(`${pythonApiUrl()}/api/jobs/backfill`);
  url.searchParams.set("min_free_gb", String(minFreeGb));
  const res = await fetch(url.toString(), { method: "POST" });
  return (await res.json()) as { ok: boolean; pid?: number; error?: string };
};

export const getAttachmentBytesBackend = async (attachmentId: number): Promise<AttachmentBytes> => {
  const res = await fetch(`${pythonApiUrl()}/api/attachment/${attachmentId}`);
  if (!res.ok) {
    throw new Error(`get_attachment backend failed: ${res.status}`);
  }
  const mimeType = res.headers.get("content-type") || "application/octet-stream";
  const filename = parseFilenameFromContentDisposition(res.headers.get("content-disposition"));
  const buf = Buffer.from(await res.arrayBuffer());
  return {
    filename: filename ?? `attachment-${attachmentId}`,
    mimeType,
    base64: buf.toString("base64"),
    sizeBytes: buf.byteLength,
  };
};

const parseFilenameFromContentDisposition = (header: string | null): string | null => {
  if (!header) return null;
  const match = /filename\*?=(?:UTF-8'')?"?([^";]+)"?/i.exec(header);
  return match?.[1] ?? null;
};
