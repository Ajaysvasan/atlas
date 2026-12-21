/**
 * REST client for the Coding section (/coding/** on the Java API; see backend/BACKEND.md). The browser
 * never talks to Python or to a model provider. API keys travel only in the body of PUT
 * /coding/providers/{p}/credential and are never stored here, in localStorage, sessionStorage or a URL.
 */
import { API_BASE_URL, ApiError, errorFromBody, NETWORK_ERROR, newRequestId, request } from "./api";

/* ------------------------------------------------------------------ types */

export type Provider = "local" | "anthropic" | "openai" | "gemini" | "scripted";
export const HOSTED_PROVIDERS: Provider[] = ["anthropic", "openai", "gemini"];

export interface ProviderProfile {
  provider: Provider;
  displayName: string;
  credentialState: "none" | "saved" | "session" | "verified" | "unavailable" | "not_needed" | string;
  modelId: string;
  lastVerifiedAt: string;
  lastErrorCode: string;
  ready: boolean;
  state: string;
  detail: string;
  sessionExpiresAt: string;
}

export interface ActiveProfile {
  provider: Provider | "";
  modelId: string;
  version: number;
  ready: boolean;
  label: string;
}

export interface CodingSettings {
  active: ActiveProfile;
  providers: ProviderProfile[];
  secureStorage: boolean;
  storageDescription: string;
  userId: string;
  hostedEnabled: boolean;
}

export interface CodingModel {
  modelId: string;
  displayName: string;
  contextTokens: number;
  outputTokens: number;
  recommended: boolean;
}

export interface CredentialStatus {
  provider: Provider;
  credentialState: string;
  sessionExpiresAt: string;
  runsStopped: number;
}

export interface TestConnectionResult {
  ok: boolean;
  category: string;
  message: string;
  billable: boolean;
  contextTokens: number;
  outputTokens: number;
}

export interface HardwareFact {
  name: string;
  value: string;
  measured: boolean;
}

export interface LocalRecommendation {
  modelKey: string;
  displayName: string;
  repository: string;
  revision: string;
  filename: string;
  sizeBytes: number;
  sha256: string;
  license: string;
  licenseUrl: string;
  contextTokens: number;
  maxOutputTokens: number;
  placement: string;
  destination: string;
  state: string;
  fits: boolean;
  hardware: HardwareFact[];
  reasons: string[];
  warnings: string[];
  freeDiskBytes: number;
  activeDownloadId: string;
}

export type DownloadState = "queued" | "checking" | "downloading" | "verifying" | "installed" | "failed" | "cancelled";

export interface DownloadStatus {
  downloadId: string;
  modelKey: string;
  state: DownloadState;
  bytesDone: number;
  bytesTotal: number;
  errorCode: string;
  message: string;
  startedAt: string;
  finishedAt: string;
  resumed: boolean;
}

export interface Root {
  rootId: string;
  displayName: string;
  location: string;
  available: boolean;
  grantedAt: string;
}

export interface RootEntry {
  name: string;
  path: string;
  isWorkspace: boolean;
  hasGit: boolean;
}

export interface Workspace {
  workspaceId: string;
  kind: "standalone" | "project";
  state: "virtual" | "materialized" | "missing" | "closed" | "promoting" | string;
  displayName: string;
  location: string;
  rootId: string;
  relativePath: string;
  revision: number;
  gitBranch: string;
  gitHead: string;
  gitDetached: boolean;
  hasGit: boolean;
  createdAt: string;
  lastOpenedAt: string;
  consents: string[];
  pendingProposals: number;
  warnings: string[];
  sessionCount: number;
}

export interface TreeEntry {
  name: string;
  path: string;
  isDir: boolean;
  sizeBytes: number;
  excluded: boolean;
}

export interface FileContent {
  path: string;
  content: string;
  sha256: string;
  sizeBytes: number;
  truncated: boolean;
  binary: boolean;
  pending: boolean;
  language: string;
}

export interface SearchHit {
  path: string;
  line: number;
  text: string;
}

export interface CodingSession {
  sessionId: string;
  workspaceId: string;
  title: string;
  status: string;
  createdAt: string;
  updatedAt: string;
  activeRunId: string;
  pendingChangesetId: string;
  currentWork: string;
}

export interface ResponseSegment {
  kind: "prose" | "code";
  text: string;
  artifactId: string;
  language: string;
  code: string;
}

export interface HistoryItem {
  historyId: string;
  request: string;
  response: string;
  segments: ResponseSegment[];
  status: string;
  createdAt: string;
  completedAt: string;
  provider: string;
  modelId: string;
  runId: string;
  changesetId: string;
  errorCode: string;
  files: string[];
}

export type RunState =
  | "QUEUED"
  | "RETRIEVING"
  | "GENERATING"
  | "PROPOSED"
  | "COMPLETED"
  | "FAILED"
  | "CANCELLED"
  | "INTERRUPTED";

export const TERMINAL_RUN_STATES: string[] = ["PROPOSED", "COMPLETED", "FAILED", "CANCELLED", "INTERRUPTED"];

export interface RunStatus {
  runId: string;
  sessionId: string;
  status: RunState | string;
  provider: string;
  modelId: string;
  profileVersion: number;
  correlationId: string;
  historyId: string;
  changesetId: string;
  errorCode: string;
  message: string;
  createdAt: string;
  finishedAt: string;
  cancelRequested: boolean;
  lastSequence: number;
  deduplicated: boolean;
}

export interface RunEvent {
  sequence: number;
  runId: string;
  type: "status" | "activity" | "text" | "proposal" | "final" | "error" | string;
  createdAt: string;
  text: string;
  status: string;
  paths: string[];
  terminal: boolean;
}

export interface RunEventsPage {
  events: RunEvent[];
  run: RunStatus;
  terminal: boolean;
  cursorExpired: boolean;
}

export interface FileChange {
  path: string;
  operation: "create" | "modify" | "delete" | "rename" | string;
  newPath: string;
  additions: number;
  deletions: number;
  diff: string;
  beforeSha256: string;
  afterSha256: string;
  state: string;
  warnings: string[];
}

export interface Changeset {
  changesetId: string;
  sessionId: string;
  workspaceId: string;
  revision: number;
  state: string;
  summary: string;
  files: FileChange[];
  warnings: string[];
  createdAt: string;
  updatedAt: string;
  executed: boolean;
  canUndo: boolean;
  conflicts: string[];
}

export interface SnapshotRecord {
  snapshotId: string;
  sessionId: string;
  label: string;
  createdAt: string;
  summary: string;
}

/* --------------------------------------------------------------- helpers */

const enc = encodeURIComponent;

function query(params: Record<string, string | number | undefined | null>): string {
  const q = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v !== undefined && v !== null && v !== "") q.set(k, String(v));
  }
  const s = q.toString();
  return s ? `?${s}` : "";
}

/** A fresh idempotency key, kept by the caller across retries of the same submission. */
export function newClientRequestId(prefix = "web"): string {
  return newRequestId().replace(/^web/, prefix).slice(0, 80);
}

/* ------------------------------------------------------------- endpoints */

export const codingApi = {
  settings: (token: string, signal?: AbortSignal) => request<CodingSettings>("/coding/settings", { token, signal }),

  setActive: (token: string, provider: Provider, modelId: string, expectedVersion: number) =>
    request<CodingSettings>("/coding/settings/active", {
      token,
      method: "PUT",
      body: { provider, modelId, expectedVersion },
    }),

  models: (token: string, provider: Provider, signal?: AbortSignal) =>
    request<{ provider: string; models: CodingModel[]; note: string }>(`/coding/providers/${enc(provider)}/models`, {
      token,
      signal,
    }),

  /** Write-only. The caller must drop its copy of the key as soon as this returns or fails. */
  putCredential: (token: string, provider: Provider, apiKey: string, sessionOnly: boolean, modelId = "") =>
    request<CredentialStatus>(`/coding/providers/${enc(provider)}/credential`, {
      token,
      method: "PUT",
      body: { apiKey, sessionOnly, modelId },
    }),

  deleteCredential: (token: string, provider: Provider) =>
    request<CredentialStatus>(`/coding/providers/${enc(provider)}/credential`, { token, method: "DELETE" }),

  testConnection: (token: string, provider: Provider, modelId = "") =>
    request<TestConnectionResult>(`/coding/providers/${enc(provider)}/test`, { token, body: { modelId } }),

  recommendation: (token: string, signal?: AbortSignal) =>
    request<LocalRecommendation>("/coding/local/recommendation", { token, signal }),

  startDownload: (token: string, modelKey: string, clientRequestId: string) =>
    request<DownloadStatus>("/coding/local/downloads", { token, body: { modelKey, clientRequestId } }),

  download: (token: string, id: string, signal?: AbortSignal) =>
    request<DownloadStatus>(`/coding/local/downloads/${enc(id)}`, { token, signal }),

  cancelDownload: (token: string, id: string) =>
    request<DownloadStatus>(`/coding/local/downloads/${enc(id)}/cancel`, { token, body: {} }),

  retryDownload: (token: string, id: string) =>
    request<DownloadStatus>(`/coding/local/downloads/${enc(id)}/retry`, { token, body: {} }),

  roots: (token: string, signal?: AbortSignal) =>
    request<{ roots: Root[]; grantCommand: string }>("/coding/roots", { token, signal }),

  rootEntries: (token: string, rootId: string, path = "", signal?: AbortSignal) =>
    request<{ rootId: string; path: string; entries: RootEntry[]; truncated: boolean }>(
      `/coding/roots/${enc(rootId)}/entries${query({ path })}`,
      { token, signal },
    ),

  workspaces: (token: string, cursor?: string, signal?: AbortSignal) =>
    request<{ workspaces: Workspace[]; nextCursor: string }>(`/coding/workspaces${query({ cursor })}`, { token, signal }),

  createWorkspace: (
    token: string,
    req: { kind: "standalone" | "existing" | "new"; rootId?: string; path?: string; name?: string; clientRequestId: string },
  ) => request<Workspace>("/coding/workspaces", { token, body: req }),

  workspace: (token: string, id: string, signal?: AbortSignal) =>
    request<Workspace>(`/coding/workspaces/${enc(id)}`, { token, signal }),

  promote: (token: string, id: string, req: { rootId: string; path: string; name: string; expectedRevision: number }) =>
    request<Workspace>(`/coding/workspaces/${enc(id)}/promote`, { token, body: req }),

  refresh: (token: string, id: string) => request<Workspace>(`/coding/workspaces/${enc(id)}/refresh`, { token, body: {} }),

  close: (token: string, id: string) => request<Workspace>(`/coding/workspaces/${enc(id)}/close`, { token, body: {} }),

  setConsent: (token: string, id: string, provider: Provider, granted: boolean) =>
    request<Workspace>(`/coding/workspaces/${enc(id)}/consents/${enc(provider)}`, {
      token,
      method: "PUT",
      body: { granted },
    }),

  tree: (token: string, id: string, path = "", cursor?: string, signal?: AbortSignal) =>
    request<{ path: string; entries: TreeEntry[]; nextCursor: string }>(
      `/coding/workspaces/${enc(id)}/tree${query({ path, cursor })}`,
      { token, signal },
    ),

  file: (token: string, id: string, path: string, opts: { sessionId?: string; changesetId?: string } = {}, signal?: AbortSignal) =>
    request<FileContent>(`/coding/workspaces/${enc(id)}/file${query({ path, ...opts })}`, { token, signal }),

  search: (token: string, id: string, q: string, signal?: AbortSignal) =>
    request<{ hits: SearchHit[]; truncated: boolean; engine: string }>(
      `/coding/workspaces/${enc(id)}/search${query({ q })}`,
      { token, signal },
    ),

  sessions: (token: string, workspaceId?: string, cursor?: string, signal?: AbortSignal) =>
    request<{ sessions: CodingSession[]; nextCursor: string }>(`/coding/sessions${query({ workspaceId, cursor })}`, {
      token,
      signal,
    }),

  createSession: (token: string, workspaceId: string, title: string, clientRequestId: string) =>
    request<CodingSession>("/coding/sessions", { token, body: { workspaceId, title, clientRequestId } }),

  session: (token: string, id: string, signal?: AbortSignal) =>
    request<CodingSession>(`/coding/sessions/${enc(id)}`, { token, signal }),

  history: (token: string, id: string, cursor?: string, signal?: AbortSignal) =>
    request<{ items: HistoryItem[]; nextCursor: string }>(`/coding/sessions/${enc(id)}/history${query({ cursor })}`, {
      token,
      signal,
    }),

  snapshot: (token: string, id: string, label: string) =>
    request<SnapshotRecord>(`/coding/sessions/${enc(id)}/snapshots`, { token, body: { label } }),

  submitTurn: (
    token: string,
    sessionId: string,
    req: {
      clientRequestId: string;
      task: string;
      attachmentRefs: string[];
      expectedWorkspaceRevision: number;
      expectedProfileVersion: number;
    },
  ) => request<RunStatus>(`/coding/sessions/${enc(sessionId)}/turns`, { token, body: req }),

  run: (token: string, id: string, signal?: AbortSignal) => request<RunStatus>(`/coding/runs/${enc(id)}`, { token, signal }),

  events: (token: string, id: string, after: number, signal?: AbortSignal) =>
    request<RunEventsPage>(`/coding/runs/${enc(id)}/events${query({ after })}`, { token, signal }),

  cancelRun: (token: string, id: string) => request<RunStatus>(`/coding/runs/${enc(id)}/cancel`, { token, body: {} }),

  changeset: (token: string, id: string, signal?: AbortSignal) =>
    request<Changeset>(`/coding/changesets/${enc(id)}`, { token, signal }),

  applyChangeset: (token: string, id: string, revision: number) =>
    request<Changeset>(`/coding/changesets/${enc(id)}/apply`, { token, body: { revision } }),

  discardChangeset: (token: string, id: string, revision: number) =>
    request<Changeset>(`/coding/changesets/${enc(id)}/discard`, { token, body: { revision } }),

  undoChangeset: (token: string, id: string, revision: number) =>
    request<Changeset>(`/coding/changesets/${enc(id)}/undo`, { token, body: { revision } }),

  /** The workspace as a zip; the filename comes from Content-Disposition. */
  exportWorkspace: async (token: string, id: string): Promise<{ blob: Blob; filename: string }> => {
    let res: Response;
    try {
      res = await fetch(`${API_BASE_URL}/coding/workspaces/${enc(id)}/export`, {
        headers: { Authorization: `Bearer ${token}`, "X-Request-Id": newRequestId() },
        cache: "no-store",
      });
    } catch {
      throw new ApiError(0, NETWORK_ERROR, `Cannot reach the Atlas API at ${API_BASE_URL}.`);
    }
    if (!res.ok) {
      let body: unknown = null;
      try {
        body = await res.json();
      } catch {
        body = null;
      }
      throw errorFromBody(res.status, body, res.headers);
    }
    const disposition = res.headers.get("Content-Disposition") ?? "";
    const match = /filename\*?=(?:UTF-8'')?"?([^";]+)"?/i.exec(disposition);
    return { blob: await res.blob(), filename: match ? decodeURIComponent(match[1]) : "workspace.zip" };
  },
};

/* ------------------------------------------------------------ messaging */

/** Plain-language text for the coding error codes the API can return. */
export function describeCodingError(err: unknown): string {
  if (!(err instanceof ApiError)) return "Something went wrong.";
  switch (err.code) {
    case "CODING_UNAVAILABLE":
      return "Coding is not running on this Atlas server. Check that `main.py serve` started without a coding error.";
    case "CONSENT_REQUIRED":
      return "This workspace has not allowed the selected provider to receive its code. Allow it in the inspector, or switch to the local model.";
    case "CREDENTIAL_REQUIRED":
      return "The selected provider has no API key for your account. Add one in Coding settings.";
    case "MODEL_NOT_INSTALLED":
      return "The local coding model is not downloaded yet. Download it in Coding settings, or choose a hosted provider.";
    case "PROFILE_CHANGED":
      return "The model was switched since this page loaded. The settings have been refreshed; send again to use the new model.";
    case "WORKSPACE_CHANGED":
      return "Files in this workspace changed since you last looked. The workspace has been refreshed; send again.";
    case "PROVIDER_AUTH":
      return `The provider rejected the API key. ${err.message}`;
    case "CODING_BUSY":
      return `A turn is already running in this conversation.${err.retryAfter ? ` Try again in ${err.retryAfter}s.` : ""}`;
    default:
      return err.message;
  }
}

/** The models Atlas sends with Anthropic's server-side refusal fallback turned on. */
export const ANTHROPIC_FALLBACK_MODELS = [
  "claude-fable-5-2",
  "claude-fable-5-1",
  "claude-opus-5-5",
  "claude-opus-5",
  "claude-sonnet-5-5",
];
