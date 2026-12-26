import { vi } from "vitest";

/** A fake of the Java /coding/** API for the frontend tests: routes by method and path, records every call. */
export interface Call {
  method: string;
  path: string;
  url: string;
  body: unknown;
  headers: Record<string, string>;
}

type Handler = (call: Call, match: RegExpMatchArray) => { status?: number; body?: unknown; headers?: Record<string, string> } | unknown;

export function fakeApi(routes: Array<[string, RegExp, Handler]>) {
  const calls: Call[] = [];
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init: RequestInit = {}) => {
    const url = new URL(String(input));
    const method = (init.method ?? "GET").toUpperCase();
    const call: Call = {
      method,
      path: url.pathname,
      url: url.toString(),
      body: init.body ? JSON.parse(String(init.body)) : undefined,
      headers: (init.headers ?? {}) as Record<string, string>,
    };
    calls.push(call);
    if (url.pathname === "/actuator/health") return new Response(JSON.stringify({ status: "UP" }), { status: 200 });
    for (const [m, re, handler] of routes) {
      const match = url.pathname.match(re);
      if (m === method && match) {
        const out = handler(call, match) as { status?: number; body?: unknown; headers?: Record<string, string> };
        const wrapped = out && typeof out === "object" && "status" in out && typeof out.status === "number" && "body" in out;
        const status = wrapped ? out.status! : 200;
        const body = wrapped ? out.body : out;
        return new Response(JSON.stringify(body), {
          status,
          headers: { "Content-Type": "application/json", ...(wrapped ? out.headers : {}) },
        });
      }
    }
    return new Response(JSON.stringify({ status: 404, code: "NOT_ROUTED", message: `${method} ${url.pathname}` }), { status: 404 });
  });
  vi.stubGlobal("fetch", fetchMock);
  return { calls, fetchMock };
}

export const WS = "11111111-2222-4333-8444-555555555555";
export const SESSION = "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee";
export const RUN = "99999999-2222-4333-8444-555555555555";
export const CHANGESET = "cccccccc-2222-4333-8444-555555555555";

export function settings(over: Record<string, unknown> = {}) {
  return {
    active: { provider: "scripted", modelId: "scripted-v1", version: 3, ready: true, label: "Scripted · scripted-v1" },
    providers: [
      { provider: "local", displayName: "Local", credentialState: "not_needed", modelId: "qwen", ready: false, state: "absent", detail: "", lastVerifiedAt: "", lastErrorCode: "", sessionExpiresAt: "" },
      { provider: "anthropic", displayName: "Anthropic", credentialState: "none", modelId: "claude-opus-5-5", ready: false, state: "setup", detail: "", lastVerifiedAt: "", lastErrorCode: "", sessionExpiresAt: "" },
      { provider: "openai", displayName: "OpenAI", credentialState: "none", modelId: "gpt-5", ready: false, state: "setup", detail: "", lastVerifiedAt: "", lastErrorCode: "", sessionExpiresAt: "" },
      { provider: "gemini", displayName: "Gemini", credentialState: "none", modelId: "gemini-2.5-pro", ready: false, state: "setup", detail: "", lastVerifiedAt: "", lastErrorCode: "", sessionExpiresAt: "" },
      { provider: "scripted", displayName: "Scripted", credentialState: "not_needed", modelId: "scripted-v1", ready: true, state: "ready", detail: "Offline test provider", lastVerifiedAt: "", lastErrorCode: "", sessionExpiresAt: "" },
    ],
    secureStorage: true,
    storageDescription: "Encrypted on this computer.",
    userId: "u1",
    hostedEnabled: true,
    ...over,
  };
}

export function workspace(over: Record<string, unknown> = {}) {
  return {
    workspaceId: WS, kind: "standalone", state: "materialized", displayName: "Scratch", location: "Atlas storage", rootId: "",
    relativePath: "", revision: 2, gitBranch: "", gitHead: "", gitDetached: false, hasGit: false, createdAt: "", lastOpenedAt: "",
    consents: [], pendingProposals: 0, warnings: [], sessionCount: 1, ...over,
  };
}

export function codingSession(over: Record<string, unknown> = {}) {
  return {
    sessionId: SESSION, workspaceId: WS, title: "Fix calc", status: "open", createdAt: "", updatedAt: "", activeRunId: "",
    pendingChangesetId: "", currentWork: "", ...over,
  };
}

export function run(status: string, over: Record<string, unknown> = {}) {
  return {
    runId: RUN, sessionId: SESSION, status, provider: "scripted", modelId: "scripted-v1", profileVersion: 3, correlationId: "",
    historyId: "h1", changesetId: "", errorCode: "", message: "", createdAt: "", finishedAt: "", cancelRequested: false,
    lastSequence: 0, deduplicated: false, ...over,
  };
}

export function changeset(state = "pending", over: Record<string, unknown> = {}) {
  return {
    changesetId: CHANGESET, sessionId: SESSION, workspaceId: WS, revision: 1, state, summary: "Fix add", warnings: [], createdAt: "",
    updatedAt: "", executed: false, canUndo: state === "applied", conflicts: [],
    files: [{ path: "src/calc.py", operation: "modify", newPath: "", additions: 1, deletions: 1,
      diff: "--- a/src/calc.py\n+++ b/src/calc.py\n@@ -1 +1 @@\n-return a - b\n+return a + b", beforeSha256: "x", afterSha256: "y",
      state: state === "applied" ? "applied" : "pending", warnings: [] }],
    ...over,
  };
}
