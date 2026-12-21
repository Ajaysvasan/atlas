import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ApiError } from "../src/lib/api";
import { codingApi, describeCodingError, newClientRequestId } from "../src/lib/coding";
import { codingStore, pollDelay } from "../src/lib/codingStore";
import { fakeApi, run, RUN, SESSION, settings } from "./codingFake";

const KEY = "sk-ant-test-0123456789abcdefghij";

beforeEach(() => {
  sessionStorage.clear();
  localStorage.clear();
  codingStore.reset();
});

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

describe("coding API client", () => {
  it("sends a key only in the PUT body, never in the URL or browser storage", async () => {
    const { calls } = fakeApi([["PUT", /^\/coding\/providers\/anthropic\/credential$/, () => ({ provider: "anthropic", credentialState: "saved", sessionExpiresAt: "", runsStopped: 0 })]]);
    const res = await codingApi.putCredential("tok", "anthropic", KEY, false, "claude-opus-5-5");
    expect(res.credentialState).toBe("saved");
    expect(calls[0].method).toBe("PUT");
    expect(calls[0].url).not.toContain(KEY);
    expect(calls[0].body).toEqual({ apiKey: KEY, sessionOnly: false, modelId: "claude-opus-5-5" });
    expect(calls[0].headers.Authorization).toBe("Bearer tok");
    expect(JSON.stringify({ ...sessionStorage })).not.toContain(KEY);
    expect(JSON.stringify({ ...localStorage })).not.toContain(KEY);
  });

  it("never sends a user id: identity comes from the token", async () => {
    const { calls } = fakeApi([["POST", /^\/coding\/sessions\/[^/]+\/turns$/, () => run("QUEUED")]]);
    await codingApi.submitTurn("tok", SESSION, { clientRequestId: "turn-12345678", task: "x", attachmentRefs: [], expectedWorkspaceRevision: 1, expectedProfileVersion: 3 });
    const body = calls[0].body as Record<string, unknown>;
    expect(Object.keys(body).sort()).toEqual(["attachmentRefs", "clientRequestId", "expectedProfileVersion", "expectedWorkspaceRevision", "task"]);
    expect(calls[0].url).not.toMatch(/user/i);
  });

  it("uses DELETE to remove a key", async () => {
    const { calls } = fakeApi([["DELETE", /^\/coding\/providers\/openai\/credential$/, () => ({ provider: "openai", credentialState: "none", sessionExpiresAt: "", runsStopped: 1 })]]);
    expect((await codingApi.deleteCredential("tok", "openai")).runsStopped).toBe(1);
    expect(calls[0].method).toBe("DELETE");
  });

  it("encodes query parameters", async () => {
    const { calls } = fakeApi([["GET", /\/file$/, () => ({ path: "a b/c.py", content: "", sha256: "", sizeBytes: 0, truncated: false, binary: false, pending: false, language: "" })]]);
    await codingApi.file("tok", "w1", "a b/c.py", { sessionId: SESSION });
    expect(calls[0].url).toContain("path=a+b%2Fc.py");
    expect(calls[0].url).toContain(`sessionId=${SESSION}`);
  });

  it("client request ids satisfy the server's pattern", () => {
    for (let i = 0; i < 20; i++) expect(newClientRequestId("turn")).toMatch(/^[A-Za-z0-9._:-]{8,80}$/);
  });

  it("explains coding error codes", () => {
    expect(describeCodingError(new ApiError(428, "CONSENT_REQUIRED", "x"))).toMatch(/allowed/);
    expect(describeCodingError(new ApiError(424, "PROVIDER_AUTH", "The provider rejected the key."))).toMatch(/rejected/);
    expect(describeCodingError(new ApiError(503, "CODING_UNAVAILABLE", "x"))).toMatch(/not running/);
  });

  it("a rejected provider key does not sign the user out", async () => {
    const onUnauthorized = vi.fn();
    const { onUnauthorized: register } = await import("../src/lib/api");
    register(onUnauthorized);
    fakeApi([["POST", /\/test$/, () => ({ status: 424, body: { status: 424, code: "PROVIDER_AUTH", message: "Rejected." } })]]);
    await expect(codingApi.testConnection("tok", "anthropic")).rejects.toMatchObject({ status: 424, code: "PROVIDER_AUTH" });
    expect(onUnauthorized).not.toHaveBeenCalled();
    register(null);
  });
});

describe("coding store", () => {
  it("backs off while polling, up to 2.5 s", () => {
    expect(pollDelay(0)).toBe(600);
    expect(pollDelay(100)).toBe(2500);
  });

  it("follows a run's events to the end, then reloads the conversation", async () => {
    vi.useFakeTimers();
    let page = 0;
    const { calls } = fakeApi([
      ["GET", /^\/coding\/runs\/[^/]+\/events$/, () => {
        page += 1;
        return page === 1
          ? { events: [{ sequence: 1, runId: RUN, type: "activity", createdAt: "", text: "Reading src/calc.py", status: "GENERATING", paths: ["src/calc.py"], terminal: false }], run: run("GENERATING"), terminal: false, cursorExpired: false }
          : { events: [{ sequence: 2, runId: RUN, type: "final", createdAt: "", text: "Answered", status: "COMPLETED", paths: [], terminal: true }], run: run("COMPLETED"), terminal: true, cursorExpired: false };
      }],
      ["GET", /^\/coding\/sessions\/[^/]+$/, () => ({ sessionId: SESSION, workspaceId: "w", title: "t", status: "open", createdAt: "", updatedAt: "", activeRunId: "", pendingChangesetId: "", currentWork: "" })],
      ["GET", /^\/coding\/sessions\/[^/]+\/history$/, () => ({ items: [], nextCursor: "" })],
    ]);
    codingStore.bind("u1");
    codingStore.track("tok", run("QUEUED"), "Fix it");
    await vi.advanceTimersByTimeAsync(400);
    expect(codingStore.getState().runs[SESSION].events).toHaveLength(1);
    await vi.advanceTimersByTimeAsync(1000);
    expect(codingStore.getState().runs[SESSION]).toBeUndefined();
    const eventCalls = calls.filter((c) => c.path.endsWith("/events"));
    expect(eventCalls[1].url).toContain("after=1");
    expect(calls.some((c) => c.path.endsWith("/history"))).toBe(true);
  });

  it("reuses the client request id when retrying a failed submission", async () => {
    let attempt = 0;
    const { calls } = fakeApi([["POST", /\/turns$/, () => {
      attempt += 1;
      return attempt === 1 ? { status: 503, body: { status: 503, code: "BACKEND_UNAVAILABLE", message: "down" } } : run("QUEUED");
    }]]);
    codingStore.bind("u1");
    expect(await codingStore.submit("tok", SESSION, "Fix", ["src/a.py"], 1, 3)).toBe(false);
    const failure = codingStore.getState().submitFailure!;
    expect(failure.code).toBe("BACKEND_UNAVAILABLE");
    expect(await codingStore.submit("tok", SESSION, "Fix", [], 1, 3, failure)).toBe(true);
    const bodies = calls.filter((c) => c.path.endsWith("/turns")).map((c) => c.body as { clientRequestId: string; attachmentRefs: string[] });
    expect(bodies[0].clientRequestId).toBe(bodies[1].clientRequestId);
    expect(bodies[1].attachmentRefs).toEqual(["src/a.py"]);
    codingStore.reset();
  });

  it("refreshes settings when the profile changed under a submission", async () => {
    const { calls } = fakeApi([
      ["POST", /\/turns$/, () => ({ status: 409, body: { status: 409, code: "PROFILE_CHANGED", message: "changed" } })],
      ["GET", /^\/coding\/settings$/, () => settings()],
    ]);
    codingStore.bind("u1");
    await codingStore.submit("tok", SESSION, "Fix", [], 1, 2);
    await vi.waitFor(() => expect(calls.some((c) => c.path === "/coding/settings")).toBe(true));
  });

  it("starts from nothing for a different user", () => {
    codingStore.bind("u1");
    codingStore.setSettings(settings() as never);
    codingStore.bind("u2");
    expect(codingStore.getState().settings.data).toBeNull();
  });
});
