import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { createMemoryRouter, RouterProvider } from "react-router";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AuthProvider } from "../src/lib/auth";
import { codingStore } from "../src/lib/codingStore";
import { routes } from "../src/router";
import { changeset, CHANGESET, codingSession, fakeApi, run, RUN, SESSION, settings, workspace, WS } from "./codingFake";

const KEY = "sk-ant-test-0123456789abcdefghij";

beforeEach(() => {
  sessionStorage.clear();
  sessionStorage.setItem("atlas.session", JSON.stringify({ accessToken: "t", userId: "u1", email: "a@b.c", expiresAt: Date.now() + 3_600_000 }));
  codingStore.reset();
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  codingStore.reset();
});

function renderAt(path: string) {
  const router = createMemoryRouter(routes, { initialEntries: [path] });
  render(<AuthProvider><RouterProvider router={router} /></AuthProvider>);
  return router;
}

describe("Coding page", () => {
  it("shows setup when no model is chosen, and saves a key without keeping it", async () => {
    const { calls } = fakeApi([
      ["GET", /^\/coding\/settings$/, () => settings({ active: { provider: "", modelId: "", version: 0, ready: false, label: "" } })],
      ["GET", /^\/coding\/workspaces$/, () => ({ workspaces: [], nextCursor: "" })],
      ["GET", /^\/coding\/local\/recommendation$/, () => ({ modelKey: "qwen", displayName: "Qwen2.5 Coder 3B", repository: "r", revision: "f74adce6aa16", filename: "f.gguf", sizeBytes: 2_104_932_800, sha256: "724f", license: "qwen-research", licenseUrl: "https://example.invalid", contextTokens: 16384, maxOutputTokens: 2048, placement: "CPU", destination: "Atlas models folder", state: "absent", fits: true, hardware: [{ name: "RAM", value: "15 GiB", measured: true }], reasons: ["Fits in RAM"], warnings: [], freeDiskBytes: 1e11, activeDownloadId: "" })],
      ["PUT", /^\/coding\/providers\/anthropic\/credential$/, () => ({ provider: "anthropic", credentialState: "saved", sessionExpiresAt: "", runsStopped: 0 })],
    ]);
    renderAt("/coding");
    expect(await screen.findByRole("heading", { name: "Coding model" })).toBeInTheDocument();
    expect(await screen.findByText("Qwen2.5 Coder 3B")).toBeInTheDocument();
    // The download needs explicit consent.
    expect(screen.getByRole("button", { name: "Download model" })).toBeDisabled();

    fireEvent.click(screen.getByRole("tab", { name: "API key" }));
    const input = await screen.findByLabelText("API key");
    expect(input).toHaveAttribute("type", "password");
    fireEvent.change(input, { target: { value: KEY } });
    fireEvent.click(screen.getByRole("button", { name: "Save key" }));
    await waitFor(() => expect(calls.some((c) => c.method === "PUT")).toBe(true));
    expect((input as HTMLInputElement).value).toBe("");
    expect(JSON.stringify({ ...sessionStorage })).not.toContain(KEY);
    expect(JSON.stringify({ ...localStorage })).not.toContain(KEY);
  });

  it("needs workspace consent before a hosted provider gets code", async () => {
    const { calls } = fakeApi([
      ["GET", /^\/coding\/settings$/, () => settings({ active: { provider: "anthropic", modelId: "claude-opus-5-5", version: 4, ready: true, label: "Anthropic · claude-opus-5-5" } })],
      ["GET", /^\/coding\/workspaces$/, () => ({ workspaces: [workspace()], nextCursor: "" })],
      ["GET", /^\/coding\/sessions$/, () => ({ sessions: [], nextCursor: "" })],
      ["GET", /\/tree$/, () => ({ path: "", entries: [], nextCursor: "" })],
      ["PUT", /\/consents\/anthropic$/, (c) => workspace({ consents: (c.body as { granted: boolean }).granted ? ["anthropic"] : [] })],
    ]);
    renderAt(`/coding?workspace=${WS}`);
    const box = await screen.findByPlaceholderText(/Ask about this code/);
    fireEvent.change(box, { target: { value: "Explain calc" } });
    const send = screen.getByRole("button", { name: "Send" });
    expect(send).toBeDisabled();
    const consent = screen.getAllByRole("checkbox", { name: /Allow anthropic/i })[0];
    fireEvent.click(consent);
    await waitFor(() => expect(screen.getByRole("button", { name: "Send" })).toBeEnabled());
    expect(calls.find((c) => c.method === "PUT")?.body).toEqual({ granted: true });
  });

  it("runs a turn, shows its progress, and applies the reviewed proposal", async () => {
    let eventsPage = 0;
    let applied = false;
    const { calls } = fakeApi([
      ["GET", /^\/coding\/settings$/, () => settings()],
      ["GET", /^\/coding\/workspaces$/, () => ({ workspaces: [workspace()], nextCursor: "" })],
      ["GET", /^\/coding\/workspaces\/[^/]+$/, () => workspace({ revision: 3 })],
      ["GET", /^\/coding\/sessions$/, () => ({ sessions: [codingSession()], nextCursor: "" })],
      ["GET", /^\/coding\/sessions\/[^/]+$/, () => codingSession({ pendingChangesetId: eventsPage >= 2 && !applied ? CHANGESET : "" })],
      ["GET", /^\/coding\/sessions\/[^/]+\/history$/, () => ({
        items: eventsPage >= 2 ? [{ historyId: "h1", request: "Fix add", response: "Proposed a fix.", segments: [{ kind: "prose", text: "Proposed a fix.", artifactId: "", language: "", code: "" }], status: applied ? "applied" : "proposed", createdAt: "", completedAt: "", provider: "scripted", modelId: "scripted-v1", runId: RUN, changesetId: CHANGESET, errorCode: "", files: ["src/calc.py"] }] : [],
        nextCursor: "",
      })],
      ["GET", /\/tree$/, () => ({ path: "", entries: [{ name: "src", path: "src", isDir: true, sizeBytes: 0, excluded: false }, { name: ".env", path: ".env", isDir: false, sizeBytes: 3, excluded: true }], nextCursor: "" })],
      ["POST", /\/turns$/, () => ({ status: 202, body: run("QUEUED") })],
      ["GET", /\/events$/, () => {
        eventsPage += 1;
        return eventsPage === 1
          ? { events: [{ sequence: 1, runId: RUN, type: "activity", createdAt: "", text: "Read src/calc.py", status: "GENERATING", paths: [], terminal: false }], run: run("GENERATING"), terminal: false, cursorExpired: false }
          : { events: [{ sequence: 2, runId: RUN, type: "proposal", createdAt: "", text: "Proposal ready for review (not applied, not executed)", status: "PROPOSED", paths: ["src/calc.py"], terminal: true }], run: run("PROPOSED", { changesetId: CHANGESET }), terminal: true, cursorExpired: false };
      }],
      ["GET", /^\/coding\/changesets\/[^/]+$/, () => changeset(applied ? "applied" : "pending")],
      ["POST", /\/apply$/, () => { applied = true; return changeset("applied"); }],
    ]);
    const router = renderAt(`/coding/${SESSION}`);
    expect(await screen.findByRole("heading", { name: "Fix calc" })).toBeInTheDocument();
    // Excluded files are listed but cannot be opened.
    expect(await screen.findByRole("button", { name: /\.env \(excluded\)/ })).toBeDisabled();

    fireEvent.change(screen.getByPlaceholderText(/Ask about this code/), { target: { value: "Fix add" } });
    fireEvent.click(screen.getByRole("button", { name: "Send" }));
    expect(await screen.findByText("Read src/calc.py", {}, { timeout: 3000 })).toBeInTheDocument();

    const review = await screen.findByRole("region", { name: "Proposed changes" }, { timeout: 4000 });
    expect(within(review).getByText("Not executed")).toBeInTheDocument();
    expect(within(review).getByText("+return a + b")).toBeInTheDocument();
    fireEvent.click(within(review).getByRole("button", { name: "Apply" }));
    expect(await within(review).findByRole("button", { name: "Undo apply" })).toBeInTheDocument();

    const submit = calls.find((c) => c.path.endsWith("/turns"))!;
    expect(submit.body).toMatchObject({ task: "Fix add", expectedWorkspaceRevision: 2, expectedProfileVersion: 3 });
    expect(calls.find((c) => c.path.endsWith("/apply"))!.body).toEqual({ revision: 1 });
    expect(router.state.location.pathname).toBe(`/coding/${SESSION}`);
  });

  it("shows another user's or an unknown conversation as not found", async () => {
    fakeApi([
      ["GET", /^\/coding\/settings$/, () => settings()],
      ["GET", /^\/coding\/workspaces$/, () => ({ workspaces: [], nextCursor: "" })],
      ["GET", /^\/coding\/sessions\/[^/]+$/, () => ({ status: 404, body: { status: 404, code: "CODING_NOT_FOUND", message: "No such coding conversation." } })],
      ["GET", /^\/coding\/sessions\/[^/]+\/history$/, () => ({ status: 404, body: { status: 404, code: "CODING_NOT_FOUND", message: "No such coding conversation." } })],
    ]);
    renderAt(`/coding/${SESSION}`);
    expect(await screen.findByText(/does not exist, or belongs to another account/)).toBeInTheDocument();
  });

  it("explains how to grant a projects folder when none exists", async () => {
    fakeApi([
      ["GET", /^\/coding\/settings$/, () => settings()],
      ["GET", /^\/coding\/workspaces$/, () => ({ workspaces: [], nextCursor: "" })],
      ["GET", /^\/coding\/roots$/, () => ({ roots: [], grantCommand: "uv run --no-sync python scripts/coding_grant_root.py --user u1 /path/to/your/projects" })],
    ]);
    renderAt("/coding");
    fireEvent.click(await screen.findByRole("button", { name: "New workspace" }));
    fireEvent.click(await screen.findByRole("radio", { name: /Existing project/ }));
    expect(await screen.findByText(/coding_grant_root\.py --user u1/)).toBeInTheDocument();
  });

  it("is in the app navigation and needs a sign-in", async () => {
    sessionStorage.clear();
    fakeApi([]);
    const router = renderAt("/coding/abc");
    await screen.findByRole("heading", { name: "Welcome back." });
    expect(router.state.location.search).toBe("?next=%2Fcoding%2Fabc");
  });
});
