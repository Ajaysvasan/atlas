import { useSyncExternalStore } from "react";
import { ApiError } from "./api";
import {
  codingApi,
  describeCodingError,
  newClientRequestId,
  TERMINAL_RUN_STATES,
  type Changeset,
  type CodingSession,
  type CodingSettings,
  type HistoryItem,
  type RunEvent,
  type RunStatus,
  type Workspace,
} from "./coding";

/**
 * The Coding section's state, separate from the thinking conversations' store. The server is the record of
 * everything here; nothing is persisted in the browser (no keys, no code, no file contents).
 */

export interface Loadable<T> {
  status: "idle" | "loading" | "ready" | "error";
  data: T;
  error?: string;
  code?: string;
}

export interface Thread {
  status: "loading" | "ready" | "missing" | "error";
  session?: CodingSession;
  items: HistoryItem[];
  nextCursor: string;
  error?: string;
}

export interface LiveRun {
  run: RunStatus;
  events: RunEvent[];
  after: number;
  /** A polling failure; polling stops until resumed. */
  error?: string;
  /** The task as typed, shown until the history row arrives. */
  task: string;
}

export interface SubmitFailure {
  sessionId: string;
  task: string;
  attachments: string[];
  clientRequestId: string;
  code: string;
  message: string;
}

interface State {
  userId: string | null;
  settings: Loadable<CodingSettings | null>;
  workspaces: Loadable<Workspace[]>;
  sessions: Record<string, Loadable<CodingSession[]>>;
  threads: Record<string, Thread>;
  runs: Record<string, LiveRun>;
  changesets: Record<string, Loadable<Changeset | null>>;
  submitting: string | null;
  submitFailure: SubmitFailure | null;
}

const EMPTY: State = {
  userId: null,
  settings: { status: "idle", data: null },
  workspaces: { status: "idle", data: [] },
  sessions: {},
  threads: {},
  runs: {},
  changesets: {},
  submitting: null,
  submitFailure: null,
};

let state: State = EMPTY;
const listeners = new Set<() => void>();
const timers = new Map<string, number>();

function emit(next: Partial<State>) {
  state = { ...state, ...next };
  listeners.forEach((l) => l());
}

function failure(err: unknown) {
  return { error: describeCodingError(err), code: err instanceof ApiError ? err.code : undefined };
}

/** Poll delay: quick at first, slower for long turns. */
export function pollDelay(attempt: number): number {
  return Math.min(2500, 600 + attempt * 150);
}

function stopPolling(sessionId: string) {
  const id = timers.get(sessionId);
  if (id !== undefined) window.clearTimeout(id);
  timers.delete(sessionId);
}

export const codingStore = {
  subscribe(listener: () => void) {
    listeners.add(listener);
    return () => listeners.delete(listener);
  },
  getState: () => state,

  /** Called with the signed-in user; a different user starts from nothing. */
  bind(userId: string) {
    if (state.userId === userId) return;
    timers.forEach((id) => window.clearTimeout(id));
    timers.clear();
    state = { ...EMPTY, userId };
    listeners.forEach((l) => l());
  },

  reset() {
    timers.forEach((id) => window.clearTimeout(id));
    timers.clear();
    state = EMPTY;
    listeners.forEach((l) => l());
  },

  async loadSettings(token: string) {
    emit({ settings: { ...state.settings, status: "loading" } });
    try {
      const data = await codingApi.settings(token);
      emit({ settings: { status: "ready", data } });
      return data;
    } catch (err) {
      emit({ settings: { status: "error", data: state.settings.data, ...failure(err) } });
      return null;
    }
  },

  setSettings(data: CodingSettings) {
    emit({ settings: { status: "ready", data } });
  },

  async loadWorkspaces(token: string) {
    emit({ workspaces: { ...state.workspaces, status: "loading" } });
    try {
      const all: Workspace[] = [];
      let cursor: string | undefined;
      for (let page = 0; page < 10; page++) {
        const res = await codingApi.workspaces(token, cursor);
        all.push(...res.workspaces);
        if (!res.nextCursor) break;
        cursor = res.nextCursor;
      }
      emit({ workspaces: { status: "ready", data: all } });
    } catch (err) {
      emit({ workspaces: { status: "error", data: state.workspaces.data, ...failure(err) } });
    }
  },

  putWorkspace(workspace: Workspace) {
    const others = state.workspaces.data.filter((w) => w.workspaceId !== workspace.workspaceId);
    const data = workspace.state === "closed" ? others : [workspace, ...others];
    emit({ workspaces: { ...state.workspaces, status: "ready", data } });
  },

  async loadSessions(token: string, workspaceId: string) {
    emit({ sessions: { ...state.sessions, [workspaceId]: { status: "loading", data: state.sessions[workspaceId]?.data ?? [] } } });
    try {
      const res = await codingApi.sessions(token, workspaceId);
      emit({ sessions: { ...state.sessions, [workspaceId]: { status: "ready", data: res.sessions } } });
    } catch (err) {
      emit({
        sessions: { ...state.sessions, [workspaceId]: { status: "error", data: state.sessions[workspaceId]?.data ?? [], ...failure(err) } },
      });
    }
  },

  putSession(session: CodingSession) {
    const current = state.sessions[session.workspaceId]?.data ?? [];
    const data = [session, ...current.filter((s) => s.sessionId !== session.sessionId)];
    const thread = state.threads[session.sessionId];
    emit({
      sessions: { ...state.sessions, [session.workspaceId]: { status: "ready", data } },
      threads: thread ? { ...state.threads, [session.sessionId]: { ...thread, session } } : state.threads,
    });
  },

  async loadThread(token: string, sessionId: string) {
    const previous = state.threads[sessionId];
    emit({ threads: { ...state.threads, [sessionId]: { status: "loading", items: previous?.items ?? [], nextCursor: "", session: previous?.session } } });
    try {
      const [session, history] = await Promise.all([codingApi.session(token, sessionId), codingApi.history(token, sessionId)]);
      emit({ threads: { ...state.threads, [sessionId]: { status: "ready", session, items: history.items, nextCursor: history.nextCursor } } });
      codingStore.putSession(session);
      if (session.activeRunId && !state.runs[sessionId]) {
        const run = await codingApi.run(token, session.activeRunId);
        codingStore.track(token, run, "");
      }
      if (session.pendingChangesetId) void codingStore.loadChangeset(token, session.pendingChangesetId);
      return session;
    } catch (err) {
      const missing = err instanceof ApiError && err.status === 404;
      emit({
        threads: {
          ...state.threads,
          [sessionId]: { status: missing ? "missing" : "error", items: previous?.items ?? [], nextCursor: "", ...failure(err) },
        },
      });
      return null;
    }
  },

  async loadOlder(token: string, sessionId: string) {
    const thread = state.threads[sessionId];
    if (!thread?.nextCursor) return;
    const page = await codingApi.history(token, sessionId, thread.nextCursor);
    emit({ threads: { ...state.threads, [sessionId]: { ...thread, items: [...page.items, ...thread.items], nextCursor: page.nextCursor } } });
  },

  /**
   * Starts a turn. The client request id is reused when the same submission is retried, so a retry after a
   * lost response never starts a second run.
   */
  async submit(
    token: string,
    sessionId: string,
    task: string,
    attachments: string[],
    workspaceRevision: number,
    profileVersion: number,
    retryOf?: SubmitFailure,
  ): Promise<boolean> {
    const clientRequestId = retryOf?.clientRequestId ?? newClientRequestId("turn");
    // A retry repeats the original submission exactly, or the server treats it as a different one.
    if (retryOf) attachments = retryOf.attachments;
    emit({ submitting: sessionId, submitFailure: null });
    try {
      const run = await codingApi.submitTurn(token, sessionId, {
        clientRequestId,
        task,
        attachmentRefs: attachments,
        expectedWorkspaceRevision: workspaceRevision,
        expectedProfileVersion: profileVersion,
      });
      emit({ submitting: null });
      codingStore.track(token, run, task);
      return true;
    } catch (err) {
      const code = err instanceof ApiError ? err.code : "ERROR";
      emit({ submitting: null, submitFailure: { sessionId, task, attachments, clientRequestId, code, message: describeCodingError(err) } });
      if (code === "PROFILE_CHANGED") void codingStore.loadSettings(token);
      return false;
    }
  },

  dismissFailure() {
    emit({ submitFailure: null });
  },

  /** Follows a run's events until it ends. */
  track(token: string, run: RunStatus, task: string) {
    const sessionId = run.sessionId;
    stopPolling(sessionId);
    const existing = state.runs[sessionId];
    const live: LiveRun =
      existing && existing.run.runId === run.runId ? { ...existing, run, error: undefined } : { run, events: [], after: 0, task };
    emit({ runs: { ...state.runs, [sessionId]: live } });
    let attempt = 0;
    let failures = 0;

    const tick = async () => {
      const current = state.runs[sessionId];
      if (!current || current.run.runId !== run.runId) return;
      try {
        const page = await codingApi.events(token, run.runId, current.after);
        failures = 0;
        const latest = state.runs[sessionId];
        if (!latest || latest.run.runId !== run.runId) return;
        const events = page.cursorExpired ? page.events : [...latest.events, ...page.events].slice(-400);
        const after = page.events.length ? page.events[page.events.length - 1].sequence : latest.after;
        emit({ runs: { ...state.runs, [sessionId]: { ...latest, run: page.run, events, after } } });
        if (page.terminal || TERMINAL_RUN_STATES.includes(page.run.status)) {
          timers.delete(sessionId);
          await codingStore.finish(token, sessionId, page.run);
          return;
        }
      } catch (err) {
        failures += 1;
        if (failures >= 5 || (err instanceof ApiError && err.status === 404)) {
          const latest = state.runs[sessionId];
          if (latest) emit({ runs: { ...state.runs, [sessionId]: { ...latest, error: describeCodingError(err) } } });
          timers.delete(sessionId);
          return;
        }
      }
      attempt += 1;
      timers.set(sessionId, window.setTimeout(() => void tick(), pollDelay(attempt)));
    };
    timers.set(sessionId, window.setTimeout(() => void tick(), 300));
  },

  resume(token: string, sessionId: string) {
    const live = state.runs[sessionId];
    if (live) codingStore.track(token, live.run, live.task);
  },

  async finish(token: string, sessionId: string, run: RunStatus) {
    await codingStore.loadThread(token, sessionId);
    if (run.changesetId) await codingStore.loadChangeset(token, run.changesetId);
    const runs = { ...state.runs };
    delete runs[sessionId];
    emit({ runs });
  },

  async cancel(token: string, sessionId: string) {
    const live = state.runs[sessionId];
    if (!live) return;
    try {
      const run = await codingApi.cancelRun(token, live.run.runId);
      emit({ runs: { ...state.runs, [sessionId]: { ...live, run } } });
    } catch (err) {
      emit({ runs: { ...state.runs, [sessionId]: { ...live, error: describeCodingError(err) } } });
    }
  },

  async loadChangeset(token: string, changesetId: string) {
    emit({ changesets: { ...state.changesets, [changesetId]: { status: "loading", data: state.changesets[changesetId]?.data ?? null } } });
    try {
      const data = await codingApi.changeset(token, changesetId);
      emit({ changesets: { ...state.changesets, [changesetId]: { status: "ready", data } } });
      return data;
    } catch (err) {
      emit({ changesets: { ...state.changesets, [changesetId]: { status: "error", data: null, ...failure(err) } } });
      return null;
    }
  },

  async changesetAction(token: string, changeset: Changeset, action: "apply" | "discard" | "undo") {
    const call = { apply: codingApi.applyChangeset, discard: codingApi.discardChangeset, undo: codingApi.undoChangeset }[action];
    emit({ changesets: { ...state.changesets, [changeset.changesetId]: { status: "loading", data: changeset } } });
    try {
      const data = await call(token, changeset.changesetId, changeset.revision);
      emit({ changesets: { ...state.changesets, [changeset.changesetId]: { status: "ready", data } } });
      return data;
    } catch (err) {
      // A stale or conflicting review reloads the server's current version.
      const fresh = await codingApi.changeset(token, changeset.changesetId).catch(() => changeset);
      emit({ changesets: { ...state.changesets, [changeset.changesetId]: { status: "error", data: fresh, ...failure(err) } } });
      return null;
    }
  },
};

export function useCoding(): State {
  return useSyncExternalStore(codingStore.subscribe, codingStore.getState, codingStore.getState);
}
