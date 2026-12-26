import { useEffect, useRef, useState, type KeyboardEvent, type SubmitEvent } from "react";
import { Link, useNavigate, useParams, useSearchParams } from "react-router";
import { Answer } from "../components/Answer";
import { CodingSetup, ModelSwitcher, Notice, ProfileLine } from "../components/coding/CodingSetup";
import { ConsentControl, Inspector } from "../components/coding/Inspector";
import { useSession } from "../lib/auth";
import {
  codingApi,
  describeCodingError,
  HOSTED_PROVIDERS,
  newClientRequestId,
  type CodingSettings,
  type HistoryItem,
  type Provider,
  type Root,
  type RootEntry,
  type Workspace,
} from "../lib/coding";
import { codingStore, useCoding, type LiveRun } from "../lib/codingStore";

export const TASK_MAX_CHARS = 20_000;
const MAX_PINNED = 8;

/** /coding and /coding/:conversationId — a coding conversation is one session in one workspace. */
export function Coding() {
  const { conversationId } = useParams();
  const [search, setSearch] = useSearchParams();
  const session = useSession();
  const navigate = useNavigate();
  const state = useCoding();
  const [showSettings, setShowSettings] = useState(false);
  const [showNew, setShowNew] = useState(false);
  const [pinned, setPinned] = useState<string[]>([]);
  const [showInspector, setShowInspector] = useState(false);

  useEffect(() => codingStore.bind(session.userId), [session.userId]);

  useEffect(() => {
    if (state.settings.status === "idle") void codingStore.loadSettings(session.accessToken);
    if (state.workspaces.status === "idle") void codingStore.loadWorkspaces(session.accessToken);
  }, [state.settings.status, state.workspaces.status, session.accessToken]);

  useEffect(() => {
    if (conversationId && !codingStore.getState().threads[conversationId]) void codingStore.loadThread(session.accessToken, conversationId);
    setPinned([]);
  }, [conversationId, session.accessToken]);

  const thread = conversationId ? state.threads[conversationId] : undefined;
  const workspaceId = thread?.session?.workspaceId ?? search.get("workspace") ?? undefined;
  const workspace = state.workspaces.data.find((w) => w.workspaceId === workspaceId);

  useEffect(() => {
    if (workspaceId && !state.sessions[workspaceId]) void codingStore.loadSessions(session.accessToken, workspaceId);
  }, [workspaceId, state.sessions, session.accessToken]);

  // A workspace the list does not hold (an older page, or opened from a link) is fetched on its own.
  useEffect(() => {
    if (workspaceId && state.workspaces.status === "ready" && !workspace) {
      codingApi.workspace(session.accessToken, workspaceId).then(codingStore.putWorkspace).catch(() => undefined);
    }
  }, [workspaceId, workspace, state.workspaces.status, session.accessToken]);

  const settings = state.settings.data;

  if (state.settings.status === "error" && !settings) {
    return (
      <div className="mx-auto max-w-2xl px-gutter py-16">
        <h1 className="display text-4xl">Coding</h1>
        <div className="mt-6">
          <Notice tone="danger">{state.settings.error}</Notice>
        </div>
        <button type="button" className="btn mt-6" onClick={() => void codingStore.loadSettings(session.accessToken)}>
          Retry
        </button>
      </div>
    );
  }
  if (!settings) return <p className="label px-gutter py-10">Loading coding settings</p>;

  const needsSetup = !settings.active.provider || showSettings;
  const live = conversationId ? state.runs[conversationId] : undefined;
  const changesetId = live?.run.changesetId || thread?.session?.pendingChangesetId || latestChangeset(thread?.items ?? []);

  return (
    <div className="grid h-[calc(100svh-3.5rem)] grid-cols-1 lg:grid-cols-[17rem_minmax(0,1fr)] xl:grid-cols-[17rem_minmax(0,1fr)_26rem]">
      <WorkspaceRail
        activeWorkspace={workspaceId}
        activeSession={conversationId}
        onNew={() => setShowNew(true)}
        className="hidden border-r border-rule lg:flex"
      />

      <section className="flex min-h-0 flex-col" aria-label="Coding conversation">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-rule px-gutter py-3">
          <div className="min-w-0">
            <p className="label">
              <span className="text-accent-ink">Coding</span>
              <span className="mx-2 text-ink-faint">/</span>
              {workspace ? workspace.displayName : "No workspace"}
            </p>
            <h1 className="truncate text-lg font-bold">
              {thread?.session?.title || (conversationId ? (thread?.status === "missing" ? "Unknown conversation" : "Loading") : "New conversation")}
            </h1>
          </div>
          <div className="flex items-center gap-4">
            {workspace && (
              <button type="button" className="label link xl:hidden" onClick={() => setShowInspector(true)}>
                Inspector{changesetId ? " •" : ""}
              </button>
            )}
            <MobileWorkspacePicker activeWorkspace={workspaceId} onNew={() => setShowNew(true)} />
            <ModelSwitcher settings={settings} onOpenSettings={() => setShowSettings(true)} />
          </div>
        </div>

        <div className="scrollbar-thin min-h-0 flex-1 overflow-y-auto">
          {needsSetup ? (
            <CodingSetup settings={settings} onClose={settings.active.provider ? () => setShowSettings(false) : undefined} />
          ) : thread?.status === "missing" ? (
            <div className="px-gutter py-10">
              <p>This coding conversation does not exist, or belongs to another account.</p>
              <Link to="/coding" className="label link mt-4 inline-block">
                Start a new one
              </Link>
            </div>
          ) : !workspace ? (
            <EmptyState onNew={() => setShowNew(true)} settings={settings} />
          ) : (
            <ThreadView items={thread?.items ?? []} live={live} status={thread?.status} error={thread?.error} currentWork={thread?.session?.currentWork} />
          )}
        </div>

        {!needsSetup && workspace && (
          <Composer
            settings={settings}
            workspace={workspace}
            sessionId={conversationId}
            live={live}
            pinned={pinned}
            onUnpin={(p) => setPinned(pinned.filter((x) => x !== p))}
            onCreated={(id) => {
              navigate(`/coding/${encodeURIComponent(id)}`, { replace: !conversationId });
              if (search.get("workspace")) setSearch({}, { replace: true });
            }}
          />
        )}
      </section>

      {workspace && (
        <div
          className={
            showInspector
              ? "fixed inset-0 top-14 z-40 flex flex-col bg-base xl:static xl:z-auto xl:min-h-0"
              : "hidden min-h-0 xl:flex xl:flex-col"
          }
        >
          {showInspector && (
            <button type="button" className="label link self-end px-5 py-2 xl:hidden" onClick={() => setShowInspector(false)}>
              Close inspector
            </button>
          )}
          <Inspector
            workspace={workspace}
            sessionId={conversationId}
            changesetId={changesetId || undefined}
            settings={settings}
            pinned={pinned}
            onPin={(p) => setPinned((cur) => (cur.includes(p) ? cur.filter((x) => x !== p) : [...cur, p].slice(0, MAX_PINNED)))}
          />
        </div>
      )}

      {showNew && (
        <NewWorkspaceDialog
          onClose={() => setShowNew(false)}
          onCreated={(w) => {
            setShowNew(false);
            codingStore.putWorkspace(w);
            navigate(`/coding?workspace=${encodeURIComponent(w.workspaceId)}`);
          }}
        />
      )}
    </div>
  );
}

function latestChangeset(items: HistoryItem[]): string {
  for (let i = items.length - 1; i >= 0; i--) if (items[i].changesetId) return items[i].changesetId;
  return "";
}

/* ------------------------------------------------------------------ rail */

function WorkspaceRail({
  activeWorkspace,
  activeSession,
  onNew,
  className = "",
}: {
  activeWorkspace?: string;
  activeSession?: string;
  onNew: () => void;
  className?: string;
}) {
  const session = useSession();
  const { workspaces, sessions } = useCoding();

  return (
    <aside className={`min-h-0 flex-col ${className}`} aria-label="Workspaces">
      <div className="flex items-center justify-between px-6 py-4">
        <p className="label">Workspaces</p>
        <button type="button" className="label link text-ink" onClick={onNew}>
          + New
        </button>
      </div>
      <nav className="scrollbar-thin min-h-0 flex-1 overflow-y-auto border-t border-rule" aria-busy={workspaces.status === "loading"}>
        {workspaces.status === "error" && (
          <div className="px-6 py-4" role="alert">
            <p className="text-sm text-ink-dim">{workspaces.error}</p>
            <button type="button" className="label link mt-2" onClick={() => void codingStore.loadWorkspaces(session.accessToken)}>
              Retry
            </button>
          </div>
        )}
        {workspaces.status === "ready" && !workspaces.data.length && <p className="px-6 py-4 text-sm text-ink-dim">No workspaces yet.</p>}
        <ul>
          {workspaces.data.map((w) => {
            const open = w.workspaceId === activeWorkspace;
            const list = sessions[w.workspaceId];
            return (
              <li key={w.workspaceId} className="border-b border-rule">
                <Link
                  to={`/coding?workspace=${encodeURIComponent(w.workspaceId)}`}
                  className={`block px-6 py-3 ${open ? "bg-base-2" : "hover:bg-base-2"}`}
                  aria-current={open && !activeSession ? "page" : undefined}
                >
                  <span className="block truncate text-sm font-bold">{w.displayName}</span>
                  <span className="label block truncate normal-case tracking-[0.08em]">
                    {w.kind === "standalone" ? "standalone" : w.location}
                    {w.state === "missing" ? " · missing" : ""}
                    {w.pendingProposals ? ` · ${w.pendingProposals} to review` : ""}
                  </span>
                </Link>
                {open && list && (
                  <ul className="pb-2">
                    {list.data.map((s) => (
                      <li key={s.sessionId}>
                        <Link
                          to={`/coding/${encodeURIComponent(s.sessionId)}`}
                          aria-current={s.sessionId === activeSession ? "page" : undefined}
                          className={`block truncate py-1 pl-10 pr-6 text-sm ${s.sessionId === activeSession ? "text-accent-ink" : "text-ink-dim hover:text-ink"}`}
                        >
                          {s.title || "Untitled"}
                          {s.activeRunId ? " · running" : ""}
                        </Link>
                      </li>
                    ))}
                    <li>
                      <Link to={`/coding?workspace=${encodeURIComponent(w.workspaceId)}`} className="label link block py-1 pl-10">
                        + New conversation
                      </Link>
                    </li>
                  </ul>
                )}
              </li>
            );
          })}
        </ul>
      </nav>
    </aside>
  );
}

function MobileWorkspacePicker({ activeWorkspace, onNew }: { activeWorkspace?: string; onNew: () => void }) {
  const { workspaces } = useCoding();
  const navigate = useNavigate();
  return (
    <div className="lg:hidden">
      <label className="sr-only" htmlFor="mobile-workspace">
        Workspace
      </label>
      <select
        id="mobile-workspace"
        className="max-w-[10rem] border border-rule-strong bg-base px-2 py-1 font-mono text-xs"
        value={activeWorkspace ?? ""}
        onChange={(e) => (e.target.value === "__new" ? onNew() : navigate(`/coding?workspace=${encodeURIComponent(e.target.value)}`))}
      >
        <option value="">Workspace…</option>
        {workspaces.data.map((w) => (
          <option key={w.workspaceId} value={w.workspaceId}>
            {w.displayName}
          </option>
        ))}
        <option value="__new">+ New workspace</option>
      </select>
    </div>
  );
}

function EmptyState({ onNew, settings }: { onNew: () => void; settings: CodingSettings }) {
  return (
    <div className="mx-auto max-w-2xl px-gutter py-14">
      <h2 className="display text-4xl">Chart the code.</h2>
      <p className="mt-4 text-ink-dim">
        Open a project folder or start a standalone workspace. Atlas reads, searches and proposes edits; you review every change before it
        touches a file, and nothing it writes is ever run.
      </p>
      <p className="mt-4 text-sm">
        Model: <ProfileLine settings={settings} />
      </p>
      <button type="button" className="btn btn-solid mt-8" onClick={onNew}>
        New workspace
      </button>
    </div>
  );
}

/* ---------------------------------------------------------------- thread */

function HistoryEntry({ item }: { item: HistoryItem }) {
  return (
    <li className="border-b border-rule px-gutter py-6">
      <p className="label">You</p>
      <p className="mt-1 whitespace-pre-wrap">{item.request}</p>
      <div className="mt-5">
        <p className="label">
          Atlas{item.modelId && <span className="ml-2 normal-case tracking-[0.08em] text-ink-faint">{item.modelId}</span>}
          <span className="ml-2">{item.status}</span>
        </p>
        <div className="mt-2 space-y-3">
          {item.segments.length
            ? item.segments.map((s, i) =>
                s.kind === "code" ? (
                  <pre key={i} className="scrollbar-thin overflow-x-auto border border-rule bg-base-2 p-3 font-mono text-[12px]">
                    {s.code}
                  </pre>
                ) : (
                  <Answer key={i} text={s.text} />
                ),
              )
            : item.response && <Answer text={item.response} />}
        </div>
        {item.errorCode && <p className="mt-2 text-sm text-danger">Stopped: {item.errorCode}</p>}
        {item.changesetId && <p className="label mt-3 text-brass">Changes proposed · not executed · review in the inspector</p>}
        {item.files.length > 0 && <p className="mt-2 truncate font-mono text-xs text-ink-faint">Files: {item.files.join(", ")}</p>}
      </div>
    </li>
  );
}

function LiveRunView({ live }: { live: LiveRun }) {
  const session = useSession();
  const shown = live.events.filter((e) => e.type !== "text");
  return (
    <li className="border-b border-rule px-gutter py-6" aria-live="polite">
      {live.task && (
        <>
          <p className="label">You</p>
          <p className="mt-1 whitespace-pre-wrap">{live.task}</p>
        </>
      )}
      <p className="label mt-5">
        Atlas · <span className="text-accent-ink">{live.run.status.toLowerCase()}</span>
        {live.run.cancelRequested && " · stopping"}
      </p>
      <ol className="mt-2 space-y-1 font-mono text-xs text-ink-dim">
        {shown.slice(-12).map((e) => (
          <li key={e.sequence}>
            {e.text}
            {e.paths.length > 0 && <span className="text-ink-faint"> {e.paths.join(", ")}</span>}
          </li>
        ))}
      </ol>
      {live.error && (
        <div className="mt-3">
          <Notice tone="danger">{live.error}</Notice>
          <button type="button" className="label link mt-2" onClick={() => codingStore.resume(session.accessToken, live.run.sessionId)}>
            Keep watching
          </button>
        </div>
      )}
    </li>
  );
}

function ThreadView({
  items,
  live,
  status,
  error,
  currentWork,
}: {
  items: HistoryItem[];
  live?: LiveRun;
  status?: string;
  error?: string;
  currentWork?: string;
}) {
  const end = useRef<HTMLDivElement>(null);
  useEffect(() => end.current?.scrollIntoView?.({ block: "end" }), [items.length, live?.events.length]);
  const visible = live ? items.filter((i) => i.runId !== live.run.runId) : items;

  return (
    <div>
      {status === "error" && (
        <div className="px-gutter py-4">
          <Notice tone="danger">{error}</Notice>
        </div>
      )}
      {currentWork && (
        <details className="border-b border-rule px-gutter py-3">
          <summary className="label cursor-pointer">Current work</summary>
          <pre className="mt-2 whitespace-pre-wrap font-mono text-xs text-ink-dim">{currentWork}</pre>
        </details>
      )}
      {!visible.length && !live && status !== "loading" && (
        <p className="px-gutter py-10 text-ink-dim">Describe what you want: a bug to find, a change to make, or code to explain.</p>
      )}
      <ul>
        {visible.map((item) => (
          <HistoryEntry key={item.historyId} item={item} />
        ))}
        {live && <LiveRunView live={live} />}
      </ul>
      <div ref={end} />
    </div>
  );
}

/* -------------------------------------------------------------- composer */

function Composer({
  settings,
  workspace,
  sessionId,
  live,
  pinned,
  onUnpin,
  onCreated,
}: {
  settings: CodingSettings;
  workspace: Workspace;
  sessionId?: string;
  live?: LiveRun;
  pinned: string[];
  onUnpin: (p: string) => void;
  onCreated: (id: string) => void;
}) {
  const session = useSession();
  const { submitting, submitFailure } = useCoding();
  const [text, setText] = useState("");
  const [error, setError] = useState<string | null>(null);
  const area = useRef<HTMLTextAreaElement>(null);
  const provider = settings.active.provider as Provider;
  const needsConsent = HOSTED_PROVIDERS.includes(provider) && !workspace.consents.includes(provider);
  const failure = submitFailure && submitFailure.sessionId === sessionId ? submitFailure : null;
  const trimmed = text.trim();
  const over = text.length > TASK_MAX_CHARS;
  const running = Boolean(live);
  const canSend = settings.active.ready && !needsConsent && !running && !submitting && trimmed.length > 0 && !over && workspace.state !== "missing";

  useEffect(() => {
    const el = area.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 260)}px`;
  }, [text]);

  async function send(e?: SubmitEvent) {
    e?.preventDefault();
    if (!canSend) return;
    setError(null);
    let target = sessionId;
    if (!target) {
      try {
        const created = await codingApi.createSession(session.accessToken, workspace.workspaceId, trimmed.slice(0, 80), newClientRequestId("sess"));
        codingStore.putSession(created);
        target = created.sessionId;
      } catch (err) {
        setError(describeCodingError(err));
        return;
      }
    }
    const task = trimmed;
    setText("");
    const ok = await codingStore.submit(session.accessToken, target, task, pinned, workspace.revision, settings.active.version);
    if (!sessionId) onCreated(target);
    if (!ok) setText(task);
    else pinned.forEach(onUnpin);
  }

  async function retry() {
    if (!failure || !sessionId) return;
    if (failure.code === "WORKSPACE_CHANGED") {
      codingStore.putWorkspace(await codingApi.workspace(session.accessToken, workspace.workspaceId));
      codingStore.dismissFailure();
      return;
    }
    await codingStore.submit(session.accessToken, sessionId, failure.task, failure.attachments, workspace.revision, settings.active.version, failure);
  }

  function onKeyDown(e: KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      void send();
    }
  }

  return (
    <form onSubmit={send} className="border-t border-rule px-gutter py-4">
      {!settings.active.ready && (
        <div className="mb-3">
          <Notice tone="warn">The selected model is not ready. Open Settings from the model menu.</Notice>
        </div>
      )}
      {needsConsent && (
        <div className="mb-3 border border-brass p-3">
          <ConsentControl workspace={workspace} provider={provider} />
        </div>
      )}
      {(failure || error) && (
        <div className="mb-3">
          <Notice tone="danger">{failure?.message ?? error}</Notice>
          {failure && (
            <div className="mt-2 flex gap-4">
              {["CODING_BUSY", "NETWORK_ERROR", "BACKEND_UNAVAILABLE", "BACKEND_TIMEOUT", "WORKSPACE_CHANGED", "PROFILE_CHANGED"].includes(
                failure.code,
              ) && (
                <button type="button" className="label link" onClick={() => void retry()}>
                  {failure.code === "WORKSPACE_CHANGED" ? "Refresh workspace" : "Try again"}
                </button>
              )}
              <button type="button" className="label link" onClick={() => codingStore.dismissFailure()}>
                Dismiss
              </button>
            </div>
          )}
        </div>
      )}
      {pinned.length > 0 && (
        <ul className="mb-2 flex flex-wrap gap-2" aria-label="Pinned files">
          {pinned.map((p) => (
            <li key={p} className="border border-rule-strong px-2 py-0.5 font-mono text-xs">
              {p}
              <button type="button" className="ml-2 text-ink-dim" aria-label={`Unpin ${p}`} onClick={() => onUnpin(p)}>
                ×
              </button>
            </li>
          ))}
        </ul>
      )}
      <label htmlFor="coding-task" className="sr-only">
        Coding task
      </label>
      <textarea
        id="coding-task"
        ref={area}
        rows={2}
        className="field resize-none font-body"
        placeholder={running ? "A turn is running…" : "Ask about this code, or describe a change"}
        value={text}
        onChange={(e) => setText(e.target.value)}
        onKeyDown={onKeyDown}
        aria-invalid={over || undefined}
      />
      <div className="mt-3 flex items-center justify-between gap-4">
        <p className="label normal-case tracking-[0.08em]">
          {over ? <span className="text-danger">{text.length - TASK_MAX_CHARS} characters over</span> : "Enter to send · Shift+Enter for a new line"}
        </p>
        {running ? (
          <button type="button" className="btn" onClick={() => sessionId && void codingStore.cancel(session.accessToken, sessionId)} disabled={live?.run.cancelRequested}>
            {live?.run.cancelRequested ? "Stopping" : "Stop"}
          </button>
        ) : (
          <button type="submit" className="btn btn-solid" disabled={!canSend}>
            {submitting ? "Sending" : "Send"}
          </button>
        )}
      </div>
    </form>
  );
}

/* ---------------------------------------------------------- new workspace */

function NewWorkspaceDialog({ onClose, onCreated }: { onClose: () => void; onCreated: (w: Workspace) => void }) {
  const session = useSession();
  const [kind, setKind] = useState<"standalone" | "existing" | "new">("standalone");
  const [roots, setRoots] = useState<Root[] | null>(null);
  const [grantCommand, setGrantCommand] = useState("");
  const [rootId, setRootId] = useState("");
  const [path, setPath] = useState("");
  const [entries, setEntries] = useState<RootEntry[] | null>(null);
  const [name, setName] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const clientId = useRef(newClientRequestId("ws"));
  const dialog = useRef<HTMLDivElement>(null);

  useEffect(() => {
    codingApi
      .roots(session.accessToken)
      .then((r) => {
        setRoots(r.roots);
        setGrantCommand(r.grantCommand);
        setRootId(r.roots.find((x) => x.available)?.rootId ?? "");
      })
      .catch((err) => setError(describeCodingError(err)));
    const onKey = (e: globalThis.KeyboardEvent) => e.key === "Escape" && onClose();
    document.addEventListener("keydown", onKey);
    dialog.current?.querySelector<HTMLElement>("button, input, select")?.focus();
    return () => document.removeEventListener("keydown", onKey);
  }, [session.accessToken, onClose]);

  useEffect(() => {
    if (kind === "standalone" || !rootId) return;
    const ctrl = new AbortController();
    setEntries(null);
    codingApi
      .rootEntries(session.accessToken, rootId, path, ctrl.signal)
      .then((r) => setEntries(r.entries))
      .catch((err) => !ctrl.signal.aborted && setError(describeCodingError(err)));
    return () => ctrl.abort();
  }, [kind, rootId, path, session.accessToken]);

  async function submit(e: SubmitEvent) {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const w = await codingApi.createWorkspace(session.accessToken, {
        kind,
        rootId: kind === "standalone" ? undefined : rootId,
        path: kind === "standalone" ? undefined : path,
        name: name.trim() || undefined,
        clientRequestId: clientId.current,
      });
      onCreated(w);
    } catch (err) {
      setError(describeCodingError(err));
      clientId.current = newClientRequestId("ws");
    } finally {
      setBusy(false);
    }
  }

  const up = path.includes("/") ? path.slice(0, path.lastIndexOf("/")) : "";

  return (
    <div className="fixed inset-0 z-50 flex items-start justify-center overflow-y-auto bg-base/80 p-4 backdrop-blur-sm" onClick={onClose}>
      <div
        ref={dialog}
        role="dialog"
        aria-modal="true"
        aria-labelledby="new-workspace-title"
        className="mt-[8vh] w-full max-w-xl border border-rule-strong bg-base p-6"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-baseline justify-between">
          <h2 id="new-workspace-title" className="display text-2xl">
            New workspace
          </h2>
          <button type="button" className="label link" onClick={onClose}>
            Cancel
          </button>
        </div>
        <form onSubmit={submit} className="mt-6 space-y-5">
          <fieldset className="space-y-2">
            <legend className="label">Kind</legend>
            {(
              [
                ["standalone", "Standalone", "Stored by Atlas. Save it as a project folder later."],
                ["existing", "Existing project", "A folder inside a projects folder you granted."],
                ["new", "New project", "Create a new folder inside a granted projects folder."],
              ] as const
            ).map(([value, title, help]) => (
              <label key={value} className="flex items-start gap-3 text-sm">
                <input type="radio" name="kind" value={value} checked={kind === value} onChange={() => setKind(value)} className="mt-1" />
                <span>
                  <strong>{title}</strong> <span className="text-ink-dim">— {help}</span>
                </span>
              </label>
            ))}
          </fieldset>

          {kind !== "standalone" && roots && !roots.length && (
            <div className="space-y-2 text-sm">
              <p>
                Atlas can open only folders you grant it from this computer's terminal. Run this from <code>backend/app</code>, with the folder
                that holds your projects:
              </p>
              <pre className="scrollbar-thin overflow-x-auto border border-rule bg-base-2 p-3 font-mono text-xs">{grantCommand}</pre>
              <p className="text-ink-dim">Then reopen this dialog.</p>
            </div>
          )}

          {kind !== "standalone" && roots && roots.length > 0 && (
            <div className="space-y-3">
              <label className="block">
                <span className="label">Projects folder</span>
                <select className="field" value={rootId} onChange={(e) => (setRootId(e.target.value), setPath(""))}>
                  {roots.map((r) => (
                    <option key={r.rootId} value={r.rootId} disabled={!r.available}>
                      {r.displayName} {r.available ? "" : "(unavailable)"}
                    </option>
                  ))}
                </select>
              </label>
              <div>
                <p className="label">
                  {kind === "existing" ? "Folder" : "Create inside"}: <span className="normal-case text-ink">/{path}</span>
                </p>
                <ul className="mt-2 max-h-48 overflow-y-auto border border-rule text-sm">
                  {path && (
                    <li>
                      <button type="button" className="w-full px-3 py-1 text-left font-mono" onClick={() => setPath(up)}>
                        ..
                      </button>
                    </li>
                  )}
                  {entries === null && <li className="label px-3 py-1">Loading</li>}
                  {entries?.map((e) => (
                    <li key={e.path}>
                      <button type="button" className="w-full px-3 py-1 text-left font-mono hover:bg-base-2" onClick={() => setPath(e.path)}>
                        {e.name}/{e.isWorkspace ? "  · Atlas workspace" : ""}
                        {e.hasGit ? "  · git" : ""}
                      </button>
                    </li>
                  ))}
                </ul>
              </div>
            </div>
          )}

          <label className="block">
            <span className="label">{kind === "new" ? "New folder name" : "Display name (optional)"}</span>
            <input className="field" value={name} onChange={(e) => setName(e.target.value)} maxLength={80} required={kind === "new"} />
          </label>

          {error && <Notice tone="danger">{error}</Notice>}
          <button
            type="submit"
            className="btn btn-solid"
            disabled={busy || (kind !== "standalone" && (!rootId || (kind === "existing" && !path))) || (kind === "new" && !name.trim())}
          >
            {busy ? "Opening" : kind === "new" ? "Create project" : "Open workspace"}
          </button>
        </form>
      </div>
    </div>
  );
}
