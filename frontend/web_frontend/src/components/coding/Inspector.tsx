import { useEffect, useState, type SubmitEvent } from "react";
import { useSession } from "../../lib/auth";
import {
  codingApi,
  describeCodingError,
  HOSTED_PROVIDERS,
  type Changeset,
  type CodingSettings,
  type FileChange,
  type FileContent,
  type Provider,
  type Root,
  type SearchHit,
  type TreeEntry,
  type Workspace,
} from "../../lib/coding";
import { codingStore, useCoding } from "../../lib/codingStore";
import { Notice } from "./CodingSetup";

type Tab = "changes" | "files" | "search" | "workspace";

/** The right-hand panel: proposed changes, the file tree, search, and the workspace's settings. */
export function Inspector({
  workspace,
  sessionId,
  changesetId,
  settings,
  pinned,
  onPin,
}: {
  workspace: Workspace;
  sessionId?: string;
  changesetId?: string;
  settings: CodingSettings;
  pinned: string[];
  onPin: (path: string) => void;
}) {
  const [tab, setTab] = useState<Tab>(changesetId ? "changes" : "files");
  const [openPath, setOpenPath] = useState<string | null>(null);

  useEffect(() => {
    if (changesetId) setTab("changes");
  }, [changesetId]);

  const open = (path: string) => {
    setOpenPath(path);
    setTab("files");
  };

  return (
    <aside className="flex min-h-0 flex-col border-l border-rule" aria-label="Inspector">
      <div role="tablist" aria-label="Inspector" className="flex gap-5 border-b border-rule px-5 pt-3">
        {(["changes", "files", "search", "workspace"] as const).map((t) => (
          <button
            key={t}
            role="tab"
            type="button"
            aria-selected={tab === t}
            className={`label pb-2 ${tab === t ? "border-b border-accent text-ink" : ""}`}
            onClick={() => setTab(t)}
          >
            {t}
            {t === "changes" && changesetId ? " •" : ""}
          </button>
        ))}
      </div>
      <div className="scrollbar-thin min-h-0 flex-1 overflow-y-auto px-5 py-4">
        {tab === "changes" &&
          (changesetId ? (
            <ChangesetReview changesetId={changesetId} onOpen={open} />
          ) : (
            <p className="text-sm text-ink-dim">No proposed changes in this conversation. Changes the model proposes appear here for review.</p>
          ))}
        {tab === "files" && (
          <Files workspace={workspace} sessionId={sessionId} openPath={openPath} setOpenPath={setOpenPath} pinned={pinned} onPin={onPin} />
        )}
        {tab === "search" && <Search workspace={workspace} onOpen={open} />}
        {tab === "workspace" && <WorkspacePanel workspace={workspace} settings={settings} />}
      </div>
    </aside>
  );
}

/* ---------------------------------------------------------------- changes */

export function DiffView({ diff }: { diff: string }) {
  return (
    <pre className="scrollbar-thin overflow-x-auto border border-rule bg-base-2 p-3 font-mono text-[12px] leading-[1.5]">
      {diff.split("\n").map((line, i) => {
        const cls = line.startsWith("+++") || line.startsWith("---")
          ? "text-ink-dim"
          : line.startsWith("+")
            ? "bg-[color-mix(in_oklab,var(--accent)_14%,transparent)] text-ink"
            : line.startsWith("-")
              ? "bg-[color-mix(in_oklab,var(--danger)_18%,transparent)] text-ink"
              : line.startsWith("@@")
                ? "text-brass"
                : "text-ink-dim";
        return (
          <span key={i} className={`block ${cls}`}>
            {line || " "}
          </span>
        );
      })}
    </pre>
  );
}

function FileChangeView({ change, onOpen }: { change: FileChange; onOpen: (p: string) => void }) {
  const [open, setOpen] = useState(true);
  const label = change.operation === "rename" ? `${change.path} → ${change.newPath}` : change.path;
  return (
    <li className="border-t border-rule py-3">
      <div className="flex items-center justify-between gap-3">
        <button type="button" className="min-w-0 truncate text-left font-mono text-sm" onClick={() => setOpen(!open)} aria-expanded={open}>
          <span className="label mr-2">{change.operation}</span>
          {label}
        </button>
        <span className="shrink-0 font-mono text-xs">
          <span className="text-accent-ink">+{change.additions}</span> <span className="text-danger">−{change.deletions}</span>
          {change.state !== "pending" && <span className="label ml-2">{change.state}</span>}
        </span>
      </div>
      {change.warnings.map((w) => (
        <p key={w} className="mt-1 text-xs text-brass">
          {w}
        </p>
      ))}
      {open && (
        <div className="mt-2">
          <DiffView diff={change.diff} />
          {change.operation !== "delete" && (
            <button type="button" className="label link mt-2" onClick={() => onOpen(change.newPath || change.path)}>
              Open file
            </button>
          )}
        </div>
      )}
    </li>
  );
}

export function ChangesetReview({ changesetId, onOpen }: { changesetId: string; onOpen: (p: string) => void }) {
  const session = useSession();
  const { changesets } = useCoding();
  const entry = changesets[changesetId];
  const cs: Changeset | null | undefined = entry?.data;

  useEffect(() => {
    if (!entry) void codingStore.loadChangeset(session.accessToken, changesetId);
  }, [entry, changesetId, session.accessToken]);

  if (!cs) {
    return entry?.status === "error" ? <Notice tone="danger">{entry.error}</Notice> : <p className="label">Loading changes</p>;
  }
  const busy = entry?.status === "loading";
  const act = async (action: "apply" | "discard" | "undo") => {
    const done = await codingStore.changesetAction(session.accessToken, cs, action);
    if (done) {
      const thread = codingStore.getState().threads[cs.sessionId];
      if (thread) void codingStore.loadThread(session.accessToken, cs.sessionId);
      void codingApi.workspace(session.accessToken, cs.workspaceId).then(codingStore.putWorkspace).catch(() => undefined);
    }
  };

  return (
    <section aria-label="Proposed changes">
      <div className="flex items-baseline justify-between gap-3">
        <p className="label">
          Revision {cs.revision} · <span className="text-ink">{cs.state}</span>
        </p>
        <p className="label text-brass">Not executed</p>
      </div>
      {cs.summary && <p className="mt-2 text-sm">{cs.summary}</p>}
      <p className="mt-2 text-xs text-ink-dim">
        Atlas never runs proposed code. Review the diff; applying writes these files to the workspace, and nothing was tested.
      </p>
      {cs.warnings.map((w) => (
        <div key={w} className="mt-2">
          <Notice tone="warn">{w}</Notice>
        </div>
      ))}
      {cs.conflicts.length > 0 && (
        <div className="mt-3">
          <Notice tone="danger">Changed on disk since the proposal: {cs.conflicts.join(", ")}. Applying was refused for those files.</Notice>
        </div>
      )}
      {entry?.status === "error" && entry.error && (
        <div className="mt-3">
          <Notice tone="danger">{entry.error}</Notice>
        </div>
      )}

      <div className="mt-4 flex flex-wrap gap-3">
        {(cs.state === "pending" || cs.state === "conflict") && (
          <>
            <button type="button" className="btn btn-solid" disabled={busy} onClick={() => void act("apply")}>
              Apply
            </button>
            <button type="button" className="btn" disabled={busy} onClick={() => void act("discard")}>
              Discard
            </button>
          </>
        )}
        {cs.canUndo && (
          <button type="button" className="btn" disabled={busy} onClick={() => void act("undo")}>
            Undo apply
          </button>
        )}
      </div>

      <ul className="mt-4">
        {cs.files.map((f) => (
          <FileChangeView key={`${f.path}|${f.newPath}`} change={f} onOpen={onOpen} />
        ))}
      </ul>
    </section>
  );
}

/* ------------------------------------------------------------------ files */

function Files({
  workspace,
  sessionId,
  openPath,
  setOpenPath,
  pinned,
  onPin,
}: {
  workspace: Workspace;
  sessionId?: string;
  openPath: string | null;
  setOpenPath: (p: string | null) => void;
  pinned: string[];
  onPin: (p: string) => void;
}) {
  if (openPath) {
    return (
      <FileView
        workspace={workspace}
        sessionId={sessionId}
        path={openPath}
        onBack={() => setOpenPath(null)}
        pinned={pinned.includes(openPath)}
        onPin={() => onPin(openPath)}
      />
    );
  }
  return <TreeLevel workspace={workspace} path="" depth={0} onOpen={setOpenPath} />;
}

function TreeLevel({ workspace, path, depth, onOpen }: { workspace: Workspace; path: string; depth: number; onOpen: (p: string) => void }) {
  const session = useSession();
  const [entries, setEntries] = useState<TreeEntry[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [expanded, setExpanded] = useState<Record<string, boolean>>({});

  useEffect(() => {
    const ctrl = new AbortController();
    codingApi
      .tree(session.accessToken, workspace.workspaceId, path, undefined, ctrl.signal)
      .then((r) => setEntries(r.entries))
      .catch((err) => !ctrl.signal.aborted && setError(describeCodingError(err)));
    return () => ctrl.abort();
  }, [session.accessToken, workspace.workspaceId, workspace.revision, path]);

  if (error) return <Notice tone="danger">{error}</Notice>;
  if (!entries) return <p className="label">Loading</p>;
  if (!entries.length && depth === 0) {
    return <p className="text-sm text-ink-dim">{workspace.state === "virtual" ? "No files yet. Ask for something to be created." : "Empty folder."}</p>;
  }
  return (
    <ul role={depth === 0 ? "tree" : "group"} aria-label={depth === 0 ? "Files" : undefined}>
      {entries.map((e) => (
        <li key={e.path} role="treeitem" aria-expanded={e.isDir ? Boolean(expanded[e.path]) : undefined}>
          <button
            type="button"
            disabled={e.excluded}
            className={`w-full truncate py-0.5 text-left font-mono text-[13px] ${e.excluded ? "text-ink-faint" : "hover:text-accent-ink"}`}
            style={{ paddingLeft: depth * 14 }}
            title={e.excluded ? "Excluded: never shown to the model" : e.path}
            onClick={() => (e.isDir ? setExpanded({ ...expanded, [e.path]: !expanded[e.path] }) : onOpen(e.path))}
          >
            {e.isDir ? (expanded[e.path] ? "▾ " : "▸ ") : "  "}
            {e.name}
            {e.excluded && " (excluded)"}
          </button>
          {e.isDir && expanded[e.path] && <TreeLevel workspace={workspace} path={e.path} depth={depth + 1} onOpen={onOpen} />}
        </li>
      ))}
    </ul>
  );
}

function FileView({
  workspace,
  sessionId,
  path,
  onBack,
  pinned,
  onPin,
}: {
  workspace: Workspace;
  sessionId?: string;
  path: string;
  onBack: () => void;
  pinned: boolean;
  onPin: () => void;
}) {
  const session = useSession();
  const [file, setFile] = useState<FileContent | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const ctrl = new AbortController();
    setFile(null);
    setError(null);
    codingApi
      .file(session.accessToken, workspace.workspaceId, path, { sessionId }, ctrl.signal)
      .then(setFile)
      .catch((err) => !ctrl.signal.aborted && setError(describeCodingError(err)));
    return () => ctrl.abort();
  }, [session.accessToken, workspace.workspaceId, workspace.revision, path, sessionId]);

  return (
    <div>
      <div className="flex items-center justify-between gap-3">
        <button type="button" className="label link" onClick={onBack}>
          ← Files
        </button>
        {sessionId && (
          <button type="button" className="label link" onClick={onPin} aria-pressed={pinned}>
            {pinned ? "Unpin from next turn" : "Pin to next turn"}
          </button>
        )}
      </div>
      <p className="mt-3 break-all font-mono text-sm">{path}</p>
      {error && <Notice tone="danger">{error}</Notice>}
      {!file && !error && <p className="label mt-3">Loading</p>}
      {file && (
        <>
          {file.pending && (
            <div className="mt-2">
              <Notice tone="warn">Showing the proposed version. It is not on disk until you apply it, and it has not been executed.</Notice>
            </div>
          )}
          {file.binary ? (
            <p className="mt-3 text-sm text-ink-dim">Binary file, not shown.</p>
          ) : (
            <pre className="scrollbar-thin mt-3 overflow-x-auto border border-rule bg-base-2 p-3 font-mono text-[12px] leading-[1.5]">
              {file.content}
            </pre>
          )}
          {file.truncated && <p className="mt-2 text-xs text-ink-dim">Truncated for display.</p>}
        </>
      )}
    </div>
  );
}

/* ----------------------------------------------------------------- search */

function Search({ workspace, onOpen }: { workspace: Workspace; onOpen: (p: string) => void }) {
  const session = useSession();
  const [q, setQ] = useState("");
  const [hits, setHits] = useState<SearchHit[] | null>(null);
  const [meta, setMeta] = useState<{ truncated: boolean; engine: string } | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function run(e: SubmitEvent) {
    e.preventDefault();
    if (!q.trim()) return;
    setError(null);
    try {
      const res = await codingApi.search(session.accessToken, workspace.workspaceId, q.trim());
      setHits(res.hits);
      setMeta({ truncated: res.truncated, engine: res.engine });
    } catch (err) {
      setError(describeCodingError(err));
    }
  }

  return (
    <div>
      <form onSubmit={run} role="search">
        <label className="block">
          <span className="label">Search text</span>
          <input className="field font-mono" value={q} onChange={(e) => setQ(e.target.value)} maxLength={200} />
        </label>
      </form>
      {error && <Notice tone="danger">{error}</Notice>}
      {hits && (
        <>
          <p className="label mt-3">
            {hits.length} match{hits.length === 1 ? "" : "es"} · {meta?.engine}
            {meta?.truncated ? " · more not shown" : ""}
          </p>
          <ul className="mt-2 space-y-2">
            {hits.map((h, i) => (
              <li key={`${h.path}:${h.line}:${i}`}>
                <button type="button" className="w-full text-left" onClick={() => onOpen(h.path)}>
                  <span className="font-mono text-xs text-accent-ink">
                    {h.path}:{h.line}
                  </span>
                  <span className="block truncate font-mono text-xs text-ink-dim">{h.text}</span>
                </button>
              </li>
            ))}
          </ul>
        </>
      )}
    </div>
  );
}

/* -------------------------------------------------------------- workspace */

export function ConsentControl({ workspace, provider }: { workspace: Workspace; provider: Provider }) {
  const session = useSession();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const granted = workspace.consents.includes(provider);

  async function set(next: boolean) {
    setBusy(true);
    setError(null);
    try {
      codingStore.putWorkspace(await codingApi.setConsent(session.accessToken, workspace.workspaceId, provider, next));
    } catch (err) {
      setError(describeCodingError(err));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div>
      <label className="flex items-start gap-3 text-sm">
        <input type="checkbox" checked={granted} disabled={busy} onChange={(e) => void set(e.target.checked)} className="mt-1" />
        <span>
          Allow <strong className="capitalize">{provider}</strong> to receive this workspace's code: the files the model reads, your
          instructions and the conversation. Excluded files (.env, keys, .git) are never sent.
        </span>
      </label>
      {error && <Notice tone="danger">{error}</Notice>}
    </div>
  );
}

function WorkspacePanel({ workspace, settings }: { workspace: Workspace; settings: CodingSettings }) {
  const session = useSession();
  const [busy, setBusy] = useState<string | null>(null);
  const [message, setMessage] = useState<{ tone: "info" | "danger"; text: string } | null>(null);

  async function act(name: string, fn: () => Promise<void>) {
    setBusy(name);
    setMessage(null);
    try {
      await fn();
    } catch (err) {
      setMessage({ tone: "danger", text: describeCodingError(err) });
    } finally {
      setBusy(null);
    }
  }

  const exportZip = () =>
    act("export", async () => {
      const { blob, filename } = await codingApi.exportWorkspace(session.accessToken, workspace.workspaceId);
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = filename;
      a.click();
      URL.revokeObjectURL(url);
    });

  return (
    <div className="space-y-6 text-sm">
      <dl className="grid grid-cols-[max-content_1fr] gap-x-5 gap-y-1">
        <dt className="label">Kind</dt>
        <dd>{workspace.kind === "standalone" ? "Standalone (stored by Atlas)" : "Project folder"}</dd>
        <dt className="label">State</dt>
        <dd>{workspace.state}</dd>
        <dt className="label">Location</dt>
        <dd className="break-all">{workspace.location}</dd>
        {workspace.hasGit && (
          <>
            <dt className="label">Git</dt>
            <dd>
              {workspace.gitDetached ? `detached at ${workspace.gitHead.slice(0, 10)}` : workspace.gitBranch || "unknown branch"}
              <span className="ml-2 text-ink-faint">(read only; Atlas never runs git)</span>
            </dd>
          </>
        )}
        <dt className="label">Revision</dt>
        <dd>{workspace.revision}</dd>
      </dl>
      {workspace.warnings.map((w) => (
        <Notice key={w} tone="warn">
          {w}
        </Notice>
      ))}

      {settings.hostedEnabled && (
        <div className="space-y-3">
          <p className="label">Hosted providers allowed</p>
          {HOSTED_PROVIDERS.map((p) => (
            <ConsentControl key={p} workspace={workspace} provider={p} />
          ))}
        </div>
      )}

      <div className="flex flex-wrap gap-3">
        <button type="button" className="btn" disabled={busy !== null} onClick={() => act("refresh", async () => codingStore.putWorkspace(await codingApi.refresh(session.accessToken, workspace.workspaceId)))}>
          Rescan files
        </button>
        <button type="button" className="btn" disabled={busy !== null} onClick={() => void exportZip()}>
          Export zip
        </button>
      </div>

      {workspace.kind === "standalone" && <PromoteForm workspace={workspace} />}

      <div className="border-t border-rule pt-4">
        <button
          type="button"
          className="label link text-danger"
          disabled={busy !== null}
          onClick={() => {
            if (window.confirm("Close this workspace? Its files stay where they are; it leaves your list.")) {
              void act("close", async () => codingStore.putWorkspace(await codingApi.close(session.accessToken, workspace.workspaceId)));
            }
          }}
        >
          Close workspace
        </button>
      </div>
      {message && <Notice tone={message.tone}>{message.text}</Notice>}
    </div>
  );
}

function PromoteForm({ workspace }: { workspace: Workspace }) {
  const session = useSession();
  const [roots, setRoots] = useState<Root[] | null>(null);
  const [rootId, setRootId] = useState("");
  const [path, setPath] = useState("");
  const [name, setName] = useState(workspace.displayName);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    codingApi
      .roots(session.accessToken)
      .then((r) => {
        setRoots(r.roots);
        setRootId(r.roots.find((x) => x.available)?.rootId ?? "");
      })
      .catch((err) => setError(describeCodingError(err)));
  }, [session.accessToken]);

  async function submit(e: SubmitEvent) {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      codingStore.putWorkspace(
        await codingApi.promote(session.accessToken, workspace.workspaceId, { rootId, path, name, expectedRevision: workspace.revision }),
      );
    } catch (err) {
      setError(describeCodingError(err));
    } finally {
      setBusy(false);
    }
  }

  if (roots && !roots.length) {
    return <p className="text-ink-dim">To save this as a project folder, first grant Atlas a projects folder (see “New workspace”).</p>;
  }
  return (
    <form onSubmit={submit} className="space-y-3 border-t border-rule pt-4">
      <p className="label">Save as project</p>
      <select className="field" value={rootId} onChange={(e) => setRootId(e.target.value)} aria-label="Projects folder">
        {roots?.map((r) => (
          <option key={r.rootId} value={r.rootId} disabled={!r.available}>
            {r.displayName}
          </option>
        ))}
      </select>
      <input className="field" placeholder="Inside folder (optional)" value={path} onChange={(e) => setPath(e.target.value)} aria-label="Parent folder" />
      <input className="field" placeholder="New folder name" value={name} onChange={(e) => setName(e.target.value)} aria-label="Folder name" required />
      <button type="submit" className="btn" disabled={busy || !rootId || !name.trim()}>
        {busy ? "Saving" : "Save as project"}
      </button>
      {error && <Notice tone="danger">{error}</Notice>}
    </form>
  );
}
