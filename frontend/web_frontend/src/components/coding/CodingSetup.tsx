import { useEffect, useRef, useState, type SubmitEvent } from "react";
import { formatBytes } from "../../lib/api";
import { useSession } from "../../lib/auth";
import {
  ANTHROPIC_FALLBACK_MODELS,
  codingApi,
  describeCodingError,
  HOSTED_PROVIDERS,
  newClientRequestId,
  type CodingModel,
  type CodingSettings,
  type DownloadStatus,
  type LocalRecommendation,
  type Provider,
  type TestConnectionResult,
} from "../../lib/coding";
import { codingStore } from "../../lib/codingStore";

const ACTIVE_DOWNLOAD = ["queued", "checking", "downloading", "verifying"];

export function Notice({ tone = "info", children }: { tone?: "info" | "danger" | "warn"; children: React.ReactNode }) {
  const border = tone === "danger" ? "border-danger" : tone === "warn" ? "border-brass" : "border-rule-strong";
  return (
    <p role={tone === "danger" ? "alert" : "status"} className={`border-l ${border} py-1 pl-4 text-sm text-ink`}>
      {children}
    </p>
  );
}

/** A one-line description of what is selected and whether it can run now. */
export function ProfileLine({ settings }: { settings: CodingSettings }) {
  const { active } = settings;
  if (!active.provider) return <span className="text-ink-dim">No model selected</span>;
  return (
    <span>
      {active.label}
      <span className={`ml-2 ${active.ready ? "text-accent-ink" : "text-danger"}`}>{active.ready ? "ready" : "not ready"}</span>
    </span>
  );
}

/** Settings: choose local or an API key, download the local model, and switch the active model. */
export function CodingSetup({ settings, onClose }: { settings: CodingSettings; onClose?: () => void }) {
  const [mode, setMode] = useState<"local" | "hosted">(
    settings.active.provider && settings.active.provider !== "local" && settings.active.provider !== "scripted" ? "hosted" : "local",
  );
  const scripted = settings.providers.find((p) => p.provider === "scripted");

  return (
    <section aria-labelledby="coding-setup" className="mx-auto w-full max-w-3xl px-gutter py-8">
      <div className="flex items-baseline justify-between gap-4">
        <h2 id="coding-setup" className="display text-3xl">
          Coding model
        </h2>
        {onClose && (
          <button type="button" className="label link" onClick={onClose}>
            Close settings
          </button>
        )}
      </div>
      <p className="mt-2 text-sm text-ink-dim">
        Active: <ProfileLine settings={settings} />. Switching takes effect on the next turn; nothing restarts.
      </p>

      <div role="tablist" aria-label="Where the model runs" className="mt-6 flex gap-6 border-b border-rule">
        {(["local", "hosted"] as const).map((m) => (
          <button
            key={m}
            role="tab"
            type="button"
            aria-selected={mode === m}
            className={`label pb-2 ${mode === m ? "border-b border-accent text-ink" : ""}`}
            onClick={() => setMode(m)}
          >
            {m === "local" ? "Local model" : "API key"}
          </button>
        ))}
      </div>

      <div className="mt-6">{mode === "local" ? <LocalSetup settings={settings} /> : <HostedSetup settings={settings} />}</div>

      {scripted && (
        <div className="mt-10 border-t border-rule pt-6">
          <p className="label">Test provider</p>
          <p className="mt-2 text-sm text-ink-dim">{scripted.detail}</p>
          <UseButton settings={settings} provider="scripted" modelId={scripted.modelId} disabled={false} />
        </div>
      )}
    </section>
  );
}

function UseButton({
  settings,
  provider,
  modelId,
  disabled,
}: {
  settings: CodingSettings;
  provider: Provider;
  modelId: string;
  disabled: boolean;
}) {
  const session = useSession();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const active = settings.active.provider === provider && settings.active.modelId === modelId;

  async function use() {
    setBusy(true);
    setError(null);
    try {
      codingStore.setSettings(await codingApi.setActive(session.accessToken, provider, modelId, settings.active.version));
    } catch (err) {
      setError(describeCodingError(err));
      void codingStore.loadSettings(session.accessToken);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="mt-4">
      <button type="button" className="btn btn-solid" disabled={disabled || busy || active || !modelId} onClick={use}>
        {active ? "In use" : busy ? "Switching" : "Use this model"}
      </button>
      {error && (
        <div className="mt-3">
          <Notice tone="danger">{error}</Notice>
        </div>
      )}
    </div>
  );
}

/* ------------------------------------------------------------------ local */

function LocalSetup({ settings }: { settings: CodingSettings }) {
  const session = useSession();
  const [rec, setRec] = useState<LocalRecommendation | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [download, setDownload] = useState<DownloadStatus | null>(null);
  const [consent, setConsent] = useState(false);
  const [busy, setBusy] = useState(false);
  const clientId = useRef(newClientRequestId("dl"));
  const profile = settings.providers.find((p) => p.provider === "local");

  useEffect(() => {
    const ctrl = new AbortController();
    codingApi
      .recommendation(session.accessToken, ctrl.signal)
      .then((r) => {
        setRec(r);
        if (r.activeDownloadId) return codingApi.download(session.accessToken, r.activeDownloadId, ctrl.signal).then(setDownload);
      })
      .catch((err) => !ctrl.signal.aborted && setError(describeCodingError(err)));
    return () => ctrl.abort();
  }, [session.accessToken]);

  // Poll an active download.
  useEffect(() => {
    if (!download || !ACTIVE_DOWNLOAD.includes(download.state)) return;
    const id = window.setTimeout(async () => {
      try {
        const next = await codingApi.download(session.accessToken, download.downloadId);
        setDownload(next);
        if (next.state === "installed") {
          setRec(await codingApi.recommendation(session.accessToken));
          void codingStore.loadSettings(session.accessToken);
        }
      } catch (err) {
        setError(describeCodingError(err));
      }
    }, 1000);
    return () => window.clearTimeout(id);
  }, [download, session.accessToken]);

  async function act(fn: () => Promise<DownloadStatus>) {
    setBusy(true);
    setError(null);
    try {
      setDownload(await fn());
    } catch (err) {
      setError(describeCodingError(err));
    } finally {
      setBusy(false);
    }
  }

  if (error && !rec) return <Notice tone="danger">{error}</Notice>;
  if (!rec) return <p className="label">Measuring this machine</p>;

  const installed = rec.state === "installed" || rec.state === "ready" || profile?.ready;
  const active = download && ACTIVE_DOWNLOAD.includes(download.state);
  const fraction = download && download.bytesTotal > 0 ? download.bytesDone / download.bytesTotal : 0;

  return (
    <div className="space-y-6">
      <div>
        <p className="label">Recommended for this machine</p>
        <h3 className="mt-1 text-xl font-bold">{rec.displayName}</h3>
        <p className="mt-1 text-sm text-ink-dim">
          {formatBytes(rec.sizeBytes)} · runs on the {rec.placement} · {rec.contextTokens.toLocaleString()} token context ·{" "}
          {rec.maxOutputTokens.toLocaleString()} output
        </p>
        <ul className="mt-3 list-disc space-y-1 pl-5 text-sm">
          {rec.reasons.map((r) => (
            <li key={r}>{r}</li>
          ))}
        </ul>
        {rec.warnings.map((w) => (
          <div key={w} className="mt-2">
            <Notice tone="warn">{w}</Notice>
          </div>
        ))}
      </div>

      <dl className="grid grid-cols-[max-content_1fr] gap-x-6 gap-y-1 text-sm">
        {rec.hardware.map((h) => (
          <div key={h.name} className="contents">
            <dt className="label">{h.name}</dt>
            <dd>
              {h.value}
              {!h.measured && <span className="ml-2 text-ink-faint">(estimate)</span>}
            </dd>
          </div>
        ))}
        <dt className="label">Source</dt>
        <dd className="break-all">
          {rec.repository} @ {rec.revision.slice(0, 12)}
        </dd>
        <dt className="label">SHA-256</dt>
        <dd className="break-all font-mono text-xs">{rec.sha256}</dd>
        <dt className="label">Saved to</dt>
        <dd>{rec.destination}</dd>
        <dt className="label">Free disk</dt>
        <dd>{formatBytes(rec.freeDiskBytes)}</dd>
        <dt className="label">Licence</dt>
        <dd>
          <a className="link" href={rec.licenseUrl} target="_blank" rel="noreferrer noopener">
            {rec.license}
          </a>
        </dd>
      </dl>

      {installed ? (
        <div>
          <Notice>Installed and verified. It loads on the first turn and is released after a while idle.</Notice>
          <UseButton settings={settings} provider="local" modelId={rec.modelKey} disabled={false} />
        </div>
      ) : active ? (
        <div aria-live="polite">
          <p className="label">
            {download.state} {download.resumed ? "(resumed)" : ""}
          </p>
          <div
            className="mt-2 h-1 w-full bg-rule"
            role="progressbar"
            aria-label="Download progress"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={Math.round(fraction * 100)}
          >
            <div className="h-1 bg-accent" style={{ width: `${Math.round(fraction * 100)}%` }} />
          </div>
          <p className="mt-2 text-sm text-ink-dim">
            {formatBytes(download.bytesDone)} of {formatBytes(download.bytesTotal || rec.sizeBytes)}
          </p>
          <button type="button" className="btn mt-4" disabled={busy} onClick={() => act(() => codingApi.cancelDownload(session.accessToken, download.downloadId))}>
            Cancel download
          </button>
        </div>
      ) : (
        <div className="space-y-4">
          {download && (download.state === "failed" || download.state === "cancelled") && (
            <Notice tone={download.state === "failed" ? "danger" : "info"}>
              {download.state === "failed" ? `Download failed: ${download.message || download.errorCode}` : "Download cancelled."} A partial
              file is kept and resumed.
            </Notice>
          )}
          <label className="flex items-start gap-3 text-sm">
            <input type="checkbox" checked={consent} onChange={(e) => setConsent(e.target.checked)} className="mt-1" />
            <span>
              Download {formatBytes(rec.sizeBytes)} from Hugging Face to {rec.destination}. It is checked against the SHA-256 above before
              use. I accept the {rec.license} licence.
            </span>
          </label>
          {!rec.fits && <Notice tone="warn">This model may not fit this machine; see the warnings above.</Notice>}
          <div className="flex gap-4">
            {download && (download.state === "failed" || download.state === "cancelled") ? (
              <button
                type="button"
                className="btn btn-solid"
                disabled={!consent || busy}
                onClick={() => act(() => codingApi.retryDownload(session.accessToken, download.downloadId))}
              >
                Retry download
              </button>
            ) : (
              <button
                type="button"
                className="btn btn-solid"
                disabled={!consent || busy}
                onClick={() => act(() => codingApi.startDownload(session.accessToken, rec.modelKey, clientId.current))}
              >
                Download model
              </button>
            )}
          </div>
        </div>
      )}
      {error && <Notice tone="danger">{error}</Notice>}
    </div>
  );
}

/* ----------------------------------------------------------------- hosted */

function HostedSetup({ settings }: { settings: CodingSettings }) {
  const session = useSession();
  const [provider, setProvider] = useState<Provider>(
    HOSTED_PROVIDERS.includes(settings.active.provider as Provider) ? (settings.active.provider as Provider) : "anthropic",
  );
  const profile = settings.providers.find((p) => p.provider === provider);
  const [key, setKey] = useState("");
  const [sessionOnly, setSessionOnly] = useState(!settings.secureStorage);
  const [models, setModels] = useState<CodingModel[] | null>(null);
  const [modelId, setModelId] = useState(profile?.modelId ?? "");
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [check, setCheck] = useState<TestConnectionResult | null>(null);
  const configured = Boolean(profile && ["saved", "session", "verified"].includes(profile.credentialState));

  useEffect(() => {
    setModelId(profile?.modelId ?? "");
    setModels(null);
    setCheck(null);
    setError(null);
  }, [provider, profile?.modelId]);

  useEffect(() => {
    if (!configured) return;
    const ctrl = new AbortController();
    codingApi
      .models(session.accessToken, provider, ctrl.signal)
      .then((r) => setModels(r.models))
      .catch((err) => !ctrl.signal.aborted && setError(describeCodingError(err)));
    return () => ctrl.abort();
  }, [configured, provider, session.accessToken]);

  async function save(e: SubmitEvent) {
    e.preventDefault();
    if (!key.trim()) return;
    setBusy("save");
    setError(null);
    const value = key.trim();
    setKey(""); // never kept in component state longer than the request
    try {
      await codingApi.putCredential(session.accessToken, provider, value, sessionOnly, modelId);
      await codingStore.loadSettings(session.accessToken);
    } catch (err) {
      setError(describeCodingError(err));
    } finally {
      setBusy(null);
    }
  }

  async function remove() {
    setBusy("remove");
    setError(null);
    try {
      const res = await codingApi.deleteCredential(session.accessToken, provider);
      if (res.runsStopped) setError(`Removed. ${res.runsStopped} running turn(s) using this key were stopped.`);
      await codingStore.loadSettings(session.accessToken);
    } catch (err) {
      setError(describeCodingError(err));
    } finally {
      setBusy(null);
    }
  }

  async function test() {
    setBusy("test");
    setError(null);
    try {
      setCheck(await codingApi.testConnection(session.accessToken, provider, modelId));
      await codingStore.loadSettings(session.accessToken);
    } catch (err) {
      setError(describeCodingError(err));
    } finally {
      setBusy(null);
    }
  }

  if (!settings.hostedEnabled) return <Notice>Hosted providers are turned off on this Atlas server.</Notice>;

  return (
    <div className="space-y-6">
      <label className="block">
        <span className="label">Provider</span>
        <select className="field" value={provider} onChange={(e) => setProvider(e.target.value as Provider)}>
          {HOSTED_PROVIDERS.map((p) => (
            <option key={p} value={p}>
              {settings.providers.find((x) => x.provider === p)?.displayName ?? p}
            </option>
          ))}
        </select>
      </label>

      <p className="text-sm text-ink-dim">
        Key: <span className="text-ink">{profile?.credentialState ?? "none"}</span>
        {profile?.sessionExpiresAt && <> until {new Date(profile.sessionExpiresAt).toLocaleString()}</>}
        {profile?.lastErrorCode && <span className="ml-2 text-danger">last check: {profile.lastErrorCode}</span>}. Keys are sent to the
        Atlas server once and never shown again. {settings.storageDescription}
      </p>

      <form onSubmit={save} className="space-y-4" autoComplete="off">
        <label className="block">
          <span className="label">{configured ? "Replace API key" : "API key"}</span>
          <input
            className="field font-mono"
            type="password"
            name="coding-api-key"
            autoComplete="off"
            spellCheck={false}
            value={key}
            onChange={(e) => setKey(e.target.value)}
            maxLength={512}
            aria-describedby="key-help"
          />
        </label>
        <p id="key-help" className="text-xs text-ink-faint">
          Not stored in this browser. Requests go from the Atlas server to the provider's fixed API address only.
        </p>
        <label className="flex items-center gap-3 text-sm">
          <input
            type="checkbox"
            checked={sessionOnly}
            disabled={!settings.secureStorage}
            onChange={(e) => setSessionOnly(e.target.checked)}
          />
          Keep only for this session (forgotten after a few hours or a server restart)
          {!settings.secureStorage && " (no secure storage is available, so this is required)"}
        </label>
        <div className="flex flex-wrap gap-4">
          <button type="submit" className="btn btn-solid" disabled={!key.trim() || busy !== null}>
            {busy === "save" ? "Saving" : "Save key"}
          </button>
          {configured && (
            <>
              <button type="button" className="btn" disabled={busy !== null} onClick={test}>
                {busy === "test" ? "Checking" : "Check key"}
              </button>
              <button type="button" className="btn" disabled={busy !== null} onClick={remove}>
                Remove key
              </button>
            </>
          )}
        </div>
      </form>

      {check && (
        <Notice tone={check.ok ? "info" : "danger"}>
          {check.ok ? "The key works." : `Check failed (${check.category}).`} {check.message}{" "}
          {check.billable ? "This check was billed." : "This check used a free endpoint."}
        </Notice>
      )}

      {configured && (
        <div>
          <label className="block">
            <span className="label">Model</span>
            <select className="field" value={modelId} onChange={(e) => setModelId(e.target.value)} disabled={!models}>
              {!models && <option value={modelId}>{modelId || "Loading models"}</option>}
              {models?.map((m) => (
                <option key={m.modelId} value={m.modelId}>
                  {m.displayName || m.modelId}
                  {m.recommended ? " (recommended)" : ""}
                  {m.contextTokens ? ` · ${Math.round(m.contextTokens / 1000)}k context` : ""}
                </option>
              ))}
            </select>
          </label>
          {provider === "anthropic" && ANTHROPIC_FALLBACK_MODELS.includes(modelId) && (
            <p className="mt-3 text-xs text-ink-dim">
              Server-side refusal fallback is on for this model: if Anthropic's safety classifiers decline a request, Anthropic may answer
              with a fallback model instead. Atlas shows which model answered.
            </p>
          )}
          <p className="mt-3 text-xs text-ink-dim">
            Using a hosted model is billed to your provider account. Each workspace must allow this provider before any of its code is sent.
          </p>
          <UseButton settings={settings} provider={provider} modelId={modelId} disabled={!profile?.ready} />
        </div>
      )}
      {error && <Notice tone="danger">{error}</Notice>}
    </div>
  );
}

/** The compact switcher in the Coding header: every ready provider's remembered model. */
export function ModelSwitcher({ settings, onOpenSettings }: { settings: CodingSettings; onOpenSettings: () => void }) {
  const session = useSession();
  const [error, setError] = useState<string | null>(null);
  const ready = settings.providers.filter((p) => p.ready);
  const current = settings.active.provider ? `${settings.active.provider}|${settings.active.modelId}` : "";

  async function change(value: string) {
    if (value === "__settings") {
      onOpenSettings();
      return;
    }
    const [provider, modelId] = value.split("|") as [Provider, string];
    setError(null);
    try {
      codingStore.setSettings(await codingApi.setActive(session.accessToken, provider, modelId, settings.active.version));
    } catch (err) {
      setError(describeCodingError(err));
      void codingStore.loadSettings(session.accessToken);
    }
  }

  return (
    <div className="flex items-center gap-3">
      <label className="sr-only" htmlFor="model-switcher">
        Active coding model
      </label>
      <select
        id="model-switcher"
        className="max-w-[22rem] border border-rule-strong bg-base px-2 py-1 font-mono text-xs"
        value={current}
        onChange={(e) => void change(e.target.value)}
      >
        {!current && <option value="">Choose a model</option>}
        {current && !ready.some((p) => `${p.provider}|${p.modelId}` === current) && (
          <option value={current}>{settings.active.label} (not ready)</option>
        )}
        {ready.map((p) => (
          <option key={p.provider} value={`${p.provider}|${p.modelId}`}>
            {p.displayName} · {p.modelId}
          </option>
        ))}
        <option value="__settings">Settings…</option>
      </select>
      {error && (
        <span role="alert" className="text-xs text-danger">
          {error}
        </span>
      )}
    </div>
  );
}
