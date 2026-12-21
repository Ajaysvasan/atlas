"""Drive the Coding section end to end: browser-shaped REST calls -> Java -> gRPC -> Python coding layer.

Offline and keyless unless --live is given: it uses the scripted test
provider, never a model or a hosted API, and never executes anything it writes.

    uv run --no-sync python scripts/coding_e2e.py --launch
        Starts an isolated stack in a temporary folder and removes it after: a
        throwaway PostgreSQL container (postgres:17-alpine, the image the Java
        tests use), a coding-only Python gRPC server with
        ATLAS_CODING_TEST_PROVIDER=1, and the Java jar from
        ../atlas/target (build it first: ./mvnw -o package -DskipTests). Real
        credentials, .env and the secrets file are never read.

    uv run --no-sync python scripts/coding_e2e.py --launch --live local gemini
        The same isolated stack without the scripted provider: downloads the
        local model (2.1 GB, SHA-256 verified) into models/coding_model/ through
        POST /coding/local/downloads, then runs one real turn on it; for each
        provider named, one short billed turn with the key read from that
        provider's *_API_KEY variable, sent only as a session-only credential
        through PUT /coding/providers/{p}/credential and deleted after.
        Proposals are applied in throwaway workspaces and never executed.

    uv run --no-sync python scripts/coding_e2e.py --base-url http://localhost:8080
        Drives a stack you started yourself; its Python side must run with
        ATLAS_CODING_TEST_PROVIDER=1. It writes two e2e_* users, workspaces and
        files under that server's coding data folder.
"""

import argparse
import base64
import io
import json
import os
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
import zipfile
from pathlib import Path

APP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP))

FAKE_KEY = "sk-ant-e2e-" + "x" * 24  # shaped like a key, accepted by nobody; never sent to a provider
OTHER = "00000000-0000-4000-8000-000000000000"


class Api:
    def __init__(self, base: str) -> None:
        self.base = base.rstrip("/")

    def call(self, method, path, body=None, token=None, timeout=60, raw=False):
        headers = {"Accept": "application/json"}
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        if token:
            headers["Authorization"] = f"Bearer {token}"
        request = urllib.request.Request(self.base + path, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                status, payload, out = response.status, response.read(), dict(response.headers)
        except urllib.error.HTTPError as error:
            status, payload, out = error.code, error.read(), dict(error.headers)
        if raw:
            return status, payload, out
        try:
            parsed = json.loads(payload) if payload else None
        except ValueError:
            parsed = payload.decode(errors="replace")
        return status, parsed, out


class Run:
    def __init__(self, api: Api) -> None:
        self.api = api
        self.results = []

    def check(self, name, ok, detail=""):
        self.results.append((name, bool(ok)))
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail and not ok else ""), flush=True)
        return ok

    def account(self):
        suffix = uuid.uuid4().hex[:8]
        user = {"username": f"e2e_{suffix}", "email": f"e2e.{suffix}@example.com", "password": f"e2e-password-{suffix}"}
        status, _, _ = self.api.call("POST", "/register", user)
        self.check(f"register {user['username']}", status == 201, f"{status}")
        status, body, _ = self.api.call("POST", "/login", {"email": user["email"], "password": user["password"]})
        self.check(f"login {user['username']}", status == 200, f"{status}")
        user["token"] = body["accessToken"]
        return user

    def turn(self, user, session_id, task, revision=0, version=0, attachments=None):
        body = {"clientRequestId": f"e2e-{uuid.uuid4().hex[:16]}", "task": task, "attachmentRefs": attachments or [],
                "expectedWorkspaceRevision": revision, "expectedProfileVersion": version}
        status, run, _ = self.api.call("POST", f"/coding/sessions/{session_id}/turns", body, user["token"])
        if not self.check(f"submit '{task[:40]}' is accepted (202)", status == 202, f"{status} {run}"):
            return None, []
        status, again, _ = self.api.call("POST", f"/coding/sessions/{session_id}/turns", body, user["token"])
        self.check("resubmitting the same client request id returns the same run",
                   status == 202 and again["runId"] == run["runId"] and again["deduplicated"], f"{status} {again}")
        return run, self.follow(user, run["runId"])

    def follow(self, user, run_id, timeout=60):
        after, events, deadline = 0, [], time.monotonic() + timeout
        while time.monotonic() < deadline:
            status, page, _ = self.api.call("GET", f"/coding/runs/{run_id}/events?after={after}", token=user["token"])
            if status != 200:
                self.check("poll run events", False, f"{status} {page}")
                return events
            events += page["events"]
            if page["events"]:
                after = page["events"][-1]["sequence"]
            if page["terminal"]:
                return events + [{"type": "_run", "run": page["run"]}]
            time.sleep(0.3)
        self.check("run finished in time", False)
        return events


def final_run(events):
    return next((e["run"] for e in reversed(events) if e.get("type") == "_run"), {})


def drive(api: Api, projects: Path | None, grant) -> bool:
    run = Run(api)
    status, _, _ = api.call("GET", "/coding/settings")
    run.check("coding needs a token (401)", status == 401, f"{status}")

    alice, bob = run.account(), run.account()
    token = alice["token"]

    status, settings, headers = api.call("GET", "/coding/settings", token=token)
    run.check("settings load through Java and gRPC", status == 200, f"{status} {settings}")
    run.check("coding responses are not cacheable", headers.get("Cache-Control") == "no-store", str(headers.get("Cache-Control")))
    user_id = settings["userId"]
    scripted = next((p for p in settings["providers"] if p["provider"] == "scripted"), None)
    if not run.check("the scripted test provider is offered", scripted is not None,
                     "start Python with ATLAS_CODING_TEST_PROVIDER=1"):
        return False

    status, body, _ = api.call("PUT", "/coding/settings/active",
                               {"provider": "scripted", "modelId": "scripted-v1", "expectedVersion": settings["active"]["version"]}, token)
    run.check("switch the active model without a restart", status == 200 and body["active"]["provider"] == "scripted", f"{status} {body}")
    version = body["active"]["version"]
    status, body, _ = api.call("PUT", "/coding/settings/active",
                               {"provider": "scripted", "modelId": "scripted-v1", "expectedVersion": version - 1}, token)
    run.check("a stale model switch is refused (409)", status == 409 and body["code"] in ("CODING_STALE", "PROFILE_CHANGED"), f"{status} {body}")

    # Keys are write-only. This key is fake and is never sent to a provider: saving does not call one.
    status, body, _ = api.call("PUT", "/coding/providers/anthropic/credential", {"apiKey": FAKE_KEY, "sessionOnly": True}, token)
    run.check("save a session-only key", status == 200 and body["credentialState"] == "session", f"{status} {body}")
    run.check("the saved key is not echoed", FAKE_KEY not in json.dumps(body))
    status, body, _ = api.call("GET", "/coding/settings", token=token)
    run.check("settings never return the key", FAKE_KEY not in json.dumps(body))
    status, body, _ = api.call("PUT", "/coding/providers/anthropic/credential", {"apiKey": FAKE_KEY, "userId": OTHER}, token)
    run.check("a body naming a user is refused (400)", status == 400 and "userId" in json.dumps(body), f"{status} {body}")
    status, body, _ = api.call("DELETE", "/coding/providers/anthropic/credential", token=token)
    run.check("delete the key", status == 200 and body["credentialState"] == "none", f"{status} {body}")

    # A standalone workspace and a conversation in it.
    status, ws, _ = api.call("POST", "/coding/workspaces", {"kind": "standalone", "name": "e2e scratch",
                                                             "clientRequestId": f"ws-{uuid.uuid4().hex[:12]}"}, token)
    run.check("create a standalone workspace (201)", status == 201 and ws["kind"] == "standalone", f"{status} {ws}")
    status, session, _ = api.call("POST", "/coding/sessions", {"workspaceId": ws["workspaceId"], "title": "e2e"}, token)
    run.check("create a coding conversation (201)", status == 201, f"{status} {session}")
    sid = session["sessionId"]

    _, events = run.turn(alice, sid, 'create notes/hello.md with "Hello from Atlas\\n"', ws["revision"], version)
    result = final_run(events)
    run.check("the turn ends with a proposal", result.get("status") == "PROPOSED" and result.get("changesetId"), str(result))
    run.check("progress events arrive in order", [e["sequence"] for e in events if "sequence" in e] ==
              sorted(e["sequence"] for e in events if "sequence" in e) and len(events) > 2)
    run.check("the proposal is labelled not executed", any("not executed" in e.get("text", "") for e in events))
    cid = result.get("changesetId")
    status, cs, _ = api.call("GET", f"/coding/changesets/{cid}", token=token)
    run.check("the changeset is staged, not applied, never executed",
              status == 200 and cs["state"] == "pending" and cs["executed"] is False and cs["files"][0]["operation"] == "create", f"{status} {cs}")
    status, f, _ = api.call("GET", f"/coding/workspaces/{ws['workspaceId']}/file?path=notes/hello.md&sessionId={sid}", token=token)
    run.check("the pending version is viewable and labelled", status == 200 and f["pending"] and "Hello from Atlas" in f["content"], f"{status} {f}")
    status, _, _ = api.call("GET", f"/coding/workspaces/{ws['workspaceId']}/file?path=notes/hello.md", token=token)
    run.check("nothing is on disk before Apply", status in (404, 400), f"{status}")

    # Bob cannot see or act on anything of Alice's, and gets the same answer as for an unknown id.
    for path in (f"/coding/workspaces/{ws['workspaceId']}", f"/coding/sessions/{sid}", f"/coding/runs/{result.get('runId')}",
                 f"/coding/changesets/{cid}"):
        status, body, _ = api.call("GET", path, token=bob["token"])
        unknown_status, unknown, _ = api.call("GET", path.rsplit("/", 1)[0] + "/" + OTHER, token=bob["token"])
        run.check(f"another user gets not-found for {path.split('/')[2]}",
                  status == 404 and unknown_status == 404 and body["code"] == unknown["code"] == "CODING_NOT_FOUND"
                  and body["message"] == unknown["message"], f"{status} {body} / {unknown}")
    status, body, _ = api.call("POST", f"/coding/changesets/{cid}/apply", {"revision": cs["revision"]}, bob["token"])
    run.check("another user cannot apply it", status == 404, f"{status} {body}")
    status, body, _ = api.call("GET", "/coding/workspaces", token=bob["token"])
    run.check("another user's workspace list is empty", status == 200 and body["workspaces"] == [], f"{status} {body}")

    status, cs, _ = api.call("POST", f"/coding/changesets/{cid}/apply", {"revision": cs["revision"]}, token)
    run.check("Apply writes the reviewed revision", status == 200 and cs["state"] == "applied" and cs["canUndo"], f"{status} {cs}")
    status, f, _ = api.call("GET", f"/coding/workspaces/{ws['workspaceId']}/file?path=notes/hello.md", token=token)
    run.check("the file is on disk after Apply", status == 200 and f["content"] == "Hello from Atlas\n" and not f["pending"], f"{status} {f}")
    status, wsv, _ = api.call("GET", f"/coding/workspaces/{ws['workspaceId']}", token=token)
    run.check("Apply materialised the workspace and bumped its revision",
              wsv["state"] == "materialized" and wsv["revision"] > ws["revision"], str(wsv))

    _, events = run.turn(alice, sid, 'replace "Hello" with "Ahoy" in notes/hello.md', wsv["revision"], version)
    second = final_run(events)
    run.check("a second turn proposes an edit after reading the file", second.get("status") == "PROPOSED", str(second))
    status, cs2, _ = api.call("GET", f"/coding/changesets/{second.get('changesetId')}", token=token)
    run.check("its diff comes from the real file", status == 200 and "-Hello from Atlas" in cs2["files"][0]["diff"]
              and "+Ahoy from Atlas" in cs2["files"][0]["diff"], f"{status} {cs2}")
    status, body, _ = api.call("POST", f"/coding/changesets/{cs2['changesetId']}/apply", {"revision": cs2["revision"] + 1}, token)
    run.check("applying a revision you did not review is refused", status == 409, f"{status} {body}")
    status, cs2, _ = api.call("POST", f"/coding/changesets/{cs2['changesetId']}/apply", {"revision": cs2["revision"]}, token)
    run.check("apply the edit", status == 200 and cs2["state"] == "applied", f"{status} {cs2}")
    status, cs2, _ = api.call("POST", f"/coding/changesets/{cs2['changesetId']}/undo", {"revision": cs2["revision"]}, token)
    run.check("Undo restores the previous content", status == 200 and cs2["state"] == "undone", f"{status} {cs2}")
    status, f, _ = api.call("GET", f"/coding/workspaces/{ws['workspaceId']}/file?path=notes/hello.md", token=token)
    run.check("the file is back to the first version", f.get("content") == "Hello from Atlas\n", str(f))

    status, history, _ = api.call("GET", f"/coding/sessions/{sid}/history", token=token)
    run.check("history keeps both turns", status == 200 and len(history["items"]) == 2, f"{status} {history}")
    status, session, _ = api.call("GET", f"/coding/sessions/{sid}", token=token)
    run.check("current_work.md says nothing was executed", "Not executed" in session["currentWork"], session.get("currentWork", "")[:200])
    status, snap, _ = api.call("POST", f"/coding/sessions/{sid}/snapshots", {"label": "e2e"}, token)
    run.check("take a snapshot (201)", status == 201 and snap["label"] == "e2e", f"{status} {snap}")

    # Cancellation.
    status, wsv, _ = api.call("GET", f"/coding/workspaces/{ws['workspaceId']}", token=token)
    body = {"clientRequestId": f"e2e-{uuid.uuid4().hex[:16]}", "task": "slow 20 then read notes/hello.md",
            "attachmentRefs": [], "expectedWorkspaceRevision": 0, "expectedProfileVersion": 0}
    status, slow, _ = api.call("POST", f"/coding/sessions/{sid}/turns", body, token)
    run.check("start a slow turn", status == 202, f"{status} {slow}")
    time.sleep(1)
    body2 = dict(body, clientRequestId=f"e2e-{uuid.uuid4().hex[:16]}", task="read notes/hello.md")
    status, busy, headers = api.call("POST", f"/coding/sessions/{sid}/turns", body2, token)
    run.check("a second turn in the same conversation is refused with Retry-After",
              status == 429 and busy["code"] == "CODING_BUSY" and headers.get("Retry-After"), f"{status} {busy}")
    status, cancelled, _ = api.call("POST", f"/coding/runs/{slow['runId']}/cancel", {}, token)
    run.check("cancel is accepted", status == 200 and cancelled["cancelRequested"], f"{status} {cancelled}")
    events = run.follow(alice, slow["runId"], timeout=30)
    run.check("the run ends cancelled", final_run(events).get("status") == "CANCELLED", str(final_run(events)))

    # Consent and export.
    status, wsv, _ = api.call("PUT", f"/coding/workspaces/{ws['workspaceId']}/consents/anthropic", {"granted": True}, token)
    run.check("allow a hosted provider for this workspace", status == 200 and "anthropic" in wsv["consents"], f"{status} {wsv}")
    status, data, headers = api.call("GET", f"/coding/workspaces/{ws['workspaceId']}/export", token=token, raw=True)
    names = zipfile.ZipFile(io.BytesIO(data)).namelist() if status == 200 else []
    run.check("export is a zip attachment with the workspace's files",
              status == 200 and "attachment" in headers.get("Content-Disposition", "") and "notes/hello.md" in names
              and not any(n.startswith(".atlas_coding") for n in names), f"{status} {names}")

    # An existing project inside a granted folder (a throwaway one when launched).
    if projects is not None:
        grant(user_id)
        status, roots, _ = api.call("GET", "/coding/roots", token=token)
        root = roots["roots"][0] if status == 200 and roots["roots"] else None
        run.check("the granted projects folder is listed", root is not None, f"{status} {roots}")
        status, roots_b, _ = api.call("GET", "/coding/roots", token=bob["token"])
        run.check("another user does not see it", status == 200 and roots_b["roots"] == [], f"{status} {roots_b}")
        if root:
            status, entries, _ = api.call("GET", f"/coding/roots/{root['rootId']}/entries", token=token)
            run.check("browse the granted folder", status == 200 and any(e["name"] == "demo" for e in entries["entries"]), f"{status} {entries}")
            status, demo, _ = api.call("POST", "/coding/workspaces", {"kind": "existing", "rootId": root["rootId"], "path": "demo",
                                                                     "clientRequestId": f"ws-{uuid.uuid4().hex[:12]}"}, token)
            run.check("open an existing project", status == 201 and demo["kind"] == "project" and demo["hasGit"], f"{status} {demo}")
            status, hits, _ = api.call("GET", f"/coding/workspaces/{demo['workspaceId']}/search?q=def%20add", token=token)
            run.check("search the project", status == 200 and any(h["path"] == "calc.py" for h in hits["hits"]), f"{status} {hits}")
            status, tree, _ = api.call("GET", f"/coding/workspaces/{demo['workspaceId']}/tree", token=token)
            env = next((e for e in tree["entries"] if e["name"] == ".env"), None)
            run.check("secrets are listed as excluded", env is not None and env["excluded"], str(tree))
            status, body, _ = api.call("GET", f"/coding/workspaces/{demo['workspaceId']}/file?path=.env", token=token)
            run.check("an excluded file cannot be read", status in (400, 403), f"{status} {body}")
            status, body, _ = api.call("GET", f"/coding/workspaces/{demo['workspaceId']}/file?path=../../etc/passwd", token=token)
            run.check("a path outside the project is refused", status in (400, 403, 404), f"{status} {body}")
            run.check("Atlas state is kept out of git", ".atlas_coding/" in (projects / "demo" / ".git" / "info" / "exclude").read_text())

    status, body, _ = api.call("GET", "/coding/workspaces/not-a-uuid", token=token)
    run.check("a malformed id is not-found too", status == 404 and body["code"] == "CODING_NOT_FOUND", f"{status} {body}")

    failed = [name for name, ok in run.results if not ok]
    print(f"\n{len(run.results) - len(failed)} passed, {len(failed)} failed", flush=True)
    return not failed


# ------------------------------------------------------------------------------------------- live checks


LIVE_TASK = ('Create a new file greet.py containing a Python function greet(name) that returns the string '
             '"Hello, " followed by name. Keep it to that one function.')
LIVE_MODELS_DIR = APP / "models" / "coding_model"     # Config.CODING_MODELS_DIR, git-ignored
KEY_VARIABLES = {"gemini": "GEMINI_API_KEY", "anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}


def live_workspace(run, user, label):
    """A new standalone workspace and a conversation in it."""
    api, token = run.api, user["token"]
    status, ws, _ = api.call("POST", "/coding/workspaces", {"kind": "standalone", "name": f"live {label}",
                                                             "clientRequestId": f"ws-{uuid.uuid4().hex[:12]}"}, token)
    run.check(f"{label}: create a standalone workspace", status == 201, f"{status} {ws}")
    status, session, _ = api.call("POST", "/coding/sessions", {"workspaceId": ws["workspaceId"], "title": label}, token)
    return ws, session["sessionId"]


def live_follow(run, user, ws, sid, label, version, timeout):
    """One real turn; a proposal is applied (written, never run) and the file is read back."""
    api, token = run.api, user["token"]
    body = {"clientRequestId": f"live-{uuid.uuid4().hex[:16]}", "task": LIVE_TASK, "attachmentRefs": [],
            "expectedWorkspaceRevision": ws["revision"], "expectedProfileVersion": version}
    started = time.monotonic()
    status, accepted, _ = api.call("POST", f"/coding/sessions/{sid}/turns", body, token)
    if not run.check(f"{label}: the turn is accepted (202)", status == 202, f"{status} {accepted}"):
        return
    events = run.follow(user, accepted["runId"], timeout=timeout)
    elapsed = time.monotonic() - started
    result = final_run(events)
    for event in events:
        if event.get("type") != "_run":
            print(f"    {event.get('kind', '')}: {event.get('text', '')[:160]}", flush=True)
    print(f"    {label}: finished as {result.get('status')} in {elapsed:.1f}s ({result.get('message', '')})", flush=True)
    if not run.check(f"{label}: the model finished the turn", result.get("status") in ("PROPOSED", "COMPLETED"),
                     f"{result.get('status')} {result.get('errorCode')} {result.get('message')}"):
        return
    if result["status"] != "PROPOSED":
        run.check(f"{label}: the model proposed greet.py", False, "it answered without proposing a change")
        return
    status, cs, _ = api.call("GET", f"/coding/changesets/{result['changesetId']}", token=token)
    files = [f["path"] for f in cs.get("files", [])]
    run.check(f"{label}: the proposal is staged and not executed",
              status == 200 and cs["state"] == "pending" and cs["executed"] is False, f"{status} {cs}")
    run.check(f"{label}: the proposal creates greet.py", "greet.py" in files, str(files))
    status, cs, _ = api.call("POST", f"/coding/changesets/{cs['changesetId']}/apply", {"revision": cs["revision"]}, token)
    run.check(f"{label}: Apply writes it", status == 200 and cs["state"] == "applied", f"{status} {cs}")
    status, f, _ = api.call("GET", f"/coding/workspaces/{ws['workspaceId']}/file?path=greet.py", token=token)
    content = f.get("content", "") if status == 200 else ""
    print(f"    {label}: greet.py as written (not executed):\n" + "\n".join("      | " + line for line in content.splitlines()),
          flush=True)
    run.check(f"{label}: greet.py defines greet(name)", "def greet(" in content, content[:200])


def drive_live(api: Api, parts, download_timeout: int, models=None) -> tuple[bool, list]:
    """Real model, real provider: the local model downloaded through the API, and one short hosted turn per key."""
    run = Run(api)
    user = run.account()
    token = user["token"]
    keys = []
    status, settings, _ = api.call("GET", "/coding/settings", token=token)
    run.check("settings load", status == 200, f"{status} {settings}")
    version = settings["active"]["version"]

    if "local" in parts:
        status, rec, _ = api.call("GET", "/coding/local/recommendation", token=token)
        run.check("local: the recommendation reads this machine's hardware", status == 200, f"{status} {rec}")
        print(f"    local: {json.dumps(rec)[:600]}", flush=True)
        status, dl, _ = api.call("POST", "/coding/local/downloads", {"clientRequestId": f"dl-{uuid.uuid4().hex[:12]}"}, token)
        run.check("local: the download is accepted (202)", status == 202, f"{status} {dl}")
        deadline, shown = time.monotonic() + download_timeout, -1
        while status == 202 or (status == 200 and dl["state"] in ("queued", "checking", "downloading", "verifying")):
            if time.monotonic() > deadline:
                break
            time.sleep(5)
            status, dl, _ = api.call("GET", f"/coding/local/downloads/{dl['downloadId']}", token=token)
            tenth = int(10 * int(dl.get("bytesDone", 0)) / max(1, int(dl.get("bytesTotal", 1))))
            if status == 200 and (tenth != shown or dl["state"] == "verifying"):
                shown = tenth
                print(f"    local: {dl['state']} {int(dl.get('bytesDone', 0)) / 1e9:.2f} / "
                      f"{int(dl.get('bytesTotal', 0)) / 1e9:.2f} GB", flush=True)
        if run.check("local: downloaded and SHA-256 verified", status == 200 and dl["state"] == "installed", f"{status} {dl}"):
            status, test, _ = api.call("POST", "/coding/providers/local/test", {}, token)
            run.check("local: the connection check passes", status == 200 and test["ok"], f"{status} {test}")
            model_key = dl["modelKey"]
            status, body, _ = api.call("PUT", "/coding/settings/active",
                                       {"provider": "local", "modelId": model_key, "expectedVersion": version}, token)
            run.check("local: select the local model", status == 200 and body["active"]["provider"] == "local", f"{status} {body}")
            version = body["active"]["version"]
            ws, sid = live_workspace(run, user, "local")
            live_follow(run, user, ws, sid, "local", version, timeout=900)

    for provider in (p for p in parts if p != "local"):
        key = os.environ.get(KEY_VARIABLES[provider], "").strip()
        if not run.check(f"{provider}: {KEY_VARIABLES[provider]} is set in this shell", bool(key)):
            continue
        keys.append(key)
        status, body, _ = api.call("PUT", f"/coding/providers/{provider}/credential", {"apiKey": key, "sessionOnly": True}, token)
        run.check(f"{provider}: save the key (session only)", status == 200 and key not in json.dumps(body), f"{status}")
        status, test, _ = api.call("POST", f"/coding/providers/{provider}/test", {}, token)
        run.check(f"{provider}: the key check passes (models endpoint, not billed)", status == 200 and test["ok"],
                  f"{status} {test}")
        status, listed, _ = api.call("GET", f"/coding/providers/{provider}/models", token=token)
        ids = [m["modelId"] for m in listed.get("models", [])] if status == 200 else []
        run.check(f"{provider}: list models", bool(ids), f"{status} {listed}")
        model = (models or {}).get(provider) or next((m["modelId"] for m in listed.get("models", []) if m["recommended"]),
                                                     ids[0] if ids else "")
        run.check(f"{provider}: {model} is offered to this key", model in ids, str(ids))
        print(f"    {provider}: {len(ids)} models listed; using {model}", flush=True)
        status, body, _ = api.call("PUT", "/coding/settings/active",
                                   {"provider": provider, "modelId": model, "expectedVersion": version}, token)
        run.check(f"{provider}: select {model}", status == 200 and body["active"]["provider"] == provider, f"{status} {body}")
        version = body["active"]["version"]
        ws, sid = live_workspace(run, user, provider)
        body = {"clientRequestId": f"live-{uuid.uuid4().hex[:16]}", "task": LIVE_TASK, "attachmentRefs": [],
                "expectedWorkspaceRevision": ws["revision"], "expectedProfileVersion": version}
        status, refused, _ = api.call("POST", f"/coding/sessions/{sid}/turns", body, token)
        run.check(f"{provider}: nothing is sent before workspace consent (428)",
                  status == 428 and refused["code"] == "CONSENT_REQUIRED", f"{status} {refused}")
        status, ws, _ = api.call("PUT", f"/coding/workspaces/{ws['workspaceId']}/consents/{provider}", {"granted": True}, token)
        run.check(f"{provider}: allow it for this workspace", status == 200, f"{status} {ws}")
        live_follow(run, user, ws, sid, provider, version, timeout=300)
        status, body, _ = api.call("DELETE", f"/coding/providers/{provider}/credential", token=token)
        run.check(f"{provider}: delete the key", status == 200 and body["credentialState"] == "none", f"{status} {body}")

    failed = [name for name, ok in run.results if not ok]
    print(f"\n{len(run.results) - len(failed)} passed, {len(failed)} failed", flush=True)
    return not failed, keys


# ------------------------------------------------------------------------------------------- launching


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_for(check, what, timeout, procs=()):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if any(p.poll() is not None for p in procs):
            raise RuntimeError(f"A process exited while waiting for {what}; see the logs (--keep)")
        try:
            if check():
                return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"{what} did not start within {timeout}s")


def serve_coding_only() -> None:
    """The coding service alone on a loopback port, for --launch (AtlasService answers UNIMPLEMENTED)."""
    from coding_layer.service import CodingService
    from coding_layer.settings import CodingSettings
    from grpc_server.coding_servicer import CodingServicer
    from grpc_server.generated import atlas_service_pb2_grpc as pb_grpc
    from grpc_server.server import build_server
    from grpc_server.settings import GrpcSettings

    service = CodingService(CodingSettings.from_environment())
    service.recover()
    settings = GrpcSettings(service_token=os.environ["ATLAS_GRPC_SERVICE_TOKEN"], port=int(os.environ["ATLAS_GRPC_PORT"]))
    server, _port = build_server(pb_grpc.AtlasServiceServicer(), settings, coding=CodingServicer(service))
    server.start()
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    signal.signal(signal.SIGINT, lambda *_: stop.append(1))
    while not stop:
        time.sleep(0.2)
    server.stop(5).wait()
    service.close()


def child_environment() -> dict:
    """This shell's environment without Atlas settings, database settings or provider keys."""
    dropped = set(KEY_VARIABLES.values()) | {"GOOGLE_API_KEY"}
    return {k: v for k, v in os.environ.items() if not k.startswith(("ATLAS_", "DB_")) and k not in dropped}


def launch(jar: Path, keep: bool, live=(), download_timeout: int = 3600, models=None) -> bool:
    if not jar.exists():
        print(f"No Java jar at {jar}; build it with ./mvnw -o package -DskipTests in backend/atlas.", file=sys.stderr)
        return False
    runtime = shutil.which("docker") or shutil.which("podman")
    if not runtime:
        print("Needs docker or podman for the throwaway PostgreSQL.", file=sys.stderr)
        return False
    work = Path(tempfile.mkdtemp(prefix="atlas-coding-e2e-"))
    os.chmod(work, 0o700)
    token, db_password = secrets.token_urlsafe(32), secrets.token_urlsafe(16)
    grpc_port, http_port, db_port = free_port(), free_port(), free_port()
    container = f"atlas-coding-e2e-{uuid.uuid4().hex[:8]}"
    procs = []
    logs = {"python": work / "python.log", "java": work / "java.log"}
    projects = work / "projects"
    (projects / "demo" / ".git" / "info").mkdir(parents=True)
    (projects / "demo" / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
    (projects / "demo" / "calc.py").write_text("def add(a, b):\n    return a - b\n")
    (projects / "demo" / ".env").write_text("SECRET=never-sent\n")
    coding_env = {
        **child_environment(),
        "ATLAS_CODING_DIR": str(work / "coding"), "ATLAS_CODING_MODELS_DIR": str(work / "models"),
        "ATLAS_CODING_KEY_FILE": str(work / "coding.key"), "ATLAS_CODING_TEST_PROVIDER": "1",
        "ATLAS_SECRETS_FILE": str(work / "absent.env"),
    }
    if live:
        # The real provider list only, and the real models folder, so a model downloaded here stays installed.
        del coding_env["ATLAS_CODING_TEST_PROVIDER"]
        coding_env["ATLAS_CODING_MODELS_DIR"] = str(LIVE_MODELS_DIR)
    try:
        subprocess.run([runtime, "run", "-d", "--rm", "--name", container, "-e", f"POSTGRES_PASSWORD={db_password}",
                        "-e", "POSTGRES_DB=atlas_e2e", "-p", f"127.0.0.1:{db_port}:5432", "postgres:17-alpine"],
                       check=True, stdout=subprocess.DEVNULL)
        wait_for(lambda: subprocess.run([runtime, "exec", container, "pg_isready", "-U", "postgres"],
                                        capture_output=True).returncode == 0, "PostgreSQL", 60)
        procs.append(subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "--serve-coding-only"], cwd=APP,
            env={**coding_env, "ATLAS_GRPC_SERVICE_TOKEN": token, "ATLAS_GRPC_PORT": str(grpc_port)},
            stdout=logs["python"].open("w"), stderr=subprocess.STDOUT))
        java_env = {**child_environment(),
                    "ATLAS_ENV_FILE": str(work / "absent"), "ATLAS_SECRETS_FILE": str(work / "absent.env"),
                    "ATLAS_DB_URL": f"jdbc:postgresql://127.0.0.1:{db_port}/atlas_e2e", "ATLAS_DB_USER": "postgres",
                    "ATLAS_DB_PASSWORD": db_password, "ATLAS_JWT_SECRET": base64.b64encode(secrets.token_bytes(48)).decode(),
                    "ATLAS_GRPC_SERVICE_TOKEN": token, "ATLAS_GRPC_PORT": str(grpc_port), "ATLAS_HTTP_PORT": str(http_port),
                    "ATLAS_ARGON2_MEMORY_KIB": "8192", "ATLAS_ARGON2_ITERATIONS": "1"}
        procs.append(subprocess.Popen(["java", "-jar", str(jar)], env=java_env, cwd=work,
                                      stdout=logs["java"].open("w"), stderr=subprocess.STDOUT))
        base = f"http://127.0.0.1:{http_port}"
        wait_for(lambda: urllib.request.urlopen(base + "/actuator/health", timeout=2).status == 200, "The Java API", 120, procs)

        def grant(user_id):
            subprocess.run([sys.executable, "scripts/coding_grant_root.py", "--user", user_id, str(projects)], cwd=APP,
                           env=coding_env, check=True, stdout=subprocess.DEVNULL)

        keys = [FAKE_KEY]
        if live:
            ok, real_keys = drive_live(Api(base), live, download_timeout, models)
            keys += real_keys
        else:
            ok = drive(Api(base), projects, grant)
        for name, path in logs.items():
            text = path.read_text(errors="replace")
            leaked = any(k in text for k in keys) or db_password in text or token in text
            ok &= not leaked
            print(f"[{'FAIL' if leaked else 'PASS'}] the {name} log holds no key, token or password", flush=True)
        db_dump = b"".join(p.read_bytes() for p in (work / "coding").rglob("*") if p.is_file())
        clean = not any(k.encode() in db_dump for k in keys)
        ok &= clean
        print(f"[{'PASS' if clean else 'FAIL'}] the key is not stored in clear in the coding data", flush=True)
        return ok
    finally:
        for proc in reversed(procs):
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
        subprocess.run([runtime, "rm", "-f", container], capture_output=True)
        if keep:
            print(f"Kept {work}", flush=True)
        else:
            shutil.rmtree(work, ignore_errors=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--base-url", help="a running Java API whose Python side has ATLAS_CODING_TEST_PROVIDER=1")
    target.add_argument("--launch", action="store_true", help="start an isolated throwaway stack and remove it after")
    target.add_argument("--serve-coding-only", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--jar", type=Path, default=APP.parent / "atlas" / "target" / "atlas-0.0.1-SNAPSHOT.jar")
    parser.add_argument("--keep", action="store_true", help="--launch: keep the temporary folder and logs")
    parser.add_argument("--live", nargs="+", choices=("local", "gemini", "anthropic", "openai"), default=(),
                        help="--launch: real checks instead of the scripted ones -- local downloads the 2.1 GB model "
                             "into models/coding_model/; a provider name makes one short billed turn with the key "
                             "in that provider's *_API_KEY variable")
    parser.add_argument("--model", action="append", default=[], metavar="PROVIDER=MODEL",
                        help="--live: use this model instead of the provider's recommended one")
    parser.add_argument("--download-timeout", type=int, default=3600, help="--live local: seconds to wait for the download")
    args = parser.parse_args(argv)
    if args.serve_coding_only:
        serve_coding_only()
        return 0
    if args.launch:
        models = dict(item.split("=", 1) for item in args.model if "=" in item)
        return 0 if launch(args.jar, args.keep, tuple(args.live), args.download_timeout, models) else 1
    if args.live:
        parser.error("--live needs --launch")
    return 0 if drive(Api(args.base_url), None, None) else 1


if __name__ == "__main__":
    sys.exit(main())
