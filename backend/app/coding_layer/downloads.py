"""CL-08: verified, resumable downloads of the manifest's local model, started only by an explicit request.

One transfer per model file is shared by every account that asked for it;
each account sees its own record and may cancel only that record (the
transfer stops when nobody is waiting for it). The file is written to a
.part beside its destination, resumed with an HTTP Range request, checked
against the manifest's size and SHA-256, and only then renamed into place.
Redirects are followed by hand and only to Hugging Face's own hosts.
"""

import hashlib
import json
import os
import shutil
import threading
from pathlib import Path
from typing import Callable, Dict
from urllib.parse import urljoin, urlsplit

from coding_layer.common import is_client_id, new_id, now
from coding_layer.errors import Conflict, Invalid, NotFound, StorageFull
from coding_layer.local_models import LocalModel
from coding_layer.settings import CodingSettings
from coding_layer.store import CodingStore
from config import get_logger

logger = get_logger(__name__)

CHUNK = 1024 * 1024
HEADROOM = 256 * 1024 * 1024
MAX_REDIRECTS = 5
ACTIVE = ("queued", "downloading", "verifying")
RESUMABLE = ("failed", "cancelled")


def allowed_url(url: str) -> bool:
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    return parts.scheme == "https" and (host == "huggingface.co" or host.endswith(".huggingface.co")
                                        or host.endswith(".hf.co"))


def _http_client():
    import httpx

    return httpx.Client(follow_redirects=False, timeout=httpx.Timeout(30.0, read=60.0))


class Transfer:
    def __init__(self, model: LocalModel) -> None:
        self.model = model
        self.stop = threading.Event()
        self.bytes_done = 0
        self.state = "queued"
        self.thread: threading.Thread | None = None


class DownloadManager:
    def __init__(self, store: CodingStore, settings: CodingSettings, manifest: Dict[str, LocalModel],
                 http_factory: Callable = _http_client) -> None:
        self.store = store
        self.settings = settings
        self.manifest = manifest
        self.http_factory = http_factory
        self.__transfers: Dict[str, Transfer] = {}
        self.__lock = threading.Lock()

    # ------------------------------------------------------------------ files

    def final_path(self, model: LocalModel) -> Path:
        return self.settings.models_dir / model.file

    def _marker(self, model: LocalModel) -> Path:
        return self.settings.models_dir / f"{model.file}.verified.json"

    def installed(self, model: LocalModel) -> bool:
        """True when the file is present and matches what was verified (size, mtime and the manifest hash)."""
        path = self.final_path(model)
        try:
            info = os.stat(path)
            marker = json.loads(self._marker(model).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        return (marker.get("sha256") == model.sha256 and marker.get("size") == info.st_size == model.size
                and marker.get("mtime_ns") == info.st_mtime_ns)

    def verify_existing(self, model: LocalModel) -> bool:
        """Hashes a file someone placed by hand; records it when it matches the manifest."""
        path = self.final_path(model)
        if not path.is_file() or path.stat().st_size != model.size:
            return False
        if _sha256(path) != model.sha256:
            return False
        self._write_marker(model)
        return True

    def _write_marker(self, model: LocalModel) -> None:
        info = os.stat(self.final_path(model))
        temporary = self._marker(model).with_suffix(".tmp")
        temporary.write_text(json.dumps({"sha256": model.sha256, "size": info.st_size, "mtime_ns": info.st_mtime_ns,
                                         "revision": model.revision, "verified_at": now()}), encoding="utf-8")
        os.replace(temporary, self._marker(model))

    # ------------------------------------------------------------------ records

    def _row(self, user_id: str, download_id: str) -> Dict:
        row = self.store.one("SELECT * FROM coding_downloads WHERE download_id = ? AND user_id = ?",
                             (download_id, user_id))
        if row is None:
            raise NotFound("download")
        transfer = self.__transfers.get(row["model_key"])
        if row["state"] in ACTIVE and transfer is not None:
            row["bytes_done"] = transfer.bytes_done
            row["state"] = transfer.state if transfer.state in ACTIVE else row["state"]
        return row

    def status(self, user_id: str, download_id: str) -> Dict:
        return self._row(user_id, download_id)

    def latest(self, user_id: str, model_key: str) -> Dict | None:
        row = self.store.one("SELECT download_id FROM coding_downloads WHERE user_id = ? AND model_key = ? "
                             "ORDER BY started_at DESC LIMIT 1", (user_id, model_key))
        return self._row(user_id, row["download_id"]) if row else None

    def start(self, user_id: str, model_key: str, client_request_id: str | None = None) -> Dict:
        model = self.manifest.get(model_key)
        if model is None:
            raise Invalid("That model is not in Atlas's reviewed local model list.")
        if client_request_id:
            if not is_client_id(client_request_id):
                raise Invalid("client_request_id is malformed.")
            again = self.store.one("SELECT download_id FROM coding_downloads WHERE user_id = ? AND client_request_id = ?",
                                   (user_id, client_request_id))
            if again:
                return self._row(user_id, again["download_id"])
        active = self.store.one(f"SELECT download_id FROM coding_downloads WHERE user_id = ? AND model_key = ? AND "
                                f"state IN {ACTIVE}", (user_id, model_key))
        if active:
            return self._row(user_id, active["download_id"])
        download_id = new_id()
        self.store.execute(
            "INSERT INTO coding_downloads (download_id, user_id, model_key, state, bytes_total, client_request_id, "
            "started_at) VALUES (?,?,?,?,?,?,?)",
            (download_id, user_id, model_key, "queued", model.size, client_request_id, now()))
        self._ensure_transfer(model)
        return self._row(user_id, download_id)

    def retry(self, user_id: str, download_id: str) -> Dict:
        row = self._row(user_id, download_id)
        if row["state"] in ACTIVE or row["state"] == "installed":
            return row
        if row["state"] not in RESUMABLE:
            raise Conflict("That download cannot be retried.")
        self.store.execute("UPDATE coding_downloads SET state = 'queued', error_code = '', message = '', "
                           "finished_at = NULL WHERE download_id = ?", (download_id,))
        self._ensure_transfer(self.manifest[row["model_key"]])
        return self._row(user_id, download_id)

    def cancel(self, user_id: str, download_id: str) -> Dict:
        row = self._row(user_id, download_id)
        if row["state"] not in ACTIVE:
            return row
        self.store.execute("UPDATE coding_downloads SET state = 'cancelled', message = ?, finished_at = ? "
                           "WHERE download_id = ?",
                           ("Cancelled. The partial file is kept so a retry resumes.", now(), download_id))
        waiting = self.store.one(f"SELECT COUNT(*) AS n FROM coding_downloads WHERE model_key = ? AND state IN {ACTIVE}",
                                 (row["model_key"],))["n"]
        if not waiting:
            transfer = self.__transfers.get(row["model_key"])
            if transfer is not None:
                transfer.stop.set()
        return self._row(user_id, download_id)

    def recover(self) -> int:
        """Records left active by a stopped process become failed with DOWNLOAD_INTERRUPTED (and resumable)."""
        return self.store.execute(f"UPDATE coding_downloads SET state = 'failed', error_code = 'DOWNLOAD_INTERRUPTED', "
                                  f"message = ?, finished_at = ? WHERE state IN {ACTIVE}",
                                  ("Atlas stopped during the download; retry to resume.", now()))

    def wait(self, model_key: str, timeout: float = 30.0) -> None:
        transfer = self.__transfers.get(model_key)
        if transfer is not None and transfer.thread is not None:
            transfer.thread.join(timeout)

    # ------------------------------------------------------------------ transfer

    def _ensure_transfer(self, model: LocalModel) -> None:
        with self.__lock:
            current = self.__transfers.get(model.key)
            if current is not None and current.thread is not None and current.thread.is_alive():
                return
            transfer = Transfer(model)
            self.__transfers[model.key] = transfer
            transfer.thread = threading.Thread(target=self._run, args=(transfer,), name=f"coding-download-{model.key[:20]}",
                                               daemon=True)
            transfer.thread.start()

    def _finish(self, model: LocalModel, state: str, code: str = "", message: str = "") -> None:
        self.store.execute(
            f"UPDATE coding_downloads SET state = ?, error_code = ?, message = ?, finished_at = ?, "
            f"bytes_done = CASE WHEN ? = 'installed' THEN bytes_total ELSE bytes_done END "
            f"WHERE model_key = ? AND state IN {ACTIVE}", (state, code, message, now(), state, model.key))

    def _progress(self, transfer: Transfer, state: str) -> None:
        transfer.state = state
        self.store.execute(f"UPDATE coding_downloads SET state = ?, bytes_done = ? WHERE model_key = ? AND state IN {ACTIVE}",
                           (state, transfer.bytes_done, transfer.model.key))

    def _run(self, transfer: Transfer) -> None:
        model = transfer.model
        try:
            self._transfer(transfer)
        except StorageFull as error:
            self._finish(model, "failed", error.code, error.message)
        except _Stopped:
            transfer.state = "cancelled"
        except _Failed as error:
            self._finish(model, "failed", error.code, error.message)
        except Exception as error:
            logger.warning("Model download failed: %s", error.__class__.__name__)
            self._finish(model, "failed", "DOWNLOAD_NETWORK",
                         "The download stopped (network or server problem). Retry to resume from where it stopped.")
        finally:
            if transfer.state not in ("installed", "cancelled"):
                transfer.state = "failed"

    def _transfer(self, transfer: Transfer) -> None:
        model = transfer.model
        directory = self.settings.models_dir
        directory.mkdir(parents=True, exist_ok=True)
        final, part = self.final_path(model), directory / f"{model.file}.part"
        if self.installed(model):
            transfer.bytes_done = model.size
            transfer.state = "installed"
            self._finish(model, "installed", message="Already installed and verified.")
            return
        if final.exists():
            self._progress(transfer, "verifying")
            if self.verify_existing(model):
                transfer.bytes_done = model.size
                transfer.state = "installed"
                self._finish(model, "installed", message="An existing file matched the manifest.")
                return
            os.replace(final, directory / f"{model.file}.mismatch")
        offset = part.stat().st_size if part.exists() else 0
        if offset > model.size:
            part.unlink()
            offset = 0
        free = shutil.disk_usage(directory).free
        if free < model.size - offset + HEADROOM:
            raise StorageFull(f"Not enough free disk space: {(model.size - offset + HEADROOM) / 1e9:.1f} GB needed, "
                              f"{free / 1e9:.1f} GB free.")
        transfer.bytes_done = offset
        if offset:
            self.store.execute(f"UPDATE coding_downloads SET resumed = 1 WHERE model_key = ? AND state IN {ACTIVE}",
                               (model.key,))
        self._progress(transfer, "downloading")
        if offset < model.size:
            self._fetch(transfer, part, offset)
        self._progress(transfer, "verifying")
        if part.stat().st_size != model.size:
            raise _Failed("DOWNLOAD_SIZE_MISMATCH", "The downloaded file has the wrong size; retry to resume.")
        digest = _sha256(part, transfer.stop)
        if digest != model.sha256:
            part.unlink()
            raise _Failed("CHECKSUM_MISMATCH", "The downloaded file did not match the expected SHA-256 and was "
                                               "deleted. Retry to download it again.")
        os.replace(part, final)
        self._write_marker(model)
        transfer.state = "installed"
        self._finish(model, "installed", message="Downloaded and verified (SHA-256 matched).")
        logger.info("Local coding model %s downloaded and verified", model.key)

    def _fetch(self, transfer: Transfer, part: Path, offset: int) -> None:
        model = transfer.model
        url = model.url
        with self.http_factory() as client:
            for _ in range(MAX_REDIRECTS + 1):
                if not allowed_url(url):
                    raise _Failed("DOWNLOAD_ORIGIN", "The download was redirected to a host Atlas does not trust.")
                headers = {"Range": f"bytes={offset}-"} if offset else {}
                with client.stream("GET", url, headers=headers) as response:
                    if response.status_code in (301, 302, 303, 307, 308):
                        location = response.headers.get("location", "")
                        url = urljoin(url, location)
                        continue
                    if response.status_code == 416 and offset == model.size:
                        return
                    if response.status_code == 200 and offset:
                        offset = 0          # the server ignored Range: start over
                        transfer.bytes_done = 0
                    elif response.status_code not in (200, 206):
                        raise _Failed("DOWNLOAD_HTTP", f"The download server answered {response.status_code}; retry later.")
                    length = response.headers.get("content-length")
                    if length is not None and int(length) + offset != model.size:
                        raise _Failed("DOWNLOAD_SIZE_MISMATCH", "The server offered a file of an unexpected size.")
                    with open(part, "r+b" if offset else "wb") as handle:
                        handle.seek(offset)
                        handle.truncate()
                        written = offset
                        for chunk in response.iter_bytes(CHUNK):
                            if transfer.stop.is_set():
                                handle.flush()
                                raise _Stopped()
                            written += len(chunk)
                            if written > model.size:
                                raise _Failed("DOWNLOAD_SIZE_MISMATCH", "The server sent more data than expected.")
                            handle.write(chunk)
                            transfer.bytes_done = written
                            if written % (64 * CHUNK) < len(chunk):
                                self._progress(transfer, "downloading")
                        handle.flush()
                        os.fsync(handle.fileno())
                    return
            raise _Failed("DOWNLOAD_ORIGIN", "Too many redirects.")


class _Stopped(Exception):
    pass


class _Failed(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _sha256(path: Path, stop: threading.Event | None = None) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            if stop is not None and stop.is_set():
                raise _Stopped()
            block = handle.read(4 * CHUNK)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()
