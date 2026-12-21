"""CL-08: the reviewed local model manifest, hardware facts and the recommendation built from them.

The manifest (local_models.json) pins a repository revision, file, size,
SHA-256 and licence; nothing outside it is ever downloaded. Hardware facts
are read without privileges and reported with how they were measured.
"""

import json
import os
import platform
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

from coding_layer.errors import CodingError

MANIFEST = Path(__file__).with_name("local_models.json")
GIB = 1024 ** 3


@dataclass(frozen=True)
class LocalModel:
    key: str
    display_name: str
    repository: str
    revision: str
    file: str
    url: str
    size: int
    sha256: str
    license: str
    license_url: str
    context_tokens: int
    max_output_tokens: int
    threads: int
    min_available_ram_gb: float
    notes: str = ""


def load_manifest(path: Path = MANIFEST) -> Dict[str, LocalModel]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != 1:
        raise CodingError("The local model manifest has an unsupported version.")
    models = {}
    for entry in data["models"]:
        model = LocalModel(**entry)
        if len(model.sha256) != 64 or not model.url.startswith("https://huggingface.co/") or model.size <= 0:
            raise CodingError("The local model manifest has an invalid entry.")
        models[model.key] = model
    if data["default"] not in models:
        raise CodingError("The local model manifest names a missing default.")
    return models


def default_key(path: Path = MANIFEST) -> str:
    return json.loads(path.read_text(encoding="utf-8"))["default"]


def _cpu_name() -> str:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def hardware_facts(models_dir: Path) -> List[Dict[str, str]]:
    """(name, value, source) facts; the GPU fact says whether llama.cpp itself can offload."""
    facts = [{"name": "CPU", "value": f"{_cpu_name()} ({os.cpu_count() or 0} logical cores)", "source": "operating system"}]
    try:
        import psutil

        memory = psutil.virtual_memory()
        facts.append({"name": "Memory", "value": f"{memory.total / GIB:.1f} GiB total, {memory.available / GIB:.1f} GiB available now",
                      "source": "psutil"})
    except Exception:
        facts.append({"name": "Memory", "value": "unknown", "source": "psutil unavailable"})
    try:
        from inference import devices

        offload = devices.llama_gpu_offload()
        facts.append({"name": "GPU offload", "value": "available to llama.cpp" if offload else
                      "not available (CPU inference)", "source": "llama_supports_gpu_offload()"})
    except Exception:
        facts.append({"name": "GPU offload", "value": "unknown", "source": "llama.cpp not importable"})
    target = models_dir if models_dir.exists() else next((p for p in models_dir.parents if p.exists()), Path("/"))
    try:
        free = shutil.disk_usage(target).free
        facts.append({"name": "Free disk", "value": f"{free / GIB:.1f} GiB where models are stored", "source": "disk usage"})
    except OSError:
        pass
    return facts


def available_ram_gb() -> float | None:
    try:
        import psutil

        return psutil.virtual_memory().available / GIB
    except Exception:
        return None


def recommendation(models_dir: Path, model: LocalModel) -> Dict:
    ram = available_ram_gb()
    warnings = []
    if ram is not None and ram < model.min_available_ram_gb:
        warnings.append(f"Only {ram:.1f} GiB of memory is free now; the model needs about "
                        f"{model.min_available_ram_gb:.1f} GiB. Close other programs before loading it.")
    reason = ("A 3B coding model is the largest that fits beside Atlas's resident thinking model on a 15 GiB "
              "machine: a 7B model measured 8.5 GB peak RSS here, too much with the thinking model loaded. "
              "It runs on the CPU when the GPU is unavailable, and offloads all layers when llama.cpp can. "
              "It is a small model: expect simple, focused edits, not large refactors.")
    return {"model": model, "facts": hardware_facts(models_dir), "reason": reason, "warnings": warnings}
