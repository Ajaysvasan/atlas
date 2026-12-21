"""CL-04: the developer's own Markdown configuration from .atlas/, loaded deliberately and with provenance.

Only these files are read: .atlas/config.md, instructions.md, conventions.md
and .atlas/skills/*.md, each bounded. They shape the prompt as project
conventions; they cannot grant tools, widen paths or approve anything, and
the prompt says so. Skills are included only when the task mentions them.
"""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List

from coding_layer import paths
from coding_layer.common import sha256_bytes
from coding_layer.errors import CodingError

FILES = ("config.md", "instructions.md", "conventions.md")
MAX_FILE_BYTES = 16 * 1024
MAX_SKILLS = 3
MAX_SKILL_FILES = 50
_WORD = re.compile(r"[a-z0-9]{4,}")


@dataclass(frozen=True)
class Instruction:
    path: str
    sha256: str
    text: str
    kind: str                           # project or skill


def load(root: Path | None, task: str) -> List[Instruction]:
    if root is None:
        return []
    found: List[Instruction] = []
    for name in FILES:
        item = _read(root, f".atlas/{name}", "project")
        if item:
            found.append(item)
    skills_dir = root / ".atlas" / "skills"
    if skills_dir.is_dir() and not skills_dir.is_symlink():
        words = set(_WORD.findall(task.lower()))
        scored = []
        for path in sorted(skills_dir.glob("*.md"))[:MAX_SKILL_FILES]:
            stem_words = set(_WORD.findall(path.stem.lower().replace("-", " ").replace("_", " ")))
            overlap = len(words & stem_words)
            if overlap:
                scored.append((-overlap, path.name))
        for _score, name in sorted(scored)[:MAX_SKILLS]:
            item = _read(root, f".atlas/skills/{name}", "skill")
            if item:
                found.append(item)
    return found


def _read(root: Path, relative: str, kind: str) -> Instruction | None:
    try:
        data = paths.read_bytes(root, relative, MAX_FILE_BYTES)
    except CodingError:
        return None
    except OSError:
        return None
    text = data.decode("utf-8", errors="replace").strip()
    if not text:
        return None
    return Instruction(relative, sha256_bytes(data), text, kind)
