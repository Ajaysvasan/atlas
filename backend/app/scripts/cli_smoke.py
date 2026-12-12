"""Drive the real CLI through plain stdin, twice, as two separate processes.

    uv run --no-sync python scripts/cli_smoke.py [user]

The second run is a restart that resumes the first run's conversation. Uses
the real model, database and corpus; conversations are created for the given
user (default atlas-e2e) so they are easy to find and remove. Runs the same on
Linux, macOS and Windows.
"""

import os
import subprocess
import sys
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))


def run_cli(user: str, lines: list) -> None:
    """One `main.py start`, fed `lines` on stdin; its output goes straight to this console."""
    command = [sys.executable, "main.py", "--no-acquire", "--user", user, "start"]
    environment = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    subprocess.run(command, input="\n".join(lines) + "\n", text=True, encoding="utf-8",
                   cwd=APP, env=environment, check=True)


def latest_conversation(user: str) -> str:
    from memory.conversation_registry import open_conversation_registry

    return open_conversation_registry().list(user)[0].conversation_id


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    user = argv[0] if argv else "atlas-e2e"

    print("=== run 1: new conversation, status commands ===", flush=True)
    run_cli(user, [
        "status --time",
        "status --retries",
        "How does write-ahead logging help crash recovery?",
        "status --time",
        "status --retries",
        "status",
        "exit",
    ])

    conversation = latest_conversation(user)
    print(f"\n=== run 2 (restart): switch to {conversation} and continue it ===", flush=True)
    run_cli(user, [
        "switch",
        conversation,
        "And what is a checkpoint in that process?",
        "status --time",
        "exit",
    ])
    return 0


if __name__ == "__main__":
    sys.exit(main())
