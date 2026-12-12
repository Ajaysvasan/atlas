"""Create the secrets the Java API and the Python pipeline share, once, on any platform.

    uv run python scripts/make_secrets.py            # fill in whatever is missing
    uv run python scripts/make_secrets.py --rotate   # new values for both (signs everyone out)

Writes ~/.config/atlas/secrets.env (or $ATLAS_SECRETS_FILE) as plain KEY=value
lines, owner-only, which both services read directly, so nothing needs
`source`. Values already there are kept, and an older `export KEY="..."` file
is rewritten in the plain form. Values are never printed.
"""

import argparse
import base64
import binascii
import os
import secrets
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from portability.files import replace  # noqa: E402
from portability.secrets_file import read_env_file, secrets_path  # noqa: E402

JWT = "ATLAS_JWT_SECRET"
TOKEN = "ATLAS_GRPC_SERVICE_TOKEN"
JWT_MIN_BYTES = 32      # JwtConfig.MIN_KEY_BYTES
TOKEN_MIN_CHARS = 16    # grpc_server/settings.py


def jwt_usable(value: str | None) -> bool:
    try:
        return value is not None and len(base64.b64decode(value, validate=True)) >= JWT_MIN_BYTES
    except (binascii.Error, ValueError):
        return False


def token_usable(value: str | None) -> bool:
    return value is not None and len(value) >= TOKEN_MIN_CHARS


def fill(values: dict, rotate: bool) -> list:
    """Generate what is missing, unusable, or everything when rotating; returns the keys made."""
    made = []
    if rotate or not jwt_usable(values.get(JWT)):
        values[JWT] = base64.b64encode(secrets.token_bytes(48)).decode("ascii")
        made.append(JWT)
    if rotate or not token_usable(values.get(TOKEN)):
        values[TOKEN] = secrets.token_hex(32)
        made.append(TOKEN)
    return made


def write(path: Path, values: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = path.with_name(f".{path.name}.tmp")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as out:
        out.write("# Shared by the Atlas Java API and Python pipeline. Keep private.\n")
        for key, value in values.items():
            out.write(f"{key}={value}\n")
    replace(temporary, path)
    if sys.platform != "win32":
        os.chmod(path, 0o600)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Create the secrets both Atlas services share")
    parser.add_argument("--rotate", action="store_true", help="replace both values (signs every user out)")
    parser.add_argument("--path", type=Path, default=None, help="where to write (default: %(default)s)")
    args = parser.parse_args(argv)
    path = args.path or secrets_path()
    values = read_env_file(path)
    made = fill(values, args.rotate)
    write(path, values)
    kept = [key for key in (JWT, TOKEN) if key not in made]
    print(f"Secrets file: {path}")
    print(f"  created: {', '.join(made) or 'nothing'}")
    print(f"  kept:    {', '.join(kept) or 'nothing'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
