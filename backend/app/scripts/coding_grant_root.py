"""Grant (or revoke) a projects folder for one Atlas account's Coding section.

    uv run --no-sync python scripts/coding_grant_root.py --user <user-id> /path/to/projects
    uv run --no-sync python scripts/coding_grant_root.py --user <user-id> --list
    uv run --no-sync python scripts/coding_grant_root.py --user <user-id> --revoke <root-id>

This is the only way a folder on this machine becomes reachable from Coding:
it runs locally, by whoever can run Atlas, never from the browser. The user
id is shown in Coding settings (it is the account's JWT subject). Inside a
granted folder the account can open existing projects and create new ones;
nothing outside it is reachable. Do not grant your home directory or a whole
disk (refused), and prefer a dedicated projects folder.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from coding_layer.common import is_user  # noqa: E402
from coding_layer.errors import CodingError  # noqa: E402
from coding_layer.settings import CodingSettings  # noqa: E402
from coding_layer.store import CodingStore  # noqa: E402
from coding_layer.workspaces import WorkspaceManager  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--user", required=True, help="the Atlas user id shown in Coding settings")
    parser.add_argument("folder", nargs="?", help="the projects folder to grant")
    parser.add_argument("--name", help="a display name (default: the folder's name)")
    parser.add_argument("--list", action="store_true", help="list this account's granted folders")
    parser.add_argument("--revoke", metavar="ROOT_ID", help="revoke a granted folder")
    args = parser.parse_args(argv)
    if not is_user(args.user):
        print("That is not a valid user id.", file=sys.stderr)
        return 2
    settings = CodingSettings.from_environment()
    store = CodingStore(settings.database)
    store.migrate()
    manager = WorkspaceManager(store, settings)
    try:
        if args.list:
            for root in manager.roots(args.user):
                state = "available" if root["available"] else "missing"
                print(f"{root['root_id']}  {root['display_name']}  {root['canonical_path']}  ({state})")
            return 0
        if args.revoke:
            if manager.revoke_root(args.user, args.revoke):
                print("Revoked.")
                return 0
            print("No such granted folder for that user.", file=sys.stderr)
            return 1
        if not args.folder:
            parser.error("give a folder, --list or --revoke")
        root = manager.grant_root(args.user, Path(args.folder).expanduser(), args.name)
        print(f"Granted {root['canonical_path']} as '{root['display_name']}' (root {root['root_id']}).")
        return 0
    except CodingError as error:
        print(error.message, file=sys.stderr)
        return 1
    finally:
        store.close()


if __name__ == "__main__":
    sys.exit(main())
