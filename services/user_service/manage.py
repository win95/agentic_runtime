"""Admin CLI for bot permissions (run inside the user-service container).

    python -m services.user_service.manage list
    python -m services.user_service.manage grant <email> <permission> [...]
    python -m services.user_service.manage revoke <email> <permission> [...]

Permissions: crm_admin, ops_alert, crm_notify. (Who may use Agent_CRM is the
CRM Staff table, not a permission here.)
"""

from __future__ import annotations

import sys

from services.user_service import permissions as perms
from services.user_service.db import SessionLocal
from services.user_service.models import PERMISSIONS


def main(argv: list[str]) -> int:
    if not argv or argv[0] not in ("list", "grant", "revoke"):
        print(__doc__)
        return 2
    db = SessionLocal()
    try:
        if argv[0] == "list":
            for name, users in perms.holders(db).items():
                print(f"{name:12} {PERMISSIONS[name]}")
                for u in users:
                    print(f"    - {u['email']} {u['display_name']}")
            return 0
        if len(argv) < 3:
            print(__doc__)
            return 2
        email, names = argv[1], argv[2:]
        for name in names:
            if argv[0] == "grant":
                user = perms.grant(db, email, name, granted_by="cli")
                print(f"granted {name} -> {user.email}")
            else:
                print(f"revoke {name} -> {email}: {perms.revoke(db, email, name)}")
        return 0
    except perms.PermissionError_ as exc:
        print(f"error: {exc}")
        return 1
    finally:
        db.close()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
