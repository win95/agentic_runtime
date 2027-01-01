"""Admin CLI for bot permissions and CRM authorization (inside the container).

    python -m services.user_service.manage list
    python -m services.user_service.manage grant <email> <permission> [...]
    python -m services.user_service.manage revoke <email> <permission> [...]
    python -m services.user_service.manage staff
    python -m services.user_service.manage check <requester-email> [<owner-email>]
    python -m services.user_service.manage scope <email>
    python -m services.user_service.manage roles [<email>]

Permissions: crm_admin, ops_alert, crm_notify. Who may use Agent_CRM and
whose CRM data they may see is decided by crm_authz from the Staff snapshot
(``staff`` shows it, ``check`` asks it). ``roles`` shows the Base permission
roles copied from Lark (with an email: that person's roles).
"""

from __future__ import annotations

import sys

from services.user_service import crm_authz, crm_roles, crm_staff
from services.user_service import crm_role_rules as rules_lib
from services.user_service import permissions as perms
from services.user_service.db import SessionLocal
from services.user_service.models import PERMISSIONS

COMMANDS = ("list", "grant", "revoke", "staff", "check", "scope", "roles")


def _staff(db) -> int:
    info = crm_staff.snapshot_info(db)
    print(f"Staff: {info['count']} người, đồng bộ lúc {info['synced_at'] or '(chưa đồng bộ)'}")
    print(f"BU Leader ({len(info['leaders'])}): {', '.join(info['leaders'])}")
    return 0


def _check(db, argv: list[str]) -> int:
    requester = {"email": argv[0]}
    if len(argv) == 1:
        out = crm_authz.check(db, action="use_bot", requester=requester)
        print(f"use_bot {argv[0]}: {'CHO' if out['allowed'] else 'CHẶN'} {out['reason']}")
        out = crm_authz.check(db, action="dept_summary", requester=requester)
        print(f"dept_summary {argv[0]}: {'CHO' if out['allowed'] else 'CHẶN'} {out['reason']}")
        return 0
    out = crm_authz.check(db, action="access_person", requester=requester, owner={"email": argv[1]})
    print(f"access_person {argv[0]} -> {argv[1]}: {'CHO' if out['allowed'] else 'CHẶN'} {out['reason']}")
    return 0


def _scope(db, email: str) -> int:
    sc = crm_authz.scope(db, email=email)
    print(f"Role: {', '.join(r['name'] for r in sc['roles']) or '(chưa được gán role nào)'}")
    tables = set(sc["tables"]) | set(crm_authz._known_tables(db))
    for table in sorted(tables):
        rules = rules_lib.table_rules(sc, table)
        print(f"    {table:28} {rules_lib.describe(rules) if rules else 'không có quyền'}")
    return 0


def _roles(db, argv: list[str]) -> int:
    if argv:
        sub = crm_authz.subject(db, email=argv[0])
        roles = sub.get("roles") or []
        print(f"{argv[0]}: {', '.join(r['name'] for r in roles) or '(không thuộc role nào trên Base)'}")
        return 0
    info = crm_roles.roles_info(db)
    print(f"Role trên Base: {info['count']}, đồng bộ lúc {info['synced_at'] or '(chưa đồng bộ)'}")
    for r in info["items"]:
        members = ", ".join(f"{n} {t}" for t, n in sorted(r["members"].items())) or "0"
        print(f"  {r['name']:<28} {r['role_type']:<12} thành viên: {members}")
        perms_by = {}
        for table, perm in r["tables"].items():
            perms_by.setdefault(perm or "?", []).append(table)
        for perm, tables in sorted(perms_by.items()):
            print(f"      {perm:<10} {', '.join(sorted(tables))}")
    return 0


def main(argv: list[str]) -> int:
    if not argv or argv[0] not in COMMANDS:
        print(__doc__)
        return 2
    db = SessionLocal()
    try:
        if argv[0] == "list":
            for name, users in perms.holders(db).items():
                print(f"{name:12} {PERMISSIONS.get(name, '(không còn dùng)')}")
                for u in users:
                    print(f"    - {u['email']} {u['display_name']}")
            return 0
        if argv[0] == "staff":
            return _staff(db)
        if argv[0] == "roles":
            return _roles(db, argv[1:])
        if argv[0] == "scope":
            if len(argv) < 2:
                print(__doc__)
                return 2
            return _scope(db, argv[1])
        if argv[0] == "check":
            if len(argv) < 2:
                print(__doc__)
                return 2
            return _check(db, argv[1:])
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
    except (perms.PermissionError_, crm_authz.AuthzError) as exc:
        print(f"error: {exc}")
        return 1
    finally:
        db.close()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
