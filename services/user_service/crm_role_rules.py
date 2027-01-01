"""One person's CRM data rules, from the Base permission roles (crm_roles).

Lark Base advanced permissions are the source of truth. This module turns
the roles a person holds into per-table rules that a caller holding the
rows (awing-base) can apply. Semantics follow Lark's role config:

- ``perm``: no_perm (table hidden) | read_only | edit | manage.
- editable rows: ``edit_filter_rule_group``; absent = every row.
- readable rows: the editable rows, plus every row when
  ``other_record_all_read``, else the rows of ``read_filter_rule_group``.
  read_only: every row when ``other_record_all_read`` or no filter at all,
  else the read (or edit) filter rows.
- ``record_operations``: add / delete (edit); manage = both.
- ``field_rule``: all_edit / all_read = every column; specify = per column
  (edit | create | read | no_perm; unlisted non-system columns are hidden);
  no_perm = none.

A person holding several roles gets the union: a row is readable when one
role's rule reads it. Tables a custom role does not list are no_perm; the
system roles keep their default for unlisted tables (Editor: edit all,
Reader: read all) and ``full_access`` (Base admins) manages everything.

Filters keep Lark's shape; a filter on a person column without values
means "the current user" and is marked ``"me": true``.
"""

from __future__ import annotations

import json

from sqlalchemy.orm import Session

from services.user_service.models import CrmRole

USER_TYPES = {"user", "createduser", "modifieduser", "created_by", "modified_by", "updated_by"}
PERM_ORDER = {"no_perm": 0, "read_only": 1, "edit": 2, "manage": 3}
_ALL_OPS = ["add", "delete"]


def _filter(f: dict) -> dict:
    ftype = str(f.get("field_type") or "")
    ref = str(f.get("reference_type") or "")
    values = f.get("filter_values")
    me = values is None and (
        ftype.lower() in USER_TYPES or ref.lower() in USER_TYPES or f.get("field_name") == "CreatedUser"
    )
    return {
        "field": str(f.get("field_name") or ""),
        "op": str(f.get("operator") or ""),
        "values": [str(v) for v in values] if isinstance(values, list) else [],
        "me": me,
        "type": ftype,
        "ref": ref,
        "invalid": bool(f.get("is_invalid")),
    }


def _group(g: dict | None) -> dict | None:
    """Lark FilterRuleGroup -> {conj, rules: [{conj, filters}]}; None = no filter."""
    if not isinstance(g, dict):
        return None
    rules = []
    for r in g.get("filter_rules") or []:
        filters = [_filter(f) for f in (r or {}).get("filters") or []]
        if filters:
            rules.append({"conj": (r.get("conjunction") or "and").lower(), "filters": filters})
    if not rules:
        return None
    return {"conj": (g.get("conjunction") or "and").lower(), "rules": rules}


def _fields(field_rule: dict | None) -> tuple[str, dict | None]:
    fr = field_rule or {}
    mode = fr.get("field_perm_mode") or "all_edit"
    if mode == "specify":
        return mode, {str(k): str(v) for k, v in (fr.get("field_perms") or {}).items()}
    return mode, None


def table_rule(role: str, rule: dict) -> dict | None:
    """One role's rule for one table -> normalized rule, None = no access."""
    perm = (rule or {}).get("perm") or "no_perm"
    if perm not in PERM_ORDER or perm == "no_perm":
        return None
    rr = rule.get("record_rule") or {}
    edit = _group(rr.get("edit_filter_rule_group"))
    read = _group(rr.get("read_filter_rule_group"))
    other_all = bool(rr.get("other_record_all_read"))
    mode, fields = _fields(rule.get("field_rule"))
    views = (rule.get("view_rule") or {}).get("visibility") or {}
    out = {
        "role": role,
        "perm": perm,
        "field_mode": mode,
        "fields": fields,
        "views": None if views.get("all_visible", True) else list(views.get("visible_views") or []),
    }
    if perm == "manage":
        out.update(read_all=True, read=[], edit_all=True, edit=None, ops=list(_ALL_OPS))
    elif perm == "read_only":
        groups = [g for g in (read or edit,) if g]
        out.update(read_all=other_all or not groups, read=groups, edit_all=False, edit=None, ops=[])
    else:  # edit
        out.update(
            read_all=other_all or edit is None,
            read=[g for g in (edit, read) if g],
            edit_all=edit is None,
            edit=edit,
            ops=[o for o in rr.get("record_operations") or [] if o in _ALL_OPS],
        )
    return out


def _system_default(role_type: str, name: str) -> dict | None:
    if role_type == "full_access":
        return table_rule(name, {"perm": "manage"})
    if role_type == "editor":
        return table_rule(name, {"perm": "edit", "record_rule": {"record_operations": _ALL_OPS}})
    if role_type == "reader":
        return table_rule(name, {"perm": "read_only", "record_rule": {"other_record_all_read": True}})
    return None


def rules_for(db: Session, role_ids: list[str]) -> dict:
    """Roles -> {tables: {table: [rule…]}, defaults: [{rule, except}]}."""
    tables: dict[str, list[dict]] = {}
    defaults: list[dict] = []
    if not role_ids:
        return {"tables": tables, "defaults": defaults}
    for role in db.query(CrmRole).filter(CrmRole.role_id.in_(role_ids)).order_by(CrmRole.name).all():
        config = json.loads(role.config or "{}")
        listed = config.get("table_rule_map") or {}
        for table, rule in listed.items():
            out = table_rule(role.name, rule)
            if out:
                tables.setdefault(table, []).append(out)
        default = _system_default(role.role_type, role.name)
        if default:
            defaults.append({"rule": default, "except": sorted(listed)})
    return {"tables": tables, "defaults": defaults}


def table_rules(rules: dict, table: str) -> list[dict]:
    """Every rule that applies to ``table`` (listed + system defaults)."""
    out = list((rules.get("tables") or {}).get(table) or [])
    out += [d["rule"] for d in rules.get("defaults") or [] if table not in d["except"]]
    return out


# ------------------------------------------------------------ wording

_OPS_VI = {
    "is": "là",
    "isNot": "không là",
    "contains": "có",
    "doesNotContain": "không có",
    "isEmpty": "trống",
    "isNotEmpty": "có giá trị",
    "isGreater": ">",
    "isGreaterEqual": "≥",
    "isLess": "<",
    "isLessEqual": "≤",
}


def _say_filter(f: dict) -> str:
    field = "Người tạo" if f["field"] == "CreatedUser" else f["field"]
    if f["me"]:
        return f"{field} là bạn"
    op = _OPS_VI.get(f["op"], f["op"])
    vals = "/".join(f["values"])
    return f"{field} {op} {vals}".strip()


def _say_group(g: dict) -> str:
    parts = []
    for r in g["rules"]:
        inner = (" và " if r["conj"] == "and" else " hoặc ").join(_say_filter(f) for f in r["filters"])
        parts.append(inner if len(r["filters"]) == 1 or len(g["rules"]) == 1 else f"({inner})")
    return (" và " if g["conj"] == "and" else " hoặc ").join(parts)


def _alternatives(groups: list[dict]) -> list[str]:
    """Groups joined by "or" -> their alternatives, flattened and deduplicated."""
    out: list[str] = []
    for g in groups:
        if g["conj"] == "or" or len(g["rules"]) == 1:
            for r in g["rules"]:
                if r["conj"] == "or" or len(r["filters"]) == 1:
                    out += [_say_filter(f) for f in r["filters"]]
                else:
                    out.append(" và ".join(_say_filter(f) for f in r["filters"]))
        else:
            out.append(_say_group(g))
    return list(dict.fromkeys(out))


def describe(table_rules_: list[dict]) -> str:
    """Rules of one table -> 'xem …; sửa …' (Vietnamese, for the bot)."""
    if any(r["read_all"] for r in table_rules_):
        read = "xem tất cả"
    else:
        alts = _alternatives([g for r in table_rules_ for g in r["read"]])
        read = "xem dòng " + " hoặc ".join(alts) if alts else "không xem dòng nào"
    writers = [r for r in table_rules_ if r["perm"] in ("edit", "manage")]
    if not writers:
        write = "không sửa"
    elif any(r["edit_all"] for r in writers):
        write = "sửa tất cả"
    else:
        write = "sửa dòng " + " hoặc ".join(_alternatives([r["edit"] for r in writers if r["edit"]]))
    if read == "xem tất cả" and write == "sửa tất cả":
        return "xem, sửa tất cả"
    return f"{read}; {write}"


def summary(role_names: list[str], rules: dict, tables: list[str]) -> str:
    """One line for the bot: role names, then each table's scope."""
    if not role_names:
        return (
            "Bạn chưa được gán role nào trên Lark Base CRM nên bot không đọc được dữ liệu CRM cho bạn. "
            "Nhờ quản trị Base gán role."
        )
    seen, hidden = [], []
    for t in tables:
        rs = table_rules(rules, t)
        if rs:
            seen.append(f"{t}: {describe(rs)}")
        else:
            hidden.append(t)
    text = f"Phạm vi dữ liệu CRM của bạn theo role trên Lark Base ({', '.join(role_names)}). " + " | ".join(seen)
    if hidden:
        text += f" | Không xem được: {', '.join(hidden)}"
    return text
