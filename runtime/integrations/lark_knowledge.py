"""Lark knowledge readers for the worker RAG ingest (B3, D6).

Read-only reads of the sources tran points at — Lark Base tables and
Lark Docs / wiki — through the same official ``lark-oapi`` SDK client
as ``runtime/integrations/lark_client.py`` (the agent's own Custom App
credentials, tenant token cached by the SDK). No writes, no chat.

Conventions (same as ``lark_client.py``):

- Lark returns HTTP 200 even on API errors — every call checks the
  body ``code`` via ``_check`` and turns a non-zero code into a
  structured ``{"error": ...}`` dict, never an exception.
- No record / document content is logged — only counts.
- The SDK is imported lazily (``_bitable_model`` etc., mirroring
  ``lark_client._task_model``) so importing this module never requires
  ``lark-oapi`` to be installed; a missing SDK / missing credentials
  surfaces as an ``{"error": ...}`` dict from the function that needs it.

The ingest side (``app/services/lark_ingest_service.py``) turns what
these functions return into managed documents — these functions only
read Lark and render plain text.
"""

from __future__ import annotations

import json
import logging

logger = logging.getLogger(__name__)

_MAX_TABLES = 100
_MAX_RECORDS_PER_TABLE = 500
_MAX_WIKI_NODES = 500
_MAX_WIKI_DEPTH = 10
_PAGE_SIZE = 100


def _bitable_model():
    """The bitable/v1 SDK model module, or a RuntimeError to surface."""
    from runtime.integrations import lark_client

    try:
        client = lark_client.get_client()
        from lark_oapi.api.bitable.v1 import model
    except RuntimeError as exc:
        raise exc
    except ImportError as exc:
        raise RuntimeError(
            "lark-oapi is not installed — run `pip install -r requirements.txt`"
        ) from exc
    return client, model


def _docx_model():
    """The docx/v1 SDK model module, or a RuntimeError to surface."""
    from runtime.integrations import lark_client

    try:
        client = lark_client.get_client()
        from lark_oapi.api.docx.v1 import model
    except RuntimeError as exc:
        raise exc
    except ImportError as exc:
        raise RuntimeError(
            "lark-oapi is not installed — run `pip install -r requirements.txt`"
        ) from exc
    return client, model


def _wiki_model():
    """The wiki/v2 SDK model module, or a RuntimeError to surface."""
    from runtime.integrations import lark_client

    try:
        client = lark_client.get_client()
        from lark_oapi.api.wiki.v2 import model
    except RuntimeError as exc:
        raise exc
    except ImportError as exc:
        raise RuntimeError(
            "lark-oapi is not installed — run `pip install -r requirements.txt`"
        ) from exc
    return client, model


def _check(resp, *, what: str) -> dict | None:
    """None when the Lark call succeeded, else a structured error dict.

    Same rule as ``lark_client._check`` (kept local so this module
    never imports a private name): Lark answers HTTP 200 even when
    the call failed, so the body ``code`` is the only signal.
    """
    code = getattr(resp, "code", None)
    if code == 0:
        return None
    msg = str(getattr(resp, "msg", "") or "")[:500]
    logger.warning("Lark %s failed: code=%s msg=%s", what, code, msg)
    return {"error": f"lark {what} failed (code {code}): {msg}"}


# --- Base -----------------------------------------------------------------


def list_base_tables(*, app_token: str, limit: int = _MAX_TABLES) -> dict:
    """GET bitable tables — tables the bot can read in one Base.

    Returns ``{"tables": [{table_id, name, revision}], "count": n,
    "truncated": bool}``, or ``{"error": ...}`` (e.g. Lark 1254001
    when the Base is not shared with the bot).
    """
    capped = max(1, min(int(limit), _MAX_TABLES))
    try:
        client, model = _bitable_model()
    except RuntimeError as exc:
        return {"error": str(exc)}
    tables: list[dict] = []
    token = None
    has_more = False
    while len(tables) < capped:
        builder = (
            model.ListAppTableRequest.builder()
            .app_token(app_token)
            .page_size(min(_PAGE_SIZE, capped - len(tables)))
        )
        if token:
            builder.page_token(token)
        try:
            resp = client.bitable.v1.app_table.list(builder.build())
        except Exception as exc:  # noqa: BLE001 — provider failure is data
            logger.warning("Lark list_base_tables raised: %s", exc)
            return {"error": f"lark list_base_tables raised: {exc}"[:500]}
        err = _check(resp, what="list_base_tables")
        if err is not None:
            return err
        data = resp.data
        for item in getattr(data, "items", None) or []:
            if len(tables) >= capped:
                break
            tables.append({
                "table_id": getattr(item, "table_id", None),
                "name": getattr(item, "name", None),
                "revision": getattr(item, "revision", None),
            })
        has_more = bool(getattr(data, "has_more", False))
        if not has_more:
            break
        token = getattr(data, "page_token", None)
        if not token:
            break
    return {"tables": tables, "count": len(tables), "truncated": has_more}


def _list_base_fields(*, app_token: str, table_id: str) -> dict:
    """Field id -> field name for one table (record fields are keyed by id)."""
    try:
        client, model = _bitable_model()
    except RuntimeError as exc:
        return {"error": str(exc)}
    fields: dict[str, str] = {}
    token = None
    has_more = False
    while True:
        builder = (
            model.ListAppTableFieldRequest.builder()
            .app_token(app_token)
            .table_id(table_id)
            .page_size(_PAGE_SIZE)
        )
        if token:
            builder.page_token(token)
        try:
            resp = client.bitable.v1.app_table_field.list(builder.build())
        except Exception as exc:  # noqa: BLE001 — provider failure is data
            logger.warning("Lark list_base_fields raised: %s", exc)
            return {"error": f"lark list_base_fields raised: {exc}"[:500]}
        err = _check(resp, what="list_base_fields")
        if err is not None:
            return err
        data = resp.data
        for item in getattr(data, "items", None) or []:
            field_id = getattr(item, "field_id", None)
            if field_id:
                fields[field_id] = getattr(item, "field_name", None) or field_id
        has_more = bool(getattr(data, "has_more", False))
        if not has_more:
            break
        token = getattr(data, "page_token", None)
        if not token:
            break
    return {"fields": fields}


def render_value(value) -> str:
    """One field value as plain text (attachments keep name + url)."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = [render_value(item) for item in value]
        return "; ".join(p for p in parts if p)
    if isinstance(value, dict):
        for key in ("text", "name", "title"):
            if value.get(key):
                text = render_value(value[key])
                url = value.get("url") or value.get("tmp_url") or ""
                return f"{text} ({url})" if url else text
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def render_record(fields: dict) -> str:
    """One record's fields as ``Name: value`` lines (empty values skipped)."""
    lines = []
    for name, value in fields.items():
        text = render_value(value).strip()
        if text:
            lines.append(f"{name}: {text}")
    return "\n".join(lines)


def list_base_records(
    *, app_token: str, table_id: str, limit: int = _MAX_RECORDS_PER_TABLE
) -> dict:
    """GET all records of one Base table, fields keyed by field NAME.

    Returns ``{"records": [{record_id, fields}], "count": n,
    "truncated": bool}``, or ``{"error": ...}``. Record fields arrive
    keyed by field id, so the table's field list is read first to map
    ids to names; a field whose name is unknown keeps its id.
    """
    capped = max(1, min(int(limit), _MAX_RECORDS_PER_TABLE))
    field_result = _list_base_fields(app_token=app_token, table_id=table_id)
    if "error" in field_result:
        return field_result
    field_names = field_result["fields"]
    try:
        client, model = _bitable_model()
    except RuntimeError as exc:
        return {"error": str(exc)}
    records: list[dict] = []
    token = None
    has_more = False
    while len(records) < capped:
        builder = (
            model.ListAppTableRecordRequest.builder()
            .app_token(app_token)
            .table_id(table_id)
            .page_size(min(_PAGE_SIZE, capped - len(records)))
        )
        if token:
            builder.page_token(token)
        try:
            resp = client.bitable.v1.app_table_record.list(builder.build())
        except Exception as exc:  # noqa: BLE001 — provider failure is data
            logger.warning("Lark list_base_records raised: %s", exc)
            return {"error": f"lark list_base_records raised: {exc}"[:500]}
        err = _check(resp, what="list_base_records")
        if err is not None:
            return err
        data = resp.data
        for item in getattr(data, "items", None) or []:
            if len(records) >= capped:
                break
            raw_fields = getattr(item, "fields", None) or {}
            records.append({
                "record_id": getattr(item, "record_id", None),
                "fields": {
                    field_names.get(fid, fid): value
                    for fid, value in dict(raw_fields).items()
                },
            })
        has_more = bool(getattr(data, "has_more", False))
        if not has_more:
            break
        token = getattr(data, "page_token", None)
        if not token:
            break
    return {"records": records, "count": len(records), "truncated": has_more}


# --- Docs / wiki ------------------------------------------------------------


def get_doc_text(*, document_id: str) -> dict:
    """GET a Lark doc's raw text content (docx ``raw_content``).

    Returns ``{"text": ...}``, or ``{"error": ...}``. Raw content is
    plain text with newlines — no block parsing needed at ingest.
    """
    try:
        client, model = _docx_model()
    except RuntimeError as exc:
        return {"error": str(exc)}
    request = model.RawContentDocumentRequest.builder().document_id(document_id).build()
    try:
        resp = client.docx.v1.document.raw_content(request)
    except Exception as exc:  # noqa: BLE001 — provider failure is data
        logger.warning("Lark get_doc_text raised: %s", exc)
        return {"error": f"lark get_doc_text raised: {exc}"[:500]}
    err = _check(resp, what="get_doc_text")
    if err is not None:
        return err
    return {"text": getattr(resp.data, "content", None) or ""}


def list_wiki_nodes(
    *, space_id: str, parent_node_token: str | None = None,
    limit: int = _MAX_WIKI_NODES,
) -> dict:
    """Walk a wiki space tree (depth-first), yielding every node.

    Returns ``{"nodes": [{node_token, obj_token, obj_type, title,
    has_child}], "count": n, "truncated": bool}``, or
    ``{"error": ...}``. Only ``obj_type == "docx"`` nodes are
    ingestible as text — sheets / bitables / folders are listed and
    skipped by the caller. Depth is capped so a pathological tree
    cannot recurse forever.
    """
    capped = max(1, min(int(limit), _MAX_WIKI_NODES))
    try:
        client, model = _wiki_model()
    except RuntimeError as exc:
        return {"error": str(exc)}
    nodes: list[dict] = []
    truncated = False

    def _walk(parent: str | None, depth: int) -> dict | None:
        nonlocal truncated
        if depth > _MAX_WIKI_DEPTH or len(nodes) >= capped:
            truncated = True
            return None
        token = None
        while len(nodes) < capped:
            builder = (
                model.ListSpaceNodeRequest.builder()
                .space_id(space_id)
                .page_size(min(_PAGE_SIZE, capped - len(nodes)))
            )
            if parent:
                builder.parent_node_token(parent)
            if token:
                builder.page_token(token)
            try:
                resp = client.wiki.v2.space_node.list(builder.build())
            except Exception as exc:  # noqa: BLE001 — provider failure is data
                logger.warning("Lark list_wiki_nodes raised: %s", exc)
                return {"error": f"lark list_wiki_nodes raised: {exc}"[:500]}
            err = _check(resp, what="list_wiki_nodes")
            if err is not None:
                return err
            data = resp.data
            children = []
            for item in getattr(data, "items", None) or []:
                if len(nodes) >= capped:
                    truncated = True
                    break
                node = {
                    "node_token": getattr(item, "node_token", None),
                    "obj_token": getattr(item, "obj_token", None),
                    "obj_type": getattr(item, "obj_type", None),
                    "title": getattr(item, "title", None),
                    "has_child": bool(getattr(item, "has_child", False)),
                }
                nodes.append(node)
                children.append(node)
            has_more = bool(getattr(data, "has_more", False))
            if not has_more:
                break
            token = getattr(data, "page_token", None)
            if not token:
                break
        for child in children:
            if child["has_child"] and child["node_token"]:
                error = _walk(child["node_token"], depth + 1)
                if error is not None:
                    return error
        return None

    error = _walk(parent_node_token, 0)
    if error is not None:
        return error
    return {"nodes": nodes, "count": len(nodes), "truncated": truncated}
