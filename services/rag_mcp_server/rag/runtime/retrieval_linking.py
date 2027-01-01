"""Qdrant payload node linking — Phase 1 (report §3.1, §8 Phase 1)."""

from __future__ import annotations

# doc_id -> payload link fields. ``node_ids`` always includes the
# document's own id when it is an ontology Document node, plus every
# Asset/Component/Building the chunk is about.
DOCUMENT_LINKS: dict[str, dict] = {
    "doc-door-sensor": {
        "node_ids": ["O21", "door-sensor-DS1", "building-B1", "doc-door-sensor"],
        "asset_id": "O21",
        "component_id": "door-sensor-DS1",
        "building_id": "building-B1",
    },
    "doc-motor-overheat": {
        "node_ids": ["O21", "motor-M2", "building-B1", "doc-motor-overheat"],
        "asset_id": "O21",
        "component_id": "motor-M2",
        "building_id": "building-B1",
    },
    "doc-brake-inspection": {
        "node_ids": ["O21", "brake-BK1", "building-B1", "doc-brake-inspection"],
        "asset_id": "O21",
        "component_id": "brake-BK1",
        "building_id": "building-B1",
    },
    "doc-controller-errors": {
        "node_ids": ["O21", "controller-C1", "building-B1"],
        "asset_id": "O21",
        "component_id": "controller-C1",
        "building_id": "building-B1",
    },
    "doc-leveling": {
        "node_ids": ["O21", "building-B1"],
        "asset_id": "O21",
        "component_id": None,
        "building_id": "building-B1",
    },
    "doc-rope-inspection": {
        "node_ids": ["O21", "building-B1"],
        "asset_id": "O21",
        "component_id": None,
        "building_id": "building-B1",
    },
    "doc-o23-overview": {
        "node_ids": ["O23", "building-B2"],
        "asset_id": "O23",
        "component_id": None,
        "building_id": "building-B2",
    },
}


def compute_document_links(doc: dict, *, allow_demo_links: bool = False) -> dict:
    """Payload link fields for one document dict (``id``/``title``/``content``)."""
    if allow_demo_links:
        links = DOCUMENT_LINKS.get(doc.get("id", ""))
        if links is not None:
            return {
                "node_ids": list(links["node_ids"]),
                "asset_id": links["asset_id"],
                "component_id": links["component_id"],
                "building_id": links["building_id"],
            }
    node_ids: list[str] = []
    asset_id = doc.get("asset_id")
    component_id = doc.get("component_id")
    building_id = doc.get("building_id")
    for key in (asset_id, component_id, building_id):
        if key and key not in node_ids:
            node_ids.append(key)
    doc_id = doc.get("id", "")
    # The doc's own id is a Document node exactly when ingest creates
    # its DOCUMENTED_BY edge — i.e. when it has an asset_id
    # (``ingest/loaders.py::documented_by_relations`` + ``load_relations``
    # ensure both endpoints, so the Document node exists). A doc with
    # no asset_id gets no edge and no Document node, so its own id
    # must not be listed.
    if asset_id and doc_id and doc_id not in node_ids:
        node_ids.append(doc_id)
    return {
        "node_ids": node_ids,
        "asset_id": asset_id or None,
        "component_id": component_id or None,
        "building_id": building_id or None,
    }


def with_document_links(doc: dict, *, allow_demo_links: bool = False) -> dict:
    """Return a copy of ``doc`` with payload link fields attached."""
    out = dict(doc)
    computed = compute_document_links(doc, allow_demo_links=allow_demo_links)
    for key, value in computed.items():
        if key not in out or out[key] in (None, [], ""):
            out[key] = value
    return out


def linking_coverage(docs: list[dict], *, allow_demo_links: bool = False) -> dict:
    """Linking coverage over a doc list: share with >=1 ``node_id``."""
    if not docs:
        return {"n_docs": 0, "n_linked": 0, "coverage": 0.0}
    linked = 0
    for doc in docs:
        node_ids = doc.get("node_ids")
        if node_ids is None:
            node_ids = compute_document_links(doc, allow_demo_links=allow_demo_links)["node_ids"]
        if node_ids:
            linked += 1
    return {
        "n_docs": len(docs),
        "n_linked": linked,
        "coverage": linked / len(docs),
    }
