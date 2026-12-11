"""Write-time validation against ontology metadata (design §4.1, B2)."""

from __future__ import annotations

from typing import Any

from services.rag_mcp_server.rag.ontology.canonical.schema import (
    ENTITY_TYPES_V1,
    RELATIONSHIP_TYPES_V1,
)
from services.rag_mcp_server.rag.ontology.graph.protocol import GraphStore
from services.rag_mcp_server.rag.ontology.metadata.store import ANY_CLASS, get_metadata
from services.rag_mcp_server.rag.ontology.reasoning import subclass_ancestors

#: Keys owned by the store layer (or the write path), never user data
#: properties. Exempt from the unknown-key rule and datatype checks.
SYSTEM_PROPERTY_KEYS = frozenset(
    {"id", "status", "version", "class", "base_ref", "derived", "trace_id"}
)

#: Declared datatype name -> acceptable Python type(s).
_DATATYPE_TYPES: dict[str, type | tuple[type, ...]] = {
    "str": str,
    "string": str,
    "int": int,
    "integer": int,
    "float": (int, float),
    "number": (int, float),
    "bool": bool,
    "boolean": bool,
}


def _has_metadata(store: GraphStore) -> bool:
    """True once at least one OntologyClass node exists."""
    return len(get_metadata(store)["classes"]) > 0


def _applicable_data_properties(
    store: GraphStore, *, entity_type: str
) -> list[dict[str, Any]]:
    """Data properties defined for ``entity_type`` — including ones"""
    meta = get_metadata(store)
    domains = {entity_type}
    domains.update(subclass_ancestors(store, entity_type))
    return [
        prop
        for prop in meta["data_properties"]
        if prop.get("domain") in domains
    ]


def _check_datatype(datatype: str, key: str, value: Any, *, entity_type: str) -> None:
    expected = _DATATYPE_TYPES.get(str(datatype).lower())
    if expected is None:
        # Unknown datatype name in metadata: do not invent a rule.
        return
    if isinstance(value, bool) and expected is not bool:
        raise ValueError(
            f"property {key!r} on {entity_type} must be {datatype}, "
            f"got bool {value!r}"
        )
    if not isinstance(value, expected):
        raise ValueError(
            f"property {key!r} on {entity_type} must be {datatype}, "
            f"got {type(value).__name__} {value!r}"
        )


def validate_entity(
    store: GraphStore, *, entity_type: str, properties: dict[str, Any] | None
) -> None:
    """Validate one entity write. Raises ValueError on violation."""
    if _has_metadata(store):
        class_ids = {row["id"] for row in get_metadata(store)["classes"]}
        if entity_type not in class_ids:
            raise ValueError(
                f"entity_type {entity_type!r} is not a defined class"
            )
    elif entity_type not in ENTITY_TYPES_V1:
        raise ValueError(f"entity_type {entity_type!r} not allowed in v1")
    if properties is None:
        return
    if not _has_metadata(store):
        # Fallback mode: no data-property definitions exist, so there
        # is nothing to datatype/required/unknown-key check against.
        return
    defined = _applicable_data_properties(store, entity_type=entity_type)
    defined_keys = {prop["id"] for prop in defined}
    for prop in defined:
        key = prop["id"]
        if prop.get("required") and key not in properties:
            raise ValueError(
                f"required data property {key!r} is missing for {entity_type}"
            )
        if key in properties:
            _check_datatype(
                str(prop.get("datatype") or "str"),
                key,
                properties[key],
                entity_type=entity_type,
            )
    if defined:
        unknown = [
            key
            for key in properties
            if key not in defined_keys and key not in SYSTEM_PROPERTY_KEYS
        ]
        if unknown:
            raise ValueError(
                f"unknown data propert{'y' if len(unknown) == 1 else 'ies'} "
                f"{sorted(unknown)} for {entity_type}"
            )


def validate_relationship(
    store: GraphStore,
    *,
    relationship_type: str,
    source_type: str,
    source_key: str,
    target_type: str,
    target_key: str,
) -> None:
    """Validate one relationship write. Raises ValueError on violation."""
    if _has_metadata(store):
        meta = get_metadata(store)
        prop = next(
            (
                row
                for row in meta["object_properties"]
                if row["id"] == relationship_type
            ),
            None,
        )
        if prop is None:
            raise ValueError(
                f"relationship_type {relationship_type!r} is not a "
                "defined object property"
            )
        class_ids = {row["id"] for row in meta["classes"]}
        for endpoint_type in (source_type, target_type):
            if endpoint_type not in class_ids:
                raise ValueError(
                    f"entity_type {endpoint_type!r} is not a defined class"
                )
        domain = prop.get("domain")
        range_ = prop.get("range")
    else:
        if relationship_type not in RELATIONSHIP_TYPES_V1:
            raise ValueError(
                f"relationship_type {relationship_type!r} not allowed in v1"
            )
        for endpoint_type in (source_type, target_type):
            if endpoint_type not in ENTITY_TYPES_V1:
                raise ValueError(
                    f"entity_type {endpoint_type!r} not allowed in v1"
                )
        # Fallback mode has no domain/range definitions to check.
        return
    for endpoint_type, endpoint_key, expected in (
        (source_type, source_key, domain),
        (target_type, target_key, range_),
    ):
        if expected is None or expected == ANY_CLASS:
            continue
        node = store.get_node(endpoint_type, endpoint_key)
        if node is None:
            # Endpoint does not exist yet: domain/range cannot be
            # verified, so this side is skipped (not assumed valid).
            continue
        actual = node.get("class") or endpoint_type
        if actual != expected and expected not in subclass_ancestors(store, actual):
            raise ValueError(
                f"{endpoint_type}:{endpoint_key} is a {actual}, not a "
                f"{expected} (domain/range of {relationship_type})"
            )


def default_entity_validator(
    store: GraphStore, *, entity_type: str, properties: dict[str, Any] | None
) -> None:
    """Entity half of the validator the write service calls: same"""
    validate_entity(store, entity_type=entity_type, properties=properties)


def default_relationship_validator(
    store: GraphStore,
    *,
    relationship_type: str,
    source_type: str,
    source_key: str,
    target_type: str,
    target_key: str,
) -> None:
    """Relationship half of the validator the write service calls."""
    validate_relationship(
        store,
        relationship_type=relationship_type,
        source_type=source_type,
        source_key=source_key,
        target_type=target_type,
        target_key=target_key,
    )
