"""Pydantic schemas for the Platform API (request/response shapes).

This package is the split of the former ``app/schemas.py``. Every schema
remains importable from ``app.schemas`` (this module re-exports them all),
so ``from app.schemas import X`` and ``from app import schemas`` keep
working.
"""

from __future__ import annotations

from app.schemas.agent import (
    AgentCreate,
    AgentRead,
    AgentVersionRead,
    ToolRead,
)
from app.schemas.document import (
    DocumentGrantCreate,
    DocumentRead,
)
from app.schemas.execution import (
    ExecutionCreate,
    ExecutionRead,
    ExecutionResultRead,
    ExecutionResumeRequest,
)
from app.schemas.misc import (
    HealthResponse,
    LarkUserSyncCreate,
    LarkUserSyncRead,
    ModelInfo,
    PolicyCreate,
    PolicyRead,
)
from app.schemas.mission import (
    MissionCreate,
    MissionRead,
)
from app.schemas.ontology import (
    CypherQueryRequest,
    CypherQueryResponse,
    DerivedEdgeRead,
    EntityRelationshipRead,
    KnowledgeDocumentLink,
    KnowledgeLinksRead,
    OntologyClassCreate,
    OntologyClassRead,
    OntologyClassUpdate,
    OntologyDataPropertyCreate,
    OntologyDataPropertyRead,
    OntologyDataPropertyUpdate,
    OntologyEntityCreate,
    OntologyEntityRead,
    OntologyEntityUpdate,
    OntologyEntityValidate,
    OntologyGraphStatsRead,
    OntologyObjectPropertyCreate,
    OntologyObjectPropertyRead,
    OntologyObjectPropertyUpdate,
    OntologyRelationshipCreate,
    OntologySchemaConstraintRead,
    OntologySchemaRead,
    OntologySubclassCreate,
    OntologySubclassRead,
    OntologySubgraphRead,
    OntologyValidateResult,
    OntologyWriteResult,
    ProjectionDrainResult,
    ReasoningRecomputeRequest,
    ReasoningRecomputeResponse,
    ReasoningRuleRead,
)
from app.schemas.permission import (
    PermissionDecision,
    PermissionRequestRead,
)
from app.schemas.schedule import (
    ScheduleCreate,
    ScheduleRead,
    ScheduleUpdate,
)
from app.schemas.session import (
    GuestChatCreate,
    GuestChatRead,
    GuestSessionRead,
    SessionRead,
)
from app.schemas.thread import (
    RunRead,
    ThreadRead,
    ThreadRunCreate,
)

__all__ = [
    "MissionCreate",
    "MissionRead",
    "AgentCreate",
    "AgentRead",
    "AgentVersionRead",
    "ToolRead",
    "ExecutionCreate",
    "ExecutionResumeRequest",
    "ExecutionRead",
    "ExecutionResultRead",
    "GuestChatCreate",
    "GuestChatRead",
    "GuestSessionRead",
    "SessionRead",
    "DocumentRead",
    "DocumentGrantCreate",
    "PermissionRequestRead",
    "PermissionDecision",
    "ScheduleCreate",
    "ScheduleRead",
    "ScheduleUpdate",
    "ThreadRead",
    "RunRead",
    "ThreadRunCreate",
    "OntologyEntityRead",
    "OntologyEntityCreate",
    "OntologyEntityUpdate",
    "OntologyEntityValidate",
    "OntologyValidateResult",
    "OntologyRelationshipCreate",
    "OntologyWriteResult",
    "OntologyClassCreate",
    "OntologyClassRead",
    "OntologyClassUpdate",
    "OntologySubclassCreate",
    "OntologySubclassRead",
    "OntologyObjectPropertyCreate",
    "OntologyObjectPropertyRead",
    "OntologyObjectPropertyUpdate",
    "OntologyDataPropertyCreate",
    "OntologyDataPropertyRead",
    "OntologyDataPropertyUpdate",
    "EntityRelationshipRead",
    "KnowledgeDocumentLink",
    "KnowledgeLinksRead",
    "OntologySubgraphRead",
    "ProjectionDrainResult",
    "CypherQueryRequest",
    "CypherQueryResponse",
    "OntologySchemaConstraintRead",
    "OntologySchemaRead",
    "OntologyGraphStatsRead",
    "ReasoningRuleRead",
    "DerivedEdgeRead",
    "ReasoningRecomputeRequest",
    "ReasoningRecomputeResponse",
    "HealthResponse",
    "ModelInfo",
    "PolicyCreate",
    "PolicyRead",
    "LarkUserSyncCreate",
    "LarkUserSyncRead",
]

# Resolve the ``ThreadRead.runs`` forward reference (``list["RunRead"]``),
# as the original single-module file did at import time via Pydantic.
ThreadRead.model_rebuild()
