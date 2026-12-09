"""SQLAlchemy models — the business state of the platform.

PostgreSQL is the source of truth for Mission / Agent / Tool / Policy /
Execution / Result. LangSmith is observability only and never stores this
state. Column types are deliberately portable (String/JSON/Text) so the
same models run on SQLite in tests.

This package is the split of the former ``app/models.py``. Every model
remains importable from ``app.models`` (this module re-exports them all),
so ``from app.models import X`` and ``from app import models`` keep
working for runtime/, seeds/, scripts/, tests/ and Alembic.
"""

from __future__ import annotations

from app.models.base import Base, Mapped, _utcnow, mapped_column
from app.models.catalog import (
    FaultHistory,
    MaintenanceRecord,
    Policy,
    SensorReading,
    Tool,
)
from app.models.document import Document, DocumentACL
from app.models.execution import Execution, ExecutionResult, PermissionRequest
from app.models.ingest import (
    IngestQuarantine,
    IngestQuarantineStatus,
    IngestRun,
    IngestRunStatus,
)
from app.models.mission import Agent, AgentVersion, Mission
from app.models.mission_runtime import MissionRuntimeRow, MissionRuntimeTodo
from app.models.observability import AuditLog, LLMUsage
from app.models.schedule import Schedule
from app.models.session import (
    LongTermMemory,
    SessionGuestScope,
    SessionSandbox,
    SessionWritePending,
    WriteIdempotencyResult,
)

__all__ = [
    "Agent",
    "AgentVersion",
    "AuditLog",
    "Base",
    "Document",
    "DocumentACL",
    "Execution",
    "ExecutionResult",
    "FaultHistory",
    "IngestQuarantine",
    "IngestQuarantineStatus",
    "IngestRun",
    "IngestRunStatus",
    "LLMUsage",
    "LongTermMemory",
    "MaintenanceRecord",
    "Mapped",
    "Mission",
    "MissionRuntimeRow",
    "MissionRuntimeTodo",
    "PermissionRequest",
    "Policy",
    "Schedule",
    "SensorReading",
    "SessionGuestScope",
    "SessionSandbox",
    "SessionWritePending",
    "Tool",
    "WriteIdempotencyResult",
    "_utcnow",
    "mapped_column",
]

# Ontology canonical tables — side-effect import so Alembic sees metadata.
from ontology import models as _ontology_models  # noqa: E402, F401
