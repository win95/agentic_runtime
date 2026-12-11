"""Pydantic schemas for the Platform API (request/response shapes)."""

from __future__ import annotations

from app.schemas.agent import (
    AgentCreate,
    AgentRead,
    AgentVersionRead,
    ToolRead,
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
    "PermissionRequestRead",
    "PermissionDecision",
    "ScheduleCreate",
    "ScheduleRead",
    "ScheduleUpdate",
    "ThreadRead",
    "RunRead",
    "ThreadRunCreate",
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
