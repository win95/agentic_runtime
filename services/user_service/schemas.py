"""Pydantic schemas for the user service API."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field

_EMAIL_PATTERN = r"^[^@\s]+@[^@\s]+\.[^@\s]+$"


class RegisterRequest(BaseModel):
    email: str = Field(max_length=255, pattern=_EMAIL_PATTERN)
    password: str = Field(min_length=8, max_length=128)


class LoginRequest(BaseModel):
    email: str = Field(max_length=255, pattern=_EMAIL_PATTERN)
    password: str = Field(min_length=1, max_length=128)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    # Seconds until the access token expires.
    expires_in: int


class UserRead(BaseModel):
    id: str
    email: str
    role: str
    is_active: bool
    created_at: datetime | None = None
    display_name: str | None = None
    contact_email: str | None = None
    # Bot permissions (user_permissions); filled by the identity lookup.
    permissions: list[str] = Field(default_factory=list)


class UserProfileUpdate(BaseModel):
    """Set a user's profile (Lark contact lookup on sync)."""

    display_name: str | None = Field(default=None, max_length=255)
    contact_email: str | None = Field(default=None, max_length=255)


class UserProfileRead(UserRead):
    """A user with its linked identities (who is this user_id?)."""

    identities: list["UserIdentityRead"] = Field(default_factory=list)


class UserUpdate(BaseModel):
    is_active: bool


class UserIdentityRead(BaseModel):
    provider: str
    external_id: str
    user_id: str


class AdminUserCreate(BaseModel):
    """Create a user + link one external identity, in one call."""

    email: str = Field(max_length=255, pattern=_EMAIL_PATTERN)
    provider: str = Field(max_length=32)
    external_id: str = Field(max_length=255)
    role: str = "user"


class AdminIdentityCreate(BaseModel):
    """Link one more external identity to an existing user."""

    provider: str = Field(max_length=32)
    external_id: str = Field(max_length=255)


class TasklistMembershipSync(BaseModel):
    """Replace the synced member set of one Lark tasklist."""

    tasklist_guid: str = Field(max_length=255)
    # At most 1,000 members per call — a tasklist with more members
    # than that is not realistic; the cap bounds a bad payload.
    member_open_ids: list[str] = Field(default_factory=list, max_length=1000)


class TasklistMembershipSyncRead(BaseModel):
    """Result of one replace-set sync for one tasklist."""

    tasklist_guid: str
    # Members newly inserted.
    added: int
    # Members removed — stored before, absent from the new list.
    removed: int
    # Members stored before and still listed (last_seen_at refreshed).
    kept: int
    # Members in the new list (added + kept).
    member_count: int


class CrmStaffItem(BaseModel):
    """One Staff row as crm_lookup(kind=staff) returns it."""

    # No per-field length limits: one odd Base row must not fail the whole
    # snapshot (422). crm_staff._clean clamps to the column sizes and skips
    # rows whose record_id cannot be stored.
    record_id: str
    email: str = ""
    open_id: str = ""
    name: str = ""
    lark_name: str = ""
    dept: str = ""
    phong: str = ""
    is_leader: bool = False
    leader_open_ids: list[str] = Field(default_factory=list)


class CrmStaffSync(BaseModel):
    """Replace the whole Staff snapshot (at most 5,000 rows)."""

    items: list[CrmStaffItem] = Field(default_factory=list, max_length=5000)


class CrmRoleMemberItem(BaseModel):
    type: str = ""
    id: str = ""
    name: str = ""


class CrmRoleItem(BaseModel):
    """One Base role as crm_lookup(kind=roles) returns it."""

    role_id: str
    name: str = ""
    role_type: str = ""
    config: dict = Field(default_factory=dict)
    members: list[CrmRoleMemberItem] = Field(default_factory=list, max_length=5000)


class CrmRolesSync(BaseModel):
    """Replace all Base roles. ``errors``: roles that could not be read this
    time; with any error, roles missing from ``items`` are kept, not removed."""

    items: list[CrmRoleItem] = Field(default_factory=list, max_length=200)
    errors: list[str] = Field(default_factory=list)


class CrmPersonRef(BaseModel):
    email: str = Field(default="", max_length=255)
    open_id: str = Field(default="", max_length=255)


class CrmAuthzCheck(BaseModel):
    action: str = Field(max_length=32)
    requester: CrmPersonRef
    owner: CrmPersonRef | None = None
    dept: str | None = Field(default=None, max_length=64)


UserProfileRead.model_rebuild()
