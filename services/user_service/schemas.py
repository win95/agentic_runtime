"""Pydantic schemas for the user service API.

Email validation is a plain regex on purpose: ``EmailStr`` would pull
in the ``email-validator`` package, which the platform does not use.
"""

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


class UserProfileUpdate(BaseModel):
    """Set a user's profile (Lark contact lookup on sync).

    Service-to-service only (PATCH /admin/users/{user_id}/profile,
    X-Service-Key). ``None`` leaves a field unchanged.
    """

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
    """Create a user + link one external identity, in one call.

    Service-to-service only (POST /admin/users, X-Service-Key) — the
    platform's Lark sync uses it. The password is a random unusable
    hash: a synced user never logs in with a password.
    """

    email: str = Field(max_length=255, pattern=_EMAIL_PATTERN)
    provider: str = Field(max_length=32)
    external_id: str = Field(max_length=255)
    role: str = "user"


class AdminIdentityCreate(BaseModel):
    """Link one more external identity to an existing user.

    Service-to-service only (POST /admin/users/{user_id}/identities,
    X-Service-Key) — the platform's Lark sync uses it to attach a
    second identity (e.g. the ``union:<union_id>`` identity) to the
    user a first identity already resolved to.
    """

    provider: str = Field(max_length=32)
    external_id: str = Field(max_length=255)


class TasklistMembershipSync(BaseModel):
    """Replace the synced member set of one Lark tasklist.

    Service-to-service only (POST /admin/lark/tasklist-memberships,
    X-Service-Key) — agent_lark_me's sync loop (option A) calls it
    once per tasklist with the member open_ids it harvested from
    that tasklist's tasks in the same run. Members are Lark open_ids
    only; there is no link to a platform user (option B, not built).
    """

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


UserProfileRead.model_rebuild()
