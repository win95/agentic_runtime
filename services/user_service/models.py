"""User model — owned by the user service, no other service imports this."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, ForeignKey, Index, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from services.user_service.db import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class User(Base):
    __tablename__ = "users"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    # Lowercased at write time; unique so one email is one account.
    email: Mapped[str] = mapped_column(String(255), unique=True, nullable=False, index=True)
    # argon2 hash, never a plaintext password.
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    # "user" | "admin"
    role: Mapped[str] = mapped_column(String(32), nullable=False, default="user")
    # False = login refused (admin-disabled); the row is kept for audit.
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    # Profile from the Lark contact API (migration 0004). contact_email
    # is informational — the login identity stays ``email``.
    display_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    contact_email: Mapped[str | None] = mapped_column(String(255), nullable=True)
    profile_synced_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=_utcnow, onupdate=_utcnow
    )


class UserIdentity(Base):
    """One external login linked to a user (agent_lark_me, D-LARK-11)."""

    __tablename__ = "user_identities"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    provider: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    external_id: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    user_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False, index=True,
    )
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=_utcnow)

    __table_args__ = (
        UniqueConstraint("provider", "external_id", name="uq_user_identities_provider_external"),
    )


class TasklistMembership(Base):
    """One member of one Lark tasklist, synced by agent_lark_me (option A)."""

    __tablename__ = "tasklist_memberships"

    tasklist_guid: Mapped[str] = mapped_column(String(255), primary_key=True)
    member_open_id: Mapped[str] = mapped_column(String(255), primary_key=True)
    last_seen_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=_utcnow
    )

    __table_args__ = (
        Index(
            "ix_tasklist_memberships_member_open_id", "member_open_id"
        ),
    )


# What a user may do with the bots (migration 0005). One row per grant.
# The bots read these lists instead of per-service env vars. Who may use
# Agent_CRM at all is the CRM Staff table (LARK_USER_GATE=staff), not here.
PERMISSIONS = {
    "crm_admin": "Duyệt yêu cầu dùng Agent_CRM, quản trị bot CRM",
    "ops_alert": "Nhận cảnh báo sự cố của bot",
    "crm_notify": "Nhận tin nhắc việc CRM (crm-notifier)",
}


class UserPermission(Base):
    __tablename__ = "user_permissions"

    user_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="CASCADE"), primary_key=True
    )
    permission: Mapped[str] = mapped_column(String(64), primary_key=True)
    granted_by: Mapped[str | None] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=_utcnow)

    __table_args__ = (Index("ix_user_permissions_permission", "permission"),)


class CrmStaff(Base):
    """One active row of the CRM Staff table on Lark Base (migration 0007).

    A snapshot synced by lark-frame (PUT /admin/crm/staff); the rules that
    read it live in crm_authz.py.
    """

    __tablename__ = "crm_staff"

    # Lark Base record id of the Staff row.
    record_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    email: Mapped[str] = mapped_column(String(255), nullable=False, default="", index=True)
    # The "Nhân viên" Lark account, open_id as the CRM app sees it.
    open_id: Mapped[str] = mapped_column(String(255), nullable=False, default="", index=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False, default="")
    lark_name: Mapped[str] = mapped_column(String(255), nullable=False, default="")
    dept: Mapped[str] = mapped_column(String(255), nullable=False, default="")
    phong: Mapped[str] = mapped_column(String(255), nullable=False, default="")
    is_bu_leader: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    synced_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=_utcnow)


class CrmStaffLeader(Base):
    """One "CRM · Leader BU" entry of a Staff row: that row's leader."""

    __tablename__ = "crm_staff_leaders"

    record_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("crm_staff.record_id", ondelete="CASCADE"), primary_key=True
    )
    leader_open_id: Mapped[str] = mapped_column(String(255), primary_key=True)

    __table_args__ = (Index("ix_crm_staff_leaders_leader_open_id", "leader_open_id"),)


class CrmRole(Base):
    """One advanced-permission role of the CRM Base (migration 0008).

    ``config`` is the role's rules as Lark returns them (JSON text:
    table_rule_map, dashboard_rule_map, base_rule_map). Synced by lark-frame
    (PUT /admin/crm/roles); role_id ``full_access`` = the Base admins.
    """

    __tablename__ = "crm_roles"

    role_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False, default="")
    # custom_role | editor | reader | full_access
    role_type: Mapped[str] = mapped_column(String(32), nullable=False, default="")
    config: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    synced_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=_utcnow)


class CrmRoleMember(Base):
    """One member of a role: a person (open_id), a chat, a department, ..."""

    __tablename__ = "crm_role_members"

    role_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("crm_roles.role_id", ondelete="CASCADE"), primary_key=True
    )
    # user | chat | department | workspace | app | other
    member_type: Mapped[str] = mapped_column(String(32), primary_key=True)
    member_id: Mapped[str] = mapped_column(String(255), primary_key=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False, default="")

    __table_args__ = (Index("ix_crm_role_members_member_id", "member_id"),)
