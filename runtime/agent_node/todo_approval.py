"""F11 todo approval decisions from a Lark card (phase 3)."""

from __future__ import annotations

from runtime.state import MissionState


async def apply_todo_approval(
    state: MissionState, mission: dict, input_data: dict, approval: dict
) -> dict:
    """Apply F11 todo approval decisions from a Lark card (phase 3)."""
    from runtime.mission_runtime import resolve_run_mission_runtime

    decision = str(approval.get("decision") or "")
    if decision not in ("approve", "reject"):
        return {"errors": [f"Invalid todo approval decision {decision!r}"]}
    if resolve_run_mission_runtime(mission, state, input_data) is None:
        return {"errors": ["Todo approval without a determined mission runtime — refusing"]}
    from app.services import mission_runtime_service as service

    raw_ids = approval.get("approval_ids") or []
    if not raw_ids:
        # Phase 6 (F6 hardening): a card tap that names no approval
        # id carries no decision — the frame refuses these before
        # enqueue, but a direct dispatch must refuse too, not answer
        # "done" for nothing.
        return {"errors": ["Todo approval without any approval id — refusing"]}
    lines: list[str] = []
    try:
        for raw_id in raw_ids:
            try:
                approval_id = int(raw_id)
            except (TypeError, ValueError):
                lines.append(f"- việc #{raw_id}: id không hợp lệ")
                continue
            row, outcome = await service.apply_approval_async(
                approval_id, decision, expected_chat_id=approval.get("chat_id")
            )
            if row is None:
                lines.append(f"- việc #{approval_id}: không tìm thấy (có thể đã xử lý rồi)")
            elif outcome == "approved":
                lines.append(f"- đã thêm vào todo list: {row.get('content')}")
            elif outcome == "rejected":
                lines.append(f"- đã bỏ: {row.get('content')}")
            elif outcome == "capped":
                lines.append(
                    "- chưa thêm được (todo list đã đủ cap): "
                    f"{row.get('content')} — vẫn chờ phê duyệt"
                )
            elif outcome == "runtime_inactive":
                lines.append(
                    "- việc này thuộc phiên làm việc đã kết thúc "
                    f"({row.get('content')}) — không đổi, cần tạo lại trong phiên mới"
                )
            elif outcome == "wrong_chat":
                lines.append(f"- việc #{approval_id}: không thuộc chat này — không đổi")
            else:  # not_pending
                lines.append(f"- việc #{approval_id}: đã xử lý trước đó, không đổi")
    except Exception as exc:  # noqa: BLE001 — a failed decision is a failed run
        return {"errors": [f"Todo approval failed: {exc}"]}
    verb = "đồng ý thêm việc" if decision == "approve" else "từ chối thêm việc"
    answer = f"Bạn đã {verb}:\n" + "\n".join(lines) if lines else f"Bạn đã {verb}."
    result: dict = {"answer": answer}
    required_keys = list((mission.get("output_schema") or {}).get("properties", {}).keys())
    if "summary" in required_keys:
        result["summary"] = answer
    if "actions_taken" in required_keys:
        result["actions_taken"] = []
    if "files" in required_keys:
        result["files"] = []
    evidence = [
        {
            "source": "todo_approval",
            "kind": "summary",
            "summary": answer,
            "stub": False,
        }
    ]
    return {
        "evidence": evidence,
        "result": result,
        "notes": ["Todo approval applied from Lark card"],
        "errors": [],
    }
