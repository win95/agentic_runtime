"""Task-confirmation gate (E5) — tier 2 of the mission gate (D5).

Runs in ``resolve_mission``, right after the mission is determined
and before ``create_execution``. It checks ONLY what is already
declared — nothing is invented here:

1. The matched flow is ``executable`` in the router catalog (flows of
   a second mapped skill are not executable; the execution's flow
   subgraph only runs the first mapped skill's map).
2. The merged input satisfies the mission's ``input_schema`` — the same
   Layer-1 validator ``create_execution`` uses (``anyOf``: interactive
   ``{message, chat_id}`` or scheduled ``{mode}``).
3. A ``resume_gated`` flow has prior turns to resume from (history or
   pending turns) — the same condition the flow subgraph enforces
   (``runtime/subgraph/flow.py`` ends the turn when a resume-gated
   flow is declared on a fresh turn).

Any failure flips the turn to ``clarify`` (with a question naming the
missing piece) instead of creating an execution the worker would only
bounce back from.
"""

from __future__ import annotations

from runtime.router.catalog import catalog_flow_executable
from runtime.security import validate_execution_input_data


def _catalog_flow(catalog: dict, flow_id: str) -> dict | None:
    for flow in catalog.get("flows") or []:
        if flow["id"] == flow_id:
            return flow
    return None


def _prior_turn_count(state: dict, pending_turns: list[dict]) -> int:
    history = state.get("history") or {}
    turns = history.get("turns") or []
    return len(turns) + len(pending_turns or [])


def check_task_confirmation(
    state: dict, merged_input: dict, pending_turns: list[dict] | None = None
) -> dict | None:
    """E5 field-check. Returns None (pass) or a clarify update dict.

    The clarify update carries ``decision="clarify"``,
    ``missing_info`` and a ``reply`` question; the caller merges it
    into state and routes to ``fast_answer`` (clarify renders there).
    """
    flow_id = state.get("flow_id")
    if not flow_id:
        return None  # no flow matched — nothing declared to check
    catalog = state.get("catalog") or {}
    if not catalog_flow_executable(catalog, flow_id):
        return {
            "decision": "clarify",
            "reply": (
                f"Tôi chưa chạy được việc này ({flow_id}) trong lượt này — "
                "bạn mô tả lại giúp tôi việc cần làm nhé."
            ),
            "missing_info": [f"flow {flow_id} is not executable"],
            "gate_blocked": f"flow_not_executable:{flow_id}",
        }
    flow = _catalog_flow(catalog, flow_id)
    if flow and flow.get("resume_gated"):
        if _prior_turn_count(state, pending_turns or []) == 0:
            return {
                "decision": "clarify",
                "reply": (
                    "Việc này tiếp nối một việc trước đó, nhưng tôi chưa "
                    "thấy lượt trò chuyện nào trước đó — bạn nhắc lại "
                    "giúp tôi việc cần tiếp tục nhé."
                ),
                "missing_info": [f"flow {flow_id} is resume-gated, no prior turns"],
                "gate_blocked": f"resume_gated_no_prior_turns:{flow_id}",
            }
    mission = state.get("mission") or {}
    problems = validate_execution_input_data(mission, merged_input)
    if problems:
        return {
            "decision": "clarify",
            "reply": (
                "Tôi chưa đủ thông tin để làm việc này: "
                + "; ".join(problems)
                + " — bạn bổ sung giúp tôi nhé."
            ),
            "missing_info": problems,
            "gate_blocked": "missing_required_input_fields",
        }
    return None
