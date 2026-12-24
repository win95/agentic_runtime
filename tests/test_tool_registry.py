"""Tool Registry tests — registration, schemas, permission checks."""



import runtime.tools  # noqa: F401 — importing registers the built-in tools
from runtime.tools.registry import registry

TAVILY_TOOLS = {"tavily_search", "tavily_extract"}

LARK_TOOLS = {
    "lark_create_group",
    "lark_send_message",
    "lark_get_group",
    "lark_upload_image",
    "lark_add_members",
    "lark_reply_message",
    "lark_get_history",
    "lark_update_group",
}

EXPECTED_TOOLS = {
    "search_fault_history",
    "get_maintenance_records",
    "search_technical_documents",
    "query_asset_relationships",
    "get_sensor_data",
    "calculate_failure_rate",
    # Admin tools (runtime/tools/admin_tools.py).
    "get_executions",
    "get_missions",
    "list_agents",
    "system_health",
    "save_mission",
    "delete_mission",
    "dispatch_execution",
    "cancel_execution",
    "reply_to_guest",
    # No confirm stub anymore (Phase 3): the confirm tool is
    # session-scoped, its stub is registered lazily by the agent under
    # the pipeline-id name (confirm_booking_create), never at import.
}

FAULT_CONTEXT = {
    "mission_id": "fault_analysis",
    "tenant": "default",
    "execution_id": "exec_test",
    "capabilities": ["fault_history", "maintenance_analysis", "knowledge_retrieval"],
}


def test_tool_schemas_valid():
    for entry in registry.list():
        assert entry.name
        assert entry.description
        assert entry.capability
        assert entry.tool is not None
        # LangChain infers the args schema from the typed signature; it is
        # legitimately empty for parameterless tools (system_health).
        assert isinstance(entry.input_schema, dict)


def test_permission_check_denies_unlisted_capability():
    # sensor_data and asset_relations are NOT in the mission's capabilities.
    assert registry.check("get_sensor_data", FAULT_CONTEXT) is False
    assert registry.check("query_asset_relationships", FAULT_CONTEXT) is False
    assert registry.check("nonexistent_tool", FAULT_CONTEXT) is False


