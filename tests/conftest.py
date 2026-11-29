"""Test setup — environment first, then app imports.

Tests run against an in-memory SQLite DB (no Postgres/Redis needed) and
with API-key auth disabled. Celery dispatch is monkeypatched per test, so
no broker is needed either.
"""

import os
import tempfile

os.environ["DATABASE_URL"] = "sqlite:///:memory:"
os.environ["API_KEY"] = ""
os.environ["CELERY_BROKER_URL"] = "memory://"
os.environ["CELERY_RESULT_BACKEND"] = "cache+memory://"
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["CHECKPOINT_ENABLED"] = "false"
os.environ["HARNESS_SOURCE"] = "seed"
# MLflow: no tracing, and any tracking call lands in a throwaway local
# store — never the dev MLflow server a .env points at (pytest runs used
# to fill the live `agentic-runtime` experiment with test executions).
# Tests that exercise MLflow opt in with their own sqlite URI.
os.environ["MLFLOW_TRACING_ENABLED"] = "false"
os.environ["MLFLOW_TRACKING_URI"] = (
    "sqlite:///" + os.path.join(tempfile.mkdtemp(prefix="pytest-mlflow-"), "mlflow.db")
)

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.core.db import SessionLocal, engine, get_db  # noqa: E402
from app.main import create_app  # noqa: E402
from app.models import Base  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def _create_tables():
    Base.metadata.create_all(bind=engine)
    yield
    Base.metadata.drop_all(bind=engine)


@pytest.fixture(autouse=True)
def _isolate_tool_registry():
    """Restore the global tool registry after every test.

    ``load_mcp_tools()`` registers MCP tools into ``registry._tools``;
    a test that runs a mission while ``MCP_SERVER_URL`` is configured
    (e.g. a dev ``.env`` plus a running mock server) would otherwise
    leak those tools into every later test and break the "exactly the
    built-in set" assertions in alphabetical order.
    """
    from runtime.tools import registry as tool_registry

    snapshot = dict(tool_registry._tools)
    yield
    tool_registry._tools.clear()
    tool_registry._tools.update(snapshot)


@pytest.fixture(autouse=True)
def _disable_mcp(monkeypatch):
    """Keep tests off the MCP server a dev ``.env`` may point at.

    Without this, a mission test that happens to run while the mock (or
    a real) MCP server is up loads its tools, and the skill-map cache is
    then built with MCP tool names that the reception test expects to be
    dropped. Tests that exercise MCP opt in by monkeypatching these two
    settings themselves (``tests/test_mock_hotel_mcp.py``).
    """
    from app.config import settings

    for server in ("lark", "hotel"):
        monkeypatch.setattr(settings, f"{server}_mcp_server_url", "")
        monkeypatch.setattr(settings, f"{server}_mcp_tool_capabilities", "")


@pytest.fixture()
def db_session():
    session = SessionLocal()
    try:
        yield session
    finally:
        # Clean all rows so tests are independent (same in-memory DB).
        for table in reversed(Base.metadata.sorted_tables):
            session.execute(table.delete())
        session.commit()
        session.close()


@pytest.fixture()
def client(db_session):
    app = create_app()

    def override_get_db():
        yield db_session

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


@pytest.fixture()
def demo_gazetteer():
    """Gazetteer cache loaded with the demo ontology's keys for one test.

    Cleared afterwards, so a test that asserts fail-closed (empty
    cache links nothing) is not polluted by an earlier refresh.
    """
    from runtime.retrieval_graph import clear_gazetteer_codes
    from tests.retrieval_stubs import refresh_demo_gazetteer

    refresh_demo_gazetteer()
    yield
    clear_gazetteer_codes()


@pytest.fixture()
def lark_mcp_read_tools():
    """Register stand-ins for the Lark READ tools served over MCP.

    Since P1 these five tools exist in the registry only after
    ``load_mcp_tools`` ran against the official Lark MCP server; unit
    tests that need them (scope guards, skill-map tool validation)
    register same-named tools with the registry metadata the live
    ``LARK_MCP_TOOL_CAPABILITIES`` map gives them. The autouse
    registry-isolation fixture restores the registry afterwards.
    """
    from langchain_core.tools import StructuredTool

    from runtime.skills.loader import reset_known_tools_cache
    from runtime.tools.registry import registry

    capabilities = {
        "lark_list_tasklists": "lark_tasks",
        "lark_list_tasklist_tasks": "lark_tasks",
        "lark_get_task": "lark_tasks",
        "lark_get_group": "lark_messaging",
        "lark_get_history": "lark_messaging",
    }
    schema = {"type": "object", "properties": {}, "additionalProperties": True}
    tools = {}
    for name, capability in capabilities.items():
        tool = StructuredTool(
            name=name,
            description=name,
            func=lambda **kw: {"messages": [], "count": 0, "truncated": False},
            args_schema=schema,
        )
        registry.register(
            tool,
            capability=capability,
            permission="mcp",
            read_only=True,
            requires_approval=False,
        )
        tools[name] = tool
    reset_known_tools_cache()
    yield tools
    reset_known_tools_cache()
