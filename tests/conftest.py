"""Test setup — environment first, then app imports.

Tests run against an in-memory SQLite DB (no Postgres/Redis needed) and
with API-key auth disabled. Celery dispatch is monkeypatched per test, so
no broker is needed either.

No test reaches a real external service (AR-21). ``infra.config.Settings``
reads ``.env``, but process env wins over ``.env`` in pydantic-settings,
so every endpoint / credential a dev ``.env`` may hold is overridden
here BEFORE the first app import: LLM, embeddings, Cloudflare, Neo4j,
Qdrant, MinIO, MLflow, LangSmith, Tavily, Slack, Lark, the user service.
On top of that a socket guard (``_block_external_network``) refuses any
TCP connect outside loopback and to the dev stack's loopback ports, and
the session summary reports every refused attempt. A test that needs a
real service is marked ``@pytest.mark.live`` and only runs with
``AGENTIC_LIVE_TESTS=1`` (then neither the overrides nor the guard apply).
"""

import os
import tempfile

LIVE_TESTS = os.environ.get("AGENTIC_LIVE_TESTS") == "1"

# Unroutable on purpose: port 9 (discard) on loopback refuses at once,
# and the socket guard below blocks it before the kernel sees it.
UNREACHABLE_HTTP = "http://127.0.0.1:9"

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
os.environ["MLFLOW_TRACKING_URI"] = "sqlite:///" + os.path.join(
    tempfile.mkdtemp(prefix="pytest-mlflow-"), "mlflow.db"
)

# Every external endpoint / credential a dev .env may carry.
NEUTRALIZED_ENV = {
    "LLM_PROVIDER": "litellm",
    "LLM_API_BASE": UNREACHABLE_HTTP,
    "LLM_API_KEY": "",
    "LLM_REQUEST_MAX_RETRIES": "0",
    "ROUTER_LLM_MODEL": "",
    "CLOUDFLARE_ACCOUNT_ID": "",
    "CLOUDFLARE_API_TOKEN": "",
    "EMBEDDING_API_BASE": UNREACHABLE_HTTP,
    "EMBEDDING_API_KEY": "",
    "ANTHROPIC_API_KEY": "",
    "OPENAI_API_KEY": "",
    "RAG_SERVICE_API_KEY": "",
    # GenAI eval judge routing (scripts/eval_mission.py): a dev .env must
    # not point a test at a real judge provider/model.
    "JUDGE_PROVIDER": "",
    "JUDGE_MODEL": "",
    "LANGSMITH_API_KEY": "",
    "LANGSMITH_ENDPOINT": UNREACHABLE_HTTP,
    "TAVILY_API_KEY": "",
    "SLACK_WEBHOOK_URL": "",
    "NEO4J_URI": "bolt://127.0.0.1:9",
    "NEO4J_PASSWORD": "",
    "QDRANT_URL": UNREACHABLE_HTTP,
    "QDRANT_API_KEY": "",
    "MINIO_ENDPOINT": "127.0.0.1:9",
    "MINIO_PRESIGN_ENDPOINT": "",
    "MINIO_ACCESS_KEY": "",
    "MINIO_SECRET_KEY": "",
    "MLFLOW_S3_ENDPOINT_URL": UNREACHABLE_HTTP,
    "AWS_ACCESS_KEY_ID": "",
    "AWS_SECRET_ACCESS_KEY": "",
    "MCP_SERVER_URL": "",
    "LARK_MCP_SERVER_URL": "",
    "LARK_APP_ID": "",
    "LARK_APP_SECRET": "",
    "LARK_APP_SECRET_FILE": "",
    "USER_SERVICE_URL": UNREACHABLE_HTTP,
    "USER_SERVICE_API_KEY": "",
    "SANDBOX_API_KEY": "",
    "PLATFORM_BASE_URL": UNREACHABLE_HTTP,
    "PLATFORM_API_KEY": "",
    "REDIS_URL": "redis://127.0.0.1:9/0",
    "JWT_SECRET": "",
}
if not LIVE_TESTS:
    os.environ.update(NEUTRALIZED_ENV)

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.main import create_app  # noqa: E402
from app.runtime_ports import install_runtime_ports  # noqa: E402
from infra.db import SessionLocal, engine, get_db  # noqa: E402
from infra.models import Base  # noqa: E402

# --- external network guard (AR-21) ---------------------------------------

# Dev stack ports published on loopback (LiteLLM, MLflow, Postgres,
# Qdrant, Redis, Neo4j, MinIO, the API / user service, MCP tools) plus
# the UNREACHABLE_HTTP port. Other loopback ports stay allowed
# (in-process test servers, asyncio socketpairs).
DEV_STACK_LOOPBACK_PORTS = frozenset(
    {9, 3000, 4000, 5000, 5432, 6333, 6334, 6379, 7474, 7687, 8000, 8001, 9000, 9001}
)
BLOCKED_CONNECTIONS: list[tuple[str, int, str]] = []


class ExternalNetworkBlocked(ConnectionRefusedError):
    """A test tried to reach a real service (see tests/conftest.py)."""


def _is_loopback(host: str) -> bool:
    import ipaddress

    if host in ("localhost", "ip6-localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def guarded_address(address) -> tuple[str, int] | None:
    """(host, port) when a connect to ``address`` must be refused."""
    if not isinstance(address, tuple) or len(address) < 2:
        return None  # AF_UNIX path etc.
    host, port = str(address[0]), int(address[1])
    if not _is_loopback(host) or port in DEV_STACK_LOOPBACK_PORTS:
        return host, port
    return None


def _record_and_refuse(host: str, port: int):
    import traceback

    frames = [
        f"{f.filename}:{f.lineno}"
        for f in traceback.extract_stack()
        if "/tests/" in f.filename and not f.filename.endswith("conftest.py")
    ]
    BLOCKED_CONNECTIONS.append((host, port, frames[-1] if frames else "?"))
    raise ExternalNetworkBlocked(f"pytest: external connection to {host}:{port} blocked")


@pytest.fixture(scope="session", autouse=True)
def _block_external_network():
    """Refuse TCP connects outside loopback and to dev-stack ports.

    Patched at ``socket.socket.connect`` / ``connect_ex`` (every client
    library — httpx, requests, neo4j, redis, qdrant, minio — ends
    there) plus ``getaddrinfo`` for non-local names, so a test fails
    fast instead of resolving a real host. Skipped for live runs.
    """
    if LIVE_TESTS:
        yield
        return
    import socket

    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex
    real_getaddrinfo = socket.getaddrinfo

    def connect(sock, address):
        blocked = guarded_address(address)
        if blocked:
            _record_and_refuse(*blocked)
        return real_connect(sock, address)

    def connect_ex(sock, address):
        blocked = guarded_address(address)
        if blocked:
            _record_and_refuse(*blocked)
        return real_connect_ex(sock, address)

    def getaddrinfo(host, port, *args, **kwargs):
        name = host.decode() if isinstance(host, bytes) else host
        if name and not _is_loopback(str(name)):
            _record_and_refuse(str(name), int(port or 0))
        return real_getaddrinfo(host, port, *args, **kwargs)

    socket.socket.connect = connect
    socket.socket.connect_ex = connect_ex
    socket.getaddrinfo = getaddrinfo
    try:
        yield
    finally:
        socket.socket.connect = real_connect
        socket.socket.connect_ex = real_connect_ex
        socket.getaddrinfo = real_getaddrinfo


# Runtime tests call graph nodes directly, without create_app(): the
# platform services must be installed for them too.
install_runtime_ports()


def pytest_configure(config):
    # Registered here (not in pyproject.toml) so the guard is
    # self-contained in the tests package.
    config.addinivalue_line(
        "markers",
        "live: needs real external services (LLM, Neo4j, Qdrant, ...); "
        "skipped unless AGENTIC_LIVE_TESTS=1",
    )


def pytest_collection_modifyitems(config, items):
    if LIVE_TESTS:
        return
    skip_live = pytest.mark.skip(reason="live test: set AGENTIC_LIVE_TESTS=1 to run")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip_live)


def pytest_terminal_summary(terminalreporter):
    if LIVE_TESTS:
        terminalreporter.write_line("external network guard: OFF (AGENTIC_LIVE_TESTS=1)")
        return
    terminalreporter.write_line(
        f"external network guard: {len(BLOCKED_CONNECTIONS)} connection attempt(s) blocked"
    )
    for host, port, where in BLOCKED_CONNECTIONS:
        terminalreporter.write_line(f"  blocked {host}:{port}  {where}")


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
    settings themselves.
    """
    from infra.config import settings

    for server in ("lark", "rag"):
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
