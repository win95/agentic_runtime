"""The RAG split (PR #21) moved ingest/documents/ontology out of this
repo. Mission-runtime phase work must not reintroduce their imports,
routers or beat entries, and the lark-frame image must ship the
modules the frame imports. No Postgres, no network.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_beat_schedule_has_no_rag_split_entries():
    from app.worker.celery_app import celery_app

    schedule = celery_app.conf.beat_schedule
    assert "run-ingest-batch" not in schedule
    assert "ontology-projection-drain" not in schedule
    assert "tick-active-mission-runtimes" in schedule


def test_app_has_no_documents_or_ontology_routes():
    from app.main import app

    paths = {getattr(r, "path", "") for r in app.routes}
    assert not any(p.startswith(("/documents", "/ontology")) for p in paths)


def test_models_package_does_not_import_rag_split_modules():
    import infra.models as models

    for name in ("Document", "DocumentACL", "IngestRun", "IngestQuarantine"):
        assert not hasattr(models, name), name


def test_migration_0020_batch_ops_do_not_force_table_recreate():
    """recreate="always" rebuilt the table on Postgres and failed on the
    primary-key dependency; "auto" only recreates where ALTER cannot."""
    text = (ROOT / "alembic/versions/0020_mission_runtime_phase4.py").read_text()
    assert 'recreate="always"' not in text
    assert len(re.findall(r'recreate="auto"', text)) == 4


def test_lark_frame_image_ships_card_action_gate_modules():
    text = (ROOT / "services/lark_frame/Dockerfile").read_text()
    assert "COPY runtime/mission_runtime.py ./runtime/mission_runtime.py" in text
    assert (
        "COPY runtime/router/mission_binding.py ./runtime/router/mission_binding.py" in text
    )
