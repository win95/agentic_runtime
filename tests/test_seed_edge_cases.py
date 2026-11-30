"""Edge-case seed tests — poison projection row.

No live Neo4j: the drain runs against the in-memory fake graph store.
"""

from app.core.db import SessionLocal
from ontology.models import OntologyProjectionState
from ontology.projection import provider as provider_module
from ontology.projection.engine import drain_pending_projections
from seeds.seed_edge_cases import POISON_SUBJECT_REF, plant_poison_row
from seeds.seed_edge_cases import main as seed_edge_main
from tests.ontology.test_projection_fake_store import FakeGraphStore


def test_plant_poison_row_idempotent(db_session):
    db = SessionLocal()
    try:
        first = plant_poison_row(db)
        assert first == {"planted": True, "status": "pending"}
        second = plant_poison_row(db)
        assert second == {"planted": False, "status": "pending"}
        rows = (
            db.query(OntologyProjectionState)
            .filter_by(subject_ref=POISON_SUBJECT_REF)
            .all()
        )
        assert len(rows) == 1
        row = rows[0]
        assert row.subject_kind == "relationship"
        assert row.canonical_version == 1
        assert row.attempts == 0
    finally:
        db.close()


def test_poison_row_goes_dead_after_max_attempts(db_session, monkeypatch):
    monkeypatch.setattr(provider_module, "_store", FakeGraphStore())
    db = SessionLocal()
    try:
        plant_poison_row(db)
        # One attempt is enough when max_attempts=1: the drain cannot
        # parse the ref, records the failure, and marks the row dead.
        result = drain_pending_projections(db, max_attempts=1)
        assert result["dead"] == 1
        assert result["errors"] == 1
        assert result["processed"] == 0
        row = (
            db.query(OntologyProjectionState)
            .filter_by(subject_ref=POISON_SUBJECT_REF)
            .one()
        )
        assert row.status == "dead"
        assert row.attempts == 1
        assert "rel:seed-edge-poison" in (row.last_error or "")
    finally:
        db.close()


def test_seed_edge_cases_dry_run(capsys, db_session):
    assert seed_edge_main(["--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "Dry run OK" in out
    assert "would plant 1 row" in out
    db = SessionLocal()
    try:
        assert db.query(OntologyProjectionState).count() == 0
    finally:
        db.close()

