"""Phase 4 tests for consent gate, standard SUS scoring, validation, duplicate prevention,
access-controlled anonymised export, and strict dashboard/storage isolation.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from backend.api import create_app
from backend.evaluation import CONSENT_PLACEHOLDER, SUS_ITEMS, compute_sus_score


def test_sus_scoring_known_cases_and_bounds() -> None:
    # Brooke (1996): odd items (score - 1), even items (5 - score), sum * 2.5
    # Best case: 5 on odd (1,3,5,7,9), 1 on even (2,4,6,8,10) -> 100.0
    assert compute_sus_score([5, 1, 5, 1, 5, 1, 5, 1, 5, 1]) == 100.0
    # Neutral midpoint: all 3s -> 50.0
    assert compute_sus_score([3] * 10) == 50.0
    # Worst case: 1 on odd, 5 on even -> 0.0
    assert compute_sus_score([1, 5, 1, 5, 1, 5, 1, 5, 1, 5]) == 0.0
    # Mixed case check: 3+3+2+3+3+4+4+3+3+3 = 31 -> 77.5
    assert compute_sus_score([4, 2, 3, 2, 4, 1, 5, 2, 4, 2]) == 77.5

    # Standard length and 1..5 strict integer validation
    with pytest.raises(ValueError):
        compute_sus_score([3] * 9)
    with pytest.raises(ValueError):
        compute_sus_score([0, 3, 3, 3, 3, 3, 3, 3, 3, 3])
    with pytest.raises(ValueError):
        compute_sus_score([3, 3, 3, 3, 6, 3, 3, 3, 3, 3])
    with pytest.raises(ValueError):
        compute_sus_score([True, 3, 3, 3, 3, 3, 3, 3, 3, 3])  # type: ignore[list-item]


def test_strict_separation_consent_placeholder_and_null_defaults(tmp_path: Path) -> None:
    db_path = tmp_path / "eval_sep.sqlite3"
    app = create_app(evaluation_db_path=db_path, facilitator_token="test-token")
    with TestClient(app) as client:
        # Dashboard MUST NOT link to evaluation UI
        dash_html = client.get("/").text
        assert "/evaluation" not in dash_html

        # Evaluation HTML MUST NOT contain simulation controls or dashboard run buttons
        eval_html = client.get("/evaluation").text
        assert CONSENT_PLACEHOLDER in eval_html
        assert "/scenarios/run" not in eval_html
        assert 'id="runSimulationBtn"' not in eval_html
        assert 'id="nzMap"' not in eval_html
        assert "autofocus" not in eval_html.lower()
        assert "checked" not in eval_html.lower()

        # Config endpoint exposes null initial scale, exact placeholder, and 10 Brooke items
        cfg = client.get("/api/evaluation/config").json()
        assert cfg["consent_placeholder_text"] == CONSENT_PLACEHOLDER
        assert cfg["likert_scale"]["initial"] is None
        assert len(cfg["sus_items"]) == 10
        assert cfg["sus_items"][0]["text"] == SUS_ITEMS[0]["text"]
        assert cfg["sus_items"][9]["text"] == SUS_ITEMS[9]["text"]
        assert len(cfg["domain_items"]) == 4


def test_session_consent_validation_duplicate_and_access_control(tmp_path: Path) -> None:
    db_path = tmp_path / "isolated_eval.sqlite3"
    app = create_app(evaluation_db_path=db_path, facilitator_token="fac-secret-123")
    with TestClient(app) as client:
        # 1. Access control on facilitator routes (create session / export)
        assert (
            client.post("/api/evaluation/sessions", json={"session_id": "WORKSHOP-01"}).status_code
            == 401
        )
        assert (
            client.post(
                "/api/evaluation/sessions",
                json={"session_id": "WORKSHOP-01"},
                headers={"X-Facilitator-Token": "wrong"},
            ).status_code
            == 403
        )
        assert client.get("/api/evaluation/export").status_code == 401
        assert (
            client.get(
                "/api/evaluation/export", headers={"X-Facilitator-Token": "wrong"}
            ).status_code
            == 403
        )

        # Create facilitator session cleanly
        sess_resp = client.post(
            "/api/evaluation/sessions",
            json={
                "session_id": "WORKSHOP-01",
                "label": "CDEM Tabletop",
                "scenario_id": "north_island_cyclone",
            },
            headers={"X-Facilitator-Token": "fac-secret-123"},
        )
        assert sess_resp.status_code == 201
        assert sess_resp.json()["session_id"] == "WORKSHOP-01"

        # 2. Session gate & consent gate
        assert (
            client.post(
                "/api/evaluation/sessions/verify", json={"session_id": "UNKNOWN-99"}
            ).status_code
            == 404
        )
        assert (
            client.post(
                "/api/evaluation/sessions/verify", json={"session_id": "WORKSHOP-01"}
            ).status_code
            == 200
        )

        # Reject unacknowledged consent
        assert (
            client.post(
                "/api/evaluation/consent",
                json={"session_id": "WORKSHOP-01", "consent_acknowledged": False},
            ).status_code
            == 422
        )

        # Reject personal fields (e.g., name / email)
        assert (
            client.post(
                "/api/evaluation/consent",
                json={"session_id": "WORKSHOP-01", "consent_acknowledged": True, "name": "Jane"},
            ).status_code
            == 422
        )

        consent_ok = client.post(
            "/api/evaluation/consent",
            json={"session_id": "WORKSHOP-01", "consent_acknowledged": True},
        )
        assert consent_ok.status_code == 201
        pcode = consent_ok.json()["participant_code"]
        assert pcode.startswith("P-")
        assert consent_ok.json()["consent_acknowledged"] is True
        assert consent_ok.json()["consent_acknowledged_at"]

        valid_payload = {
            "session_id": "WORKSHOP-01",
            "participant_code": pcode,
            "scenario_id": "north_island_cyclone",
            "participant_role": "CDEM / Emergency Management",
            "sus_responses": [5, 1, 5, 1, 5, 1, 5, 1, 5, 1],
            "domain_responses": {
                "decision_realism": 4,
                "algorithmic_transparency": 5,
                "institutional_fit": 4,
                "decision_usefulness": 5,
            },
            "comments": "Clear outage indicators.",
        }

        # 3. Backend validation rejects incomplete, null, out-of-range, bool, wrong role, extra PII
        bad_cases = [
            {**valid_payload, "sus_responses": [5, 1, 5]},  # incomplete
            {**valid_payload, "sus_responses": [5, 1, None, 1, 5, 1, 5, 1, 5, 1]},  # null
            {**valid_payload, "sus_responses": [6, 1, 5, 1, 5, 1, 5, 1, 5, 1]},  # >5
            {**valid_payload, "sus_responses": [0, 1, 5, 1, 5, 1, 5, 1, 5, 1]},  # <1
            {**valid_payload, "sus_responses": [True, 1, 5, 1, 5, 1, 5, 1, 5, 1]},  # bool
            {
                **valid_payload,
                "domain_responses": {**valid_payload["domain_responses"], "decision_realism": 0},
            },
            {
                **valid_payload,
                "domain_responses": {
                    "decision_realism": 4,
                    "algorithmic_transparency": 5,
                    "institutional_fit": 4,
                },  # missing decision_usefulness
            },
            {**valid_payload, "participant_role": "Fake Role"},
            {**valid_payload, "participant_code": "P-UNCONSENTED"},
            {**valid_payload, "email": "user@example.com"},
        ]
        for bad in bad_cases:
            r_bad = client.post("/api/evaluation/responses", json=bad)
            assert r_bad.status_code == 422, f"Expected 422 for payload {bad}, got {r_bad.status_code}"

        # 4. Valid submission succeeds & computes exact SUS without mixing domain items
        r_ok = client.post("/api/evaluation/responses", json=valid_payload)
        assert r_ok.status_code == 201
        r_body = r_ok.json()
        assert r_body["sus_score"] == 100.0
        assert r_body["domain_responses"]["decision_realism"] == 4

        # 5. Duplicate submission for same participant_code is blocked (409 Conflict)
        r_dup = client.post("/api/evaluation/responses", json=valid_payload)
        assert r_dup.status_code == 409

        # 6. Facilitator JSON and CSV export succeed, report SUS & domain separately, and store separately
        exp_json = client.get(
            "/api/evaluation/export",
            params={"format": "json", "session_id": "WORKSHOP-01"},
            headers={"X-Facilitator-Token": "fac-secret-123"},
        )
        assert exp_json.status_code == 200
        ej = exp_json.json()
        assert ej["anonymised"] is True
        assert ej["count"] == 1
        assert ej["sus_summary"]["mean"] == 100.0
        assert ej["domain_summary"]["decision_realism"]["mean"] == 4.0
        assert set(ej["responses"][0].keys()).isdisjoint({"name", "email", "ip", "ip_address"})

        exp_csv = client.get(
            "/api/evaluation/export",
            params={"format": "csv", "session_id": "WORKSHOP-01"},
            headers={"X-Facilitator-Token": "fac-secret-123"},
        )
        assert exp_csv.status_code == 200
        rows = list(csv.DictReader(io.StringIO(exp_csv.text)))
        assert len(rows) == 1
        assert rows[0]["participant_code"] == pcode
        assert rows[0]["sus_score"] == "100.0"

        # 7. Storage separation check: SQLite DB lives strictly at db_path, not inside /data
        assert db_path.is_file()
        data_dir = Path(__file__).resolve().parent.parent.parent / "data"
        assert list(data_dir.rglob("*.sqlite*")) == []


def test_export_unavailable_when_facilitator_token_unset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DSS_FACILITATOR_TOKEN", raising=False)
    app = create_app(evaluation_db_path=tmp_path / "no_tok.sqlite3")
    with TestClient(app) as client:
        resp = client.get("/api/evaluation/export")
        assert resp.status_code == 503


def test_facilitator_session_links_scenario_and_run_id_in_export(tmp_path: Path) -> None:
    db_path = tmp_path / "eval_run_link.sqlite3"
    app = create_app(evaluation_db_path=db_path, facilitator_token="fac-link-token")
    with TestClient(app) as client:
        sess = client.post(
            "/api/evaluation/sessions",
            json={
                "session_id": "LINKED-01",
                "label": "Run-linked workshop",
                "scenario_id": "north_island_cyclone",
                "run_id": "run_abc123",
            },
            headers={"X-Facilitator-Token": "fac-link-token"},
        )
        assert sess.status_code == 201
        assert sess.json()["scenario_id"] == "north_island_cyclone"
        assert sess.json()["run_id"] == "run_abc123"

        ver = client.post("/api/evaluation/sessions/verify", json={"session_id": "LINKED-01"})
        assert ver.status_code == 200
        assert ver.json()["session"]["scenario_id"] == "north_island_cyclone"
        assert ver.json()["session"]["run_id"] == "run_abc123"

        consent = client.post(
            "/api/evaluation/consent",
            json={"session_id": "LINKED-01", "consent_acknowledged": True},
        )
        assert consent.status_code == 201
        assert consent.json()["run_id"] == "run_abc123"
        pcode = consent.json()["participant_code"]

        # Participant leaves scenario_id and run_id blank -> inherits facilitator session link.
        sub = client.post(
            "/api/evaluation/responses",
            json={
                "session_id": "LINKED-01",
                "participant_code": pcode,
                "scenario_id": "   ",
                "run_id": "",
                "participant_role": "Fuel Sector / Logistics Operations",
                "sus_responses": [4, 2, 4, 2, 4, 2, 4, 2, 4, 2],
                "domain_responses": {
                    "decision_realism": 4,
                    "algorithmic_transparency": 4,
                    "institutional_fit": 4,
                    "decision_usefulness": 4,
                },
            },
        )
        assert sub.status_code == 201
        assert sub.json()["scenario_id"] == "north_island_cyclone"
        assert sub.json()["run_id"] == "run_abc123"

        exp_json = client.get(
            "/api/evaluation/export",
            params={"format": "json", "session_id": "LINKED-01"},
            headers={"X-Facilitator-Token": "fac-link-token"},
        ).json()
        assert exp_json["count"] == 1
        assert exp_json["responses"][0]["scenario_id"] == "north_island_cyclone"
        assert exp_json["responses"][0]["run_id"] == "run_abc123"

        exp_csv = client.get(
            "/api/evaluation/export",
            params={"format": "csv", "session_id": "LINKED-01"},
            headers={"X-Facilitator-Token": "fac-link-token"},
        ).text
        rows = list(csv.DictReader(io.StringIO(exp_csv)))
        assert len(rows) == 1
        assert rows[0]["scenario_id"] == "north_island_cyclone"
        assert rows[0]["run_id"] == "run_abc123"
