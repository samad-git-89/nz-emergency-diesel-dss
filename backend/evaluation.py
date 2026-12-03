"""Practitioner evaluation module (consent gate, SUS, and domain Likert items).

Evaluation records are persisted in a dedicated SQLite database strictly separated
from simulation run storage and linked only by ``session_id`` and optional ``scenario_id``
or ``run_id``. No participant names, emails, or IP addresses are collected or stored.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import re
import secrets
import sqlite3
import statistics
import threading
from typing import Annotated, Any, Literal, Sequence

from fastapi import FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse
from pydantic import AfterValidator, BaseModel, BeforeValidator, ConfigDict, Field

CONSENT_PLACEHOLDER: str = "REPLACE WITH ETHICS-APPROVED WORDING (University of Waikato HREC)"
ETHICS_NOTICE: str = (
    "Ethics approval (e.g., University of Waikato HREC) and replacement of the placeholder "
    "consent wording are required before any practitioner study use."
)

DEFAULT_EVALUATION_DB_PATH: Path = (
    Path(__file__).resolve().parent.parent / "evaluation_data" / "evaluation.sqlite3"
)

SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,40}$")
PARTICIPANT_CODE_RE = re.compile(r"^P-[A-F0-9]{10}$")

# Standard 10-item System Usability Scale (Brooke, 1996) in standard wording and order.
SUS_ITEMS: tuple[dict[str, Any], ...] = (
    {
        "index": 1,
        "polarity": "positive",
        "text": "I think that I would like to use this system frequently.",
    },
    {
        "index": 2,
        "polarity": "negative",
        "text": "I found the system unnecessarily complex.",
    },
    {
        "index": 3,
        "polarity": "positive",
        "text": "I thought the system was easy to use.",
    },
    {
        "index": 4,
        "polarity": "negative",
        "text": "I think that I would need the support of a technical person to be able to use this system.",
    },
    {
        "index": 5,
        "polarity": "positive",
        "text": "I found the various functions in this system were well integrated.",
    },
    {
        "index": 6,
        "polarity": "negative",
        "text": "I thought there was too much inconsistency in this system.",
    },
    {
        "index": 7,
        "polarity": "positive",
        "text": "I would imagine that most people would learn to use this system very quickly.",
    },
    {
        "index": 8,
        "polarity": "negative",
        "text": "I found the system very cumbersome to use.",
    },
    {
        "index": 9,
        "polarity": "positive",
        "text": "I felt very confident using the system.",
    },
    {
        "index": 10,
        "polarity": "negative",
        "text": "I needed to learn a lot of things before I could get going with this system.",
    },
)

DOMAIN_ITEMS: tuple[dict[str, str], ...] = (
    {
        "key": "decision_realism",
        "label": "Decision Realism",
        "text": "The disruptions, transport constraints, and stockout trade-offs represented in the tool feel realistic for an Aotearoa New Zealand fuel emergency.",
    },
    {
        "key": "algorithmic_transparency",
        "label": "Algorithmic Transparency",
        "text": "It is clear why the model dispatches fuel where it does and which constraints (driver shift, power, or corridor blockages) limit feasibility.",
    },
    {
        "key": "institutional_fit",
        "label": "Institutional Fit (NEMA / CDEM / Fuel Sector)",
        "text": "The tool outputs and terminology align well with NEMA, CDEM Group, and fuel-sector emergency coordination workflows.",
    },
    {
        "key": "decision_usefulness",
        "label": "Decision Usefulness",
        "text": "Comparing intervention options with Monte Carlo spread and paired deltas is useful for tabletop exercises or planning discussions.",
    },
)

PARTICIPANT_ROLES: tuple[str, ...] = (
    "CDEM / Emergency Management",
    "NEMA / Central Government",
    "Fuel Sector / Logistics Operations",
    "Lifelines / Infrastructure Utility",
    "Local Government / Council",
    "Researcher / Academic",
    "Other",
)


def _reject_non_strict_int(v: Any) -> int:
    if isinstance(v, bool) or not isinstance(v, int):
        raise ValueError("Rating must be an integer between 1 and 5.")
    return v


def _check_likert_range(v: int) -> int:
    if not (1 <= v <= 5):
        raise ValueError("Rating must be between 1 and 5.")
    return v


LikertRating = Annotated[int, BeforeValidator(_reject_non_strict_int), AfterValidator(_check_likert_range)]


def compute_sus_score(scores: Sequence[int]) -> float:
    """Compute Brooke (1996) SUS score on a 0–100 scale from 10 integer 1–5 responses."""
    if len(scores) != 10:
        raise ValueError(f"SUS requires exactly 10 responses; got {len(scores)}.")
    total = 0
    for idx, val in enumerate(scores):
        if isinstance(val, bool) or not isinstance(val, int) or not (1 <= val <= 5):
            raise ValueError(f"SUS item {idx + 1} must be an integer between 1 and 5 (got {val!r}).")
        # Odd items (1-indexed: even indices 0, 2, 4, 6, 8) -> (score - 1)
        # Even items (1-indexed: odd indices 1, 3, 5, 7, 9) -> (5 - score)
        total += (val - 1) if (idx % 2 == 0) else (5 - val)
    return float(total * 2.5)


class CreateSessionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str | None = Field(default=None, min_length=4, max_length=40)
    label: str | None = Field(default=None, max_length=120)
    scenario_id: str | None = Field(default=None, max_length=100)
    run_id: str | None = Field(default=None, max_length=64)


class VerifySessionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(..., min_length=4, max_length=40)


class ConsentAcknowledgeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(..., min_length=4, max_length=40)
    consent_acknowledged: Literal[True]


class DomainRatings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision_realism: LikertRating
    algorithmic_transparency: LikertRating
    institutional_fit: LikertRating
    decision_usefulness: LikertRating


class EvaluationSubmitRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(..., min_length=4, max_length=40)
    participant_code: str = Field(..., min_length=4, max_length=32)
    scenario_id: str | None = Field(default=None, max_length=100)
    run_id: str | None = Field(default=None, max_length=64)
    participant_role: str = Field(..., min_length=1, max_length=80)
    sus_responses: list[LikertRating] = Field(..., min_length=10, max_length=10)
    domain_responses: DomainRatings
    comments: str | None = Field(default=None, max_length=2000)


class SessionNotFoundError(LookupError):
    pass


class ParticipantConsentError(ValueError):
    pass


class DuplicateSubmissionError(ValueError):
    pass


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class EvaluationStore:
    """Thread-safe SQLite store for consent records and anonymised practitioner evaluations."""

    def __init__(self, db_path: Path | str = DEFAULT_EVALUATION_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    label TEXT,
                    scenario_id TEXT,
                    run_id TEXT,
                    created_at TEXT NOT NULL,
                    active INTEGER NOT NULL DEFAULT 1
                );

                CREATE TABLE IF NOT EXISTS participants (
                    participant_code TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL REFERENCES sessions(session_id),
                    consent_acknowledged INTEGER NOT NULL,
                    consent_acknowledged_at TEXT NOT NULL,
                    submitted INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS responses (
                    response_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    participant_code TEXT NOT NULL UNIQUE REFERENCES participants(participant_code),
                    session_id TEXT NOT NULL REFERENCES sessions(session_id),
                    scenario_id TEXT,
                    run_id TEXT,
                    consent_acknowledged INTEGER NOT NULL,
                    consent_acknowledged_at TEXT NOT NULL,
                    participant_role TEXT NOT NULL,
                    sus_q1 INTEGER NOT NULL,
                    sus_q2 INTEGER NOT NULL,
                    sus_q3 INTEGER NOT NULL,
                    sus_q4 INTEGER NOT NULL,
                    sus_q5 INTEGER NOT NULL,
                    sus_q6 INTEGER NOT NULL,
                    sus_q7 INTEGER NOT NULL,
                    sus_q8 INTEGER NOT NULL,
                    sus_q9 INTEGER NOT NULL,
                    sus_q10 INTEGER NOT NULL,
                    sus_score REAL NOT NULL,
                    domain_decision_realism INTEGER NOT NULL,
                    domain_algorithmic_transparency INTEGER NOT NULL,
                    domain_institutional_fit INTEGER NOT NULL,
                    domain_decision_usefulness INTEGER NOT NULL,
                    comments TEXT,
                    submitted_at TEXT NOT NULL
                );
                """
            )

    def create_session(
        self,
        *,
        session_id: str | None = None,
        label: str | None = None,
        scenario_id: str | None = None,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        sid = session_id.strip() if session_id else f"SES-{secrets.token_hex(4).upper()}"
        if not SESSION_ID_RE.match(sid):
            raise ValueError(
                "session_id must be 4–40 characters matching [A-Za-z0-9_-]."
            )
        label_clean = label.strip() or None if label is not None else None
        scenario_clean = scenario_id.strip() or None if scenario_id is not None else None
        run_clean = run_id.strip() or None if run_id is not None else None
        created_at = _utc_now_iso()
        with self._lock, self._connect() as conn:
            existing = conn.execute(
                "SELECT session_id FROM sessions WHERE session_id = ?", (sid,)
            ).fetchone()
            if existing is not None:
                raise DuplicateSubmissionError(f"Session '{sid}' already exists.")
            conn.execute(
                """
                INSERT INTO sessions (session_id, label, scenario_id, run_id, created_at, active)
                VALUES (?, ?, ?, ?, ?, 1)
                """,
                (sid, label_clean, scenario_clean, run_clean, created_at),
            )
        return {
            "session_id": sid,
            "label": label_clean,
            "scenario_id": scenario_clean,
            "run_id": run_clean,
            "created_at": created_at,
            "active": True,
        }

    def get_session(self, session_id: str) -> dict[str, Any]:
        sid = session_id.strip()
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT session_id, label, scenario_id, run_id, created_at, active FROM sessions WHERE session_id = ?",
                (sid,),
            ).fetchone()
            if row is None or not bool(row["active"]):
                raise SessionNotFoundError(f"Evaluation session '{sid}' was not found or is inactive.")
            return {
                "session_id": row["session_id"],
                "label": row["label"],
                "scenario_id": row["scenario_id"],
                "run_id": row["run_id"],
                "created_at": row["created_at"],
                "active": bool(row["active"]),
            }

    def list_sessions(self) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT s.session_id, s.label, s.scenario_id, s.run_id, s.created_at, s.active,
                       COUNT(r.response_id) AS response_count
                FROM sessions s
                LEFT JOIN responses r ON r.session_id = s.session_id
                GROUP BY s.session_id
                ORDER BY s.created_at DESC
                """
            ).fetchall()
            return [
                {
                    "session_id": row["session_id"],
                    "label": row["label"],
                    "scenario_id": row["scenario_id"],
                    "run_id": row["run_id"],
                    "created_at": row["created_at"],
                    "active": bool(row["active"]),
                    "response_count": int(row["response_count"]),
                }
                for row in rows
            ]

    def record_consent(self, session_id: str) -> dict[str, Any]:
        sess = self.get_session(session_id)
        pcode = f"P-{secrets.token_hex(5).upper()}"
        consented_at = _utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO participants (
                    participant_code, session_id, consent_acknowledged, consent_acknowledged_at, submitted
                ) VALUES (?, ?, 1, ?, 0)
                """,
                (pcode, sess["session_id"], consented_at),
            )
        return {
            "session_id": sess["session_id"],
            "participant_code": pcode,
            "consent_acknowledged": True,
            "consent_acknowledged_at": consented_at,
            "scenario_id": sess["scenario_id"],
            "run_id": sess["run_id"],
        }

    def submit_response(self, req: EvaluationSubmitRequest) -> dict[str, Any]:
        if req.participant_role not in PARTICIPANT_ROLES:
            raise ValueError(
                f"Invalid participant_role '{req.participant_role}'; must be one of {PARTICIPANT_ROLES}."
            )

        sus_score = compute_sus_score(req.sus_responses)
        submitted_at = _utc_now_iso()
        comments_clean = req.comments.strip() if req.comments else None

        with self._lock, self._connect() as conn:
            sess = conn.execute(
                "SELECT session_id, scenario_id, run_id, active FROM sessions WHERE session_id = ?",
                (req.session_id.strip(),),
            ).fetchone()
            if sess is None or not bool(sess["active"]):
                raise SessionNotFoundError(
                    f"Evaluation session '{req.session_id}' was not found or is inactive."
                )

            part = conn.execute(
                """
                SELECT participant_code, session_id, consent_acknowledged, consent_acknowledged_at, submitted
                FROM participants WHERE participant_code = ?
                """,
                (req.participant_code.strip(),),
            ).fetchone()
            if part is None:
                raise ParticipantConsentError(
                    "Invalid participant_code; informed consent must be acknowledged first."
                )
            if part["session_id"] != sess["session_id"]:
                raise ParticipantConsentError(
                    "participant_code does not belong to the specified session_id."
                )
            if not bool(part["consent_acknowledged"]):
                raise ParticipantConsentError("Informed consent has not been acknowledged.")
            if bool(part["submitted"]):
                raise DuplicateSubmissionError(
                    f"Duplicate submission rejected for participant_code '{part['participant_code']}'."
                )

            existing_resp = conn.execute(
                "SELECT 1 FROM responses WHERE participant_code = ?",
                (part["participant_code"],),
            ).fetchone()
            if existing_resp is not None:
                raise DuplicateSubmissionError(
                    f"Duplicate submission rejected for participant_code '{part['participant_code']}'."
                )

            req_scen = req.scenario_id.strip() or None if req.scenario_id is not None else None
            req_run = req.run_id.strip() or None if req.run_id is not None else None
            scenario_id = req_scen if req_scen is not None else sess["scenario_id"]
            run_id = req_run if req_run is not None else sess["run_id"]

            conn.execute(
                """
                INSERT INTO responses (
                    participant_code, session_id, scenario_id, run_id,
                    consent_acknowledged, consent_acknowledged_at,
                    participant_role,
                    sus_q1, sus_q2, sus_q3, sus_q4, sus_q5,
                    sus_q6, sus_q7, sus_q8, sus_q9, sus_q10,
                    sus_score,
                    domain_decision_realism, domain_algorithmic_transparency,
                    domain_institutional_fit, domain_decision_usefulness,
                    comments, submitted_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    part["participant_code"],
                    sess["session_id"],
                    scenario_id,
                    run_id,
                    1,
                    part["consent_acknowledged_at"],
                    req.participant_role,
                    *[int(x) for x in req.sus_responses],
                    sus_score,
                    int(req.domain_responses.decision_realism),
                    int(req.domain_responses.algorithmic_transparency),
                    int(req.domain_responses.institutional_fit),
                    int(req.domain_responses.decision_usefulness),
                    comments_clean,
                    submitted_at,
                ),
            )
            conn.execute(
                "UPDATE participants SET submitted = 1 WHERE participant_code = ?",
                (part["participant_code"],),
            )

        return {
            "status": "recorded",
            "participant_code": part["participant_code"],
            "session_id": sess["session_id"],
            "scenario_id": scenario_id,
            "run_id": run_id,
            "sus_score": sus_score,
            "domain_responses": req.domain_responses.model_dump(),
            "submitted_at": submitted_at,
        }

    def export_responses(self, *, session_id: str | None = None) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            if session_id is not None:
                rows = conn.execute(
                    """
                    SELECT participant_code, session_id, scenario_id, run_id,
                           consent_acknowledged, consent_acknowledged_at, participant_role,
                           sus_q1, sus_q2, sus_q3, sus_q4, sus_q5,
                           sus_q6, sus_q7, sus_q8, sus_q9, sus_q10,
                           sus_score,
                           domain_decision_realism, domain_algorithmic_transparency,
                           domain_institutional_fit, domain_decision_usefulness,
                           comments, submitted_at
                    FROM responses
                    WHERE session_id = ?
                    ORDER BY response_id ASC
                    """,
                    (session_id.strip(),),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT participant_code, session_id, scenario_id, run_id,
                           consent_acknowledged, consent_acknowledged_at, participant_role,
                           sus_q1, sus_q2, sus_q3, sus_q4, sus_q5,
                           sus_q6, sus_q7, sus_q8, sus_q9, sus_q10,
                           sus_score,
                           domain_decision_realism, domain_algorithmic_transparency,
                           domain_institutional_fit, domain_decision_usefulness,
                           comments, submitted_at
                    FROM responses
                    ORDER BY response_id ASC
                    """
                ).fetchall()

        records: list[dict[str, Any]] = []
        sus_scores: list[float] = []
        domain_buckets: dict[str, list[int]] = {item["key"]: [] for item in DOMAIN_ITEMS}

        for r in rows:
            sus_vals = [int(r[f"sus_q{i}"]) for i in range(1, 11)]
            dom_vals = {
                "decision_realism": int(r["domain_decision_realism"]),
                "algorithmic_transparency": int(r["domain_algorithmic_transparency"]),
                "institutional_fit": int(r["domain_institutional_fit"]),
                "decision_usefulness": int(r["domain_decision_usefulness"]),
            }
            sus_score_val = float(r["sus_score"])
            sus_scores.append(sus_score_val)
            for k, v in dom_vals.items():
                domain_buckets[k].append(v)

            records.append(
                {
                    "participant_code": r["participant_code"],
                    "session_id": r["session_id"],
                    "scenario_id": r["scenario_id"],
                    "run_id": r["run_id"],
                    "consent_acknowledged": bool(r["consent_acknowledged"]),
                    "consent_acknowledged_at": r["consent_acknowledged_at"],
                    "participant_role": r["participant_role"],
                    "sus_responses": sus_vals,
                    "sus_score": sus_score_val,
                    "domain_responses": dom_vals,
                    "comments": r["comments"],
                    "submitted_at": r["submitted_at"],
                }
            )

        sus_summary = {
            "n": len(sus_scores),
            "mean": round(statistics.mean(sus_scores), 2) if sus_scores else None,
            "sd": round(statistics.stdev(sus_scores), 2) if len(sus_scores) >= 2 else None,
            "min": min(sus_scores) if sus_scores else None,
            "max": max(sus_scores) if sus_scores else None,
        }
        domain_summary = {
            key: {
                "n": len(vals),
                "mean": round(statistics.mean(vals), 2) if vals else None,
                "sd": round(statistics.stdev(vals), 2) if len(vals) >= 2 else None,
                "min": min(vals) if vals else None,
                "max": max(vals) if vals else None,
            }
            for key, vals in domain_buckets.items()
        }

        return {
            "anonymised": True,
            "ethics_notice": ETHICS_NOTICE,
            "session_filter": session_id,
            "count": len(records),
            "sus_summary": sus_summary,
            "domain_summary": domain_summary,
            "responses": records,
        }

    def export_csv(self, *, session_id: str | None = None) -> str:
        payload = self.export_responses(session_id=session_id)
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "participant_code",
                "session_id",
                "scenario_id",
                "run_id",
                "consent_acknowledged",
                "consent_acknowledged_at",
                "participant_role",
                "sus_q1",
                "sus_q2",
                "sus_q3",
                "sus_q4",
                "sus_q5",
                "sus_q6",
                "sus_q7",
                "sus_q8",
                "sus_q9",
                "sus_q10",
                "sus_score",
                "domain_decision_realism",
                "domain_algorithmic_transparency",
                "domain_institutional_fit",
                "domain_decision_usefulness",
                "comments",
                "submitted_at",
            ]
        )
        for rec in payload["responses"]:
            dom = rec["domain_responses"]
            writer.writerow(
                [
                    rec["participant_code"],
                    rec["session_id"],
                    rec["scenario_id"] or "",
                    rec["run_id"] or "",
                    rec["consent_acknowledged"],
                    rec["consent_acknowledged_at"],
                    rec["participant_role"],
                    *rec["sus_responses"],
                    rec["sus_score"],
                    dom["decision_realism"],
                    dom["algorithmic_transparency"],
                    dom["institutional_fit"],
                    dom["decision_usefulness"],
                    rec["comments"] or "",
                    rec["submitted_at"],
                ]
            )
        return buf.getvalue()


def _verify_facilitator_access(
    configured_token: str | None,
    x_facilitator_token: str | None,
    authorization: str | None,
) -> None:
    expected = configured_token if configured_token is not None else os.environ.get("DSS_FACILITATOR_TOKEN", "")
    expected = expected.strip()
    if not expected:
        raise HTTPException(
            status_code=503,
            detail="Facilitator access token (DSS_FACILITATOR_TOKEN) is not configured on this server.",
        )

    provided = x_facilitator_token
    if not provided and authorization and authorization.lower().startswith("bearer "):
        provided = authorization[7:].strip()

    if not provided:
        raise HTTPException(
            status_code=401,
            detail="Missing facilitator token (provide X-Facilitator-Token header).",
        )
    if not secrets.compare_digest(provided.strip(), expected):
        raise HTTPException(status_code=403, detail="Invalid facilitator access token.")


def register_evaluation_routes(
    application: FastAPI,
    *,
    db_path: Path | str = DEFAULT_EVALUATION_DB_PATH,
    frontend_dir: Path | str,
    facilitator_token: str | None = None,
) -> EvaluationStore:
    """Register strictly separated consent and SUS/domain evaluation endpoints."""
    store = EvaluationStore(db_path=db_path)
    resolved_frontend = Path(frontend_dir)
    application.state.evaluation_store = store

    def _require_facilitator(
        x_facilitator_token: str | None = Header(default=None),
        authorization: str | None = Header(default=None),
    ) -> None:
        _verify_facilitator_access(facilitator_token, x_facilitator_token, authorization)

    @application.get("/evaluation", include_in_schema=False)
    def serve_evaluation_page() -> Response:
        eval_path = resolved_frontend / "evaluation.html"
        if not eval_path.is_file():
            raise HTTPException(status_code=404, detail="Evaluation HTML view not found.")
        return FileResponse(str(eval_path), media_type="text/html")

    @application.get("/api/evaluation/config")
    def evaluation_config() -> dict[str, Any]:
        return {
            "consent_placeholder_text": CONSENT_PLACEHOLDER,
            "ethics_notice": ETHICS_NOTICE,
            "likert_scale": {
                "min": 1,
                "max": 5,
                "initial": None,
                "labels": {
                    "1": "Strongly disagree",
                    "2": "Disagree",
                    "3": "Neither agree nor disagree",
                    "4": "Agree",
                    "5": "Strongly agree",
                },
            },
            "sus_items": list(SUS_ITEMS),
            "domain_items": list(DOMAIN_ITEMS),
            "participant_roles": list(PARTICIPANT_ROLES),
        }

    @application.post("/api/evaluation/sessions", status_code=201)
    def create_evaluation_session(
        req: CreateSessionRequest,
        x_facilitator_token: str | None = Header(default=None),
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _require_facilitator(x_facilitator_token, authorization)
        try:
            return store.create_session(
                session_id=req.session_id,
                label=req.label,
                scenario_id=req.scenario_id,
                run_id=req.run_id,
            )
        except DuplicateSubmissionError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @application.get("/api/evaluation/sessions")
    def list_evaluation_sessions(
        x_facilitator_token: str | None = Header(default=None),
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _require_facilitator(x_facilitator_token, authorization)
        return {"sessions": store.list_sessions()}

    @application.post("/api/evaluation/sessions/verify")
    def verify_evaluation_session(req: VerifySessionRequest) -> dict[str, Any]:
        try:
            sess = store.get_session(req.session_id)
        except SessionNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {
            "valid": True,
            "session": sess,
            "consent_placeholder_text": CONSENT_PLACEHOLDER,
        }

    @application.post("/api/evaluation/consent", status_code=201)
    def acknowledge_consent(req: ConsentAcknowledgeRequest) -> dict[str, Any]:
        try:
            return store.record_consent(req.session_id)
        except SessionNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @application.post("/api/evaluation/responses", status_code=201)
    def submit_evaluation_response(req: EvaluationSubmitRequest, request: Request) -> dict[str, Any]:
        del request  # Intentionally unused: client IP addresses are never accessed or stored.
        try:
            return store.submit_response(req)
        except SessionNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except DuplicateSubmissionError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except (ParticipantConsentError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @application.get("/api/evaluation/export")
    def export_evaluation_data(
        format: Literal["json", "csv"] = Query(default="json"),
        session_id: str | None = Query(default=None, min_length=4, max_length=40),
        x_facilitator_token: str | None = Header(default=None),
        authorization: str | None = Header(default=None),
    ) -> Response:
        _require_facilitator(x_facilitator_token, authorization)
        if format == "csv":
            csv_body = store.export_csv(session_id=session_id)
            return Response(
                content=csv_body,
                media_type="text/csv",
                headers={
                    "Content-Disposition": 'attachment; filename="evaluation_anonymised.csv"'
                },
            )
        payload = store.export_responses(session_id=session_id)
        return Response(
            content=json.dumps(payload, indent=2),
            media_type="application/json",
            headers={"Content-Disposition": 'attachment; filename="evaluation_anonymised.json"'},
        )

    return store
