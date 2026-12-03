"""Practitioner evaluation module (SUS + domain Likert items) stored separately from runs.

Phase 1 stub — full implementation in Phase 3.

Planned responsibilities:
- Manage gated evaluation sessions (session ID + informed-consent flag).
- Validate 10-item System Usability Scale (SUS) + 4 domain Likert items
  (decision realism, transparency, institutional fit, decision usefulness),
  all 1–5 integer scales initialised to ``None``/``null`` with no defaults.
- Compute SUS score: odd items ``(score - 1)``, even items ``(5 - score)``,
  sum multiplied by ``2.5`` -> ``[0, 100]``.
- Store anonymised responses (categorical role, optional free text, scenario ID
  only — no personal names) separately from simulation runs, with CSV/JSON export.
"""
