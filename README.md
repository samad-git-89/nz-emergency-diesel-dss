# Aotearoa Emergency Diesel Supply Decision-Support System (PhD Research Software)

A modular, reproducible decision-support prototype for analysing emergency **diesel** supply resilience in New Zealand following major natural hazards.

- **Single Source of Truth:** Python **SimPy** discrete-event simulation engine (`backend/engine/`) using `networkx` and seeded `numpy` Generators.
- **Zero Simulation Math in JavaScript:** The Leaflet.js web frontend (`frontend/`) is strictly a visualisation and control client driven by FastAPI endpoints.
- **Zero LLM / External AI Calls:** All dispatch rules, statistics, and diagnostics are deterministic/stochastic Python models with full auditability.

---

## Repository Layout

```text
nz-emergency-diesel-dss/
├── backend/
│   ├── __init__.py
│   ├── api.py                  # FastAPI REST API + static routes (/ and /evaluation)
│   ├── evaluation.py           # Separate SUS + 4-item practitioner evaluation store
│   ├── gis_utils.py            # GeoJSON / Shapefile / OSMnx ingestion & validation
│   ├── engine/
│   │   ├── __init__.py
│   │   ├── network.py          # Multi-modal NetworkX graph (road, ferry, coastal_shipping)
│   │   ├── entities.py         # Terminals, bulk storage, depots, customers, tankers, ships
│   │   ├── policies.py         # DispatchPolicy ABC, greedy baseline, optimisation stub
│   │   ├── disruptions.py      # Time-varying disruptions + power/telecom dependencies
│   │   ├── kpis.py             # Mass balance, P90/CVaR90, OFS, percentile time series
│   │   └── runner.py           # Seeded CRN Monte Carlo runner, snapshots, event log
│   └── tests/                  # pytest verification suite
├── frontend/                   # Modular vanilla JS + Leaflet.js UI (zero build step)
├── data/
│   ├── README.md
│   ├── synthetic_nz_zones.geojson
│   ├── synthetic_nz_nodes.geojson
│   ├── synthetic_nz_edges.geojson
│   └── scenarios/
│       ├── baseline.yaml
│       ├── north_island_cyclone.yaml
│       └── alpine_fault_compound.yaml
├── ASSUMPTIONS.md              # Formal model equations, KPI definitions, & invariants
├── requirements.txt
├── pytest.ini
└── README.md
```

---

## Setup (Local Python Environment)

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

*(Note: Core dependencies exclude optional `osmnx`, `pulp`, and `ortools`, which are commented in `requirements.txt`.)*

### Running Tests

On Windows machines where Application Control (`os error 4551`) blocks unsigned `.venv\Scripts\python.exe` launcher shims, run `pytest` directly with the allowed `uv`-managed CPython 3.12 interpreter:

```powershell
& "C:\Users\samad.a\AppData\Roaming\uv\python\cpython-3.12.15-windows-x86_64-none\python.exe" -m pytest -c "C:\dev\nz-emergency-diesel-dss\pytest.ini" --rootdir="C:\dev\nz-emergency-diesel-dss" -v "C:\dev\nz-emergency-diesel-dss\backend\tests"
```

Run the offline frontend unit tests (`frontend/tests/frontend.test.mjs`) with Node 22:

```powershell
& "C:\Users\samad.a\.gemini\antigravity\scratch\nodejs\node-v22.14.0-win-x64\node.exe" --test "C:\dev\nz-emergency-diesel-dss\frontend\tests\frontend.test.mjs"
```

### Starting the Backend & Offline Frontend (Phase 3)

Start the FastAPI backend (which binds to `127.0.0.1:8000` and serves the offline Leaflet frontend at `http://127.0.0.1:8000/` with zero JS build step):

```powershell
cd C:\dev\nz-emergency-diesel-dss
& "C:\Users\samad.a\AppData\Roaming\uv\python\cpython-3.12.15-windows-x86_64-none\python.exe" -m uvicorn backend.api:app --host 127.0.0.1 --port 8000
```

Then open **`http://127.0.0.1:8000/`** in your browser. All Leaflet (`1.9.4`) assets and GeoJSON layers load locally without Internet access; online OpenStreetMap tiles are optional and disabled by default.

#### Example `curl.exe` Commands (PowerShell)

```powershell
# 1. List available scenario YAMLs
curl.exe -s http://127.0.0.1:8000/scenarios

# 2. Submit an asynchronous simulation run (defaults to 100 replications; max 500)
curl.exe -s -X POST http://127.0.0.1:8000/scenarios/run `
  -H "Content-Type: application/json" `
  -d '{"scenario_name":"north_island_cyclone","replications":100,"base_seed":1001}'

# 3. Poll job status (replace <RUN_ID> with returned run_id)
curl.exe -s http://127.0.0.1:8000/runs/<RUN_ID>/status

# 4. Fetch KPIs, percentile timeline, map state snapshot at t=12h, and event log
curl.exe -s http://127.0.0.1:8000/runs/<RUN_ID>/kpis
curl.exe -s http://127.0.0.1:8000/runs/<RUN_ID>/timeline
curl.exe -s "http://127.0.0.1:8000/runs/<RUN_ID>/state?t=12"
curl.exe -s "http://127.0.0.1:8000/runs/<RUN_ID>/events?limit=100"

# 5. Compare two completed CRN runs
curl.exe -s -X POST http://127.0.0.1:8000/compare `
  -H "Content-Type: application/json" `
  -d '{"run_id_a":"<RUN_ID_A>","run_id_b":"<RUN_ID_B>"}'

# 6. Export KPI results as CSV or JSON
curl.exe -L -o run_kpis.csv "http://127.0.0.1:8000/runs/<RUN_ID>/export?format=csv"
curl.exe -L -o run_kpis.json "http://127.0.0.1:8000/runs/<RUN_ID>/export?format=json"

# 7. Validate synthetic GIS network integrity & licensing warnings
curl.exe -s http://127.0.0.1:8000/gis/validate
```

---

## Facilitator Guide (Evaluation Sessions — Phase 4)

> **Ethics & Data-Handling Notice (Required Before Any Practitioner Use):**
> Formal institutional human ethics approval (e.g., **University of Waikato HREC**) is **required** before using the `/evaluation` module with external practitioners. Before recruitment, replace the consent placeholder string (`REPLACE WITH ETHICS-APPROVED WORDING (University of Waikato HREC)`) with ethics-approved participant information and consent text.
> Evaluation records are stored separately from simulation runs in git-ignored `evaluation_data/evaluation.sqlite3` without collecting names, email addresses, or client IP addresses.

1. **Set a facilitator access token and start the server (`127.0.0.1:8000`):**
   ```powershell
   cd C:\dev\nz-emergency-diesel-dss
   $env:DSS_FACILITATOR_TOKEN = "choose-a-strong-session-token"
   & "C:\Users\samad.a\AppData\Roaming\uv\python\cpython-3.12.15-windows-x86_64-none\python.exe" -m uvicorn backend.api:app --host 127.0.0.1 --port 8000
   ```
2. **Create a workshop evaluation session ID (optionally linked to a `scenario_id` and dashboard `run_id`):**
   ```powershell
   curl.exe -s -X POST http://127.0.0.1:8000/api/evaluation/sessions `
     -H "Content-Type: application/json" `
     -H "X-Facilitator-Token: $env:DSS_FACILITATOR_TOKEN" `
     -d '{"label":"CDEM Tabletop Workshop","scenario_id":"north_island_cyclone","run_id":"<RUN_ID>"}'
   ```
3. **Share the separate evaluation URL and Session ID with participants:**
   - Main DSS dashboard: `http://127.0.0.1:8000/` (contains no evaluation links).
   - Separate evaluation instrument: `http://127.0.0.1:8000/evaluation` (or pre-filled link `http://127.0.0.1:8000/evaluation?session_id=<SESSION_ID>`).
   - Participants verify the Session ID, acknowledge informed consent (recording only consent acknowledgement + UTC timestamp + a random participant code), complete the 10-item SUS + 4 separate domain ratings (all starting unselected/`null`), and submit once per participant code.
4. **Export anonymised responses (facilitator-only, token-gated):**
   ```powershell
   curl.exe -L -o evaluation_anonymised.json `
     -H "X-Facilitator-Token: $env:DSS_FACILITATOR_TOKEN" `
     "http://127.0.0.1:8000/api/evaluation/export?format=json&session_id=<SESSION_ID>"

   curl.exe -L -o evaluation_anonymised.csv `
     -H "X-Facilitator-Token: $env:DSS_FACILITATOR_TOKEN" `
     "http://127.0.0.1:8000/api/evaluation/export?format=csv&session_id=<SESSION_ID>"
   ```

---

## Phased Development Roadmap

- [x] **Phase 1:** Repository structure, `requirements.txt`, synthetic two-island GeoJSON + scenario YAMLs, `ASSUMPTIONS.md`, and module stubs.
- [x] **Phase 2a:** Full Python SimPy discrete-event engine (`network.py`, `entities.py`, `disruptions.py`, `policies.py`, `kpis.py`, `runner.py`), spec-first `pytest` verification suite, and baseline regression fixture (`seed=1001`).
- [x] **Phase 2b:** FastAPI backend (`api.py`) with async background jobs, `(config_hash, base_seed)` cache, Pydantic validation, `/state?t=` map snapshots, CSV/JSON export, plus `gis_utils.py` ingestion/validation and API/GIS contract tests.
- [x] **Phase 3:** Offline modular vanilla JS + local Leaflet `1.9.4` dashboard (`frontend/index.html`) served by FastAPI, with polyline-snapped tanker playback, OKABE-ITO dual-encoded layers, disruption/intervention overrides, progress bar, SVG percentile timelines, and CRN compare table.
- [x] **Phase 4:** Separate practitioner evaluation backend & UI (`evaluation.py` + `evaluation.html` mounted at `/evaluation`), standard Brooke (1996) SUS scoring, separate 4 domain Likert items, null-default validation, isolated SQLite storage, and token-gated anonymised JSON/CSV export linked by `session_id`, `scenario_id`, and `run_id`.
- [x] **Phase 5:** Rolling-horizon MILP `OptimizationDispatchPolicy` (`pulp>=2.8,<3.0` + CBC) with timeout/error greedy fallback, formal formulation in `ASSUMPTIONS.md`, API/UI policy selection (`priority_greedy` vs `optimization_milp`), `N=100` CRN benchmark, and full `pytest` & `node --test` verification.

---

## GIS Licensing Notice

- Bundled files in `/data` are **100% synthetic and illustrative**.
- **OpenStreetMap (OSMnx):** Licensed under **ODbL** (requires attribution and share-alike).
- **NZTA National Road Centreline:** Non-commercial licence; **must not be redistributed** and is never bundled here.

See [ASSUMPTIONS.md](ASSUMPTIONS.md) and [data/README.md](data/README.md) for full modelling specifications and schema details.
