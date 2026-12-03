# Offline Leaflet Frontend (Phase 3)

The interactive visualization and scenario control dashboard (`index.html`) is built with **zero build step** using modular ES modules (`frontend/js/`), bundled local **Leaflet `1.9.4`** (`frontend/vendor/leaflet/`), and **zero simulation math in JavaScript**.

## Architecture

- `index.html`: Single-page dashboard with persistent `"Synthetic illustrative data - not for operational use"` banner, scenario/disruption/intervention controls, progress bar, offline Leaflet map, KPI cards, SVG timeline charts, and CRN comparison table.
- `css/styles.css`: Okabe–Ito colour-blind-safe styles + non-colour shape/pattern/text encodings.
- `js/polyline.js`: Arc-length interpolation (`interpolateAlongPolyline`, `resolveTankerLatLng`) snapping in-transit tankers along actual GeoJSON `LineString` vertex chains (including `FERRY_COOK_STRAIT`).
- `js/format.js`: Locale number formatting, dual-encoded edge/node/delta badges.
- `js/api.js`: Thin HTTP client calling FastAPI routes.
- `js/map.js`: Leaflet GeoJSON layers (`zones`, `edges`, `nodes`, `tankers`), offline plain canvas by default, optional opt-in OpenStreetMap tiles (`© OpenStreetMap contributors`), time slider & playback driven strictly by `GET /runs/{id}/state?t=`.
- `js/kpis.js`, `js/charts.js`, `js/compare.js`: Pure renderers for KPI cards (MCSE, P90, CVaR90, onset-relative delivery times, OFS diagnostics), SVG timeline distributions (`p05–p95` spread note), and CRN paired comparison (`POST /compare`).
- `js/controls.js`, `js/main.js`: Form hydration, async progress polling (`GET /runs/{id}/status`), and state coordination.

*(Phase 4 `evaluation.html` / `/evaluation` consent + SUS workflow is intentionally deferred.)*

## Serving & Testing Locally

FastAPI serves both the API and the static frontend directly at `http://127.0.0.1:8000/`:

```powershell
cd C:\dev\nz-emergency-diesel-dss
& "C:\Users\samad.a\AppData\Roaming\uv\python\cpython-3.12.15-windows-x86_64-none\python.exe" -m uvicorn backend.api:app --host 127.0.0.1 --port 8000
```

Run frontend ES-module unit tests with Node 22:

```powershell
& "C:\Users\samad.a\.gemini\antigravity\scratch\nodejs\node-v22.14.0-win-x64\node.exe" --test "C:\dev\nz-emergency-diesel-dss\frontend\tests\frontend.test.mjs"
```
