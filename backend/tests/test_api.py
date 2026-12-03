"""FastAPI contract, lifecycle, security, and determinism tests for Phase 2b."""

from __future__ import annotations

import csv
import io
import time

from fastapi.testclient import TestClient
import pytest

from backend.api import ScenarioRunRequest, create_app


def _poll_until_done(client: TestClient, run_id: str, timeout_s: float = 15.0) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        resp = client.get(f"/runs/{run_id}/status")
        assert resp.status_code == 200
        payload = resp.json()
        if payload["status"] in {"completed", "failed"}:
            return payload
        time.sleep(0.02)
    pytest.fail(f"Run {run_id} did not finish within {timeout_s}s")


def test_health_and_list_scenarios() -> None:
    app = create_app()
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        h_body = h.json()
        assert h_body["status"] == "ok"
        assert "simpy" in h_body["package_versions"]

        sc = client.get("/scenarios")
        assert sc.status_code == 200
        names = {item["scenario_name"] for item in sc.json()["scenarios"]}
        assert {
            "baseline",
            "north_island_cyclone",
            "north_island_cyclone_interventions",
            "alpine_fault_compound",
            "alpine_fault_compound_interventions",
        }.issubset(names)


def test_input_validation_defaults_and_caps() -> None:
    default_req = ScenarioRunRequest(scenario_name="baseline")
    assert default_req.replications == 100

    app = create_app()
    with TestClient(app) as client:
        # Exceeding replications cap (> 500)
        r_reps = client.post(
            "/scenarios/run",
            json={"scenario_name": "baseline", "replications": 501},
        )
        assert r_reps.status_code == 422

        # Zero replications
        r_zero = client.post(
            "/scenarios/run",
            json={"scenario_name": "baseline", "replications": 0},
        )
        assert r_zero.status_code == 422

        # Exceeding horizon cap (> 720h)
        r_hor = client.post(
            "/scenarios/run",
            json={"scenario_name": "baseline", "replications": 5, "horizon_h": 800.0},
        )
        assert r_hor.status_code == 422

        # Extra unexpected field rejected (extra="forbid")
        r_extra = client.post(
            "/scenarios/run",
            json={"scenario_name": "baseline", "replications": 5, "unexpected": 1},
        )
        assert r_extra.status_code == 422


@pytest.mark.parametrize(
    "bad_name",
    [
        "../baseline",
        "..\\baseline",
        "/etc/passwd",
        "scenarios/baseline",
        "baseline;rm",
        "..",
    ],
)
def test_path_traversal_and_missing_scenario_rejected(bad_name: str) -> None:
    app = create_app()
    with TestClient(app) as client:
        r_bad = client.post("/scenarios/run", json={"scenario_name": bad_name, "replications": 2})
        assert r_bad.status_code == 400

        r_missing = client.post(
            "/scenarios/run",
            json={"scenario_name": "no_such_scenario_xyz", "replications": 2},
        )
        assert r_missing.status_code == 404


def test_async_lifecycle_caching_metadata_kpis_timeline_state_events_export() -> None:
    app = create_app()
    with TestClient(app) as client:
        req_body = {"scenario_name": "north_island_cyclone", "replications": 4, "base_seed": 1001}
        sub = client.post("/scenarios/run", json=req_body)
        assert sub.status_code == 202
        sub_json = sub.json()
        run_id = sub_json["run_id"]
        assert sub_json["cached"] is False
        assert sub_json["metadata"]["scenario_name"] == "north_island_cyclone"
        assert sub_json["metadata"]["base_seed"] == 1001
        assert sub_json["metadata"]["replications"] == 4
        assert len(sub_json["metadata"]["config_hash"]) == 64

        status_done = _poll_until_done(client, run_id)
        assert status_done["status"] == "completed"

        # Cache hit on identical (config_hash, base_seed)
        sub_cached = client.post("/scenarios/run", json=req_body)
        assert sub_cached.status_code == 202
        assert sub_cached.json()["run_id"] == run_id
        assert sub_cached.json()["cached"] is True

        # KPIs response contract
        kpis_resp = client.get(f"/runs/{run_id}/kpis")
        assert kpis_resp.status_code == 200
        k_body = kpis_resp.json()
        assert k_body["metadata"]["run_id"] == run_id
        assert "package_versions" in k_body["metadata"]
        notes = k_body["statistical_notes"]
        assert "mcse_definition" in notes
        assert "cvar90_definition" in notes
        assert notes["blocked_origin_counts_unit"] == "customer_origin_epochs_per_replication"
        assert "not a confidence interval" in notes["band_interpretation_note"]
        assert "mcse" in k_body["kpis"]["unmet_demand_total_kl"]
        assert (
            k_body["kpis"]["operational_feasibility_score"]["blocked_origin_counts_unit"]
            == "customer_origin_epochs_per_replication"
        )

        # Timeline response contract
        tl_resp = client.get(f"/runs/{run_id}/timeline")
        assert tl_resp.status_code == 200
        tl_body = tl_resp.json()
        assert "not a confidence interval" in tl_body["statistical_notes"]["band_interpretation_note"]
        for series_name in (
            "cumulative_unmet_demand_kl",
            "total_system_stock_kl",
            "active_stockouts",
            "fleet_utilization",
        ):
            series = tl_body["timeline"][series_name]
            for band in ("mean", "p05", "p50", "p95", "min", "max"):
                assert band in series

        # State animation snapshot at t=12h (during active cyclone disruptions & tanker transit)
        st_resp = client.get(f"/runs/{run_id}/state", params={"t": 12.0})
        assert st_resp.status_code == 200
        st_body = st_resp.json()
        assert st_body["replication"] == 0
        state = st_body["state"]
        assert len(state["active_hazards"]) > 0
        assert any(edge["status"] == "blocked" for edge in state["edges"].values())
        for tdata in state["tankers"].values():
            assert isinstance(tdata["position"], list) and len(tdata["position"]) == 2
            assert "status" in tdata
        for sdata in state["supply_nodes"].values():
            assert "stock_kl" in sdata and "bay_queue_len" in sdata
        for cdata in state["customers"].values():
            assert "stock_kl" in cdata and "in_stockout" in cdata

        # Out-of-horizon state request rejected
        st_bad = client.get(f"/runs/{run_id}/state", params={"t": 999.0})
        assert st_bad.status_code == 400

        # Events log contract
        ev_resp = client.get(f"/runs/{run_id}/events", params={"limit": 50})
        assert ev_resp.status_code == 200
        ev_body = ev_resp.json()
        assert ev_body["total_events"] > 0
        assert len(ev_body["events"]) <= 50

        # JSON export
        ex_json = client.get(f"/runs/{run_id}/export", params={"format": "json"})
        assert ex_json.status_code == 200
        assert ex_json.headers["content-type"].startswith("application/json")
        assert ex_json.json()["metadata"]["run_id"] == run_id

        # CSV export
        ex_csv = client.get(f"/runs/{run_id}/export", params={"format": "csv"})
        assert ex_csv.status_code == 200
        assert ex_csv.headers["content-type"].startswith("text/csv")
        rows = list(csv.DictReader(io.StringIO(ex_csv.text)))
        metrics = {row["metric"] for row in rows}
        assert {"run_id", "config_hash", "unmet_demand_total_kl", "cvar90_definition"}.issubset(
            metrics
        )

        # Unknown run returns 404
        assert client.get("/runs/nonexistent99/status").status_code == 404


def test_api_determinism_same_seed_across_clients() -> None:
    req = {"scenario_name": "baseline", "replications": 3, "base_seed": 2026}

    with TestClient(create_app()) as c1:
        id1 = c1.post("/scenarios/run", json=req).json()["run_id"]
        assert _poll_until_done(c1, id1)["status"] == "completed"
        k1 = c1.get(f"/runs/{id1}/kpis").json()["kpis"]
        ev1 = c1.get(f"/runs/{id1}/events", params={"limit": 2000}).json()["events"]

    with TestClient(create_app()) as c2:
        id2 = c2.post("/scenarios/run", json=req).json()["run_id"]
        assert _poll_until_done(c2, id2)["status"] == "completed"
        k2 = c2.get(f"/runs/{id2}/kpis").json()["kpis"]
        ev2 = c2.get(f"/runs/{id2}/events", params={"limit": 2000}).json()["events"]

    assert k1 == k2
    assert ev1 == ev2


def test_compare_endpoint_crn_paired_and_gis_validate_endpoint() -> None:
    with TestClient(create_app()) as client:
        id_a = client.post(
            "/scenarios/run",
            json={"scenario_name": "north_island_cyclone", "replications": 4, "base_seed": 1001},
        ).json()["run_id"]
        id_b = client.post(
            "/scenarios/run",
            json={
                "scenario_name": "north_island_cyclone_interventions",
                "replications": 4,
                "base_seed": 1001,
            },
        ).json()["run_id"]

        assert _poll_until_done(client, id_a)["status"] == "completed"
        assert _poll_until_done(client, id_b)["status"] == "completed"

        cmp_resp = client.post("/compare", json={"run_id_a": id_a, "run_id_b": id_b})
        assert cmp_resp.status_code == 200
        cmp_body = cmp_resp.json()
        assert cmp_body["crn_paired"] is True
        assert cmp_body["comparison"]["paired_replications"] == 4
        assert "p1_unmet_kl" in cmp_body["comparison"]["summary"]
        assert "mcse_delta" in cmp_body["comparison"]["summary"]["p1_unmet_kl"]

        gis_resp = client.get("/gis/validate")
        assert gis_resp.status_code == 200
        gis_body = gis_resp.json()
        assert gis_body["valid"] is True
        assert any("NZTA National Road Centreline" in w for w in gis_body["warnings"])


def test_status_progress_fields_and_config_hash_sensitivity() -> None:
    app = create_app()
    with TestClient(app) as client:
        base_req = {
            "scenario_name": "north_island_cyclone",
            "replications": 4,
            "base_seed": 1001,
            "horizon_h": 96.0,
        }
        r1 = client.post("/scenarios/run", json=base_req).json()
        done1 = _poll_until_done(client, r1["run_id"])
        assert done1["replications_completed"] == 4
        assert done1["replications_total"] == 4
        assert done1["progress"] == 1.0

        # Changing horizon_h, replications, intervention home node, or disruption severity/duration alters config_hash.
        r_hor = client.post("/scenarios/run", json={**base_req, "horizon_h": 72.0}).json()
        r_reps = client.post("/scenarios/run", json={**base_req, "replications": 5}).json()
        r_home = client.post(
            "/scenarios/run",
            json={
                **base_req,
                "interventions": {
                    "extra_commercial_tankers": {
                        "enabled": True,
                        "count_north": 2,
                        "home_node_north": "BULK_AKL",
                    }
                },
            },
        ).json()
        r_dis = client.post(
            "/scenarios/run",
            json={
                **base_req,
                "disruptions": {"severity_multiplier": 1.4, "duration_multiplier": 0.75},
            },
        ).json()

        hashes = {
            r1["metadata"]["config_hash"],
            r_hor["metadata"]["config_hash"],
            r_reps["metadata"]["config_hash"],
            r_home["metadata"]["config_hash"],
            r_dis["metadata"]["config_hash"],
        }
        assert len(hashes) == 5

        for rid in (
            r_hor["run_id"],
            r_reps["run_id"],
            r_home["run_id"],
            r_dis["run_id"],
        ):
            assert _poll_until_done(client, rid)["status"] == "completed"


def test_disruption_and_tanker_home_node_overrides_validation() -> None:
    app = create_app()
    with TestClient(app) as client:
        # Unknown extra field on disruptions override -> 422
        bad_extra = client.post(
            "/scenarios/run",
            json={
                "scenario_name": "north_island_cyclone",
                "replications": 3,
                "disruptions": {"severity_multiplier": 1.2, "unknown_flag": True},
            },
        )
        assert bad_extra.status_code == 422

        # Out-of-bounds severity multiplier -> 422
        bad_bounds = client.post(
            "/scenarios/run",
            json={
                "scenario_name": "north_island_cyclone",
                "replications": 3,
                "disruptions": {"severity_multiplier": 9.9},
            },
        )
        assert bad_bounds.status_code == 422

        # Unknown disruption_id -> 422
        bad_dis_id = client.post(
            "/scenarios/run",
            json={
                "scenario_name": "north_island_cyclone",
                "replications": 3,
                "disruptions": {"items": [{"disruption_id": "NO_SUCH_DIS", "enabled": False}]},
            },
        )
        assert bad_dis_id.status_code == 422

        # Invalid or wrong-island home_node_north -> 422
        bad_home_unknown = client.post(
            "/scenarios/run",
            json={
                "scenario_name": "north_island_cyclone",
                "replications": 3,
                "interventions": {
                    "extra_commercial_tankers": {"enabled": True, "home_node_north": "FAKE_NODE"}
                },
            },
        )
        assert bad_home_unknown.status_code == 422

        bad_home_island = client.post(
            "/scenarios/run",
            json={
                "scenario_name": "north_island_cyclone",
                "replications": 3,
                "interventions": {
                    "extra_commercial_tankers": {"enabled": True, "home_node_north": "DEP_CHC"}
                },
            },
        )
        assert bad_home_island.status_code == 422

        # Disabling all cyclone disruptions produces lower/zero P1 unmet demand vs default cyclone
        base_cyc = client.post(
            "/scenarios/run",
            json={"scenario_name": "north_island_cyclone", "replications": 4, "base_seed": 1001},
        ).json()["run_id"]
        no_edge_blocks = client.post(
            "/scenarios/run",
            json={
                "scenario_name": "north_island_cyclone",
                "replications": 4,
                "base_seed": 1001,
                "disruptions": {
                    "items": [
                        {"disruption_id": "DIS_CYC_TRG_NAP_BLK", "enabled": False},
                        {"disruption_id": "DIS_CYC_HAM_NAP_BLK", "enabled": False},
                        {"disruption_id": "DIS_CYC_NI_CENTRAL_ELEC", "enabled": False},
                    ]
                },
            },
        ).json()["run_id"]

        assert _poll_until_done(client, base_cyc)["status"] == "completed"
        assert _poll_until_done(client, no_edge_blocks)["status"] == "completed"
        k_base = client.get(f"/runs/{base_cyc}/kpis").json()["kpis"]
        k_mod = client.get(f"/runs/{no_edge_blocks}/kpis").json()["kpis"]
        assert k_mod["unmet_demand_total_kl"]["mean"] < k_base["unmet_demand_total_kl"]["mean"]


def test_scenario_detail_gis_layers_and_offline_frontend_routes() -> None:
    app = create_app()
    with TestClient(app) as client:
        # Scenario detail & traversal guard
        sc_ok = client.get("/scenarios/north_island_cyclone")
        assert sc_ok.status_code == 200
        sc_json = sc_ok.json()
        assert len(sc_json["disruptions"]) > 0
        assert "TERM_WLG" in sc_json["supply_nodes_by_island"]["north"]
        assert "DEP_CHC" in sc_json["supply_nodes_by_island"]["south"]
        assert client.get("/scenarios/..%2Fbaseline").status_code in {400, 404}
        assert client.get("/scenarios/nonexistent_xyz").status_code == 404

        # GIS layers (EPSG:4326, non-retail only)
        layers = client.get("/gis/layers")
        assert layers.status_code == 200
        lj = layers.json()
        assert lj["crs"] == "EPSG:4326"
        assert len(lj["nodes"]["features"]) == 20
        assert len(lj["edges"]["features"]) == 27
        assert len(lj["zones"]["features"]) == 6

        # Static frontend & bundled local Leaflet assets
        idx = client.get("/")
        assert idx.status_code == 200
        assert "Synthetic illustrative data - not for operational use" in idx.text
        assert "Sample replication 0 - not the average" in idx.text

        leaflet_js = client.get("/vendor/leaflet/leaflet.js")
        assert leaflet_js.status_code == 200
        assert len(leaflet_js.text) > 10000

        # Separate /evaluation route is active in Phase 4 (strictly isolated tests in test_evaluation.py)
        assert client.get("/evaluation").status_code == 200

        # Verify transit_progress field exposed in /state?t= when tankers are moving
        run_id = client.post(
            "/scenarios/run",
            json={"scenario_name": "north_island_cyclone", "replications": 2, "base_seed": 1001},
        ).json()["run_id"]
        assert _poll_until_done(client, run_id)["status"] == "completed"
        saw_progress = False
        for t_h in (2, 4, 6, 8, 10, 12):
            st = client.get(f"/runs/{run_id}/state", params={"t": t_h}).json()["state"]
            for tk in st["tankers"].values():
                assert "transit_progress" in tk
                if tk["transit_progress"] is not None:
                    assert 0.0 <= tk["transit_progress"] <= 1.0
                    assert tk["transit_edge_id"] is not None
                    saw_progress = True
        assert saw_progress is True
