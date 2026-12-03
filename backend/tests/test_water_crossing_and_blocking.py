"""Spec tests for water-crossing invariants, ferry routing, and blocked-edge exclusion."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import pytest

from backend.engine.entities import load_geojson_entities
from backend.engine.network import SupplyNetwork
from backend.engine.runner import load_scenario, run_simulation

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"


def test_road_edge_across_islands_raises_value_error() -> None:
    ds = load_geojson_entities(DATA_DIR, include_retail=False)
    bad_edges = list(ds.edge_records) + [
        {
            "edge_id": "RD_ILLEGAL_BRIDGE",
            "source": "TERM_WLG",
            "target": "DEP_PIC",
            "edge_type": "road",
            "length_km": 90.0,
            "speed_kmh": 80.0,
            "status": "open",
            "delay_multiplier": 1.0,
            "bidirectional": True,
            "active_by_default": True,
        }
    ]
    with pytest.raises(ValueError, match="island"):
        SupplyNetwork(ds.node_records, bad_edges)


def test_tanker_routing_never_uses_coastal_shipping_even_when_enabled() -> None:
    net = SupplyNetwork.from_geojson(
        DATA_DIR,
        include_retail=False,
        active_coastal_edges=["COAST_TRG_WLG", "COAST_WLG_LYT", "COAST_WLG_DUN", "COAST_LYT_DUN"],
    )
    # Block Cook Strait ferry so the only active cross-island links are coastal_shipping.
    net.edges["FERRY_COOK_STRAIT"].status = "blocked"

    # Tanker modes ("road", "ferry") must NEVER cross via coastal_shipping.
    assert net.shortest_path("TERM_WLG", "TERM_LYT", allowed_modes=("road", "ferry")) is None
    assert net.shortest_path("TERM_TRG", "BULK_DUN", allowed_modes=("road", "ferry")) is None

    # Even within the same island, tanker routing must never traverse coastal_shipping edges.
    res = net.shortest_path("TERM_TRG", "TERM_WLG", allowed_modes=("road", "ferry"))
    assert res is not None
    _, eids, _ = res
    assert all(net.edges[eid].edge_type != "coastal_shipping" for eid in eids)


def test_ferry_open_vs_blocked_controls_inter_island_crossing() -> None:
    net = SupplyNetwork.from_geojson(DATA_DIR, include_retail=False)

    # Open ferry allows inter-island routing exclusively through FERRY_COOK_STRAIT.
    path_res = net.shortest_path("TERM_WLG", "CUST_NSN_FOOD", allowed_modes=("road", "ferry"))
    assert path_res is not None
    nodes, edge_ids, total_h = path_res
    assert "FERRY_COOK_STRAIT" in edge_ids
    assert nodes[0] == "TERM_WLG" and nodes[-1] == "CUST_NSN_FOOD"

    # Verify ferry overhead (turnaround + expected schedule wait) is reflected when requested.
    base_ferry_h = net.edge_travel_time("FERRY_COOK_STRAIT", include_ferry_overhead=False)
    overhead_ferry_h = net.edge_travel_time("FERRY_COOK_STRAIT", include_ferry_overhead=True)
    assert overhead_ferry_h > base_ferry_h
    assert total_h >= overhead_ferry_h

    # Blocking ferry cuts all North <-> South tanker routes.
    net.edges["FERRY_COOK_STRAIT"].status = "blocked"
    ni_nodes = [nid for nid, n in net.nodes.items() if n["island"] == "north"]
    si_nodes = [nid for nid, n in net.nodes.items() if n["island"] == "south"]
    for u in ni_nodes:
        for v in si_nodes:
            assert net.shortest_path(u, v, allowed_modes=("road", "ferry")) is None


def test_blocked_ferry_full_horizon_produces_zero_inter_island_tanker_transits() -> None:
    cfg = load_scenario(DATA_DIR / "scenarios" / "baseline.yaml")
    cfg["simulation"]["replications"] = 2
    cfg["simulation"]["horizon_h"] = 48.0
    cfg["disruptions"] = [
        {
            "disruption_id": "DIS_FERRY_FULL_OUT",
            "target_type": "edge",
            "target_id": "FERRY_COOK_STRAIT",
            "disruption_type": "ferry_outage",
            "onset_h": 0.0,
            "severity": 1.0,
            "duration_dist": {"type": "fixed", "value": 48.0},
        }
    ]
    res = run_simulation(cfg, data_dir=DATA_DIR)
    for ev in res.events:
        if ev.get("event_type") == "edge_traverse":
            assert ev["edge_id"] != "FERRY_COOK_STRAIT"
            assert ev["edge_type"] != "coastal_shipping"
    assert res.kpis["bottlenecks"]["ferry_coastal_summary"]["ferry_transits_mean"] == 0.0


def test_blocked_edges_excluded_from_shortest_path_and_never_traversed_in_simulation() -> None:
    net = SupplyNetwork.from_geojson(DATA_DIR, include_retail=False)
    # Blocking RD_TRG_HAM forces detour via BULK_AKL (RD_TRG_AKL -> RD_AKL_HAM).
    net.edges["RD_TRG_HAM"].status = "blocked"
    detour = net.shortest_path("TERM_TRG", "DEP_HAM", allowed_modes=("road",))
    assert detour is not None
    _, detour_edges, _ = detour
    assert "RD_TRG_HAM" not in detour_edges
    assert detour_edges == ["RD_TRG_AKL", "RD_AKL_HAM"]

    # Blocking both corridors into CUST_NPL_ESS (or RD_NPL_ESS) isolates it completely.
    net.edges["RD_NPL_ESS"].status = "blocked"
    assert net.shortest_path("TERM_TRG", "CUST_NPL_ESS", allowed_modes=("road", "ferry")) is None

    # Deterministic fixed blockage scenario: verify NO edge_traverse event overlaps any active blockage.
    fixed_cfg = load_scenario(DATA_DIR / "scenarios" / "baseline.yaml")
    fixed_cfg["simulation"]["replications"] = 2
    fixed_cfg["simulation"]["horizon_h"] = 72.0
    fixed_cfg["disruptions"] = [
        {
            "disruption_id": "DIS_BLK_TRG_NAP",
            "target_type": "edge",
            "target_id": "RD_TRG_NAP",
            "disruption_type": "road_blocked",
            "onset_h": 4.0,
            "severity": 1.0,
            "duration_dist": {"type": "fixed", "value": 48.0},
        },
        {
            "disruption_id": "DIS_BLK_HAM_NAP",
            "target_type": "edge",
            "target_id": "RD_HAM_NAP",
            "disruption_type": "road_blocked",
            "onset_h": 6.0,
            "severity": 1.0,
            "duration_dist": {"type": "fixed", "value": 36.0},
        },
    ]
    fixed_res = run_simulation(fixed_cfg, data_dir=DATA_DIR)
    _assert_no_blocked_edge_traversals(fixed_res)

    # Also verify stochastic cyclone and alpine_fault scenarios never traverse a blocked edge.
    for scen_name in ("north_island_cyclone.yaml", "alpine_fault_compound.yaml"):
        scen_cfg = deepcopy(load_scenario(DATA_DIR / "scenarios" / scen_name))
        scen_cfg["simulation"]["replications"] = 3
        scen_res = run_simulation(scen_cfg, data_dir=DATA_DIR)
        _assert_no_blocked_edge_traversals(scen_res)


def _assert_no_blocked_edge_traversals(sim_result) -> None:
    """Assert that in replication 0, no edge_traverse starts or overlaps a blocked window."""
    block_windows: dict[str, list[tuple[float, float]]] = {}
    for dis in sim_result.replication_summaries[0]["disruptions"]:
        if dis["target_type"] == "edge" and dis["disruption_type"] in ("road_blocked", "ferry_outage"):
            block_windows.setdefault(dis["target_id"], []).append(
                (float(dis["onset_h"]), float(dis["restoration_h"]))
            )

    eps = 1e-9
    for ev in sim_result.events:
        if ev.get("event_type") != "edge_traverse":
            continue
        eid = ev["edge_id"]
        t_start = float(ev["time_h"])
        for b_start, b_end in block_windows.get(eid, []):
            assert not (b_start + eps < t_start < b_end - eps or abs(t_start - b_start) < eps), (
                f"Tanker {ev['tanker_id']} entered blocked edge {eid} at t={t_start} "
                f"(blocked [{b_start}, {b_end}])"
            )
