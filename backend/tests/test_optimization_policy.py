"""Tests for Phase 5 rolling-horizon PuLP/CBC OptimizationDispatchPolicy."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import time

from fastapi.testclient import TestClient
import pulp
import pytest

from backend.api import create_app
from backend.engine.entities import CustomerNode, SimState, SupplyNode, Tanker, ZoneState
from backend.engine.network import SupplyNetwork
from backend.engine.policies import OFSTracker, OptimizationDispatchPolicy
from backend.engine.runner import load_scenario, run_simulation, run_single_replication

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"


def _build_hand_solvable_instance(
    *,
    block_road: bool = False,
    shut_power: bool = False,
    tight_shift: bool = False,
    cross_island_road_attempt: bool = False,
) -> tuple[SimState, SupplyNetwork, dict[str, object]]:
    """Build a small exact 2-tanker, 2-customer hand-solvable instance."""
    zones = {
        "Z_N": ZoneState(
            zone_id="Z_N",
            name="North",
            island="north",
            electricity_available=not shut_power,
            telecom_available=True,
        ),
        "Z_S": ZoneState(
            zone_id="Z_S",
            name="South",
            island="south",
            electricity_available=True,
            telecom_available=True,
        ),
    }
    node_records = {
        "ORIG_A": {"node_id": "ORIG_A", "island": "north", "tier": "import_terminal", "maritime_access": True},
        "CUST_P1": {"node_id": "CUST_P1", "island": "north", "tier": "customer"},
        "CUST_P3": {"node_id": "CUST_P3", "island": "north", "tier": "customer"},
        "CUST_SOUTH": {"node_id": "CUST_SOUTH", "island": "south", "tier": "customer"},
    }
    edge_records = [
        {
            "edge_id": "RD_A_P1",
            "source": "ORIG_A",
            "target": "CUST_P1",
            "edge_type": "road",
            "length_km": 60.0,
            "speed_kmh": 60.0,
            "bidirectional": True,
            "active_by_default": True,
        },
        {
            "edge_id": "RD_A_P3",
            "source": "ORIG_A",
            "target": "CUST_P3",
            "edge_type": "road",
            "length_km": 60.0,
            "speed_kmh": 60.0,
            "bidirectional": True,
            "active_by_default": True,
        },
    ]
    if cross_island_road_attempt:
        # Island-disconnected without a ferry edge when testing water-crossing barrier.
        pass

    net = SupplyNetwork(node_records, edge_records)
    if block_road:
        net.edges["RD_A_P1"].status = "blocked"

    # Origin has ONLY 45 kL available; P1 needs up to 40 kL (urgent) and P3 needs up to 40 kL (less urgent).
    # Single tanker TK_1 has capacity 40 kL and another tanker TK_2 has capacity 30 kL -> stock-binding 45 kL total!
    # Known optimal objective with w_P1=125 >> w_P3=5: assign full 40 kL to P1 (reducing u_P1 to 0)
    # and the remaining 5 kL to P3 using the second tanker!
    supply_nodes = {
        "ORIG_A": SupplyNode(
            node_id="ORIG_A",
            name="Origin A",
            tier="import_terminal",
            zone_id="Z_N",
            island="north",
            storage_capacity_kl=500.0,
            initial_stock_kl=45.0,
            stock_kl=45.0,
            loading_bays=2,
            bay_throughput_kl_per_h=100.0,
            has_backup_power=False,
        )
    }
    customers = {
        "CUST_P1": CustomerNode(
            node_id="CUST_P1",
            name="Priority 1 Critical",
            tier="customer",
            sector="emergency",
            priority_tier=1,
            zone_id="Z_N",
            island="north",
            hourly_demand_kl=4.0,  # 24h projected deficit = 96 - 10 = 86, capped at ullage 40 kL
            power_outage_demand_multiplier=1.0,
            storage_capacity_kl=50.0,
            initial_stock_kl=10.0,
            stock_kl=10.0,
        ),
        "CUST_P3": CustomerNode(
            node_id="CUST_P3",
            name="Priority 3 Commercial",
            tier="customer",
            sector="commercial",
            priority_tier=3,
            zone_id="Z_N",
            island="north",
            hourly_demand_kl=4.0,
            power_outage_demand_multiplier=1.0,
            storage_capacity_kl=50.0,
            initial_stock_kl=10.0,
            stock_kl=10.0,
        ),
        "CUST_SOUTH": CustomerNode(
            node_id="CUST_SOUTH",
            name="South Island Unreachable Without Ferry",
            tier="customer",
            sector="emergency",
            priority_tier=1,
            zone_id="Z_S",
            island="south",
            hourly_demand_kl=4.0,
            power_outage_demand_multiplier=1.0,
            storage_capacity_kl=50.0,
            initial_stock_kl=5.0,
            stock_kl=5.0,
        ),
    }
    tankers = {
        "TK_1": Tanker(
            tanker_id="TK_1",
            home_node="ORIG_A",
            current_node="ORIG_A",
            island="north",
            capacity_kl=40.0,
            speed_kmh=60.0,
            duty_h=9.0 if tight_shift else 0.0,
        ),
        "TK_2": Tanker(
            tanker_id="TK_2",
            home_node="ORIG_A",
            current_node="ORIG_A",
            island="north",
            capacity_kl=30.0,
            speed_kmh=60.0,
            duty_h=9.0 if tight_shift else 0.0,
        ),
    }
    state = SimState(
        zones=zones,
        supply_nodes=supply_nodes,
        customers=customers,
        tankers=tankers,
        coastal_cargos={},
        initial_supply_kl=45.0,
        initial_customer_kl=25.0,
        horizon_h=48.0,
        current_time_h=0.0,
    )
    cfg = {
        "simulation": {"horizon_h": 48.0},
        "assumptions": {
            "driver_max_shift_h": 11.0,
            "load_turnaround_h": 0.75,
            "unload_turnaround_h": 0.75,
            "opt_lookahead_h": 24.0,
        },
        "interventions": {
            "demand_prioritisation": {
                "enabled": True,
                "priority_weights": {1: 100.0, 2: 20.0, 3: 5.0},
            }
        },
    }
    return state, net, cfg


def test_hand_solvable_milp_instance_finds_exact_priority_optimum() -> None:
    state, net, cfg = _build_hand_solvable_instance()
    policy = OptimizationDispatchPolicy()
    ofs = OFSTracker()
    orders = policy.select_dispatches(state, net, cfg, ofs_tracker=ofs)

    assert policy.fallback_count == 0
    assert sum(o.qty_kl for o in orders) == pytest.approx(45.0, abs=1e-6)
    by_dest = {o.destination_node: o.qty_kl for o in orders}
    assert by_dest["CUST_P1"] == pytest.approx(40.0, abs=1e-6)
    assert by_dest["CUST_P3"] == pytest.approx(5.0, abs=1e-6)
    assert "CUST_SOUTH" not in by_dest  # Zero inter-island crossing without ferry
    for o in orders:
        assert o.qty_kl <= state.tankers[o.tanker_id].capacity_kl + 1e-9
        for eid in o.reposition_edges + o.delivery_edges:
            assert net.edges[eid].edge_type != "coastal_shipping"


def test_milp_respects_blocked_corridor_power_outage_and_driver_shift() -> None:
    # Blocked road to P1 -> P1 must not be dispatched; only P3 receives diesel
    s_blk, n_blk, cfg_blk = _build_hand_solvable_instance(block_road=True)
    orders_blk = OptimizationDispatchPolicy().select_dispatches(s_blk, n_blk, cfg_blk)
    assert all(o.destination_node != "CUST_P1" for o in orders_blk)
    assert sum(o.qty_kl for o in orders_blk) == pytest.approx(40.0, abs=1e-6)

    # Power outage at non-backup ORIG_A -> zero dispatches allowed
    s_pwr, n_pwr, cfg_pwr = _build_hand_solvable_instance(shut_power=True)
    assert OptimizationDispatchPolicy().select_dispatches(s_pwr, n_pwr, cfg_pwr) == []

    # Tight remaining driver shift (11.0 - 9.0 = 2.0h left < 1.0h drive + 1.5h turnaround + loading) -> zero dispatches
    s_shf, n_shf, cfg_shf = _build_hand_solvable_instance(tight_shift=True)
    ofs_shf = OFSTracker()
    pol_shf = OptimizationDispatchPolicy()
    orders_shf = pol_shf.select_dispatches(s_shf, n_shf, cfg_shf, ofs_tracker=ofs_shf)
    assert orders_shf == []
    assert ofs_shf.blocked_origin_counts["driver_shift"] > 0


def test_milp_fallback_to_greedy_on_solver_timeout_and_exception() -> None:
    class _TimeoutSolver:
        def actualSolve(self, prob):  # pragma: no cover - fallback method if called directly
            return pulp.LpStatusNotSolved

        def solve(self, prob):
            return pulp.LpStatusNotSolved

    class _ExplodingSolver:
        def solve(self, prob):
            raise RuntimeError("Simulated solver crash")

    cfg = deepcopy(load_scenario(DATA_DIR / "scenarios" / "baseline.yaml"))
    cfg["simulation"]["replications"] = 1
    cfg["simulation"]["horizon_h"] = 24.0

    # 1. Non-Optimal / Timeout status triggers logged fallback to greedy
    pol_timeout = OptimizationDispatchPolicy(solver_factory=lambda _limit: _TimeoutSolver())
    res_to = run_single_replication(cfg, replication_idx=0, data_dir=DATA_DIR, policy=pol_timeout, record_details=True)
    assert pol_timeout.fallback_count > 0
    assert any(ev["event_type"] == "policy_fallback" for ev in res_to["events"])
    assert res_to["summary"]["mass_balance"]["abs_error_kl"] <= 1e-6

    # Compare against baseline greedy: outcomes match greedy identically when every MILP epoch falls back!
    res_greedy = run_single_replication(cfg, replication_idx=0, data_dir=DATA_DIR)
    assert res_to["summary"]["unmet_demand_total_kl"] == pytest.approx(
        res_greedy["summary"]["unmet_demand_total_kl"], abs=1e-9
    )

    # 2. Exception during solve also triggers logged fallback cleanly
    s, n, c = _build_hand_solvable_instance()
    pol_err = OptimizationDispatchPolicy(solver_factory=lambda _limit: _ExplodingSolver())
    orders_err = pol_err.select_dispatches(s, n, c)
    assert pol_err.fallback_count == 1
    assert pol_err.fallback_log[0]["status"] == "Exception"
    assert sum(o.qty_kl for o in orders_err) == pytest.approx(45.0, abs=1e-6)


@pytest.mark.parametrize(
    "scenario_file",
    ["baseline.yaml", "north_island_cyclone.yaml", "alpine_fault_compound.yaml"],
)
def test_milp_mass_balance_and_water_invariants_across_all_scenarios(scenario_file: str) -> None:
    cfg = deepcopy(load_scenario(DATA_DIR / "scenarios" / scenario_file))
    cfg["simulation"]["replications"] = 2
    cfg["interventions"]["demand_prioritisation"]["policy_name"] = "optimization_milp"

    res1 = run_simulation(cfg, data_dir=DATA_DIR)
    res2 = run_simulation(cfg, data_dir=DATA_DIR)

    assert res1.kpis["mass_balance"]["all_passed"] is True
    assert res1.kpis["mass_balance"]["max_abs_error_kl"] <= 1e-6
    # Deterministic under fixed seed
    assert res1.kpis == res2.kpis
    # Water-crossing rule upheld in events
    for ev in res1.events:
        if ev.get("event_type") == "edge_traverse":
            assert ev.get("edge_type") in {"road", "ferry"}


def test_api_policy_selection_and_compare_labels() -> None:
    app = create_app()
    with TestClient(app) as client:
        r_greedy = client.post(
            "/scenarios/run",
            json={
                "scenario_name": "north_island_cyclone",
                "replications": 2,
                "base_seed": 1001,
                "policy": "priority_greedy",
            },
        )
        r_milp = client.post(
            "/scenarios/run",
            json={
                "scenario_name": "north_island_cyclone",
                "replications": 2,
                "base_seed": 1001,
                "policy": "optimization_milp",
            },
        )
        assert r_greedy.status_code == 202
        assert r_milp.status_code == 202
        id_g = r_greedy.json()["run_id"]
        id_m = r_milp.json()["run_id"]
        assert id_g != id_m

        for rid in (id_g, id_m):
            deadline = time.monotonic() + 30.0
            while time.monotonic() < deadline:
                st = client.get(f"/runs/{rid}/status").json()
                if st["status"] == "completed":
                    break
                time.sleep(0.05)

        assert client.get(f"/runs/{id_g}/kpis").json()["metadata"]["policy"] == "priority_greedy"
        assert client.get(f"/runs/{id_m}/kpis").json()["metadata"]["policy"] == "optimization_milp"
        cmp_body = client.post("/compare", json={"run_id_a": id_g, "run_id_b": id_m}).json()
        assert cmp_body["crn_paired"] is True
        assert cmp_body["run_a"]["policy"] == "priority_greedy"
        assert cmp_body["run_b"]["policy"] == "optimization_milp"


def test_highs_and_cbc_produce_identical_optima_on_hand_solvable_instance() -> None:
    s_h, n_h, cfg_h = _build_hand_solvable_instance()
    s_c, n_c, cfg_c = _build_hand_solvable_instance()

    pol_highs = OptimizationDispatchPolicy(solver_backend="highs")
    pol_cbc = OptimizationDispatchPolicy(solver_backend="cbc")

    orders_h = pol_highs.select_dispatches(s_h, n_h, cfg_h)
    orders_c = pol_cbc.select_dispatches(s_c, n_c, cfg_c)

    assert pol_highs.last_solver_used == "highs"
    assert pol_cbc.last_solver_used == "cbc"
    assert pol_highs.fallback_count == 0
    assert pol_cbc.fallback_count == 0

    map_h = {o.destination_node: o.qty_kl for o in orders_h}
    map_c = {o.destination_node: o.qty_kl for o in orders_c}
    assert set(map_h.keys()) == set(map_c.keys()) == {"CUST_P1", "CUST_P3"}
    assert map_h["CUST_P1"] == pytest.approx(40.0, abs=1e-6)
    assert map_h["CUST_P3"] == pytest.approx(5.0, abs=1e-6)
    assert map_c["CUST_P1"] == pytest.approx(map_h["CUST_P1"], abs=1e-6)
    assert map_c["CUST_P3"] == pytest.approx(map_h["CUST_P3"], abs=1e-6)


def test_highs_and_cbc_agree_on_blocked_shift_and_scenario_mass_balance() -> None:
    for kwargs in ({"block_road": True}, {"shut_power": True}, {"tight_shift": True}):
        sh, nh, ch = _build_hand_solvable_instance(**kwargs)
        sc, nc, cc = _build_hand_solvable_instance(**kwargs)
        oh = OptimizationDispatchPolicy(solver_backend="highs").select_dispatches(sh, nh, ch)
        oc = OptimizationDispatchPolicy(solver_backend="cbc").select_dispatches(sc, nc, cc)
        assert [(o.destination_node, round(o.qty_kl, 5)) for o in oh] == [
            (o.destination_node, round(o.qty_kl, 5)) for o in oc
        ]

    for sfile in ("baseline.yaml", "north_island_cyclone.yaml"):
        cfg = deepcopy(load_scenario(DATA_DIR / "scenarios" / sfile))
        cfg["simulation"]["replications"] = 2
        cfg["interventions"]["demand_prioritisation"]["policy_name"] = "optimization_milp"
        res_h = run_simulation(cfg, data_dir=DATA_DIR, policy=OptimizationDispatchPolicy(solver_backend="highs"))
        assert res_h.kpis["mass_balance"]["all_passed"] is True
        assert res_h.kpis["mass_balance"]["max_abs_error_kl"] <= 1e-6


def test_milp_configurable_urgency_and_rest_rules() -> None:
    # Build scenario where a P3 node has imminent stockout (<12h) and a P2 node is non-urgent (>12h)
    # with only ONE tanker capable of serving one of them under binding origin stock (20 kL).
    state, net, cfg = _build_hand_solvable_instance()
    state.supply_nodes["ORIG_A"].stock_kl = 25.0
    # Make CUST_P1 into non-urgent P2 (20 h autonomy) and CUST_P3 into urgent P3 (2.5 h autonomy)
    state.customers["CUST_P1"].priority_tier = 2
    state.customers["CUST_P1"].hourly_demand_kl = 1.0
    state.customers["CUST_P1"].stock_kl = 20.0  # >12h autonomy, fill_frac=0.40 <= 0.65 (routine top-up)
    state.customers["CUST_P3"].priority_tier = 3
    state.customers["CUST_P3"].stock_kl = 8.0
    state.customers["CUST_P3"].hourly_demand_kl = 4.0  # 2h autonomy <= 12h (urgent)
    state.tankers.pop("TK_2")

    # With urgency_rules=True -> urgent P3 must beat routine P2 top-up!
    cfg_urg = deepcopy(cfg)
    cfg_urg["assumptions"]["opt_urgency_rules"] = True
    orders_urg = OptimizationDispatchPolicy(solver_backend="highs").select_dispatches(
        state, net, cfg_urg
    )
    assert len(orders_urg) == 1
    assert orders_urg[0].destination_node == "CUST_P3"

    # Test match_greedy_rest queues unused shift-blocked tanker when another tanker serves elsewhere
    state_r, net_r, cfg_r = _build_hand_solvable_instance()
    state_r.tankers["TK_1"].duty_h = 0.0
    state_r.tankers["TK_2"].duty_h = 9.0  # shift-blocked for full 2.65h trip
    state_r.supply_nodes["ORIG_A"].stock_kl = 40.0  # only enough stock for TK_1 on P1
    cfg_r["assumptions"]["opt_match_greedy_rest"] = True
    pol_r = OptimizationDispatchPolicy(solver_backend="highs")
    orders_r = pol_r.select_dispatches(state_r, net_r, cfg_r)
    assert len(orders_r) == 1
    assert orders_r[0].tanker_id == "TK_1"
    assert pol_r.last_shift_blocked_tankers.get("TK_2") == "CUST_P3"
