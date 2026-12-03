"""Spec tests for stochastic reproducibility, CRN pairing, and single-sample edge noise."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import numpy as np

from backend.engine.kpis import compare_runs
from backend.engine.network import SupplyNetwork
from backend.engine.policies import GreedyPriorityDispatchPolicy
from backend.engine.entities import Tanker, ZoneState, SupplyNode, CustomerNode, SimState
from backend.engine.runner import load_scenario, run_simulation

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"


def test_same_seed_produces_identical_kpis_timeline_events_and_noise() -> None:
    for scen_name in ("baseline.yaml", "north_island_cyclone.yaml"):
        cfg_a = deepcopy(load_scenario(DATA_DIR / "scenarios" / scen_name))
        cfg_b = deepcopy(load_scenario(DATA_DIR / "scenarios" / scen_name))
        cfg_a["simulation"]["replications"] = 5
        cfg_b["simulation"]["replications"] = 5
        cfg_a["simulation"]["base_seed"] = 2026
        cfg_b["simulation"]["base_seed"] = 2026

        res_a = run_simulation(cfg_a, data_dir=DATA_DIR)
        res_b = run_simulation(cfg_b, data_dir=DATA_DIR)

        assert res_a.kpis == res_b.kpis
        assert res_a.timeline == res_b.timeline
        assert res_a.events == res_b.events
        assert res_a.edge_noise_by_replication == res_b.edge_noise_by_replication


def test_different_seeds_produce_different_stochastic_realizations() -> None:
    cfg_a = deepcopy(load_scenario(DATA_DIR / "scenarios" / "north_island_cyclone.yaml"))
    cfg_b = deepcopy(load_scenario(DATA_DIR / "scenarios" / "north_island_cyclone.yaml"))
    cfg_a["simulation"]["replications"] = 4
    cfg_b["simulation"]["replications"] = 4
    cfg_a["simulation"]["base_seed"] = 1001
    cfg_b["simulation"]["base_seed"] = 9999

    res_a = run_simulation(cfg_a, data_dir=DATA_DIR)
    res_b = run_simulation(cfg_b, data_dir=DATA_DIR)

    assert res_a.edge_noise_by_replication != res_b.edge_noise_by_replication
    assert res_a.kpis != res_b.kpis


def test_crn_paired_comparison_uses_matched_replications() -> None:
    base_cfg = deepcopy(load_scenario(DATA_DIR / "scenarios" / "baseline.yaml"))
    cyc_cfg = deepcopy(load_scenario(DATA_DIR / "scenarios" / "north_island_cyclone.yaml"))
    base_cfg["simulation"]["replications"] = 5
    cyc_cfg["simulation"]["replications"] = 5
    base_cfg["simulation"]["base_seed"] = 1001
    cyc_cfg["simulation"]["base_seed"] = 1001

    res_base = run_simulation(base_cfg, data_dir=DATA_DIR)
    res_cyc = run_simulation(cyc_cfg, data_dir=DATA_DIR)

    cmp_res = compare_runs(res_base, res_cyc)
    assert cmp_res["paired_replications"] == 5
    assert len(cmp_res["paired_deltas"]["unmet_demand_total_kl"]) == 5

    # Paired deltas must equal rep_b - rep_a elementwise.
    for r in range(5):
        expected_delta = (
            res_cyc.replication_summaries[r]["unmet_demand_total_kl"]
            - res_base.replication_summaries[r]["unmet_demand_total_kl"]
        )
        assert abs(cmp_res["paired_deltas"]["unmet_demand_total_kl"][r] - expected_delta) < 1e-9


def test_travel_time_noise_sampled_once_per_edge_per_replication() -> None:
    net = SupplyNetwork.from_geojson(DATA_DIR, include_retail=False)
    rng = np.random.default_rng(12345)
    sampled = net.sample_edge_noise(rng, mean_multiplier=1.0, sigma=0.12, distribution="lognormal")

    # Repeated calls to edge_travel_time and shortest_path within the same replication
    # must return identical deterministic values (noise is NEVER re-sampled on query).
    t1 = net.edge_travel_time("RD_TRG_AKL")
    t2 = net.edge_travel_time("RD_TRG_AKL")
    t3 = net.edge_travel_time("RD_TRG_AKL")
    assert t1 == t2 == t3
    assert net.edge_noise == sampled

    sp1 = net.shortest_path("TERM_TRG", "CUST_AKL_HOSP")
    sp2 = net.shortest_path("TERM_TRG", "CUST_AKL_HOSP")
    assert sp1 == sp2

    # Repeated candidate evaluations by the policy must NEVER alter edge_noise.
    policy = GreedyPriorityDispatchPolicy()
    zones = {
        "NI_UPPER": ZoneState("NI_UPPER", "Upper NI", "north", True, True, 0.0),
    }
    supply = {
        "TERM_TRG": SupplyNode(
            "TERM_TRG", "TRG", "import_terminal", "NI_UPPER", "north",
            2500.0, 1400.0, 1400.0, 3, 60.0, True,
        ),
    }
    customers = {
        "CUST_AKL_HOSP": CustomerNode(
            "CUST_AKL_HOSP", "Hosp", "critical_customer", "hospital", 1, "NI_UPPER", "north",
            2.2, 1.45, 90.0, 10.0, 10.0,
        ),
    }
    tankers = {
        "TK_NI_01": Tanker("TK_NI_01", "TERM_TRG", "TERM_TRG", "north", 42.0, 72.0, 0.0),
    }
    state = SimState(
        zones=zones,
        supply_nodes=supply,
        customers=customers,
        tankers=tankers,
        coastal_cargos={},
        initial_supply_kl=1400.0,
        initial_customer_kl=10.0,
    )
    noise_before = dict(net.edge_noise)
    orders_1 = policy.select_dispatches(state, net, {"assumptions": {}, "interventions": {}})
    orders_2 = policy.select_dispatches(state, net, {"assumptions": {}, "interventions": {}})
    assert net.edge_noise == noise_before
    assert len(orders_1) == len(orders_2)

    # Zero sigma yields exact mean_multiplier for every edge.
    net_zero = SupplyNetwork.from_geojson(DATA_DIR, include_retail=False)
    net_zero.sample_edge_noise(np.random.default_rng(77), mean_multiplier=1.0, sigma=0.0)
    assert all(val == 1.0 for val in net_zero.edge_noise.values())

    # Across replications in a simulation run, edge noise varies when sigma > 0.
    cfg = deepcopy(load_scenario(DATA_DIR / "scenarios" / "baseline.yaml"))
    cfg["simulation"]["replications"] = 4
    res = run_simulation(cfg, data_dir=DATA_DIR)
    noise_r0 = res.edge_noise_by_replication[0]
    noise_r1 = res.edge_noise_by_replication[1]
    assert noise_r0 != noise_r1
    assert set(noise_r0.keys()) == set(net.edges.keys())
