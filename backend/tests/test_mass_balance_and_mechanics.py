"""Spec tests for fuel mass-balance invariance, infrastructure interdependencies, and mechanics."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import inspect
import pytest

from backend.engine.kpis import compute_mass_balance
from backend.engine.policies import DispatchPolicy, GreedyPriorityDispatchPolicy, OptimizationDispatchPolicy
from backend.engine.runner import load_scenario, run_simulation, run_single_replication

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"


def _assert_mass_balance_exact(sim_result, snapshot_times: tuple[float, ...] = (0.0, 12.0, 24.0, 48.0, 72.0, 96.0)) -> None:
    for rep_idx, rep in enumerate(sim_result.replication_summaries):
        mb = rep["mass_balance"]
        assert mb["abs_error_kl"] <= 1e-6, f"Rep {rep_idx} end mass-balance error {mb['abs_error_kl']}"
        assert abs(mb["lhs_kl"] - mb["rhs_kl"]) <= 1e-6

    for t in snapshot_times:
        if t <= sim_result.scenario_config["simulation"]["horizon_h"]:
            snap = sim_result.get_state_at(t)
            mb_snap = snap["mass_balance"]
            assert mb_snap["abs_error_kl"] <= 1e-6, f"Snapshot t={t} mass-balance error {mb_snap['abs_error_kl']}"


def test_mass_balance_holds_across_all_scenarios_and_interventions() -> None:
    for scen_name in ("baseline.yaml", "north_island_cyclone.yaml", "alpine_fault_compound.yaml"):
        cfg = deepcopy(load_scenario(DATA_DIR / "scenarios" / scen_name))
        cfg["simulation"]["replications"] = 5
        res = run_simulation(cfg, data_dir=DATA_DIR)
        _assert_mass_balance_exact(res)

    # All interventions enabled simultaneously on alpine_fault_compound.
    cfg_all = deepcopy(load_scenario(DATA_DIR / "scenarios" / "alpine_fault_compound.yaml"))
    cfg_all["simulation"]["replications"] = 4
    cfg_all["interventions"]["stock_prepositioning"]["enabled"] = True
    cfg_all["interventions"]["coastal_shipping"]["enabled"] = True
    cfg_all["interventions"]["extra_commercial_tankers"]["enabled"] = True
    cfg_all["interventions"]["nzdf_assets"]["enabled"] = True
    res_all = run_simulation(cfg_all, data_dir=DATA_DIR)
    _assert_mass_balance_exact(res_all)

    # Optional retail tier enabled.
    cfg_retail = deepcopy(load_scenario(DATA_DIR / "scenarios" / "baseline.yaml"))
    cfg_retail["simulation"]["replications"] = 3
    cfg_retail["assumptions"]["include_retail"] = True
    res_retail = run_simulation(cfg_retail, data_dir=DATA_DIR)
    _assert_mass_balance_exact(res_retail)


def test_ship_resupply_caps_at_storage_ullage_and_preserves_mass_balance() -> None:
    cfg = deepcopy(load_scenario(DATA_DIR / "scenarios" / "baseline.yaml"))
    cfg["simulation"]["replications"] = 1
    cfg["simulation"]["horizon_h"] = 60.0
    # Preposition huge stock at TERM_TRG so it approaches storage_capacity_kl (2500.0) before t=48h ship arrival.
    cfg["interventions"]["stock_prepositioning"]["enabled"] = True
    cfg["interventions"]["stock_prepositioning"]["allocations_kl"] = {"TERM_TRG": 1090.0}
    res = run_simulation(cfg, data_dir=DATA_DIR)

    _assert_mass_balance_exact(res, snapshot_times=(0.0, 24.0, 48.0, 60.0))
    for t in (0.0, 24.0, 48.0, 60.0):
        snap = res.get_state_at(t)
        trg = snap["supply_nodes"]["TERM_TRG"]
        assert trg["stock_kl"] <= trg["storage_capacity_kl"] + 1e-9

    # Verify ship_arrival event at TERM_TRG was capped at ullage (< full 600 kL if near full).
    ship_events = [
        ev for ev in res.events
        if ev.get("event_type") == "ship_resupply" and ev.get("node_id") == "TERM_TRG"
    ]
    assert len(ship_events) >= 1
    for ev in ship_events:
        assert ev["unloaded_kl"] <= ev["scheduled_kl"] + 1e-9


def test_electricity_outage_multiplies_demand_and_disables_non_backup_depots() -> None:
    # Baseline vs NI_CENTRAL electricity outage with fixed deterministic durations and zero sigma.
    base_cfg = deepcopy(load_scenario(DATA_DIR / "scenarios" / "baseline.yaml"))
    base_cfg["simulation"]["replications"] = 1
    base_cfg["simulation"]["horizon_h"] = 24.0
    base_cfg["simulation"]["travel_time_noise"]["sigma"] = 0.0

    elec_cfg = deepcopy(base_cfg)
    elec_cfg["disruptions"] = [
        {
            "disruption_id": "DIS_TEST_ELEC_CENTRAL",
            "target_type": "zone",
            "target_id": "NI_CENTRAL",
            "disruption_type": "electricity_outage",
            "onset_h": 2.0,
            "severity": 1.0,
            "duration_dist": {"type": "fixed", "value": 16.0},
        },
        {
            "disruption_id": "DIS_TEST_ELEC_UPPER",
            "target_type": "zone",
            "target_id": "NI_UPPER",
            "disruption_type": "electricity_outage",
            "onset_h": 2.0,
            "severity": 1.0,
            "duration_dist": {"type": "fixed", "value": 16.0},
        },
    ]
    res_elec = run_simulation(elec_cfg, data_dir=DATA_DIR)
    _assert_mass_balance_exact(res_elec, snapshot_times=(0.0, 6.0, 12.0, 18.0, 24.0))

    # CUST_NAP_EMRG has base 1.5 kL/h and power_outage_demand_multiplier 1.50.
    # For 24h with 16h outage: 8h * 1.5 + 16h * 1.5 * 1.5 = 12 + 36 = 48.0 kL demanded.
    nap_cust = res_elec.replication_summaries[0]["customers"]["CUST_NAP_EMRG"]
    assert abs(nap_cust["demanded_kl"] - 48.0) < 1e-6

    # DEP_NAP and DEP_NPL lack backup power -> zero loads initiated during [2.0, 18.0).
    # DEP_HAM has_backup_power=True -> remains operational even during NI_UPPER outage.
    for ev in res_elec.events:
        if ev.get("event_type") == "tanker_load_start" and ev.get("node_id") in ("DEP_NAP", "DEP_NPL"):
            t = float(ev["time_h"])
            assert not (2.0 <= t < 18.0), f"Loaded at unpowered depot {ev['node_id']} at t={t}"

    ham_loads = [
        ev for ev in res_elec.events
        if ev.get("event_type") == "tanker_load_start" and ev.get("node_id") == "DEP_HAM"
    ]
    # Verify DEP_HAM was NOT blocked by electricity outage (at least checked operational at t=4).
    snap_t4 = res_elec.get_state_at(4.0)
    assert snap_t4["supply_nodes"]["DEP_HAM"]["pumping_operational"] is True
    assert snap_t4["supply_nodes"]["DEP_NAP"]["pumping_operational"] is False
    assert snap_t4["supply_nodes"]["DEP_NPL"]["pumping_operational"] is False


def test_telecom_outage_introduces_dispatch_delay_and_port_outage_blocks_resupply() -> None:
    cfg = deepcopy(load_scenario(DATA_DIR / "scenarios" / "baseline.yaml"))
    cfg["simulation"]["replications"] = 1
    cfg["simulation"]["horizon_h"] = 72.0
    cfg["simulation"]["travel_time_noise"]["sigma"] = 0.0
    cfg["disruptions"] = [
        {
            "disruption_id": "DIS_TEST_TEL",
            "target_type": "zone",
            "target_id": "NI_CENTRAL",
            "disruption_type": "telecom_outage",
            "onset_h": 0.0,
            "severity": 1.0,
            "dispatch_delay_h": 3.0,
            "duration_dist": {"type": "fixed", "value": 24.0},
        },
        {
            "disruption_id": "DIS_TEST_PORT_LYT",
            "target_type": "node",
            "target_id": "TERM_LYT",
            "disruption_type": "port_outage",
            "onset_h": 0.0,
            "severity": 1.0,
            "duration_dist": {"type": "fixed", "value": 65.0},
        },
    ]
    res = run_simulation(cfg, data_dir=DATA_DIR)
    _assert_mass_balance_exact(res, snapshot_times=(0.0, 24.0, 48.0, 60.0, 72.0))

    # Telecom delay events must show delay_h == 3.0 for dispatches into/from NI_CENTRAL during [0, 24).
    tel_dispatches = [
        ev for ev in res.events
        if ev.get("event_type") == "tanker_dispatch" and ev.get("telecom_delay_h", 0.0) > 0.0
    ]
    assert len(tel_dispatches) >= 1
    assert all(abs(ev["telecom_delay_h"] - 3.0) < 1e-9 for ev in tel_dispatches)

    # TERM_LYT ship resupply is scheduled at t=60h, which falls inside port_outage [0, 65) -> must NOT unload!
    lyt_ships = [
        ev for ev in res.events
        if ev.get("event_type") == "ship_resupply" and ev.get("node_id") == "TERM_LYT"
    ]
    assert len(lyt_ships) == 0

    # No tanker loading at TERM_LYT during [0, 65).
    for ev in res.events:
        if ev.get("event_type") == "tanker_load_start" and ev.get("node_id") == "TERM_LYT":
            assert float(ev["time_h"]) >= 65.0


def test_driver_shift_rest_and_fleet_utilization_bounds() -> None:
    cfg = deepcopy(load_scenario(DATA_DIR / "scenarios" / "baseline.yaml"))
    cfg["simulation"]["replications"] = 3
    cfg["simulation"]["horizon_h"] = 96.0
    res = run_simulation(cfg, data_dir=DATA_DIR)

    for rep in res.replication_summaries:
        util = rep["fleet_utilization"]
        assert 0.0 <= util <= 1.0
        for tk_id, tk_info in rep["tankers"].items():
            # Active + rest + idle cannot exceed horizon, and single-shift dispatch rule holds.
            assert tk_info["active_h"] >= 0.0
            assert tk_info["rest_h"] >= 0.0
            assert tk_info["active_h"] + tk_info["rest_h"] <= 96.0 + 1e-6

    # Check if any rest events occurred over 96h, rest duration matches driver_mandatory_rest_h (10.0 h).
    rest_events = [ev for ev in res.events if ev.get("event_type") == "driver_rest_start"]
    if rest_events:
        for ev in rest_events:
            assert abs(ev["duration_h"] - 10.0) < 1e-9


def test_idle_tanker_proactively_rests_when_shift_blocked_for_cust_nsn_food() -> None:
    """Regression test: idle tanker with partial duty_h must rest rather than stranding CUST_NSN_FOOD.

    Uses the 3-South-Island-tanker configuration (no tanker stationed at DEP_PIC) that originally
    reproduced the idle-tanker stranding bug before the demand-driven shift-blocked rest rule.
    """
    cfg = deepcopy(load_scenario(DATA_DIR / "scenarios" / "baseline.yaml"))
    cfg["fleet"]["tankers"] = [
        tk for tk in cfg["fleet"]["tankers"] if tk["home_node"] != "DEP_PIC"
    ]
    out = run_single_replication(cfg, replication_idx=0, data_dir=DATA_DIR, record_details=True)

    nsn = out["summary"]["customers"]["CUST_NSN_FOOD"]
    assert nsn["first_delivery_h"] is not None
    # With 80% initial fill (44 kL), CUST_NSN_FOOD crosses the 65% reorder threshold around t=7h;
    # proactive shift-blocked rest (10h) + ~9h delivery arrives around t~25.8h with zero stockout
    # (without the fix, idle tankers sat un-rested and caused multi-hour stockouts).
    assert nsn["first_delivery_h"] < 30.0, (
        f"CUST_NSN_FOOD first delivery delayed to {nsn['first_delivery_h']:.2f}h"
    )
    assert nsn["stockout_hours"] == 0.0, (
        f"CUST_NSN_FOOD stockout_hours={nsn['stockout_hours']:.2f}h indicates stranded idle tanker"
    )

    early_nsn_rests = [
        ev for ev in out["events"]
        if ev.get("event_type") == "driver_rest_start"
        and ev.get("for_customer") == "CUST_NSN_FOOD"
        and float(ev["time_h"]) < 10.0
    ]
    assert len(early_nsn_rests) >= 1, (
        "Expected proactive shift-blocked mandatory rest for CUST_NSN_FOOD before t=10h"
    )
    assert all(abs(ev["duration_h"] - 10.0) < 1e-9 for ev in early_nsn_rests)


def test_driver_rest_and_urgency_thresholds_are_config_driven() -> None:
    """Verify proactive_rest_duty_fraction and driver_mandatory_rest_h are honoured from scenario config."""
    cfg = deepcopy(load_scenario(DATA_DIR / "scenarios" / "baseline.yaml"))
    cfg["simulation"]["replications"] = 1
    cfg["simulation"]["horizon_h"] = 36.0
    cfg["assumptions"]["proactive_rest_duty_fraction"] = 0.20  # Low threshold triggers early rest
    cfg["assumptions"]["driver_mandatory_rest_h"] = 8.0
    cfg["assumptions"]["urgent_autonomy_threshold_h"] = 10.0

    out = run_single_replication(cfg, replication_idx=0, data_dir=DATA_DIR, record_details=True)
    rest_events = [ev for ev in out["events"] if ev.get("event_type") == "driver_rest_start"]
    assert len(rest_events) >= 1
    assert all(abs(ev["duration_h"] - 8.0) < 1e-9 for ev in rest_events)


def test_driver_shift_constraint_is_not_trivially_satisfied() -> None:
    """Verify tightening driver_max_shift_h rejects over-shift trips and lowers OFS < 1.0."""
    cfg = deepcopy(load_scenario(DATA_DIR / "scenarios" / "baseline.yaml"))
    cfg["simulation"]["replications"] = 2
    cfg["simulation"]["horizon_h"] = 48.0
    cfg["assumptions"]["driver_max_shift_h"] = 4.0  # Shorter than DEP_CHC->DEP_PIC->CUST_NSN_FOOD
    res = run_simulation(cfg, data_dir=DATA_DIR)

    ofs = res.kpis["operational_feasibility_score"]
    assert ofs["mean"] < 1.0, (
        f"Expected OFS < 1.0 when driver_max_shift_h=4.0, got {ofs['mean']}"
    )
    assert ofs["blocked_origin_counts_mean"]["driver_shift"] > 0.0


def test_extra_commercial_tanker_home_node_is_configurable() -> None:
    """Verify extra_commercial_tankers home_node_north/south config controls initial staging."""
    cfg = deepcopy(load_scenario(DATA_DIR / "scenarios" / "north_island_cyclone_interventions.yaml"))
    cfg["simulation"]["replications"] = 1
    cfg["simulation"]["horizon_h"] = 12.0
    cfg["interventions"]["extra_commercial_tankers"]["home_node_north"] = "TERM_WLG"
    out = run_single_replication(cfg, replication_idx=0, data_dir=DATA_DIR, record_details=True)

    snap_t0 = out["snapshots"][0.0]
    assert snap_t0["tankers"]["TK_EXTRA_NI_01"]["current_node"] == "TERM_WLG"
    assert snap_t0["tankers"]["TK_EXTRA_NI_02"]["current_node"] == "TERM_WLG"


def test_dispatch_policy_interface_and_optimization_stub() -> None:
    assert inspect.isabstract(DispatchPolicy)
    assert issubclass(GreedyPriorityDispatchPolicy, DispatchPolicy)
    assert issubclass(OptimizationDispatchPolicy, DispatchPolicy)

    opt = OptimizationDispatchPolicy()
    doc = (OptimizationDispatchPolicy.__doc__ or "").lower()
    assert "milp" in doc or "mixed-integer" in doc
    assert "pulp" in doc or "cbc" in doc
    cfg = deepcopy(load_scenario(DATA_DIR / "scenarios" / "baseline.yaml"))
    cfg["simulation"]["replications"] = 1
    cfg["simulation"]["horizon_h"] = 24.0
    res = run_single_replication(cfg, replication_idx=0, data_dir=DATA_DIR, policy=opt)
    assert res["summary"]["mass_balance"]["abs_error_kl"] <= 1e-6


def test_compute_mass_balance_helper_directly() -> None:
    mb = compute_mass_balance(
        supply_stock_kl=1000.0,
        customer_stock_kl=200.0,
        in_transit_kl=40.0,
        consumed_kl=260.0,
        initial_supply_kl=1100.0,
        initial_customer_kl=100.0,
        ship_resupply_kl=300.0,
    )
    assert mb["lhs_kl"] == 1500.0
    assert mb["rhs_kl"] == 1500.0
    assert mb["abs_error_kl"] == 0.0
