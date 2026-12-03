"""Spec tests for KPIs, empirical percentile bands, OFS, costs, and bottlenecks."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import numpy as np

from backend.engine.entities import CustomerNode, SimState, SupplyNode, Tanker, ZoneState
from backend.engine.kpis import aggregate_timeseries, compare_runs, compute_cvar90, compute_mcse
from backend.engine.network import SupplyNetwork
from backend.engine.policies import validate_dispatch_feasibility
from backend.engine.runner import load_scenario, run_simulation

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"


def test_aggregate_timeseries_exact_empirical_percentiles_and_bracketing() -> None:
    rng = np.random.default_rng(42)
    matrix = rng.gamma(shape=2.0, scale=15.0, size=(30, 25))
    agg = aggregate_timeseries(matrix)

    expected_mean = np.mean(matrix, axis=0)
    expected_p05 = np.percentile(matrix, 5, axis=0)
    expected_p50 = np.percentile(matrix, 50, axis=0)
    expected_p95 = np.percentile(matrix, 95, axis=0)
    expected_min = np.min(matrix, axis=0)
    expected_max = np.max(matrix, axis=0)

    assert np.allclose(agg["mean"], expected_mean, atol=1e-12)
    assert np.allclose(agg["p05"], expected_p05, atol=1e-12)
    assert np.allclose(agg["p50"], expected_p50, atol=1e-12)
    assert np.allclose(agg["p95"], expected_p95, atol=1e-12)
    assert np.allclose(agg["min"], expected_min, atol=1e-12)
    assert np.allclose(agg["max"], expected_max, atol=1e-12)
    for m, lo, med, hi, mn, mx in zip(
        agg["mean"], agg["p05"], agg["p50"], agg["p95"], agg["min"], agg["max"]
    ):
        assert lo - 1e-9 <= med <= hi + 1e-9
        assert mn - 1e-9 <= m <= mx + 1e-9
        assert lo - 1e-9 <= m <= hi + 1e-9


def test_simulation_timeline_universal_percentile_invariants() -> None:
    """Universal invariants across all series (including discrete counts): p05 <= p50 <= p95 and min <= mean <= max."""
    for scen_name in ("baseline.yaml", "north_island_cyclone.yaml", "alpine_fault_compound.yaml"):
        cfg = deepcopy(load_scenario(DATA_DIR / "scenarios" / scen_name))
        cfg["simulation"]["replications"] = 30
        res = run_simulation(cfg, data_dir=DATA_DIR)

        tl = res.timeline
        assert len(tl["time_h"]) == int(cfg["simulation"]["horizon_h"]) + 1
        for series_name in (
            "cumulative_unmet_demand_kl",
            "total_system_stock_kl",
            "active_stockouts",
            "fleet_utilization",
        ):
            series = tl[series_name]
            for idx, t in enumerate(tl["time_h"]):
                lo = series["p05"][idx]
                med = series["p50"][idx]
                hi = series["p95"][idx]
                mean = series["mean"][idx]
                mn = series["min"][idx]
                mx = series["max"][idx]
                assert lo - 1e-9 <= med <= hi + 1e-9, (
                    f"{scen_name} {series_name} at t={t}: p05={lo}, p50={med}, p95={hi}"
                )
                assert mn - 1e-9 <= mean <= mx + 1e-9, (
                    f"{scen_name} {series_name} at t={t}: min={mn}, mean={mean}, max={mx}"
                )


def test_continuous_timeline_series_mean_within_p05_p95_sanity_check() -> None:
    """Labelled sanity check: non-zero-inflated continuous series have mean within empirical [p05, p95].

    Scoped to ``fleet_utilization`` across the three scenarios plus a non-zero-inflated synthetic
    continuous distribution. Zero-inflated series (such as ``cumulative_unmet_demand_kl`` in a
    near-nominal baseline where >=90% of replications are 0.0 kL and 1-2 replications have positive
    unmet demand) can mathematically have ``mean > p95``; universal invariants
    (``p05 <= p50 <= p95`` and ``min <= mean <= max``) are enforced across all series in
    ``test_simulation_timeline_universal_percentile_invariants``.
    """
    # Non-zero-inflated synthetic continuous series (shifted lognormal / gamma).
    rng = np.random.default_rng(123)
    synth_matrix = 50.0 + rng.gamma(shape=4.0, scale=5.0, size=(30, 20))
    synth_agg = aggregate_timeseries(synth_matrix)
    for lo, mean, hi in zip(synth_agg["p05"], synth_agg["mean"], synth_agg["p95"]):
        assert lo - 1e-9 <= mean <= hi + 1e-9

    for scen_name in ("baseline.yaml", "north_island_cyclone.yaml", "alpine_fault_compound.yaml"):
        cfg = deepcopy(load_scenario(DATA_DIR / "scenarios" / scen_name))
        cfg["simulation"]["replications"] = 30
        res = run_simulation(cfg, data_dir=DATA_DIR)

        tl = res.timeline
        series = tl["fleet_utilization"]
        for idx, t in enumerate(tl["time_h"]):
            lo = series["p05"][idx]
            mean = series["mean"][idx]
            hi = series["p95"][idx]
            assert lo - 1e-9 <= mean <= hi + 1e-9, (
                f"{scen_name} fleet_utilization at t={t}: p05={lo}, mean={mean}, p95={hi}"
            )


def test_cvar90_definition_and_tail_ordering() -> None:
    values = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 10.0, 20.0])
    p90, cvar90 = compute_cvar90(values)
    expected_p90 = float(np.percentile(values, 90))
    # N=10 -> worst 0.1*10 = 1 replication -> 20.0.
    assert abs(p90 - expected_p90) < 1e-12
    assert abs(cvar90 - 20.0) < 1e-12
    assert cvar90 >= p90


def test_cvar90_heavy_ties_zero_inflated_and_fractional_tail() -> None:
    # Zero-inflated case: 29 zeros and one 1.0 in 30 replications -> worst 3 are [1.0, 0.0, 0.0] -> 1/3.
    zero_inflated = [0.0] * 29 + [1.0]
    p90_z, cvar90_z = compute_cvar90(zero_inflated)
    assert p90_z == 0.0
    assert abs(cvar90_z - (1.0 / 3.0)) < 1e-12
    assert cvar90_z >= p90_z

    # Heavy ties at P90: 27 zeros, two 5.0s, one 20.0 (N=30) -> worst 3 are [20, 5, 5] -> 10.0.
    heavy_ties = [0.0] * 27 + [5.0, 5.0, 20.0]
    p90_t, cvar90_t = compute_cvar90(heavy_ties)
    assert abs(cvar90_t - 10.0) < 1e-12
    assert cvar90_t >= p90_t

    # All equal (100% ties): CVaR90 == P90 == constant.
    p90_c, cvar90_c = compute_cvar90([7.5] * 30)
    assert abs(p90_c - 7.5) < 1e-12
    assert abs(cvar90_c - 7.5) < 1e-12

    # Non-integer 0.1*N: N=15 -> q=1.5 -> (1.0 * 100.0 + 0.5 * 20.0) / 1.5 = 110 / 1.5.
    frac_vals = [0.0] * 13 + [20.0, 100.0]
    p90_f, cvar90_f = compute_cvar90(frac_vals)
    assert abs(cvar90_f - (110.0 / 1.5)) < 1e-12
    assert cvar90_f >= p90_f

    # Small N < 10: N=5 -> q=0.5 -> max value.
    p90_s, cvar90_s = compute_cvar90([1.0, 2.0, 3.0, 4.0, 10.0])
    assert abs(cvar90_s - 10.0) < 1e-12
    assert cvar90_s >= p90_s


def test_mcse_helper_and_headline_kpi_mcse_fields() -> None:
    vals = [2.0, 4.0, 6.0, 8.0]
    expected_mcse = float(np.std(vals, ddof=1) / np.sqrt(len(vals)))
    assert abs(compute_mcse(vals) - expected_mcse) < 1e-12
    assert compute_mcse([5.0]) == 0.0
    assert compute_mcse([]) == 0.0

    cfg = deepcopy(load_scenario(DATA_DIR / "scenarios" / "north_island_cyclone.yaml"))
    cfg["simulation"]["replications"] = 4
    res = run_simulation(cfg, data_dir=DATA_DIR)
    k = res.kpis
    assert k["unmet_demand_total_kl"]["mcse"] >= 0.0
    assert k["demand_by_priority"]["1"]["unmet_kl_mcse"] >= 0.0
    assert k["stockout_hours"]["total_mcse"] >= 0.0
    assert k["stockout_hours"]["by_priority_mcse"]["1"] >= 0.0
    assert k["time_to_first_delivery"]["p1_mean_time_from_hazard_onset_mcse"] >= 0.0
    assert k["intervention_cost_nzd"]["total_mcse"] >= 0.0
    assert k["operational_feasibility_score"]["mcse"] >= 0.0
    assert k["fleet_utilization"]["mcse"] >= 0.0


def test_ofs_compliance_checks_all_four_constraints() -> None:
    net = SupplyNetwork.from_geojson(DATA_DIR, include_retail=False)
    zones = {
        "NI_UPPER": ZoneState("NI_UPPER", "Upper NI", "north", True, True, 0.0),
        "NI_CENTRAL": ZoneState("NI_CENTRAL", "Central NI", "north", True, True, 0.0),
        "NI_LOWER": ZoneState("NI_LOWER", "Lower NI", "north", True, True, 0.0),
        "SI_UPPER": ZoneState("SI_UPPER", "Upper SI", "south", True, True, 0.0),
    }
    supply = {
        "TERM_TRG": SupplyNode("TERM_TRG", "TRG", "import_terminal", "NI_UPPER", "north", 2500.0, 1400.0, 1400.0, 3, 60.0, True),
        "DEP_NAP": SupplyNode("DEP_NAP", "NAP", "regional_depot", "NI_CENTRAL", "north", 450.0, 200.0, 200.0, 2, 35.0, False),
    }
    customers = {
        "CUST_AKL_HOSP": CustomerNode("CUST_AKL_HOSP", "Hosp", "critical_customer", "hospital", 1, "NI_UPPER", "north", 2.2, 1.45, 90.0, 40.0, 40.0),
        "CUST_NSN_FOOD": CustomerNode("CUST_NSN_FOOD", "Nelson", "critical_customer", "freight_food", 2, "SI_UPPER", "south", 1.3, 1.25, 55.0, 24.0, 24.0),
    }
    tanker = Tanker("TK_NI_01", "TERM_TRG", "TERM_TRG", "north", 40.0, 70.0, 0.0)
    state = SimState(
        zones=zones,
        supply_nodes=supply,
        customers=customers,
        tankers={"TK_NI_01": tanker},
        coastal_cargos={},
        initial_supply_kl=1600.0,
        initial_customer_kl=64.0,
    )

    # 1. Valid dispatch passes all 4 checks.
    ok, checks = validate_dispatch_feasibility(
        state=state,
        network=net,
        tanker=tanker,
        origin_id="TERM_TRG",
        dest_id="CUST_AKL_HOSP",
        qty_kl=30.0,
        reposition_edges=[],
        delivery_edges=["RD_TRG_AKL", "RD_AKL_HOSP"],
        estimated_trip_h=5.0,
        driver_max_shift_h=11.0,
    )
    assert ok is True
    assert all(checks.values())

    # 2. Tanker capacity violation.
    ok_cap, checks_cap = validate_dispatch_feasibility(
        state, net, tanker, "TERM_TRG", "CUST_AKL_HOSP", 45.0, [], ["RD_TRG_AKL", "RD_AKL_HOSP"], 5.0, 11.0
    )
    assert ok_cap is False and checks_cap["tanker_capacity"] is False

    # 3. Driver shift violation.
    tanker.duty_h = 8.0
    ok_drv, checks_drv = validate_dispatch_feasibility(
        state, net, tanker, "TERM_TRG", "CUST_AKL_HOSP", 30.0, [], ["RD_TRG_AKL", "RD_AKL_HOSP"], 5.0, 11.0
    )
    assert ok_drv is False and checks_drv["driver_shift"] is False
    tanker.duty_h = 0.0

    # 4. Loading bay / asset power violation.
    zones["NI_CENTRAL"].electricity_available = False
    ok_pwr, checks_pwr = validate_dispatch_feasibility(
        state, net, tanker, "DEP_NAP", "CUST_AKL_HOSP", 20.0, ["RD_TRG_NAP"], ["RD_TRG_AKL", "RD_AKL_HOSP"], 6.0, 11.0
    )
    assert ok_pwr is False and checks_pwr["loading_bay_power"] is False
    zones["NI_CENTRAL"].electricity_available = True

    # 5. Corridor / island violation (blocked ferry).
    net.edges["FERRY_COOK_STRAIT"].status = "blocked"
    ok_cor, checks_cor = validate_dispatch_feasibility(
        state, net, tanker, "TERM_TRG", "CUST_NSN_FOOD", 20.0, [], ["FERRY_COOK_STRAIT", "RD_PIC_NSN"], 8.0, 11.0
    )
    assert ok_cor is False and checks_cor["corridor_island"] is False


def test_undelivered_customer_censoring_intervention_costs_and_bottlenecks() -> None:
    # Isolate CUST_NPL_ESS for the full horizon so it never receives a delivery.
    cfg = deepcopy(load_scenario(DATA_DIR / "scenarios" / "baseline.yaml"))
    cfg["simulation"]["replications"] = 2
    cfg["simulation"]["horizon_h"] = 48.0
    cfg["disruptions"] = [
        {
            "disruption_id": "DIS_CUT_NPL_ESS",
            "target_type": "edge",
            "target_id": "RD_NPL_ESS",
            "disruption_type": "road_blocked",
            "onset_h": 0.0,
            "severity": 1.0,
            "duration_dist": {"type": "fixed", "value": 48.0},
        }
    ]
    res_cut = run_simulation(cfg, data_dir=DATA_DIR)
    ttfd = res_cut.kpis["time_to_first_delivery"]["per_customer"]["CUST_NPL_ESS"]
    assert ttfd["delivered_rate"] == 0.0
    assert ttfd["undelivered_replications"] == 2
    assert res_cut.kpis["time_to_first_delivery"]["undelivered_count_mean"] >= 1.0
    assert res_cut.kpis["bottlenecks"]["edges"][0]["edge_id"] == "RD_NPL_ESS"

    # Baseline intervention cost == 0.0; enabled interventions accumulate exact fixed + variable costs.
    base_cfg = deepcopy(load_scenario(DATA_DIR / "scenarios" / "baseline.yaml"))
    base_cfg["simulation"]["replications"] = 2
    res_base = run_simulation(base_cfg, data_dir=DATA_DIR)
    assert res_base.kpis["intervention_cost_nzd"]["total_mean"] == 0.0

    int_cfg = deepcopy(load_scenario(DATA_DIR / "scenarios" / "alpine_fault_compound.yaml"))
    int_cfg["simulation"]["replications"] = 2
    int_cfg["interventions"]["stock_prepositioning"]["enabled"] = True
    int_cfg["interventions"]["coastal_shipping"]["enabled"] = True
    int_cfg["interventions"]["extra_commercial_tankers"]["enabled"] = True
    int_cfg["interventions"]["nzdf_assets"]["enabled"] = True
    res_int = run_simulation(int_cfg, data_dir=DATA_DIR)
    costs = res_int.kpis["intervention_cost_nzd"]
    assert costs["stock_prepositioning_mean"] == 25000.0 + (150.0 + 25.0) * 120.0
    assert costs["coastal_shipping_mean"] >= 85000.0
    assert costs["extra_commercial_tankers_mean"] >= 2 * 8000.0
    assert costs["nzdf_assets_mean"] >= 3 * 15000.0
    assert costs["total_mean"] > 100000.0
    assert 0.0 <= res_int.kpis["operational_feasibility_score"]["mean"] <= 1.0
    ofs = res_int.kpis["operational_feasibility_score"]
    assert "components" not in ofs  # Avoid mixed-denominator component ratios
    assert ofs["blocked_origin_counts_unit"] == "customer_origin_epochs_per_replication"
    assert set(ofs["blocked_origin_counts_mean"].keys()) == {
        "tanker_capacity",
        "driver_shift",
        "loading_bay_power",
        "corridor_island",
    }
    assert ofs["capacity_constraint"]["satisfied_by_construction"] is True


def test_ofs_origin_blocking_attribution_and_post_onset_ttfd() -> None:
    base_cfg = deepcopy(load_scenario(DATA_DIR / "scenarios" / "baseline.yaml"))
    base_cfg["simulation"]["replications"] = 3
    res_base = run_simulation(base_cfg, data_dir=DATA_DIR)
    base_blocks = res_base.kpis["operational_feasibility_score"]["blocked_origin_counts_mean"]
    assert base_blocks["loading_bay_power"] == 0.0
    assert base_blocks["corridor_island"] == 0.0
    assert res_base.kpis["time_to_first_delivery"]["hazard_onset_h"] is None
    assert res_base.kpis["time_to_first_delivery"]["p1_mean_time_from_hazard_onset_h"] is None
    assert res_base.kpis["time_to_first_delivery"]["p1_mean_time_from_t0_h"] is not None

    cyc_cfg = deepcopy(load_scenario(DATA_DIR / "scenarios" / "north_island_cyclone.yaml"))
    cyc_cfg["simulation"]["replications"] = 3
    res_cyc = run_simulation(cyc_cfg, data_dir=DATA_DIR)
    cyc_blocks = res_cyc.kpis["operational_feasibility_score"]["blocked_origin_counts_mean"]
    # DEP_NAP and DEP_NPL lack backup power during NI_CENTRAL electricity outage -> loading_bay_power > 0.
    assert cyc_blocks["loading_bay_power"] > 0.0
    assert res_cyc.kpis["operational_feasibility_score"]["blocked_origin_counts_unit"] == (
        "customer_origin_epochs_per_replication"
    )
    assert res_cyc.kpis["time_to_first_delivery"]["hazard_onset_h"] == 4.0
    assert res_cyc.kpis["time_to_first_delivery"]["p1_mean_time_from_hazard_onset_h"] is not None

    alp_cfg = deepcopy(load_scenario(DATA_DIR / "scenarios" / "alpine_fault_compound.yaml"))
    alp_cfg["simulation"]["replications"] = 3
    res_alp = run_simulation(alp_cfg, data_dir=DATA_DIR)
    alp_blocks = res_alp.kpis["operational_feasibility_score"]["blocked_origin_counts_mean"]
    # TERM_LYT port outage -> loading_bay_power > 0; RD_PIC_CHC blockage -> corridor_island > 0.
    assert alp_blocks["loading_bay_power"] > 0.0
    assert alp_blocks["corridor_island"] > 0.0
    assert res_alp.kpis["time_to_first_delivery"]["hazard_onset_h"] == 2.0
    assert res_alp.kpis["time_to_first_delivery"]["p1_mean_time_from_hazard_onset_h"] is not None


def test_crn_intervention_variants_track_paired_deltas_and_costs() -> None:
    for base_name, int_name in (
        ("north_island_cyclone.yaml", "north_island_cyclone_interventions.yaml"),
        ("alpine_fault_compound.yaml", "alpine_fault_compound_interventions.yaml"),
    ):
        cfg_a = deepcopy(load_scenario(DATA_DIR / "scenarios" / base_name))
        cfg_b = deepcopy(load_scenario(DATA_DIR / "scenarios" / int_name))
        cfg_a["simulation"]["replications"] = 3
        cfg_b["simulation"]["replications"] = 3
        res_a = run_simulation(cfg_a, data_dir=DATA_DIR)
        res_b = run_simulation(cfg_b, data_dir=DATA_DIR)

        cmp_res = compare_runs(res_a, res_b)
        assert cmp_res["paired_replications"] == 3
        assert "p1_unmet_kl" in cmp_res["paired_deltas"]
        assert "p1_stockout_hours" in cmp_res["paired_deltas"]
        assert cmp_res["summary"]["unmet_demand_total_kl"]["mcse_delta"] >= 0.0
        assert cmp_res["summary"]["intervention_cost_total_nzd"]["mean_delta"] > 0.0
        assert res_b.kpis["mass_balance"]["all_passed"] is True
