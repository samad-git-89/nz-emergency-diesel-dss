"""KPI computation, mass-balance verification, percentile aggregation, and CRN comparison."""

from __future__ import annotations

from typing import Any
import math
import numpy as np

from backend.engine.entities import SimState
from backend.engine.network import SupplyNetwork
from backend.engine.policies import OFS_COMPONENTS, OFSTracker


def compute_mcse(values: np.ndarray | list[float]) -> float:
    """Compute Monte Carlo Standard Error of the sample mean: std(ddof=1) / sqrt(N)."""
    arr = np.asarray(values, dtype=float)
    n = arr.size
    if n <= 1:
        return 0.0
    return float(np.std(arr, ddof=1) / math.sqrt(n))


def compute_cvar90(values: np.ndarray | list[float]) -> tuple[float, float]:
    """Return (P90, CVaR90) using exact worst-10% tail expectation with fractional weighting.

    With ``q = 0.1 * N`` (``k = floor(q)`` full worst replications plus fractional weight
    ``f = q - k`` on the ``(k+1)``-th worst replication when ``q`` is non-integer),
    ``CVaR90 = (sum(desc[:k]) + f * desc[k]) / q``. Handles ties and zero-inflated data
    exactly without distorting the tail mass.
    """
    arr = np.asarray(values, dtype=float)
    n = arr.size
    if n == 0:
        return (0.0, 0.0)
    p90 = float(np.percentile(arr, 90))
    desc = np.sort(arr)[::-1]
    q = n / 10.0
    k = int(math.floor(q + 1e-12))
    frac = q - k
    if frac < 1e-12:
        frac = 0.0
    tail_sum = float(np.sum(desc[:k])) if k > 0 else 0.0
    if frac > 0.0 and k < n:
        tail_sum += frac * float(desc[k])
    cvar90 = tail_sum / q
    return (p90, float(cvar90))


def aggregate_timeseries(matrix: np.ndarray | list[list[float]]) -> dict[str, list[float]]:
    """Compute exact empirical mean, p05, p50, p95, min, and max at each time step across replications."""
    arr = np.asarray(matrix, dtype=float)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return {"mean": [], "p05": [], "p50": [], "p95": [], "min": [], "max": []}
    return {
        "mean": [float(x) for x in np.mean(arr, axis=0)],
        "p05": [float(x) for x in np.percentile(arr, 5, axis=0)],
        "p50": [float(x) for x in np.percentile(arr, 50, axis=0)],
        "p95": [float(x) for x in np.percentile(arr, 95, axis=0)],
        "min": [float(x) for x in np.min(arr, axis=0)],
        "max": [float(x) for x in np.max(arr, axis=0)],
    }


def compute_mass_balance(
    supply_stock_kl: float,
    customer_stock_kl: float,
    in_transit_kl: float,
    consumed_kl: float,
    initial_supply_kl: float,
    initial_customer_kl: float,
    ship_resupply_kl: float,
) -> dict[str, float]:
    """Compute exact diesel mass-balance equation terms and discrepancy (kL)."""
    lhs = float(supply_stock_kl + customer_stock_kl + in_transit_kl + consumed_kl)
    rhs = float(initial_supply_kl + initial_customer_kl + ship_resupply_kl)
    return {
        "supply_stock_kl": float(supply_stock_kl),
        "customer_stock_kl": float(customer_stock_kl),
        "in_transit_kl": float(in_transit_kl),
        "consumed_kl": float(consumed_kl),
        "initial_supply_kl": float(initial_supply_kl),
        "initial_customer_kl": float(initial_customer_kl),
        "ship_resupply_kl": float(ship_resupply_kl),
        "lhs_kl": lhs,
        "rhs_kl": rhs,
        "abs_error_kl": abs(lhs - rhs),
    }


def compute_intervention_costs(
    config: dict[str, Any],
    state: SimState,
    network: SupplyNetwork,
    horizon_h: float,
) -> dict[str, float]:
    """Compute illustrative NZD fixed and variable costs for enabled interventions."""
    interventions = config.get("interventions", {})

    dp_cfg = interventions.get("demand_prioritisation", {})
    dp_cost = (
        float(dp_cfg.get("fixed_cost_nzd", 0.0)) + float(dp_cfg.get("hourly_cost_nzd", 0.0)) * horizon_h
        if dp_cfg.get("enabled", False)
        else 0.0
    )

    sp_cfg = interventions.get("stock_prepositioning", {})
    if sp_cfg.get("enabled", False):
        allocs = sp_cfg.get("allocations_kl", {})
        total_alloc = sum(float(v) for v in allocs.values())
        sp_cost = float(sp_cfg.get("fixed_cost_nzd", 0.0)) + total_alloc * float(
            sp_cfg.get("cost_per_kl_nzd", 0.0)
        )
    else:
        sp_cost = 0.0

    cs_cfg = interventions.get("coastal_shipping", {})
    if cs_cfg.get("enabled", False):
        total_voyages = sum(
            e.coastal_voyages for e in network.edges.values() if e.edge_type == "coastal_shipping" and e.active
        )
        cs_cost = float(cs_cfg.get("fixed_cost_nzd", 0.0)) + total_voyages * float(
            cs_cfg.get("cost_per_voyage_nzd", 0.0)
        )
    else:
        cs_cost = 0.0

    ec_cfg = interventions.get("extra_commercial_tankers", {})
    if ec_cfg.get("enabled", False):
        n_extra = int(ec_cfg.get("count_north", 0)) + int(ec_cfg.get("count_south", 0))
        extra_active_h = sum(t.active_h for t in state.tankers.values() if t.is_extra_commercial)
        ec_cost = n_extra * float(ec_cfg.get("fixed_cost_per_tanker_nzd", 0.0)) + extra_active_h * float(
            ec_cfg.get("hourly_cost_per_tanker_nzd", 0.0)
        )
    else:
        ec_cost = 0.0

    nzdf_cfg = interventions.get("nzdf_assets", {})
    if nzdf_cfg.get("enabled", False):
        n_nzdf = int(nzdf_cfg.get("count_north", 0)) + int(nzdf_cfg.get("count_south", 0))
        nzdf_active_h = sum(t.active_h for t in state.tankers.values() if t.is_nzdf)
        nzdf_cost = n_nzdf * float(nzdf_cfg.get("fixed_cost_per_asset_nzd", 0.0)) + nzdf_active_h * float(
            nzdf_cfg.get("hourly_cost_per_asset_nzd", 0.0)
        )
    else:
        nzdf_cost = 0.0

    total = dp_cost + sp_cost + cs_cost + ec_cost + nzdf_cost
    return {
        "demand_prioritisation": float(dp_cost),
        "stock_prepositioning": float(sp_cost),
        "coastal_shipping": float(cs_cost),
        "extra_commercial_tankers": float(ec_cost),
        "nzdf_assets": float(nzdf_cost),
        "total": float(total),
    }


def compute_replication_kpis(
    state: SimState,
    network: SupplyNetwork,
    ofs_tracker: OFSTracker,
    config: dict[str, Any],
    disruption_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute complete per-replication KPIs and asset diagnostics."""
    horizon_h = float(config["simulation"]["horizon_h"])
    mb = state.mass_balance_components()

    demand_by_priority: dict[str, dict[str, float]] = {}
    stockout_by_priority: dict[str, float] = {}
    for tier in (1, 2, 3):
        tier_custs = [c for c in state.customers.values() if c.priority_tier == tier]
        demanded = sum(c.demanded_kl for c in tier_custs)
        met = sum(c.consumed_kl for c in tier_custs)
        unmet = sum(c.unmet_demand_kl for c in tier_custs)
        share = (unmet / demanded) if demanded > 1e-12 else 0.0
        demand_by_priority[str(tier)] = {
            "demanded_kl": float(demanded),
            "met_kl": float(met),
            "unmet_kl": float(unmet),
            "unmet_share": float(share),
        }
        stockout_by_priority[str(tier)] = float(sum(c.stockout_hours for c in tier_custs))

    demanded_total = sum(v["demanded_kl"] for v in demand_by_priority.values())
    met_total = sum(v["met_kl"] for v in demand_by_priority.values())
    unmet_total = sum(v["unmet_kl"] for v in demand_by_priority.values())
    stockout_total = sum(stockout_by_priority.values())

    hazard_onset_h = (
        min(float(d["onset_h"]) for d in disruption_records) if disruption_records else None
    )
    ttfd_per_customer: dict[str, dict[str, Any]] = {}
    for cid in sorted(state.customers):
        cust = state.customers[cid]
        delivered = cust.first_delivery_h is not None
        post_onset_delivered = (
            hazard_onset_h is not None and cust.first_post_onset_delivery_h is not None
        )
        ttfd_per_customer[cid] = {
            "priority_tier": int(cust.priority_tier),
            "delivered": delivered,
            "time_h": float(cust.first_delivery_h) if delivered else None,
            "post_onset_delivered": post_onset_delivered,
            "post_onset_time_h": (
                float(cust.first_post_onset_delivery_h - hazard_onset_h)
                if post_onset_delivered and hazard_onset_h is not None and cust.first_post_onset_delivery_h is not None
                else None
            ),
        }

    total_available_fleet_h = sum(
        max(0.0, horizon_h - t.available_from_h) for t in state.tankers.values()
    )
    total_active_h = sum(t.active_h for t in state.tankers.values())
    fleet_util = (
        min(1.0, total_active_h / total_available_fleet_h)
        if total_available_fleet_h > 1e-12
        else 0.0
    )

    costs = compute_intervention_costs(config, state, network, horizon_h)
    ofs_summary = ofs_tracker.summary()

    customer_summary = {
        cid: {
            "priority_tier": c.priority_tier,
            "demanded_kl": float(c.demanded_kl),
            "consumed_kl": float(c.consumed_kl),
            "unmet_demand_kl": float(c.unmet_demand_kl),
            "stock_kl": float(c.stock_kl),
            "stockout_hours": float(c.stockout_hours),
            "first_delivery_h": float(c.first_delivery_h) if c.first_delivery_h is not None else None,
            "first_post_onset_delivery_h": (
                float(c.first_post_onset_delivery_h)
                if c.first_post_onset_delivery_h is not None
                else None
            ),
        }
        for cid, c in sorted(state.customers.items())
    }

    tanker_summary = {
        tid: {
            "island": t.island,
            "active_h": float(t.active_h),
            "rest_h": float(t.rest_h),
            "duty_h": float(t.duty_h),
            "cargo_kl": float(t.cargo_kl),
            "trips_completed": int(t.trips_completed),
            "cross_island_transits": int(t.cross_island_transits),
        }
        for tid, t in sorted(state.tankers.items())
    }

    loading_bays = {
        nid: {
            "node_id": nid,
            "tier": n.tier,
            "bay_wait_h": float(n.bay_wait_h),
        }
        for nid, n in sorted(state.supply_nodes.items())
    }

    depots = {
        nid: {
            "node_id": nid,
            "tier": n.tier,
            "stock_zero_hours": float(n.stock_zero_hours),
            "final_stock_kl": float(n.stock_kl),
        }
        for nid, n in sorted(state.supply_nodes.items())
    }

    edges = {
        eid: {
            "edge_id": eid,
            "edge_type": e.edge_type,
            "blocked_hours": float(e.blocked_hours),
            "degraded_hours": float(e.degraded_hours),
            "detour_hours": float(e.detour_hours),
            "blocked_attempt_count": int(e.blocked_attempt_count),
            "ferry_wait_h": float(e.ferry_wait_h),
            "ferry_transits": int(e.ferry_transits),
            "coastal_voyages": int(e.coastal_voyages),
        }
        for eid, e in sorted(network.edges.items())
    }

    return {
        "mass_balance": mb,
        "demand_by_priority": demand_by_priority,
        "demanded_total_kl": float(demanded_total),
        "met_demand_total_kl": float(met_total),
        "unmet_demand_total_kl": float(unmet_total),
        "stockout_hours_total": float(stockout_total),
        "stockout_hours_by_priority": stockout_by_priority,
        "hazard_onset_h": hazard_onset_h,
        "time_to_first_delivery": ttfd_per_customer,
        "operational_feasibility_score": ofs_summary,
        "fleet_utilization": float(fleet_util),
        "intervention_cost_nzd": costs,
        "customers": customer_summary,
        "tankers": tanker_summary,
        "loading_bays": loading_bays,
        "depots": depots,
        "edges": edges,
        "disruptions": disruption_records,
    }


def aggregate_simulation_kpis(
    rep_summaries: list[dict[str, Any]],
    horizon_h: float,
) -> dict[str, Any]:
    """Aggregate KPIs across N Monte Carlo replications (Mean, P90, CVaR90, diagnostics)."""
    n_reps = len(rep_summaries)
    if n_reps == 0:
        raise ValueError("Cannot aggregate empty replication summaries")

    demand_by_priority: dict[str, dict[str, float]] = {}
    stockout_by_priority_mean: dict[str, float] = {}
    stockout_by_priority_mcse: dict[str, float] = {}
    for tier_str in ("1", "2", "3"):
        demanded_arr = [r["demand_by_priority"][tier_str]["demanded_kl"] for r in rep_summaries]
        met_arr = [r["demand_by_priority"][tier_str]["met_kl"] for r in rep_summaries]
        unmet_arr = [r["demand_by_priority"][tier_str]["unmet_kl"] for r in rep_summaries]
        share_arr = [r["demand_by_priority"][tier_str]["unmet_share"] for r in rep_summaries]
        unmet_p90, unmet_cvar90 = compute_cvar90(unmet_arr)
        share_p90, share_cvar90 = compute_cvar90(share_arr)
        demand_by_priority[tier_str] = {
            "demanded_kl_mean": float(np.mean(demanded_arr)),
            "met_kl_mean": float(np.mean(met_arr)),
            "unmet_kl_mean": float(np.mean(unmet_arr)),
            "unmet_kl_mcse": compute_mcse(unmet_arr),
            "unmet_kl_p90": unmet_p90,
            "unmet_kl_cvar90": unmet_cvar90,
            "unmet_share_mean": float(np.mean(share_arr)),
            "unmet_share_mcse": compute_mcse(share_arr),
            "unmet_share_p90": share_p90,
            "unmet_share_cvar90": share_cvar90,
        }
        so_tier_arr = [r["stockout_hours_by_priority"][tier_str] for r in rep_summaries]
        stockout_by_priority_mean[tier_str] = float(np.mean(so_tier_arr))
        stockout_by_priority_mcse[tier_str] = compute_mcse(so_tier_arr)

    unmet_tot_arr = [r["unmet_demand_total_kl"] for r in rep_summaries]
    unmet_tot_p90, unmet_tot_cvar90 = compute_cvar90(unmet_tot_arr)

    stockout_tot_arr = [r["stockout_hours_total"] for r in rep_summaries]
    stockout_p90, stockout_cvar90 = compute_cvar90(stockout_tot_arr)

    # Time to first delivery per customer (headline: from hazard onset; secondary diagnostic: from t=0).
    hazard_onset_h = rep_summaries[0].get("hazard_onset_h")
    customer_ids = sorted(rep_summaries[0]["time_to_first_delivery"].keys())
    p1_cids = [
        cid for cid in customer_ids
        if int(rep_summaries[0]["time_to_first_delivery"][cid]["priority_tier"]) == 1
    ]
    ttfd_customers: dict[str, dict[str, Any]] = {}
    undelivered_counts = [
        sum(1 for cid in customer_ids if not r["time_to_first_delivery"][cid]["delivered"])
        for r in rep_summaries
    ]
    p1_rep_t0_means: list[float] = []
    p1_rep_onset_means: list[float] = []
    for r in rep_summaries:
        rep_t0 = [
            float(r["time_to_first_delivery"][cid]["time_h"])
            for cid in p1_cids
            if r["time_to_first_delivery"][cid]["delivered"]
        ]
        if rep_t0:
            p1_rep_t0_means.append(float(np.mean(rep_t0)))
        rep_on = [
            float(r["time_to_first_delivery"][cid]["post_onset_time_h"])
            for cid in p1_cids
            if r["time_to_first_delivery"][cid]["post_onset_delivered"]
        ]
        if rep_on:
            p1_rep_onset_means.append(float(np.mean(rep_on)))

    p1_t0_means: list[float] = []
    p1_onset_means: list[float] = []
    for cid in customer_ids:
        prio_tier = int(rep_summaries[0]["time_to_first_delivery"][cid]["priority_tier"])
        times = [
            float(r["time_to_first_delivery"][cid]["time_h"])
            for r in rep_summaries
            if r["time_to_first_delivery"][cid]["delivered"]
        ]
        censored_times = [
            float(r["time_to_first_delivery"][cid]["time_h"])
            if r["time_to_first_delivery"][cid]["delivered"]
            else float(horizon_h)
            for r in rep_summaries
        ]
        post_times = [
            float(r["time_to_first_delivery"][cid]["post_onset_time_h"])
            for r in rep_summaries
            if r["time_to_first_delivery"][cid]["post_onset_delivered"]
        ]
        undelivered_reps = n_reps - len(times)
        mean_t0 = float(np.mean(times)) if times else None
        mean_post = float(np.mean(post_times)) if post_times else None
        if prio_tier == 1:
            if mean_t0 is not None:
                p1_t0_means.append(mean_t0)
            if mean_post is not None:
                p1_onset_means.append(mean_post)
        ttfd_customers[cid] = {
            "priority_tier": prio_tier,
            "delivered_rate": float(len(times) / n_reps),
            "undelivered_replications": int(undelivered_reps),
            "mean_time_h": mean_t0,
            "p90_time_h": float(np.percentile(times, 90)) if times else None,
            "censored_mean_time_h": float(np.mean(censored_times)),
            "post_onset_delivered_rate": (
                float(len(post_times) / n_reps) if hazard_onset_h is not None else None
            ),
            "post_onset_mean_time_h": mean_post,
            "post_onset_p90_time_h": float(np.percentile(post_times, 90)) if post_times else None,
        }

    # Intervention costs.
    cost_keys = (
        "demand_prioritisation",
        "stock_prepositioning",
        "coastal_shipping",
        "extra_commercial_tankers",
        "nzdf_assets",
        "total",
    )
    intervention_cost_nzd = {
        f"{k}_mean": float(np.mean([r["intervention_cost_nzd"][k] for r in rep_summaries]))
        for k in cost_keys
    }
    intervention_cost_nzd["total_mcse"] = compute_mcse(
        [r["intervention_cost_nzd"]["total"] for r in rep_summaries]
    )

    # OFS (consistent attempt denominator + clearly labelled blocked-origin diagnostic counts).
    ofs_vals = [r["operational_feasibility_score"]["ofs"] for r in rep_summaries]
    blocked_origin_counts_mean = {
        comp: float(
            np.mean(
                [r["operational_feasibility_score"]["blocked_origin_counts"][comp] for r in rep_summaries]
            )
        )
        for comp in OFS_COMPONENTS
    }
    blocked_origin_counts_by_customer_mean = {
        cid: {
            comp: float(
                np.mean(
                    [
                        r["operational_feasibility_score"]["blocked_origin_counts_by_customer"]
                        .get(cid, {})
                        .get(comp, 0)
                        for r in rep_summaries
                    ]
                )
            )
            for comp in OFS_COMPONENTS
        }
        for cid in customer_ids
    }
    feasible_dispatches_mean = float(
        np.mean([r["operational_feasibility_score"]["feasible_attempts"] for r in rep_summaries])
    )
    unserved_attempts_mean = float(
        np.mean([r["operational_feasibility_score"]["unserved_attempts"] for r in rep_summaries])
    )
    cap_meta = rep_summaries[0]["operational_feasibility_score"]["capacity_constraint"]

    # Fleet utilization.
    util_arr = [r["fleet_utilization"] for r in rep_summaries]

    # Mass balance.
    max_mb_err = max(r["mass_balance"]["abs_error_kl"] for r in rep_summaries)

    # Bottlenecks.
    supply_ids = sorted(rep_summaries[0]["loading_bays"].keys())
    bay_bottlenecks = [
        {
            "node_id": nid,
            "tier": rep_summaries[0]["loading_bays"][nid]["tier"],
            "bay_wait_h_mean": float(np.mean([r["loading_bays"][nid]["bay_wait_h"] for r in rep_summaries])),
        }
        for nid in supply_ids
    ]
    bay_bottlenecks.sort(key=lambda item: (-item["bay_wait_h_mean"], item["node_id"]))

    edge_ids = sorted(rep_summaries[0]["edges"].keys())
    edge_bottlenecks = [
        {
            "edge_id": eid,
            "edge_type": rep_summaries[0]["edges"][eid]["edge_type"],
            "blocked_hours_mean": float(np.mean([r["edges"][eid]["blocked_hours"] for r in rep_summaries])),
            "degraded_hours_mean": float(np.mean([r["edges"][eid]["degraded_hours"] for r in rep_summaries])),
            "detour_hours_mean": float(np.mean([r["edges"][eid]["detour_hours"] for r in rep_summaries])),
            "blocked_attempt_count_mean": float(
                np.mean([r["edges"][eid]["blocked_attempt_count"] for r in rep_summaries])
            ),
        }
        for eid in edge_ids
    ]
    edge_bottlenecks.sort(
        key=lambda item: (
            -(item["blocked_hours_mean"] + item["detour_hours_mean"] + item["degraded_hours_mean"]),
            item["edge_id"],
        )
    )

    depot_bottlenecks = [
        {
            "node_id": nid,
            "tier": rep_summaries[0]["depots"][nid]["tier"],
            "stock_zero_hours_mean": float(
                np.mean([r["depots"][nid]["stock_zero_hours"] for r in rep_summaries])
            ),
            "final_stock_kl_mean": float(
                np.mean([r["depots"][nid]["final_stock_kl"] for r in rep_summaries])
            ),
        }
        for nid in supply_ids
    ]
    depot_bottlenecks.sort(key=lambda item: (-item["stock_zero_hours_mean"], item["node_id"]))

    ferry_coastal = [
        {
            "edge_id": eid,
            "edge_type": rep_summaries[0]["edges"][eid]["edge_type"],
            "ferry_wait_h_mean": float(np.mean([r["edges"][eid]["ferry_wait_h"] for r in rep_summaries])),
            "ferry_transits_mean": float(np.mean([r["edges"][eid]["ferry_transits"] for r in rep_summaries])),
            "coastal_voyages_mean": float(
                np.mean([r["edges"][eid]["coastal_voyages"] for r in rep_summaries])
            ),
        }
        for eid in edge_ids
        if rep_summaries[0]["edges"][eid]["edge_type"] in ("ferry", "coastal_shipping")
    ]
    ferry_coastal.sort(
        key=lambda item: (
            -(item["ferry_wait_h_mean"] + item["ferry_transits_mean"] + item["coastal_voyages_mean"]),
            item["edge_id"],
        )
    )

    return {
        "replications": n_reps,
        "horizon_h": float(horizon_h),
        "demand_by_priority": demand_by_priority,
        "demanded_total_kl_mean": float(np.mean([r["demanded_total_kl"] for r in rep_summaries])),
        "met_demand_total_kl_mean": float(np.mean([r["met_demand_total_kl"] for r in rep_summaries])),
        "unmet_demand_total_kl": {
            "mean": float(np.mean(unmet_tot_arr)),
            "mcse": compute_mcse(unmet_tot_arr),
            "p90": unmet_tot_p90,
            "cvar90": unmet_tot_cvar90,
        },
        "stockout_hours": {
            "total_mean": float(np.mean(stockout_tot_arr)),
            "total_mcse": compute_mcse(stockout_tot_arr),
            "total_p90": stockout_p90,
            "total_cvar90": stockout_cvar90,
            "by_priority_mean": stockout_by_priority_mean,
            "by_priority_mcse": stockout_by_priority_mcse,
        },
        "time_to_first_delivery": {
            "hazard_onset_h": float(hazard_onset_h) if hazard_onset_h is not None else None,
            "undelivered_count_mean": float(np.mean(undelivered_counts)),
            "p1_mean_time_from_hazard_onset_h": (
                float(np.mean(p1_onset_means)) if p1_onset_means else None
            ),
            "p1_mean_time_from_hazard_onset_mcse": (
                compute_mcse(p1_rep_onset_means) if p1_rep_onset_means else None
            ),
            "p1_mean_time_from_t0_h": float(np.mean(p1_t0_means)) if p1_t0_means else None,
            "p1_mean_time_from_t0_mcse": (
                compute_mcse(p1_rep_t0_means) if p1_rep_t0_means else None
            ),
            "per_customer": ttfd_customers,
        },
        "intervention_cost_nzd": intervention_cost_nzd,
        "operational_feasibility_score": {
            "mean": float(np.mean(ofs_vals)),
            "mcse": compute_mcse(ofs_vals),
            "min": float(np.min(ofs_vals)),
            "feasible_dispatches_mean": feasible_dispatches_mean,
            "unserved_attempts_mean": unserved_attempts_mean,
            "blocked_origin_counts_unit": "customer_origin_epochs_per_replication",
            "blocked_origin_counts_mean": blocked_origin_counts_mean,
            "blocked_origin_counts_by_customer_mean": blocked_origin_counts_by_customer_mean,
            "capacity_constraint": {
                "satisfied_by_construction": bool(cap_meta["satisfied_by_construction"]),
                "blocked_origin_count_mean": blocked_origin_counts_mean["tanker_capacity"],
                "note": cap_meta["note"],
            },
        },
        "fleet_utilization": {
            "mean": float(np.mean(util_arr)),
            "mcse": compute_mcse(util_arr),
            "p05": float(np.percentile(util_arr, 5)),
            "p95": float(np.percentile(util_arr, 95)),
        },
        "mass_balance": {
            "max_abs_error_kl": float(max_mb_err),
            "all_passed": bool(max_mb_err <= 1e-6),
        },
        "bottlenecks": {
            "loading_bays": bay_bottlenecks,
            "edges": edge_bottlenecks,
            "depots": depot_bottlenecks,
            "ferry_coastal": ferry_coastal,
            "ferry_coastal_summary": {
                "ferry_transits_mean": float(
                    sum(item["ferry_transits_mean"] for item in ferry_coastal if item["edge_type"] == "ferry")
                ),
                "ferry_wait_h_mean": float(
                    sum(item["ferry_wait_h_mean"] for item in ferry_coastal if item["edge_type"] == "ferry")
                ),
                "coastal_voyages_mean": float(
                    sum(
                        item["coastal_voyages_mean"]
                        for item in ferry_coastal
                        if item["edge_type"] == "coastal_shipping"
                    )
                ),
            },
        },
    }


def compare_runs(run_a: Any, run_b: Any) -> dict[str, Any]:
    """Compute Common Random Numbers (CRN) paired differences (run_b - run_a)."""
    reps_a = run_a.replication_summaries
    reps_b = run_b.replication_summaries
    if len(reps_a) != len(reps_b):
        raise ValueError(
            f"Paired comparison requires equal replication counts ({len(reps_a)} vs {len(reps_b)})"
        )

    metrics = {
        "unmet_demand_total_kl": (
            lambda r: float(r["unmet_demand_total_kl"])
        ),
        "p1_unmet_kl": (
            lambda r: float(r["demand_by_priority"]["1"]["unmet_kl"])
        ),
        "p1_stockout_hours": (
            lambda r: float(r["stockout_hours_by_priority"]["1"])
        ),
        "stockout_hours_total": (
            lambda r: float(r["stockout_hours_total"])
        ),
        "fleet_utilization": (
            lambda r: float(r["fleet_utilization"])
        ),
        "intervention_cost_total_nzd": (
            lambda r: float(r["intervention_cost_nzd"]["total"])
        ),
        "operational_feasibility_score": (
            lambda r: float(r["operational_feasibility_score"]["ofs"])
        ),
    }

    paired_deltas: dict[str, list[float]] = {}
    summary: dict[str, dict[str, float]] = {}
    for name, extractor in metrics.items():
        deltas = [extractor(rb) - extractor(ra) for ra, rb in zip(reps_a, reps_b)]
        arr = np.asarray(deltas, dtype=float)
        paired_deltas[name] = deltas
        summary[name] = {
            "mean_delta": float(np.mean(arr)),
            "mcse_delta": compute_mcse(arr),
            "p05_delta": float(np.percentile(arr, 5)),
            "p95_delta": float(np.percentile(arr, 95)),
            "p90_delta": float(np.percentile(arr, 90)),
        }

    return {
        "paired_replications": len(reps_a),
        "base_seed_a": int(run_a.scenario_config["simulation"]["base_seed"]),
        "base_seed_b": int(run_b.scenario_config["simulation"]["base_seed"]),
        "paired_deltas": paired_deltas,
        "summary": summary,
    }
