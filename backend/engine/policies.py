"""Pluggable dispatch policy interface, OFS feasibility checks, and MILP stub."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import logging
from typing import Any, Callable

import pulp
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp as scipy_milp
from scipy.sparse import csc_matrix

from backend.engine.entities import (
    UNLOAD_THROUGHPUT_KL_PER_H,
    DispatchOrder,
    SimState,
    Tanker,
)
from backend.engine.network import SupplyNetwork

LOGGER = logging.getLogger(__name__)

OFS_COMPONENTS: tuple[str, ...] = (
    "tanker_capacity",
    "driver_shift",
    "loading_bay_power",
    "corridor_island",
)
BINDING_OFS_COMPONENTS: tuple[str, ...] = (
    "driver_shift",
    "loading_bay_power",
    "corridor_island",
)

# ILLUSTRATIVE default dispatch/shift thresholds (overridable via scenario assumptions config).
DEFAULT_DRIVER_MAX_SHIFT_H: float = 11.0
DEFAULT_LOAD_TURNAROUND_H: float = 0.75
DEFAULT_UNLOAD_TURNAROUND_H: float = 0.75
DEFAULT_URGENT_AUTONOMY_THRESHOLD_H: float = 12.0
DEFAULT_REORDER_AUTONOMY_THRESHOLD_H: float = 24.0
DEFAULT_REORDER_FILL_FRACTION: float = 0.65


@dataclass
class OFSTracker:
    """Tracks Operational Feasibility Score (OFS) and per-constraint origin-blocking counts.

    OFS is defined honestly as the share of feasible dispatches across executed and
    unserved urgent dispatch attempts, paired with explicit counts of candidate origins
    blocked by each operational constraint for every unserved or delayed customer.
    """

    total_attempts: int = 0
    feasible_attempts: int = 0
    unserved_attempts: int = 0
    blocked_origin_counts: dict[str, int] = field(
        default_factory=lambda: {k: 0 for k in OFS_COMPONENTS}
    )
    blocked_origin_counts_by_customer: dict[str, dict[str, int]] = field(default_factory=dict)
    capacity_satisfied_by_construction: bool = True

    def record_attempt(self, feasible: bool) -> None:
        """Record a feasible dispatch or an unserved urgent dispatch attempt."""
        self.total_attempts += 1
        if feasible:
            self.feasible_attempts += 1
        else:
            self.unserved_attempts += 1

    def record_blocked_origin(self, customer_id: str, constraints: set[str] | list[str]) -> None:
        """Record each constraint that blocked a candidate origin for an unserved or delayed customer."""
        if not constraints:
            return
        cust_bucket = self.blocked_origin_counts_by_customer.setdefault(
            customer_id, {k: 0 for k in OFS_COMPONENTS}
        )
        for key in constraints:
            if key in self.blocked_origin_counts:
                self.blocked_origin_counts[key] += 1
                cust_bucket[key] += 1

    def summary(self) -> dict[str, Any]:
        """Return OFS scalar (consistent attempt denominator) and blocked-origin diagnostics."""
        denom = max(1, self.total_attempts)
        ofs = 1.0 if self.total_attempts == 0 else (self.feasible_attempts / denom)
        return {
            "ofs": float(ofs),
            "total_attempts": int(self.total_attempts),
            "feasible_attempts": int(self.feasible_attempts),
            "unserved_attempts": int(self.unserved_attempts),
            "blocked_origin_counts_unit": "customer_origin_epochs_per_replication",
            "blocked_origin_counts": {k: int(self.blocked_origin_counts[k]) for k in OFS_COMPONENTS},
            "blocked_origin_counts_by_customer": {
                cid: {k: int(v[k]) for k in OFS_COMPONENTS}
                for cid, v in sorted(self.blocked_origin_counts_by_customer.items())
            },
            "capacity_constraint": {
                "satisfied_by_construction": bool(self.capacity_satisfied_by_construction),
                "blocked_origin_count": int(self.blocked_origin_counts["tanker_capacity"]),
                "note": (
                    "Clamped by GreedyPriorityDispatchPolicy (qty <= tanker.capacity_kl); "
                    "still explicitly checked in validate_dispatch_feasibility."
                ),
            },
        }


def validate_dispatch_feasibility(
    state: SimState,
    network: SupplyNetwork,
    tanker: Tanker,
    origin_id: str,
    dest_id: str,
    qty_kl: float,
    reposition_edges: list[str],
    delivery_edges: list[str],
    estimated_trip_h: float,
    driver_max_shift_h: float,
) -> tuple[bool, dict[str, bool]]:
    """Evaluate all four hard operational constraints from ASSUMPTIONS.md §7.5."""
    tanker_capacity_ok = 0.0 < qty_kl <= tanker.capacity_kl + 1e-9
    driver_shift_ok = (tanker.duty_h + estimated_trip_h) <= driver_max_shift_h + 1e-9
    loading_bay_power_ok = state.is_node_pumping_operational(origin_id)

    repo_ok, _ = network.validate_route(reposition_edges, allowed_modes=("road", "ferry"))
    deliv_ok, _ = network.validate_route(delivery_edges, allowed_modes=("road", "ferry"))
    corridor_island_ok = repo_ok and deliv_ok and origin_id in network.nodes and dest_id in network.nodes

    checks = {
        "tanker_capacity": tanker_capacity_ok,
        "driver_shift": driver_shift_ok,
        "loading_bay_power": loading_bay_power_ok,
        "corridor_island": corridor_island_ok,
    }
    return (all(checks.values()), checks)


class DispatchPolicy(ABC):
    """Abstract base class for emergency diesel dispatch policies."""

    @abstractmethod
    def select_dispatches(
        self,
        state: SimState,
        network: SupplyNetwork,
        config: dict[str, Any],
        ofs_tracker: OFSTracker | None = None,
    ) -> list[DispatchOrder]:
        """Select validated dispatch orders given current simulation state and network."""


class GreedyPriorityDispatchPolicy(DispatchPolicy):
    """Priority-aware, urgency-driven greedy heuristic dispatch policy.

    Ranks needy customers by priority tier (1 > 2 > 3 when ``demand_prioritisation``
    is enabled), projected hours to stockout, and shortest valid travel time,
    respecting tanker capacity, driver shift/rest limits, facility pumping power,
    and island/corridor connectivity.
    """

    def __init__(self) -> None:
        self._order_seq = 0
        self.last_shift_blocked_tankers: dict[str, str] = {}

    def select_dispatches(
        self,
        state: SimState,
        network: SupplyNetwork,
        config: dict[str, Any],
        ofs_tracker: OFSTracker | None = None,
    ) -> list[DispatchOrder]:
        self.last_shift_blocked_tankers = {}
        assumptions = config.get("assumptions", {})
        driver_max_shift_h = float(assumptions.get("driver_max_shift_h", DEFAULT_DRIVER_MAX_SHIFT_H))
        load_turnaround_h = float(assumptions.get("load_turnaround_h", DEFAULT_LOAD_TURNAROUND_H))
        unload_turnaround_h = float(assumptions.get("unload_turnaround_h", DEFAULT_UNLOAD_TURNAROUND_H))
        urgent_autonomy_h = float(
            assumptions.get("urgent_autonomy_threshold_h", DEFAULT_URGENT_AUTONOMY_THRESHOLD_H)
        )
        reorder_autonomy_h = float(
            assumptions.get("reorder_autonomy_threshold_h", DEFAULT_REORDER_AUTONOMY_THRESHOLD_H)
        )
        reorder_fill_frac = float(
            assumptions.get("reorder_fill_fraction", DEFAULT_REORDER_FILL_FRACTION)
        )

        interventions = config.get("interventions", {})
        prio_cfg = interventions.get("demand_prioritisation", {})
        prio_enabled = bool(prio_cfg.get("enabled", True))
        raw_weights = prio_cfg.get("priority_weights", {1: 100.0, 2: 20.0, 3: 5.0})
        priority_weights = {int(k): float(v) for k, v in raw_weights.items()}

        idle_tankers = sorted(
            [
                t
                for t in state.tankers.values()
                if t.status == "idle" and state.current_time_h >= t.available_from_h - 1e-9
            ],
            key=lambda t: t.tanker_id,
        )
        if not idle_tankers:
            return []

        used_tankers: set[str] = set()
        already_resting_for: set[str] = {
            t.resting_for_customer
            for t in state.tankers.values()
            if t.status == "resting" and t.resting_for_customer is not None
        }
        reserved_supply_kl: dict[str, float] = {nid: 0.0 for nid in state.supply_nodes}
        orders: list[DispatchOrder] = []

        # 1. Rank needy customers: imminent stockout danger (<= 12h) before routine top-ups,
        # strictly ordered by priority tier (1 > 2 > 3) and projected hours-to-stockout.
        needy_customers = []
        for cid in sorted(state.customers):
            cust = state.customers[cid]
            pending = state.pending_inbound_kl.get(cid, 0.0)
            eff_stock = cust.stock_kl + pending
            eff_ullage = max(0.0, cust.storage_capacity_kl - eff_stock)
            if eff_ullage < 5.0:
                continue
            rate = max(1e-6, cust.effective_demand_rate(state.zones.get(cust.zone_id)))
            hours_to_empty = eff_stock / rate
            fill_frac = eff_stock / max(1e-6, cust.storage_capacity_kl)
            if hours_to_empty <= reorder_autonomy_h or fill_frac <= reorder_fill_frac:
                weight = priority_weights.get(cust.priority_tier, 1.0)
                urgency_band = 0 if hours_to_empty <= urgent_autonomy_h else 1
                sort_key = (
                    urgency_band,
                    (cust.priority_tier if prio_enabled else 0),
                    round(hours_to_empty, 6),
                    -weight if prio_enabled else 0.0,
                    cid,
                )
                needy_customers.append((sort_key, cust, eff_ullage, hours_to_empty))

        needy_customers.sort(key=lambda item: item[0])

        # Cache shortest paths during this single dispatch call (network noise is fixed).
        path_cache: dict[tuple[str, str, float], tuple[list[str], list[str], float] | None] = {}

        def _get_path(u: str, v: str, speed: float):
            key = (u, v, speed)
            if key not in path_cache:
                path_cache[key] = network.shortest_path(
                    u, v, vehicle_speed_kmh=speed, allowed_modes=("road", "ferry")
                )
            return path_cache[key]

        for _, cust, eff_ullage, hours_to_empty in needy_customers:
            best_choice: tuple[float, float, Tanker, str, float, list[str], list[str], list[str], list[str], float] | None = None
            best_shift_blocked: tuple[float, str] | None = None
            # Per candidate origin on the customer's island: track whether ANY idle tanker succeeded
            # from that origin, and all distinct constraints that blocked it across idle tankers.
            origin_succeeded: dict[str, bool] = {}
            origin_blocking_constraints: dict[str, set[str]] = {}

            for tanker in idle_tankers:
                if tanker.tanker_id in used_tankers:
                    continue

                for oid in sorted(state.supply_nodes):
                    origin = state.supply_nodes[oid]
                    avail_stock = origin.stock_kl - reserved_supply_kl[oid]
                    if avail_stock < 5.0:
                        continue

                    qty = min(tanker.capacity_kl, eff_ullage, avail_stock)
                    if qty < 1.0:
                        continue

                    same_island_origin = origin.island == cust.island
                    if same_island_origin:
                        origin_succeeded.setdefault(oid, False)
                        origin_blocking_constraints.setdefault(oid, set())

                    repo = _get_path(tanker.current_node, oid, tanker.speed_kmh)
                    deliv = _get_path(oid, cust.node_id, tanker.speed_kmh)
                    if repo is None or deliv is None:
                        if same_island_origin:
                            if not state.is_node_pumping_operational(oid):
                                origin_blocking_constraints[oid].add("loading_bay_power")
                            origin_blocking_constraints[oid].add("corridor_island")
                        continue

                    repo_nodes, repo_edges, repo_t = repo
                    deliv_nodes, deliv_edges, deliv_t = deliv
                    load_h = load_turnaround_h + qty / max(1.0, origin.bay_throughput_kl_per_h)
                    unload_h = unload_turnaround_h + qty / UNLOAD_THROUGHPUT_KL_PER_H
                    est_trip_h = repo_t + load_h + deliv_t + unload_h

                    cross_island_penalty = (
                        (100.0 if tanker.island != cust.island else 0.0)
                        + (100.0 if origin.island != cust.island else 0.0)
                    )

                    feasible, checks = validate_dispatch_feasibility(
                        state=state,
                        network=network,
                        tanker=tanker,
                        origin_id=oid,
                        dest_id=cust.node_id,
                        qty_kl=qty,
                        reposition_edges=repo_edges,
                        delivery_edges=deliv_edges,
                        estimated_trip_h=est_trip_h,
                        driver_max_shift_h=driver_max_shift_h,
                    )
                    if not feasible:
                        if same_island_origin:
                            for cname, passed in checks.items():
                                if not passed:
                                    origin_blocking_constraints[oid].add(cname)
                        if (
                            checks["tanker_capacity"]
                            and checks["loading_bay_power"]
                            and checks["corridor_island"]
                            and not checks["driver_shift"]
                            and tanker.duty_h > 0.0
                            and est_trip_h <= driver_max_shift_h + 1e-9
                        ):
                            cand_sb = (cross_island_penalty + est_trip_h, tanker.tanker_id)
                            if best_shift_blocked is None or cand_sb < best_shift_blocked:
                                best_shift_blocked = cand_sb
                        continue

                    if same_island_origin:
                        origin_succeeded[oid] = True

                    # Prefer same-island origin & tanker, then shortest trip duration.
                    score = (
                        cross_island_penalty + est_trip_h,
                        -qty,
                        tanker.tanker_id,
                    )
                    if best_choice is None or (score[0], score[1], tanker.tanker_id, oid) < (
                        best_choice[0],
                        best_choice[1],
                        best_choice[2].tanker_id,
                        best_choice[3],
                    ):
                        best_choice = (
                            score[0],
                            score[1],
                            tanker,
                            oid,
                            qty,
                            repo_nodes,
                            repo_edges,
                            deliv_nodes,
                            deliv_edges,
                            est_trip_h,
                        )

            if best_choice is not None:
                _, _, tanker, oid, qty, r_nodes, r_edges, d_nodes, d_edges, est_h = best_choice
                origin = state.supply_nodes[oid]
                tel_delay = max(
                    state.zones[origin.zone_id].telecom_dispatch_delay_h
                    if origin.zone_id in state.zones
                    else 0.0,
                    state.zones[cust.zone_id].telecom_dispatch_delay_h
                    if cust.zone_id in state.zones
                    else 0.0,
                )
                self._order_seq += 1
                orders.append(
                    DispatchOrder(
                        order_id=f"ORD_{self._order_seq:05d}",
                        tanker_id=tanker.tanker_id,
                        origin_node=oid,
                        destination_node=cust.node_id,
                        qty_kl=qty,
                        reposition_path=r_nodes,
                        reposition_edges=r_edges,
                        delivery_path=d_nodes,
                        delivery_edges=d_edges,
                        estimated_trip_h=est_h,
                        priority_tier=cust.priority_tier,
                        is_depot_replenishment=False,
                        created_at_h=state.current_time_h,
                        telecom_delay_h=tel_delay,
                    )
                )
                used_tankers.add(tanker.tanker_id)
                reserved_supply_kl[oid] += qty
                if ofs_tracker is not None:
                    ofs_tracker.record_attempt(True)
                    # If served from a fallback origin slower than a nominally closer same-island
                    # origin (delayed customer), attribute every constraint blocking those closer origins.
                    chosen_nom_t = network.nominal_travel_time(oid, cust.node_id)
                    if chosen_nom_t is not None:
                        for cand_oid, succeeded in origin_succeeded.items():
                            if succeeded or cand_oid == oid:
                                continue
                            cand_nom_t = network.nominal_travel_time(cand_oid, cust.node_id)
                            if cand_nom_t is not None and cand_nom_t < chosen_nom_t - 1e-6:
                                ofs_tracker.record_blocked_origin(
                                    cust.node_id, origin_blocking_constraints.get(cand_oid, set())
                                )
            else:
                if hours_to_empty <= urgent_autonomy_h and ofs_tracker is not None and origin_succeeded:
                    ofs_tracker.record_attempt(False)
                    for cand_oid, succeeded in origin_succeeded.items():
                        if not succeeded:
                            ofs_tracker.record_blocked_origin(
                                cust.node_id, origin_blocking_constraints.get(cand_oid, set())
                            )
                if best_shift_blocked is not None and cust.node_id not in already_resting_for:
                    sb_tid = best_shift_blocked[1]
                    if sb_tid not in used_tankers:
                        used_tankers.add(sb_tid)
                        already_resting_for.add(cust.node_id)
                        self.last_shift_blocked_tankers[sb_tid] = cust.node_id

        # 2. Replenish depleted regional depots using remaining idle tankers.
        remaining_tankers = [t for t in idle_tankers if t.tanker_id not in used_tankers]
        if remaining_tankers:
            low_depots = sorted(
                [
                    d
                    for d in state.supply_nodes.values()
                    if d.tier == "regional_depot"
                    and (d.stock_kl + state.pending_inbound_kl.get(d.node_id, 0.0))
                    < 0.35 * d.storage_capacity_kl
                ],
                key=lambda d: (d.stock_kl / max(1.0, d.storage_capacity_kl), d.node_id),
            )
            sources = sorted(
                [
                    s
                    for s in state.supply_nodes.values()
                    if s.tier in ("import_terminal", "bulk_storage")
                ],
                key=lambda s: s.node_id,
            )
            for depot in low_depots:
                eff_ullage = max(
                    0.0,
                    depot.storage_capacity_kl
                    - (depot.stock_kl + state.pending_inbound_kl.get(depot.node_id, 0.0)),
                )
                if eff_ullage < 15.0:
                    continue
                best_dep_choice = None
                for tanker in remaining_tankers:
                    if tanker.tanker_id in used_tankers:
                        continue
                    for src in sources:
                        avail = src.stock_kl - reserved_supply_kl[src.node_id]
                        if avail < 0.4 * src.storage_capacity_kl:
                            continue
                        qty = min(tanker.capacity_kl, eff_ullage, avail - 0.3 * src.storage_capacity_kl)
                        if qty < 15.0:
                            continue
                        repo = _get_path(tanker.current_node, src.node_id, tanker.speed_kmh)
                        deliv = _get_path(src.node_id, depot.node_id, tanker.speed_kmh)
                        if repo is None or deliv is None:
                            continue
                        repo_nodes, repo_edges, repo_t = repo
                        deliv_nodes, deliv_edges, deliv_t = deliv
                        load_h = load_turnaround_h + qty / max(1.0, src.bay_throughput_kl_per_h)
                        unload_h = unload_turnaround_h + qty / UNLOAD_THROUGHPUT_KL_PER_H
                        est_h = repo_t + load_h + deliv_t + unload_h
                        feasible, _ = validate_dispatch_feasibility(
                            state,
                            network,
                            tanker,
                            src.node_id,
                            depot.node_id,
                            qty,
                            repo_edges,
                            deliv_edges,
                            est_h,
                            driver_max_shift_h,
                        )
                        if not feasible:
                            continue
                        penalty = 100.0 if src.island != depot.island else 0.0
                        cand = (penalty + est_h, tanker.tanker_id, src.node_id, qty, repo_nodes, repo_edges, deliv_nodes, deliv_edges, est_h)
                        if best_dep_choice is None or cand[0] < best_dep_choice[0]:
                            best_dep_choice = cand
                if best_dep_choice is not None:
                    _, tk_id, src_id, qty, r_n, r_e, d_n, d_e, est_h = best_dep_choice
                    src_node = state.supply_nodes[src_id]
                    tel_delay = max(
                        state.zones[src_node.zone_id].telecom_dispatch_delay_h
                        if src_node.zone_id in state.zones
                        else 0.0,
                        state.zones[depot.zone_id].telecom_dispatch_delay_h
                        if depot.zone_id in state.zones
                        else 0.0,
                    )
                    self._order_seq += 1
                    orders.append(
                        DispatchOrder(
                            order_id=f"ORD_{self._order_seq:05d}",
                            tanker_id=tk_id,
                            origin_node=src_id,
                            destination_node=depot.node_id,
                            qty_kl=qty,
                            reposition_path=r_n,
                            reposition_edges=r_e,
                            delivery_path=d_n,
                            delivery_edges=d_e,
                            estimated_trip_h=est_h,
                            priority_tier=3,
                            is_depot_replenishment=True,
                            created_at_h=state.current_time_h,
                            telecom_delay_h=tel_delay,
                        )
                    )
                    used_tankers.add(tk_id)
                    reserved_supply_kl[src_id] += qty

        return orders


class OptimizationDispatchPolicy(DispatchPolicy):
    """Rolling-horizon Mixed-Integer Linear Program (MILP) dispatch policy (HiGHS / PuLP+CBC).

    At each decision epoch ``t``, solves a single-stage rolling-horizon MILP over lookahead
    ``H = min(opt_lookahead_h, max(1.0, horizon_h - t))`` using the deterministic current
    network snapshot. Jointly assigns idle tankers to operational supply origins and needy
    destinations, minimising priority-weighted projected unmet demand plus preventive buffer
    shortfall, travel duration, and a small distance/ferry transport cost term.

    Supports both in-process SciPy HiGHS (``solver_backend="highs"``, default) and
    subprocess PuLP/CBC (``solver_backend="cbc"``). Falls back cleanly to
    :class:`GreedyPriorityDispatchPolicy` (recording every fallback) if the active solver
    raises, times out, or fails to return an optimal solution.
    """

    def __init__(
        self,
        *,
        solver_backend: str | None = None,
        solver_factory: Callable[[float], Any] | None = None,
    ) -> None:
        self._order_seq = 0
        self._solver_backend_override = solver_backend
        self._solver_factory = solver_factory
        self._greedy_fallback = GreedyPriorityDispatchPolicy()
        self._event_logger: Callable[..., None] | None = None
        self.last_shift_blocked_tankers: dict[str, str] = {}
        self.fallback_count: int = 0
        self.solve_count: int = 0
        self.fallback_log: list[dict[str, Any]] = []
        self.last_solver_used: str = ""

    def set_event_logger(self, logger_fn: Callable[..., None] | None) -> None:
        """Attach replication event logger to record solver fallback occurrences."""
        self._event_logger = logger_fn

    def _trigger_fallback(
        self,
        reason: str,
        status_label: str,
        state: SimState,
        network: SupplyNetwork,
        config: dict[str, Any],
        ofs_tracker: OFSTracker | None,
    ) -> list[DispatchOrder]:
        self.fallback_count += 1
        entry = {
            "time_h": float(state.current_time_h),
            "status": status_label,
            "reason": reason,
        }
        self.fallback_log.append(entry)
        LOGGER.warning(
            "OptimizationDispatchPolicy fallback at t=%.2fh (%s): %s",
            state.current_time_h,
            status_label,
            reason,
        )
        if self._event_logger is not None:
            self._event_logger(
                state.current_time_h,
                "policy_fallback",
                policy="optimization_milp",
                fallback_policy="priority_greedy",
                solver_status=status_label,
                reason=reason,
            )
        orders = self._greedy_fallback.select_dispatches(
            state, network, config, ofs_tracker=ofs_tracker
        )
        self.last_shift_blocked_tankers = dict(self._greedy_fallback.last_shift_blocked_tankers)
        return orders

    def _solve_epoch_highs(
        self,
        feasible_arcs: dict[tuple[str, str, str], dict[str, Any]],
        dest_specs: dict[str, dict[str, Any]],
        state: SimState,
        *,
        arcs_by_tanker: dict[str, list[tuple[str, str, str]]],
        arcs_by_origin: dict[str, list[tuple[str, str, str]]],
        arcs_by_origin_depot: dict[str, list[tuple[str, str, str]]],
        arcs_by_dest: dict[str, list[tuple[str, str, str]]],
        buffer_weight_frac: float,
        travel_time_weight: float,
        cost_weight: float,
        cross_island_penalty: float,
        solver_time_limit_s: float,
    ) -> tuple[bool, str, str, dict[tuple[str, str, str], tuple[float, float]]]:
        sorted_arcs = sorted(feasible_arcs)
        sorted_dests = sorted(arcs_by_dest)
        u_dests = [d for d in sorted_dests if not dest_specs[d]["is_depot"]]

        n_a = len(sorted_arcs)
        n_u = len(u_dests)
        n_b = len(sorted_dests)
        n_vars = 2 * n_a + n_u + n_b

        x_idx = {k: i for i, k in enumerate(sorted_arcs)}
        q_idx = {k: n_a + i for i, k in enumerate(sorted_arcs)}
        u_idx = {d: 2 * n_a + i for i, d in enumerate(u_dests)}
        b_idx = {d: 2 * n_a + n_u + i for i, d in enumerate(sorted_dests)}

        c = np.zeros(n_vars, dtype=float)
        integrality = np.zeros(n_vars, dtype=int)
        lb = np.zeros(n_vars, dtype=float)
        ub = np.zeros(n_vars, dtype=float)

        for key in sorted_arcs:
            arc = feasible_arcs[key]
            xi, qi = x_idx[key], q_idx[key]
            integrality[xi] = 1
            ub[xi] = 1.0
            c[xi] = (
                travel_time_weight * arc["est_trip_h"]
                + cost_weight * arc["transport_cost_nzd"]
                + cross_island_penalty * arc["cross_flags"]
            )
            ub[qi] = arc["q_max"]

        for d in u_dests:
            ui = u_idx[d]
            ub[ui] = dest_specs[d]["projected_deficit_kl"]
            c[ui] = dest_specs[d]["weight"]

        for d in sorted_dests:
            bi = b_idx[d]
            ub[bi] = dest_specs[d]["buffer_target_kl"]
            c[bi] = buffer_weight_frac * dest_specs[d]["weight"]

        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []
        row_lb: list[float] = []
        row_ub: list[float] = []

        def _add_row(entries: list[tuple[int, float]], rlb: float, rub: float) -> None:
            r = len(row_lb)
            for col, val in entries:
                rows.append(r)
                cols.append(col)
                vals.append(float(val))
            row_lb.append(float(rlb))
            row_ub.append(float(rub))

        # C1: Each idle tanker performs at most one dispatch per epoch.
        for tid in sorted(arcs_by_tanker):
            _add_row([(x_idx[k], 1.0) for k in arcs_by_tanker[tid]], -np.inf, 1.0)

        # C2: q_kij <= q_max * x_kij and q_kij >= q_min * x_kij.
        for key in sorted_arcs:
            arc = feasible_arcs[key]
            xi, qi = x_idx[key], q_idx[key]
            _add_row([(qi, 1.0), (xi, -arc["q_max"])], -np.inf, 0.0)
            _add_row([(qi, 1.0), (xi, -arc["q_min"])], 0.0, np.inf)

        # C3: Origin stock and depot-replenishment reserve guard.
        for oid in sorted(arcs_by_origin):
            avail = max(0.0, state.supply_nodes[oid].stock_kl)
            _add_row([(q_idx[k], 1.0) for k in arcs_by_origin[oid]], -np.inf, avail)
        for oid in sorted(arcs_by_origin_depot):
            snode = state.supply_nodes[oid]
            dep_avail = max(0.0, snode.stock_kl - 0.30 * snode.storage_capacity_kl)
            _add_row([(q_idx[k], 1.0) for k in arcs_by_origin_depot[oid]], -np.inf, dep_avail)

        # C4 & C5: Destination ullage cap and projected unmet/buffer balance.
        for did in sorted_dests:
            dspec = dest_specs[did]
            balance_target = dspec["projected_deficit_kl"] + dspec["buffer_target_kl"]
            q_terms = [(q_idx[k], 1.0) for k in arcs_by_dest[did]]
            _add_row(q_terms, -np.inf, balance_target)
            bal_terms = list(q_terms) + [(b_idx[did], 1.0)]
            if did in u_idx:
                bal_terms.append((u_idx[did], 1.0))
            _add_row(bal_terms, balance_target, np.inf)

        a_mat = csc_matrix((vals, (rows, cols)), shape=(len(row_lb), n_vars))
        res = scipy_milp(
            c=c,
            integrality=integrality,
            bounds=Bounds(lb, ub),
            constraints=LinearConstraint(a_mat, row_lb, row_ub),
            options={"time_limit": solver_time_limit_s, "presolve": True},
        )
        if not res.success or res.status != 0 or res.x is None:
            return False, f"HiGHS({res.status})", str(res.message), {}

        sol = {
            key: (float(res.x[x_idx[key]]), float(res.x[q_idx[key]]))
            for key in sorted_arcs
        }
        return True, "Optimal", "", sol

    def _solve_epoch_cbc(
        self,
        feasible_arcs: dict[tuple[str, str, str], dict[str, Any]],
        dest_specs: dict[str, dict[str, Any]],
        state: SimState,
        *,
        arcs_by_tanker: dict[str, list[tuple[str, str, str]]],
        arcs_by_origin: dict[str, list[tuple[str, str, str]]],
        arcs_by_origin_depot: dict[str, list[tuple[str, str, str]]],
        arcs_by_dest: dict[str, list[tuple[str, str, str]]],
        buffer_weight_frac: float,
        travel_time_weight: float,
        cost_weight: float,
        cross_island_penalty: float,
        solver_time_limit_s: float,
    ) -> tuple[bool, str, str, dict[tuple[str, str, str], tuple[float, float]]]:
        prob = pulp.LpProblem(f"nz_diesel_epoch_{round(state.current_time_h, 2)}", pulp.LpMinimize)

        x_vars: dict[tuple[str, str, str], pulp.LpVariable] = {}
        q_vars: dict[tuple[str, str, str], pulp.LpVariable] = {}
        for key, arc in sorted(feasible_arcs.items()):
            tid, oid, did = key
            safe = f"{tid}__{oid}__{did}"
            x_vars[key] = pulp.LpVariable(f"x_{safe}", lowBound=0, upBound=1, cat="Binary")
            q_vars[key] = pulp.LpVariable(f"q_{safe}", lowBound=0.0, upBound=arc["q_max"], cat="Continuous")

        u_vars: dict[str, pulp.LpVariable] = {}
        b_vars: dict[str, pulp.LpVariable] = {}
        for did in sorted(arcs_by_dest):
            dspec = dest_specs[did]
            if not dspec["is_depot"]:
                u_vars[did] = pulp.LpVariable(
                    f"u_{did}",
                    lowBound=0.0,
                    upBound=dspec["projected_deficit_kl"],
                    cat="Continuous",
                )
            b_vars[did] = pulp.LpVariable(
                f"b_{did}",
                lowBound=0.0,
                upBound=dspec["buffer_target_kl"],
                cat="Continuous",
            )

        obj_terms: list[Any] = []
        for did in sorted(arcs_by_dest):
            dspec = dest_specs[did]
            w = dspec["weight"]
            if did in u_vars:
                obj_terms.append(w * u_vars[did])
            obj_terms.append((buffer_weight_frac * w) * b_vars[did])

        for key, arc in sorted(feasible_arcs.items()):
            arc_penalty = (
                travel_time_weight * arc["est_trip_h"]
                + cost_weight * arc["transport_cost_nzd"]
                + cross_island_penalty * arc["cross_flags"]
            )
            obj_terms.append(arc_penalty * x_vars[key])

        prob += pulp.lpSum(obj_terms), "weighted_unmet_and_logistics_cost"

        for tid, keys in sorted(arcs_by_tanker.items()):
            prob += pulp.lpSum(x_vars[k] for k in keys) <= 1, f"tanker_assign_{tid}"

        for key, arc in sorted(feasible_arcs.items()):
            tid, oid, did = key
            prob += q_vars[key] <= arc["q_max"] * x_vars[key], f"q_cap_{tid}_{oid}_{did}"
            prob += q_vars[key] >= arc["q_min"] * x_vars[key], f"q_min_{tid}_{oid}_{did}"

        for oid, keys in sorted(arcs_by_origin.items()):
            avail = max(0.0, state.supply_nodes[oid].stock_kl)
            prob += pulp.lpSum(q_vars[k] for k in keys) <= avail, f"origin_stock_{oid}"
        for oid, keys in sorted(arcs_by_origin_depot.items()):
            snode = state.supply_nodes[oid]
            dep_avail = max(0.0, snode.stock_kl - 0.30 * snode.storage_capacity_kl)
            prob += pulp.lpSum(q_vars[k] for k in keys) <= dep_avail, f"origin_dep_res_{oid}"

        for did, keys in sorted(arcs_by_dest.items()):
            dspec = dest_specs[did]
            delivered_expr = pulp.lpSum(q_vars[k] for k in keys)
            balance_target = dspec["projected_deficit_kl"] + dspec["buffer_target_kl"]
            prob += delivered_expr <= balance_target, f"dest_ullage_{did}"
            unmet_var = u_vars[did] if did in u_vars else 0.0
            prob += unmet_var + b_vars[did] + delivered_expr >= balance_target, f"dest_balance_{did}"

        solver = (
            self._solver_factory(solver_time_limit_s)
            if self._solver_factory is not None
            else pulp.PULP_CBC_CMD(
                msg=False,
                timeLimit=solver_time_limit_s,
                threads=1,
                options=["randomSeed", "42", "randomCbcSeed", "42"],
            )
        )
        status_code = prob.solve(solver)
        status_label = pulp.LpStatus.get(status_code, f"Unknown({status_code})")
        if status_label != "Optimal":
            return False, status_label, f"CBC returned non-Optimal status '{status_label}'", {}

        sol = {
            key: (
                float(pulp.value(x_vars[key]) or 0.0),
                float(pulp.value(q_vars[key]) or 0.0),
            )
            for key in feasible_arcs
        }
        return True, "Optimal", "", sol

    def select_dispatches(
        self,
        state: SimState,
        network: SupplyNetwork,
        config: dict[str, Any],
        ofs_tracker: OFSTracker | None = None,
    ) -> list[DispatchOrder]:
        self.last_shift_blocked_tankers = {}
        assumptions = config.get("assumptions", {})
        sim_cfg = config.get("simulation", {})

        driver_max_shift_h = float(assumptions.get("driver_max_shift_h", DEFAULT_DRIVER_MAX_SHIFT_H))
        load_turnaround_h = float(assumptions.get("load_turnaround_h", DEFAULT_LOAD_TURNAROUND_H))
        unload_turnaround_h = float(assumptions.get("unload_turnaround_h", DEFAULT_UNLOAD_TURNAROUND_H))
        urgent_autonomy_h = float(
            assumptions.get("urgent_autonomy_threshold_h", DEFAULT_URGENT_AUTONOMY_THRESHOLD_H)
        )
        reorder_autonomy_h = float(
            assumptions.get("reorder_autonomy_threshold_h", DEFAULT_REORDER_AUTONOMY_THRESHOLD_H)
        )
        reorder_fill_frac = float(
            assumptions.get("reorder_fill_fraction", DEFAULT_REORDER_FILL_FRACTION)
        )

        lookahead_cfg_h = float(assumptions.get("opt_lookahead_h", 24.0))
        solver_time_limit_s = float(assumptions.get("opt_solver_time_limit_s", 2.0))
        buffer_weight_frac = float(assumptions.get("opt_buffer_weight_fraction", 0.05))
        travel_time_weight = float(assumptions.get("opt_travel_time_weight", 0.05))
        cost_weight = float(assumptions.get("opt_cost_weight", 1e-4))
        cross_island_penalty = float(assumptions.get("opt_cross_island_penalty", 2.0))
        urgency_rules_enabled = bool(assumptions.get("opt_urgency_rules", False))
        urgency_band_mult = float(assumptions.get("opt_urgency_band_multiplier", 20.0))
        match_greedy_rest = bool(assumptions.get("opt_match_greedy_rest", False))
        solver_backend = (
            self._solver_backend_override
            if self._solver_backend_override is not None
            else str(assumptions.get("opt_solver", "highs")).lower()
        )
        if self._solver_factory is not None:
            solver_backend = "cbc"

        horizon_h = float(sim_cfg.get("horizon_h", state.horizon_h))
        eff_horizon_h = min(lookahead_cfg_h, max(1.0, horizon_h - state.current_time_h))

        interventions = config.get("interventions", {})
        prio_cfg = interventions.get("demand_prioritisation", {})
        prio_enabled = bool(prio_cfg.get("enabled", True))
        raw_weights = prio_cfg.get("priority_weights", {1: 100.0, 2: 20.0, 3: 5.0})
        priority_weights = {int(k): float(v) for k, v in raw_weights.items()}

        idle_tankers = sorted(
            [
                t
                for t in state.tankers.values()
                if t.status == "idle" and state.current_time_h >= t.available_from_h - 1e-9
            ],
            key=lambda t: t.tanker_id,
        )
        if not idle_tankers:
            return []

        already_resting_for: set[str] = {
            t.resting_for_customer
            for t in state.tankers.values()
            if t.status == "resting" and t.resting_for_customer is not None
        }

        # Collect eligible needy customers (J_C) and low regional depots (J_D).
        dest_specs: dict[str, dict[str, Any]] = {}
        for cid in sorted(state.customers):
            cust = state.customers[cid]
            pending = state.pending_inbound_kl.get(cid, 0.0)
            eff_stock = cust.stock_kl + pending
            eff_ullage = max(0.0, cust.storage_capacity_kl - eff_stock)
            if eff_ullage < 5.0:
                continue
            rate = max(1e-6, cust.effective_demand_rate(state.zones.get(cust.zone_id)))
            hours_to_empty = eff_stock / rate
            fill_frac = eff_stock / max(1e-6, cust.storage_capacity_kl)
            if hours_to_empty <= reorder_autonomy_h or fill_frac <= reorder_fill_frac:
                raw_w = priority_weights.get(cust.priority_tier, 1.0) if prio_enabled else 20.0
                if urgency_rules_enabled:
                    urgency_boost = urgency_band_mult if hours_to_empty <= urgent_autonomy_h else 1.0
                    urgency_grad = 1.0 + 0.1 / (1.0 + max(0.0, hours_to_empty))
                    weight = raw_w * urgency_boost * urgency_grad
                else:
                    urgency_boost = 1.25 if hours_to_empty <= urgent_autonomy_h else 1.0
                    weight = raw_w * urgency_boost
                proj_deficit = min(eff_ullage, max(0.0, rate * eff_horizon_h - eff_stock))
                dest_specs[cid] = {
                    "dest_id": cid,
                    "is_depot": False,
                    "island": cust.island,
                    "zone_id": cust.zone_id,
                    "priority_tier": cust.priority_tier,
                    "ullage_kl": eff_ullage,
                    "projected_deficit_kl": proj_deficit,
                    "buffer_target_kl": max(0.0, eff_ullage - proj_deficit),
                    "min_delivery_kl": min(5.0, eff_ullage),
                    "weight": weight,
                    "hours_to_empty": hours_to_empty,
                }

        depot_weight_base = 0.02 * min(priority_weights.values() or [5.0])
        for did in sorted(state.supply_nodes):
            dnode = state.supply_nodes[did]
            if dnode.tier != "regional_depot":
                continue
            eff_stock = dnode.stock_kl + state.pending_inbound_kl.get(did, 0.0)
            if eff_stock >= 0.35 * dnode.storage_capacity_kl:
                continue
            eff_ullage = max(0.0, dnode.storage_capacity_kl - eff_stock)
            if eff_ullage < 15.0:
                continue
            dest_specs[did] = {
                "dest_id": did,
                "is_depot": True,
                "island": dnode.island,
                "zone_id": dnode.zone_id,
                "priority_tier": 3,
                "ullage_kl": eff_ullage,
                "projected_deficit_kl": 0.0,
                "buffer_target_kl": eff_ullage,
                "min_delivery_kl": 15.0,
                "weight": depot_weight_base,
                "hours_to_empty": float("inf"),
            }

        if not dest_specs:
            return []

        path_cache: dict[tuple[str, str, float], tuple[list[str], list[str], float] | None] = {}

        def _get_path(u: str, v: str, speed: float):
            key = (u, v, speed)
            if key not in path_cache:
                path_cache[key] = network.shortest_path(
                    u, v, vehicle_speed_kmh=speed, allowed_modes=("road", "ferry")
                )
            return path_cache[key]

        def _path_distance_and_ferries(edge_ids: list[str]) -> tuple[float, int]:
            dist_km = 0.0
            ferries = 0
            for eid in edge_ids:
                e = network.edges[eid]
                dist_km += e.length_km
                if e.edge_type == "ferry":
                    ferries += 1
            return dist_km, ferries

        feasible_arcs: dict[tuple[str, str, str], dict[str, Any]] = {}
        origin_succeeded: dict[str, dict[str, bool]] = {}
        origin_blocking: dict[str, dict[str, set[str]]] = {}
        shift_blocked_cands: dict[str, tuple[float, str]] = {}
        shift_blocked_lists: dict[str, list[tuple[float, str]]] = {}

        for did in sorted(dest_specs):
            dspec = dest_specs[did]
            is_depot = dspec["is_depot"]
            if not is_depot:
                origin_succeeded[did] = {}
                origin_blocking[did] = {}

            for tanker in idle_tankers:
                for oid in sorted(state.supply_nodes):
                    if oid == did:
                        continue
                    origin = state.supply_nodes[oid]
                    if is_depot:
                        if origin.tier not in ("import_terminal", "bulk_storage"):
                            continue
                        avail_for_dest = max(0.0, origin.stock_kl - 0.30 * origin.storage_capacity_kl)
                        if origin.stock_kl < 0.40 * origin.storage_capacity_kl:
                            continue
                    else:
                        avail_for_dest = origin.stock_kl
                        if avail_for_dest < 5.0:
                            continue

                    q_max = min(tanker.capacity_kl, dspec["ullage_kl"], avail_for_dest)
                    q_min = dspec["min_delivery_kl"]
                    if q_max < q_min - 1e-9 or q_max < 1.0:
                        continue

                    same_island_origin = (not is_depot) and (origin.island == dspec["island"])
                    if same_island_origin:
                        origin_succeeded[did].setdefault(oid, False)
                        origin_blocking[did].setdefault(oid, set())

                    repo = _get_path(tanker.current_node, oid, tanker.speed_kmh)
                    deliv = _get_path(oid, did, tanker.speed_kmh)
                    if repo is None or deliv is None:
                        if same_island_origin:
                            if not state.is_node_pumping_operational(oid):
                                origin_blocking[did][oid].add("loading_bay_power")
                            origin_blocking[did][oid].add("corridor_island")
                        continue

                    repo_nodes, repo_edges, repo_t = repo
                    deliv_nodes, deliv_edges, deliv_t = deliv
                    load_h = load_turnaround_h + q_max / max(1.0, origin.bay_throughput_kl_per_h)
                    unload_h = unload_turnaround_h + q_max / UNLOAD_THROUGHPUT_KL_PER_H
                    est_trip_h = repo_t + load_h + deliv_t + unload_h

                    cross_flags = int(tanker.island != dspec["island"]) + int(
                        origin.island != dspec["island"]
                    )
                    feasible, checks = validate_dispatch_feasibility(
                        state=state,
                        network=network,
                        tanker=tanker,
                        origin_id=oid,
                        dest_id=did,
                        qty_kl=q_max,
                        reposition_edges=repo_edges,
                        delivery_edges=deliv_edges,
                        estimated_trip_h=est_trip_h,
                        driver_max_shift_h=driver_max_shift_h,
                    )
                    if not feasible:
                        if same_island_origin:
                            for cname, passed in checks.items():
                                if not passed:
                                    origin_blocking[did][oid].add(cname)
                        if (
                            not is_depot
                            and checks["tanker_capacity"]
                            and checks["loading_bay_power"]
                            and checks["corridor_island"]
                            and not checks["driver_shift"]
                            and tanker.duty_h > 0.0
                            and est_trip_h <= driver_max_shift_h + 1e-9
                        ):
                            sb_score = (100.0 * cross_flags + est_trip_h, tanker.tanker_id)
                            shift_blocked_lists.setdefault(did, []).append(sb_score)
                            if did not in shift_blocked_cands or sb_score < shift_blocked_cands[did]:
                                shift_blocked_cands[did] = sb_score
                        continue

                    if same_island_origin:
                        origin_succeeded[did][oid] = True

                    d_repo, f_repo = _path_distance_and_ferries(repo_edges)
                    d_deliv, f_deliv = _path_distance_and_ferries(deliv_edges)
                    transport_cost_nzd = 3.5 * (d_repo + d_deliv) + 450.0 * (f_repo + f_deliv)

                    feasible_arcs[(tanker.tanker_id, oid, did)] = {
                        "tanker": tanker,
                        "origin_id": oid,
                        "dest_id": did,
                        "q_min": q_min,
                        "q_max": q_max,
                        "repo_nodes": repo_nodes,
                        "repo_edges": repo_edges,
                        "deliv_nodes": deliv_nodes,
                        "deliv_edges": deliv_edges,
                        "repo_t": repo_t,
                        "deliv_t": deliv_t,
                        "est_trip_h": est_trip_h,
                        "transport_cost_nzd": transport_cost_nzd,
                        "cross_flags": cross_flags,
                    }

        if not feasible_arcs:
            # Record OFS unserved urgent attempts and queue proactive driver rest identically to greedy.
            for did, dspec in dest_specs.items():
                if not dspec["is_depot"] and dspec["hours_to_empty"] <= urgent_autonomy_h:
                    if ofs_tracker is not None and origin_succeeded.get(did):
                        ofs_tracker.record_attempt(False)
                        for oid, ok in origin_succeeded[did].items():
                            if not ok:
                                ofs_tracker.record_blocked_origin(did, origin_blocking[did].get(oid, set()))
                if did in shift_blocked_cands and did not in already_resting_for:
                    sb_tid = shift_blocked_cands[did][1]
                    if sb_tid not in self.last_shift_blocked_tankers:
                        already_resting_for.add(did)
                        self.last_shift_blocked_tankers[sb_tid] = did
            return []

        # Build and solve single rolling-horizon MILP via HiGHS (in-process) or PuLP+CBC.
        arcs_by_tanker: dict[str, list[tuple[str, str, str]]] = {}
        arcs_by_origin: dict[str, list[tuple[str, str, str]]] = {}
        arcs_by_origin_depot: dict[str, list[tuple[str, str, str]]] = {}
        arcs_by_dest: dict[str, list[tuple[str, str, str]]] = {}

        for key in sorted(feasible_arcs):
            tid, oid, did = key
            arcs_by_tanker.setdefault(tid, []).append(key)
            arcs_by_origin.setdefault(oid, []).append(key)
            arcs_by_dest.setdefault(did, []).append(key)
            if dest_specs[did]["is_depot"]:
                arcs_by_origin_depot.setdefault(oid, []).append(key)

        self.solve_count += 1
        self.last_solver_used = solver_backend
        try:
            if solver_backend == "cbc":
                ok, status_label, reason, sol = self._solve_epoch_cbc(
                    feasible_arcs,
                    dest_specs,
                    state,
                    arcs_by_tanker=arcs_by_tanker,
                    arcs_by_origin=arcs_by_origin,
                    arcs_by_origin_depot=arcs_by_origin_depot,
                    arcs_by_dest=arcs_by_dest,
                    buffer_weight_frac=buffer_weight_frac,
                    travel_time_weight=travel_time_weight,
                    cost_weight=cost_weight,
                    cross_island_penalty=cross_island_penalty,
                    solver_time_limit_s=solver_time_limit_s,
                )
            elif solver_backend == "highs":
                ok, status_label, reason, sol = self._solve_epoch_highs(
                    feasible_arcs,
                    dest_specs,
                    state,
                    arcs_by_tanker=arcs_by_tanker,
                    arcs_by_origin=arcs_by_origin,
                    arcs_by_origin_depot=arcs_by_origin_depot,
                    arcs_by_dest=arcs_by_dest,
                    buffer_weight_frac=buffer_weight_frac,
                    travel_time_weight=travel_time_weight,
                    cost_weight=cost_weight,
                    cross_island_penalty=cross_island_penalty,
                    solver_time_limit_s=solver_time_limit_s,
                )
            else:
                raise ValueError(f"Unsupported opt_solver backend: '{solver_backend}'")
        except Exception as exc:
            return self._trigger_fallback(
                reason=f"Solver raised {type(exc).__name__}: {exc}",
                status_label="Exception",
                state=state,
                network=network,
                config=config,
                ofs_tracker=ofs_tracker,
            )

        if not ok:
            return self._trigger_fallback(
                reason=reason or f"{solver_backend} returned non-Optimal status '{status_label}'",
                status_label=status_label,
                state=state,
                network=network,
                config=config,
                ofs_tracker=ofs_tracker,
            )

        # Extract deterministic chosen dispatches and enforce final runtime feasibility checks.
        orders: list[DispatchOrder] = []
        chosen_dests: dict[str, str] = {}
        used_tankers: set[str] = set()
        for key in sorted(feasible_arcs):
            x_val, q_val = sol.get(key, (0.0, 0.0))
            if x_val < 0.5 or q_val < feasible_arcs[key]["q_min"] - 1e-4:
                continue

            tid, oid, did = key
            arc = feasible_arcs[key]
            tanker: Tanker = arc["tanker"]
            origin = state.supply_nodes[oid]
            dspec = dest_specs[did]
            qty = min(float(q_val), arc["q_max"])
            load_h = load_turnaround_h + qty / max(1.0, origin.bay_throughput_kl_per_h)
            unload_h = unload_turnaround_h + qty / UNLOAD_THROUGHPUT_KL_PER_H
            est_trip_h = arc["repo_t"] + load_h + arc["deliv_t"] + unload_h

            feasible, _ = validate_dispatch_feasibility(
                state=state,
                network=network,
                tanker=tanker,
                origin_id=oid,
                dest_id=did,
                qty_kl=qty,
                reposition_edges=arc["repo_edges"],
                delivery_edges=arc["deliv_edges"],
                estimated_trip_h=est_trip_h,
                driver_max_shift_h=driver_max_shift_h,
            )
            if not feasible:
                continue

            dest_zone_id = dspec["zone_id"]
            tel_delay = max(
                state.zones[origin.zone_id].telecom_dispatch_delay_h
                if origin.zone_id in state.zones
                else 0.0,
                state.zones[dest_zone_id].telecom_dispatch_delay_h
                if dest_zone_id in state.zones
                else 0.0,
            )
            self._order_seq += 1
            orders.append(
                DispatchOrder(
                    order_id=f"ORD_{self._order_seq:05d}",
                    tanker_id=tid,
                    origin_node=oid,
                    destination_node=did,
                    qty_kl=qty,
                    reposition_path=arc["repo_nodes"],
                    reposition_edges=arc["repo_edges"],
                    delivery_path=arc["deliv_nodes"],
                    delivery_edges=arc["deliv_edges"],
                    estimated_trip_h=est_trip_h,
                    priority_tier=int(dspec["priority_tier"]),
                    is_depot_replenishment=bool(dspec["is_depot"]),
                    created_at_h=state.current_time_h,
                    telecom_delay_h=tel_delay,
                )
            )
            used_tankers.add(tid)
            if not dspec["is_depot"]:
                chosen_dests[did] = oid

        # Update OFSTracker and proactive rest consistently across served & unserved destinations.
        dest_iter = (
            sorted(
                dest_specs.items(),
                key=lambda kv: (
                    0 if kv[1]["hours_to_empty"] <= urgent_autonomy_h else 1,
                    (kv[1]["priority_tier"] if prio_enabled else 0),
                    round(kv[1]["hours_to_empty"], 6),
                    (-priority_weights.get(kv[1]["priority_tier"], 1.0) if prio_enabled else 0.0),
                    kv[0],
                ),
            )
            if match_greedy_rest
            else sorted(dest_specs.items())
        )
        for did, dspec in dest_iter:
            if dspec["is_depot"]:
                continue
            if did in chosen_dests:
                oid = chosen_dests[did]
                if ofs_tracker is not None:
                    ofs_tracker.record_attempt(True)
                    chosen_nom_t = network.nominal_travel_time(oid, did)
                    if chosen_nom_t is not None:
                        for cand_oid, ok in origin_succeeded.get(did, {}).items():
                            if ok or cand_oid == oid:
                                continue
                            cand_nom_t = network.nominal_travel_time(cand_oid, did)
                            if cand_nom_t is not None and cand_nom_t < chosen_nom_t - 1e-6:
                                ofs_tracker.record_blocked_origin(
                                    did, origin_blocking[did].get(cand_oid, set())
                                )
            else:
                if dspec["hours_to_empty"] <= urgent_autonomy_h and ofs_tracker is not None:
                    if origin_succeeded.get(did):
                        ofs_tracker.record_attempt(False)
                        for cand_oid, ok in origin_succeeded[did].items():
                            if not ok:
                                ofs_tracker.record_blocked_origin(
                                    did, origin_blocking[did].get(cand_oid, set())
                                )
                if match_greedy_rest:
                    if did in shift_blocked_lists and did not in already_resting_for:
                        for _, sb_tid in sorted(shift_blocked_lists[did]):
                            if sb_tid not in used_tankers and sb_tid not in self.last_shift_blocked_tankers:
                                already_resting_for.add(did)
                                self.last_shift_blocked_tankers[sb_tid] = did
                                break
                elif did in shift_blocked_cands and did not in already_resting_for:
                    sb_tid = shift_blocked_cands[did][1]
                    if sb_tid not in used_tankers and sb_tid not in self.last_shift_blocked_tankers:
                        already_resting_for.add(did)
                        self.last_shift_blocked_tankers[sb_tid] = did

        return orders
