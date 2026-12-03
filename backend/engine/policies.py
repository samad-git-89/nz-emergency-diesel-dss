"""Pluggable dispatch policy interface, OFS feasibility checks, and MILP stub."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from backend.engine.entities import (
    UNLOAD_THROUGHPUT_KL_PER_H,
    DispatchOrder,
    SimState,
    Tanker,
)
from backend.engine.network import SupplyNetwork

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
    """Rolling-horizon Mixed-Integer Linear Program (MILP) dispatch policy stub.

    Planned implementation using OR-Tools (``ortools.linear_solver`` / CP-SAT)
    or PuLP over a rolling lookahead window ``[t, t + W]``:

    Decision variables:
    - Binary assignment variables ``x[k, i, j, tau]`` in ``{0, 1}`` indicating
      whether tanker ``k`` executes a dispatch from supply node ``i`` to
      destination ``j`` in decision slot ``tau``.
    - Continuous load variables ``q[k, i, j, tau] >= 0`` (kL) bounded by tanker
      capacity ``C_k``, origin available stock, and destination ullage.
    - Continuous customer inventory ``S_c[tau]`` and unmet demand ``u_c[tau]`` (kL).

    Constraints:
    - Flow and tank inventory conservation at supply nodes and customers.
    - Loading bay capacity limits at each supply node and active power checks.
    - Driver cumulative duty hours ``<= driver_max_shift_h`` with mandatory
      ``driver_mandatory_rest_h`` rest blocks.
    - Active unblocked corridor and Cook Strait ferry capacity/schedule constraints
      (strictly forbidding non-ferry inter-island crossings).

    Objective:
    - Minimise priority-weighted cumulative unmet demand plus secondary penalties
      for travel time and total dispatch cost.
    """

    def select_dispatches(
        self,
        state: SimState,
        network: SupplyNetwork,
        config: dict[str, Any],
        ofs_tracker: OFSTracker | None = None,
    ) -> list[DispatchOrder]:
        raise NotImplementedError(
            "OptimizationDispatchPolicy is a Phase 2a stub; install OR-Tools or PuLP "
            "and implement the rolling-horizon MILP solver to enable it."
        )
