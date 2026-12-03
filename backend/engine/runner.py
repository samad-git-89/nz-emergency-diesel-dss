"""Seeded Monte Carlo discrete-event SimPy simulation runner."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable
import math

import numpy as np
import simpy
import yaml

from backend.engine.disruptions import DisruptionManager
from backend.engine.entities import (
    UNLOAD_THROUGHPUT_KL_PER_H,
    CoastalCargo,
    DispatchOrder,
    SimState,
    Tanker,
    load_geojson_entities,
)
from backend.engine.kpis import (
    aggregate_simulation_kpis,
    aggregate_timeseries,
    compute_replication_kpis,
)
from backend.engine.network import SupplyNetwork
from backend.engine.policies import (
    DispatchPolicy,
    GreedyPriorityDispatchPolicy,
    OFSTracker,
)

DEFAULT_DATA_DIR: Path = Path(__file__).resolve().parents[2] / "data"

# ILLUSTRATIVE default driver shift/rest parameters (overridable via scenario assumptions config).
DEFAULT_DRIVER_MAX_SHIFT_H: float = 11.0
DEFAULT_DRIVER_MANDATORY_REST_H: float = 10.0
DEFAULT_PROACTIVE_REST_DUTY_FRACTION: float = 0.55
DEFAULT_LOAD_TURNAROUND_H: float = 0.75
DEFAULT_UNLOAD_TURNAROUND_H: float = 0.75


def load_scenario(yaml_path: Path | str) -> dict[str, Any]:
    """Load a YAML scenario configuration file."""
    with Path(yaml_path).open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Scenario YAML at {yaml_path} did not parse to a mapping")
    return data


@dataclass
class SimulationResult:
    """Complete output of a multi-replication Monte Carlo simulation."""

    scenario_config: dict[str, Any]
    kpis: dict[str, Any]
    timeline: dict[str, Any]
    events: list[dict[str, Any]]
    snapshots: dict[float, dict[str, Any]]
    replication_summaries: list[dict[str, Any]]
    edge_noise_by_replication: list[dict[str, float]] = field(default_factory=list)

    def get_state_at(self, t: float) -> dict[str, Any]:
        """Return replication 0 snapshot at time t (exact or nearest preceding step)."""
        t_val = float(t)
        if t_val in self.snapshots:
            return self.snapshots[t_val]
        keys = sorted(self.snapshots.keys())
        if not keys:
            raise KeyError("No snapshots recorded in simulation result")
        eligible = [k for k in keys if k <= t_val + 1e-9]
        chosen = eligible[-1] if eligible else keys[0]
        return self.snapshots[chosen]

    def to_dict(self) -> dict[str, Any]:
        """Serialize simulation outputs into a JSON-friendly dictionary."""
        return {
            "scenario_name": self.scenario_config.get("name", ""),
            "kpis": self.kpis,
            "timeline": self.timeline,
            "events": self.events,
            "snapshots": {str(k): v for k, v in self.snapshots.items()},
            "replication_summaries": self.replication_summaries,
        }


def _build_tankers(config: dict[str, Any]) -> dict[str, Tanker]:
    tankers: dict[str, Tanker] = {}
    for tk in config.get("fleet", {}).get("tankers", []):
        tid = str(tk["tanker_id"])
        home = str(tk["home_node"])
        tankers[tid] = Tanker(
            tanker_id=tid,
            home_node=home,
            current_node=home,
            island=str(tk["island"]),
            capacity_kl=float(tk["capacity_kl"]),
            speed_kmh=float(tk["speed_kmh"]),
            available_from_h=float(tk.get("available_from_h", 0.0)),
        )

    interventions = config.get("interventions", {})
    ec_cfg = interventions.get("extra_commercial_tankers", {})
    if ec_cfg.get("enabled", False):
        cap = float(ec_cfg.get("capacity_kl", 38.0))
        spd = float(ec_cfg.get("speed_kmh", 70.0))
        arr_h = float(ec_cfg.get("arrival_h", 6.0))
        ni_homes = list(ec_cfg.get("home_nodes_north", []))
        si_homes = list(ec_cfg.get("home_nodes_south", []))
        default_ni = str(ec_cfg.get("home_node_north", "TERM_TRG"))
        default_si = str(ec_cfg.get("home_node_south", "DEP_CHC"))
        for i in range(int(ec_cfg.get("count_north", 0))):
            tid = f"TK_EXTRA_NI_{i + 1:02d}"
            home = str(ni_homes[i % len(ni_homes)]) if ni_homes else default_ni
            tankers[tid] = Tanker(
                tanker_id=tid,
                home_node=home,
                current_node=home,
                island="north",
                capacity_kl=cap,
                speed_kmh=spd,
                available_from_h=arr_h,
                is_extra_commercial=True,
            )
        for i in range(int(ec_cfg.get("count_south", 0))):
            tid = f"TK_EXTRA_SI_{i + 1:02d}"
            home = str(si_homes[i % len(si_homes)]) if si_homes else default_si
            tankers[tid] = Tanker(
                tanker_id=tid,
                home_node=home,
                current_node=home,
                island="south",
                capacity_kl=cap,
                speed_kmh=spd,
                available_from_h=arr_h,
                is_extra_commercial=True,
            )

    nzdf_cfg = interventions.get("nzdf_assets", {})
    if nzdf_cfg.get("enabled", False):
        cap = float(nzdf_cfg.get("capacity_kl", 25.0))
        spd = float(nzdf_cfg.get("speed_kmh", 65.0))
        arr_h = float(nzdf_cfg.get("arrival_h", 18.0))
        ni_homes = list(nzdf_cfg.get("home_nodes_north", []))
        si_homes = list(nzdf_cfg.get("home_nodes_south", []))
        default_ni = str(nzdf_cfg.get("home_node_north", "TERM_WLG"))
        default_si = str(nzdf_cfg.get("home_node_south", "DEP_CHC"))
        for i in range(int(nzdf_cfg.get("count_north", 0))):
            tid = f"TK_NZDF_NI_{i + 1:02d}"
            home = str(ni_homes[i % len(ni_homes)]) if ni_homes else default_ni
            tankers[tid] = Tanker(
                tanker_id=tid,
                home_node=home,
                current_node=home,
                island="north",
                capacity_kl=cap,
                speed_kmh=spd,
                available_from_h=arr_h,
                is_nzdf=True,
            )
        for i in range(int(nzdf_cfg.get("count_south", 0))):
            tid = f"TK_NZDF_SI_{i + 1:02d}"
            home = str(si_homes[i % len(si_homes)]) if si_homes else default_si
            tankers[tid] = Tanker(
                tanker_id=tid,
                home_node=home,
                current_node=home,
                island="south",
                capacity_kl=cap,
                speed_kmh=spd,
                available_from_h=arr_h,
                is_nzdf=True,
            )

    return tankers


def _capture_snapshot(
    state: SimState,
    network: SupplyNetwork,
    horizon_h: float,
    active_hazards: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    mb = state.mass_balance_components()
    total_avail_h = sum(max(0.0, horizon_h - t.available_from_h) for t in state.tankers.values())
    total_active_h = sum(t.active_h for t in state.tankers.values())

    def _node_coords(node_id: str) -> list[float]:
        meta = network.nodes.get(node_id, {})
        return [float(meta.get("lon", 0.0)), float(meta.get("lat", 0.0))]

    def _tanker_transit_progress(t: Tanker) -> float | None:
        if (
            t.transit_from is not None
            and t.transit_to is not None
            and t.transit_end_h > t.transit_start_h + 1e-9
        ):
            frac = (state.current_time_h - t.transit_start_h) / (
                t.transit_end_h - t.transit_start_h
            )
            return round(max(0.0, min(1.0, float(frac))), 6)
        return None

    def _tanker_position(t: Tanker) -> list[float]:
        frac = _tanker_transit_progress(t)
        if frac is not None and t.transit_from is not None and t.transit_to is not None:
            p0 = _node_coords(t.transit_from)
            p1 = _node_coords(t.transit_to)
            return [
                round(p0[0] + frac * (p1[0] - p0[0]), 6),
                round(p0[1] + frac * (p1[1] - p0[1]), 6),
            ]
        return _node_coords(t.current_node)

    return {
        "time_h": float(state.current_time_h),
        "mass_balance": mb,
        "active_hazards": list(active_hazards or []),
        "zones": {
            zid: {
                "electricity_available": z.electricity_available,
                "telecom_available": z.telecom_available,
                "telecom_dispatch_delay_h": z.telecom_dispatch_delay_h,
            }
            for zid, z in sorted(state.zones.items())
        },
        "supply_nodes": {
            nid: {
                "coords": _node_coords(nid),
                "stock_kl": float(n.stock_kl),
                "storage_capacity_kl": float(n.storage_capacity_kl),
                "port_outage": bool(n.port_outage),
                "pumping_operational": state.is_node_pumping_operational(nid),
                "bay_queue_len": len(n.bay_resource.queue) if n.bay_resource is not None else 0,
                "bay_users": n.bay_resource.count if n.bay_resource is not None else 0,
            }
            for nid, n in sorted(state.supply_nodes.items())
        },
        "customers": {
            cid: {
                "coords": _node_coords(cid),
                "stock_kl": float(c.stock_kl),
                "storage_capacity_kl": float(c.storage_capacity_kl),
                "demanded_kl": float(c.demanded_kl),
                "consumed_kl": float(c.consumed_kl),
                "unmet_demand_kl": float(c.unmet_demand_kl),
                "stockout_hours": float(c.stockout_hours),
                "in_stockout": bool(
                    c.stock_kl <= 1e-6
                    and c.effective_demand_rate(state.zones.get(c.zone_id)) > 0.0
                ),
            }
            for cid, c in sorted(state.customers.items())
        },
        "tankers": {
            tid: {
                "status": t.status,
                "current_node": t.current_node,
                "target_node": t.target_node,
                "position": _tanker_position(t),
                "transit_from": t.transit_from,
                "transit_to": t.transit_to,
                "transit_edge_id": t.transit_edge_id,
                "transit_progress": _tanker_transit_progress(t),
                "cargo_kl": float(t.cargo_kl),
                "duty_h": float(t.duty_h),
                "active_h": float(t.active_h),
                "rest_h": float(t.rest_h),
            }
            for tid, t in sorted(state.tankers.items())
        },
        "edges": {
            eid: {
                "source": e.source,
                "target": e.target,
                "edge_type": e.edge_type,
                "status": e.status,
                "delay_multiplier": float(e.delay_multiplier),
                "active": bool(e.active),
                "ferry_queue_len": len(e.ferry_resource.queue)
                if e.ferry_resource is not None
                else 0,
            }
            for eid, e in sorted(network.edges.items())
        },
        "fleet_utilization": float(min(1.0, total_active_h / total_avail_h))
        if total_avail_h > 1e-12
        else 0.0,
    }


def _select_policy(config: dict[str, Any], policy: DispatchPolicy | None) -> DispatchPolicy:
    if policy is not None:
        return policy
    policy_name = (
        config.get("interventions", {})
        .get("demand_prioritisation", {})
        .get("policy_name", "priority_greedy")
    )
    if policy_name == "priority_greedy":
        return GreedyPriorityDispatchPolicy()
    if policy_name in {"optimization_milp", "optimization_stub"}:
        from backend.engine.policies import OptimizationDispatchPolicy

        return OptimizationDispatchPolicy()
    raise ValueError(f"Unknown dispatch policy_name: '{policy_name}'")


def run_single_replication(
    config: dict[str, Any],
    replication_idx: int,
    data_dir: Path | str = DEFAULT_DATA_DIR,
    policy: DispatchPolicy | None = None,
    record_details: bool = False,
) -> dict[str, Any]:
    """Execute one seeded SimPy replication and return KPIs, timelines, and optional logs."""
    sim_cfg = config["simulation"]
    assumptions = config.get("assumptions", {})
    interventions = config.get("interventions", {})

    horizon_h = float(sim_cfg["horizon_h"])
    time_step_h = float(sim_cfg.get("time_step_h", 1.0))
    dispatch_interval_h = float(sim_cfg.get("dispatch_interval_h", 1.0))
    base_seed = int(sim_cfg.get("base_seed", 1001))

    driver_max_shift_h = float(assumptions.get("driver_max_shift_h", DEFAULT_DRIVER_MAX_SHIFT_H))
    driver_mandatory_rest_h = float(
        assumptions.get("driver_mandatory_rest_h", DEFAULT_DRIVER_MANDATORY_REST_H)
    )
    proactive_rest_duty_fraction = float(
        assumptions.get("proactive_rest_duty_fraction", DEFAULT_PROACTIVE_REST_DUTY_FRACTION)
    )
    load_turnaround_h = float(assumptions.get("load_turnaround_h", DEFAULT_LOAD_TURNAROUND_H))
    unload_turnaround_h = float(assumptions.get("unload_turnaround_h", DEFAULT_UNLOAD_TURNAROUND_H))
    include_retail = bool(assumptions.get("include_retail", False))

    # Isolated deterministic RNG streams per replication using SeedSequence.
    seed_seq = np.random.SeedSequence([base_seed, replication_idx])
    edge_seed, dis_seed, _ops_seed = seed_seq.spawn(3)
    edge_rng = np.random.default_rng(edge_seed)
    dis_rng = np.random.default_rng(dis_seed)

    # Load entities and construct network.
    dataset = load_geojson_entities(data_dir, include_retail=include_retail)
    cs_cfg = interventions.get("coastal_shipping", {})
    active_coastal = list(cs_cfg.get("edges", [])) if cs_cfg.get("enabled", False) else []
    network = SupplyNetwork(
        dataset.node_records,
        dataset.edge_records,
        active_coastal_edges=active_coastal,
    )

    # Sample travel-time noise ONCE per edge per replication.
    noise_cfg = sim_cfg.get("travel_time_noise", {})
    sampled_edge_noise = network.sample_edge_noise(
        edge_rng,
        mean_multiplier=float(noise_cfg.get("mean_multiplier", 1.0)),
        sigma=float(noise_cfg.get("sigma", 0.0)),
        distribution=str(noise_cfg.get("distribution", "lognormal")),
    )

    # Apply stock prepositioning BEFORE t=0 initial stock accounting.
    sp_cfg = interventions.get("stock_prepositioning", {})
    if sp_cfg.get("enabled", False):
        for nid, extra_kl in sp_cfg.get("allocations_kl", {}).items():
            extra = max(0.0, float(extra_kl))
            if nid in dataset.supply_nodes:
                node = dataset.supply_nodes[nid]
                added = min(extra, node.ullage_kl())
                node.stock_kl += added
                node.initial_stock_kl += added
            elif nid in dataset.customers:
                cust = dataset.customers[nid]
                added = min(extra, cust.ullage_kl())
                cust.stock_kl += added
                cust.initial_stock_kl += added

    tankers = _build_tankers(config)
    initial_supply_kl = sum(n.initial_stock_kl for n in dataset.supply_nodes.values())
    initial_customer_kl = sum(c.initial_stock_kl for c in dataset.customers.values())

    state = SimState(
        zones=dataset.zones,
        supply_nodes=dataset.supply_nodes,
        customers=dataset.customers,
        tankers=tankers,
        coastal_cargos={},
        initial_supply_kl=initial_supply_kl,
        initial_customer_kl=initial_customer_kl,
        horizon_h=horizon_h,
    )

    env = simpy.Environment()
    for node in state.supply_nodes.values():
        node.bay_resource = simpy.Resource(env, capacity=max(1, node.loading_bays))
    for edge in network.edges.values():
        if edge.edge_type == "ferry":
            edge.ferry_resource = simpy.Resource(env, capacity=max(1, edge.capacity_tankers or 4))

    events: list[dict[str, Any]] = []
    snapshots: dict[float, dict[str, Any]] = {}
    tl_time: list[float] = []
    tl_unmet: list[float] = []
    tl_stock: list[float] = []
    tl_stockouts: list[float] = []
    tl_util: list[float] = []

    def log_event(time_h: float, event_type: str, **kwargs: Any) -> None:
        if not record_details:
            return
        entry = {"time_h": round(float(time_h), 6), "event_type": event_type}
        entry.update(kwargs)
        events.append(entry)

    def _clipped_dt(start_t: float, dt: float) -> float:
        return max(0.0, min(dt, horizon_h - start_t))

    disruption_mgr = DisruptionManager(config.get("disruptions", []), dis_rng, horizon_h)
    disruption_mgr.apply_summary_metrics(network)
    disruption_mgr.schedule_processes(env, state, network, log_event)
    hazard_onset_h = (
        min(float(item.spec.onset_h) for item in disruption_mgr.sampled)
        if disruption_mgr.sampled
        else None
    )

    ofs_tracker = OFSTracker()
    active_policy = _select_policy(config, policy)
    if hasattr(active_policy, "set_event_logger"):
        active_policy.set_event_logger(log_event)

    # Ship resupply processes.
    def _ship_resupply_proc(node_id: str):
        node = state.supply_nodes[node_id]
        interval = float(node.ship_resupply_interval_h or 0.0)
        qty_sched = float(node.ship_resupply_qty_kl)
        if interval <= 0.0 or qty_sched <= 0.0:
            return
        while True:
            yield env.timeout(interval)
            if env.now > horizon_h + 1e-9:
                break
            if node.port_outage:
                log_event(env.now, "ship_resupply_skipped", node_id=node_id, reason="port_outage")
                continue
            unloaded = min(qty_sched, node.ullage_kl())
            if unloaded > 0.0:
                node.stock_kl += unloaded
                state.ship_resupply_kl += unloaded
            log_event(
                env.now,
                "ship_resupply",
                node_id=node_id,
                scheduled_kl=qty_sched,
                unloaded_kl=unloaded,
            )

    for nid, snode in sorted(state.supply_nodes.items()):
        if snode.tier == "import_terminal" and snode.ship_resupply_interval_h:
            env.process(_ship_resupply_proc(nid))

    # Coastal shipping processes (only for activated coastal edges).
    coastal_seq = 0

    def _coastal_proc(edge_id: str):
        nonlocal coastal_seq
        edge = network.edges[edge_id]
        interval = float(edge.schedule_interval_h or 24.0)
        initial_wait = min(2.0, interval)
        yield env.timeout(initial_wait)
        while env.now <= horizon_h + 1e-9:
            if edge.status != "blocked" and edge.active:
                n_src = state.supply_nodes[edge.source]
                n_dst = state.supply_nodes[edge.target]
                src_fill = n_src.stock_kl / max(1.0, n_src.storage_capacity_kl)
                dst_fill = n_dst.stock_kl / max(1.0, n_dst.storage_capacity_kl)
                if dst_fill > src_fill + 0.10:
                    n_src, n_dst = n_dst, n_src
                    src_fill, dst_fill = dst_fill, src_fill

                if (
                    src_fill - dst_fill >= 0.10
                    and n_src.stock_kl > 0.25 * n_src.storage_capacity_kl
                    and n_dst.ullage_kl() >= 50.0
                    and state.is_node_pumping_operational(n_src.node_id)
                    and not n_dst.port_outage
                ):
                    qty = min(
                        float(edge.capacity_kl or 300.0),
                        n_src.stock_kl - 0.20 * n_src.storage_capacity_kl,
                        n_dst.ullage_kl(),
                    )
                    if qty >= 25.0:
                        coastal_seq += 1
                        cid = f"COAST_{coastal_seq:04d}"
                        n_src.stock_kl -= qty
                        cargo = CoastalCargo(
                            cargo_id=cid,
                            edge_id=edge_id,
                            source_node=n_src.node_id,
                            target_node=n_dst.node_id,
                            cargo_kl=qty,
                        )
                        state.coastal_cargos[cid] = cargo
                        edge.coastal_voyages += 1
                        log_event(
                            env.now,
                            "coastal_departure",
                            cargo_id=cid,
                            edge_id=edge_id,
                            source=n_src.node_id,
                            target=n_dst.node_id,
                            qty_kl=qty,
                        )
                        transit_h = network.edge_travel_time(edge_id, include_ferry_overhead=False) + 1.0
                        yield env.timeout(transit_h)
                        if not n_dst.port_outage:
                            unloaded = min(cargo.cargo_kl, n_dst.ullage_kl())
                            n_dst.stock_kl += unloaded
                            cargo.cargo_kl -= unloaded
                            cargo.status = "delivered" if cargo.cargo_kl <= 1e-9 else "partial_holding"
                            log_event(
                                env.now,
                                "coastal_arrival",
                                cargo_id=cid,
                                edge_id=edge_id,
                                target=n_dst.node_id,
                                unloaded_kl=unloaded,
                            )
            yield env.timeout(interval)

    for eid, edge in sorted(network.edges.items()):
        if edge.edge_type == "coastal_shipping" and edge.active:
            env.process(_coastal_proc(eid))

    # Tanker traversal helper: checks edge status immediately before entering each edge.
    def _traverse_leg(tanker: Tanker, path_nodes: list[str], final_dest: str):
        idx = 0
        current_nodes = list(path_nodes)
        while idx < len(current_nodes) - 1:
            u = current_nodes[idx]
            v = current_nodes[idx + 1]
            edge = network.active_edge_for_pair(u, v)

            # Never enter a blocked or inactive edge: attempt dynamic reroute or hold.
            while edge is None or edge.status == "blocked" or not edge.active:
                if edge is not None:
                    edge.blocked_attempt_count += 1
                reroute = network.shortest_path(
                    u, final_dest, vehicle_speed_kmh=tanker.speed_kmh, allowed_modes=("road", "ferry")
                )
                if reroute is not None and len(reroute[0]) >= 2:
                    new_nodes, _, _ = reroute
                    # Estimate detour penalty relative to remaining direct path.
                    current_nodes = new_nodes
                    idx = 0
                    v = current_nodes[1]
                    edge = network.active_edge_for_pair(u, v)
                    log_event(
                        env.now,
                        "tanker_reroute",
                        tanker_id=tanker.tanker_id,
                        from_node=u,
                        to_node=final_dest,
                        new_path=current_nodes,
                    )
                    if edge is not None and edge.status != "blocked" and edge.active:
                        break
                yield env.timeout(0.5)
                if env.now > horizon_h + 1e-9:
                    return
                edge = network.active_edge_for_pair(u, v)

            if edge.edge_type == "ferry" and edge.ferry_resource is not None:
                req_start = env.now
                with edge.ferry_resource.request() as freq:
                    yield freq
                    wait_h = max(0.0, env.now - req_start)
                    edge.ferry_wait_h += wait_h

                    sched = edge.schedule_interval_h or 0.0
                    sched_wait = 0.0
                    if sched > 0.0:
                        rem = env.now % sched
                        sched_wait = (sched - rem) if rem > 1e-9 else 0.0
                    board_h = edge.boarding_turnaround_h * edge.delay_multiplier
                    pre_cross_h = sched_wait + board_h
                    if pre_cross_h > 0.0:
                        tanker.active_h += _clipped_dt(env.now, pre_cross_h)
                        yield env.timeout(pre_cross_h)
                        tanker.duty_h += pre_cross_h

                    if edge.status == "blocked":
                        # Ferry became blocked while waiting for schedule: release and retry loop.
                        continue

                    cross_h = network.edge_travel_time(
                        edge.edge_id, vehicle_speed_kmh=tanker.speed_kmh, include_ferry_overhead=False
                    )
                    edge.ferry_transits += 1
                    tanker.cross_island_transits += 1
                    log_event(
                        env.now,
                        "edge_traverse",
                        tanker_id=tanker.tanker_id,
                        edge_id=edge.edge_id,
                        edge_type=edge.edge_type,
                        from_node=u,
                        to_node=v,
                        travel_h=cross_h,
                    )
                    tanker.transit_from = u
                    tanker.transit_to = v
                    tanker.transit_edge_id = edge.edge_id
                    tanker.transit_start_h = float(env.now)
                    tanker.transit_end_h = float(env.now + cross_h)
                    tanker.active_h += _clipped_dt(env.now, cross_h)
                    yield env.timeout(cross_h)
                    tanker.duty_h += cross_h
                    tanker.transit_from = None
                    tanker.transit_to = None
                    tanker.transit_edge_id = None
                    tanker.transit_start_h = 0.0
                    tanker.transit_end_h = 0.0
            else:
                trav_h = network.edge_travel_time(
                    edge.edge_id, vehicle_speed_kmh=tanker.speed_kmh, include_ferry_overhead=False
                )
                log_event(
                    env.now,
                    "edge_traverse",
                    tanker_id=tanker.tanker_id,
                    edge_id=edge.edge_id,
                    edge_type=edge.edge_type,
                    from_node=u,
                    to_node=v,
                    travel_h=trav_h,
                )
                tanker.transit_from = u
                tanker.transit_to = v
                tanker.transit_edge_id = edge.edge_id
                tanker.transit_start_h = float(env.now)
                tanker.transit_end_h = float(env.now + trav_h)
                tanker.active_h += _clipped_dt(env.now, trav_h)
                yield env.timeout(trav_h)
                tanker.duty_h += trav_h
                tanker.transit_from = None
                tanker.transit_to = None
                tanker.transit_edge_id = None
                tanker.transit_start_h = 0.0
                tanker.transit_end_h = 0.0

            tanker.current_node = v
            idx += 1

    def _rest_tanker_proc(tanker: Tanker, for_customer: str | None = None):
        tanker.status = "resting"
        tanker.resting_for_customer = for_customer
        log_event(
            env.now,
            "driver_rest_start",
            tanker_id=tanker.tanker_id,
            node_id=tanker.current_node,
            duration_h=driver_mandatory_rest_h,
            for_customer=for_customer,
        )
        tanker.rest_h += _clipped_dt(env.now, driver_mandatory_rest_h)
        yield env.timeout(driver_mandatory_rest_h)
        tanker.duty_h = 0.0
        tanker.resting_for_customer = None
        tanker.status = "idle"
        log_event(env.now, "driver_rest_end", tanker_id=tanker.tanker_id, node_id=tanker.current_node)

    def _execute_dispatch_proc(order: DispatchOrder):
        tanker = state.tankers[order.tanker_id]
        origin = state.supply_nodes[order.origin_node]
        dest_is_customer = order.destination_node in state.customers
        dest_node = (
            state.customers[order.destination_node]
            if dest_is_customer
            else state.supply_nodes[order.destination_node]
        )

        tanker.status = "dispatched"
        tanker.origin_node = order.origin_node
        tanker.target_node = order.destination_node
        state.pending_inbound_kl[order.destination_node] = (
            state.pending_inbound_kl.get(order.destination_node, 0.0) + order.qty_kl
        )
        log_event(
            env.now,
            "tanker_dispatch",
            order_id=order.order_id,
            tanker_id=tanker.tanker_id,
            origin_node=order.origin_node,
            destination_node=order.destination_node,
            qty_kl=order.qty_kl,
            telecom_delay_h=order.telecom_delay_h,
            is_depot_replenishment=order.is_depot_replenishment,
        )

        try:
            # 1. Telecom dispatch confirmation delay.
            if order.telecom_delay_h > 0.0:
                yield env.timeout(order.telecom_delay_h)

            # 2. Reposition empty tanker to origin supply node.
            if len(order.reposition_path) >= 2:
                tanker.status = "in_transit"
                yield from _traverse_leg(tanker, order.reposition_path, order.origin_node)
                if env.now > horizon_h + 1e-9:
                    return

            # 3. Loading at origin (wait for power if lost en route, then acquire bay).
            while not state.is_node_pumping_operational(origin.node_id):
                yield env.timeout(0.5)
                if env.now > horizon_h + 1e-9:
                    return

            assert origin.bay_resource is not None
            loaded_qty = 0.0
            while True:
                req_start = env.now
                with origin.bay_resource.request() as req:
                    yield req
                    origin.bay_wait_h += max(0.0, env.now - req_start)
                    if not state.is_node_pumping_operational(origin.node_id):
                        # Release bay immediately and wait outside queue if power failed.
                        pass
                    else:
                        headroom = max(0.0, tanker.capacity_kl - tanker.cargo_kl)
                        loaded_qty = min(order.qty_kl, origin.stock_kl, headroom)
                        if loaded_qty > 1e-9:
                            tanker.status = "loading"
                            origin.stock_kl -= loaded_qty
                            tanker.cargo_kl += loaded_qty
                            load_h = load_turnaround_h + loaded_qty / max(
                                1.0, origin.bay_throughput_kl_per_h
                            )
                            log_event(
                                env.now,
                                "tanker_load_start",
                                order_id=order.order_id,
                                tanker_id=tanker.tanker_id,
                                node_id=origin.node_id,
                                qty_kl=loaded_qty,
                                load_h=load_h,
                            )
                            tanker.active_h += _clipped_dt(env.now, load_h)
                            yield env.timeout(load_h)
                            tanker.duty_h += load_h
                        break
                yield env.timeout(0.5)
                if env.now > horizon_h + 1e-9:
                    return

            if loaded_qty <= 1e-9 and tanker.cargo_kl <= 1e-9:
                tanker.status = "idle"
                return

            # 4. Loaded transit to destination.
            tanker.status = "in_transit"
            deliv_path = order.delivery_path
            if tanker.current_node != deliv_path[0]:
                reroute = network.shortest_path(
                    tanker.current_node,
                    order.destination_node,
                    vehicle_speed_kmh=tanker.speed_kmh,
                    allowed_modes=("road", "ferry"),
                )
                if reroute is not None:
                    deliv_path = reroute[0]
            yield from _traverse_leg(tanker, deliv_path, order.destination_node)
            if env.now > horizon_h + 1e-9:
                return

            # 5. Unload at destination capped by tank ullage (exact mass balance preserved).
            tanker.status = "unloading"
            unloaded = min(tanker.cargo_kl, dest_node.ullage_kl())
            unload_h = unload_turnaround_h + unloaded / UNLOAD_THROUGHPUT_KL_PER_H
            tanker.active_h += _clipped_dt(env.now, unload_h)
            yield env.timeout(unload_h)
            tanker.duty_h += unload_h

            # Credit delivery at completion of unloading.
            actual_unloaded = min(tanker.cargo_kl, dest_node.ullage_kl())
            if actual_unloaded > 0.0:
                dest_node.stock_kl += actual_unloaded
                tanker.cargo_kl -= actual_unloaded
                if dest_is_customer:
                    arrival_t = min(horizon_h, float(env.now))
                    if dest_node.first_delivery_h is None:
                        dest_node.first_delivery_h = arrival_t
                    if (
                        hazard_onset_h is not None
                        and arrival_t >= hazard_onset_h - 1e-9
                        and dest_node.first_post_onset_delivery_h is None
                    ):
                        dest_node.first_post_onset_delivery_h = arrival_t
            tanker.trips_completed += 1
            log_event(
                env.now,
                "tanker_unload_complete",
                order_id=order.order_id,
                tanker_id=tanker.tanker_id,
                destination_node=order.destination_node,
                unloaded_kl=actual_unloaded,
            )

            if tanker.duty_h >= driver_max_shift_h - 1e-9:
                yield from _rest_tanker_proc(tanker)
            else:
                tanker.status = "idle"
        finally:
            rem_pending = state.pending_inbound_kl.get(order.destination_node, 0.0) - order.qty_kl
            state.pending_inbound_kl[order.destination_node] = max(0.0, rem_pending)
            tanker.origin_node = None
            tanker.target_node = None

    # Hourly demand consumption and snapshot/timeline recording.
    def _record_step(t_now: float) -> None:
        state.current_time_h = float(t_now)
        if record_details:
            t_val = float(t_now)
            active_hazards = [
                {
                    "disruption_id": item.spec.disruption_id,
                    "target_type": item.spec.target_type,
                    "target_id": item.spec.target_id,
                    "disruption_type": item.spec.disruption_type,
                    "severity": float(item.spec.severity),
                    "onset_h": float(item.spec.onset_h),
                    "restoration_h": float(item.restoration_h),
                }
                for item in disruption_mgr.sampled
                if item.spec.onset_h <= t_val + 1e-9 and t_val < item.restoration_h - 1e-9
            ]
            snapshots[round(t_val, 6)] = _capture_snapshot(
                state, network, horizon_h, active_hazards=active_hazards
            )

        tl_time.append(float(t_now))
        tl_unmet.append(float(sum(c.unmet_demand_kl for c in state.customers.values())))
        tl_stock.append(
            float(
                sum(n.stock_kl for n in state.supply_nodes.values())
                + sum(c.stock_kl for c in state.customers.values())
                + sum(t.cargo_kl for t in state.tankers.values())
                + sum(cc.cargo_kl for cc in state.coastal_cargos.values())
            )
        )
        tl_stockouts.append(
            float(
                sum(
                    1
                    for c in state.customers.values()
                    if c.stock_kl <= 1e-6 and c.effective_demand_rate(state.zones.get(c.zone_id)) > 0.0
                )
            )
        )
        total_avail = sum(max(0.0, horizon_h - t.available_from_h) for t in state.tankers.values())
        total_act = sum(t.active_h for t in state.tankers.values())
        tl_util.append(float(min(1.0, total_act / total_avail)) if total_avail > 1e-12 else 0.0)

    def _consumption_and_snapshot_proc():
        _record_step(0.0)
        n_steps = int(round(horizon_h / time_step_h))
        for _ in range(n_steps):
            yield env.timeout(time_step_h)
            for cid in sorted(state.customers):
                cust = state.customers[cid]
                rate = cust.effective_demand_rate(state.zones.get(cust.zone_id))
                demand = rate * time_step_h
                cust.demanded_kl += demand
                burned = min(cust.stock_kl, demand)
                cust.stock_kl -= burned
                cust.consumed_kl += burned
                cust.unmet_demand_kl += demand - burned
                if cust.stock_kl <= 1e-6 and rate > 0.0:
                    cust.stockout_hours += time_step_h
            for nid in sorted(state.supply_nodes):
                snode = state.supply_nodes[nid]
                if snode.stock_kl <= 1e-6:
                    snode.stock_zero_hours += time_step_h
            _record_step(env.now)

    # Dispatch controller process.
    def _dispatch_loop_proc():
        while env.now <= horizon_h - 1e-9:
            state.current_time_h = float(env.now)
            orders = active_policy.select_dispatches(state, network, config, ofs_tracker=ofs_tracker)
            dispatched_ids = {o.tanker_id for o in orders}
            for order in orders:
                env.process(_execute_dispatch_proc(order))

            # Idle tankers either shift-blocked from serving a needy customer on a fresh-shift-feasible
            # trip or with high cumulative duty (>= proactive_rest_duty_fraction * driver_max_shift_h)
            # enter mandatory rest.
            shift_blocked_map = getattr(active_policy, "last_shift_blocked_tankers", {})
            for tid in sorted(state.tankers):
                tk = state.tankers[tid]
                if (
                    tk.status == "idle"
                    and tk.tanker_id not in dispatched_ids
                    and tk.duty_h > 0.0
                    and env.now >= tk.available_from_h - 1e-9
                    and (
                        tk.tanker_id in shift_blocked_map
                        or tk.duty_h >= proactive_rest_duty_fraction * driver_max_shift_h
                    )
                ):
                    env.process(_rest_tanker_proc(tk, for_customer=shift_blocked_map.get(tk.tanker_id)))

            yield env.timeout(dispatch_interval_h)

    env.process(_consumption_and_snapshot_proc())
    env.process(_dispatch_loop_proc())
    env.run(until=horizon_h + 1e-6)
    state.current_time_h = horizon_h

    rep_summary = compute_replication_kpis(
        state=state,
        network=network,
        ofs_tracker=ofs_tracker,
        config=config,
        disruption_records=disruption_mgr.to_records(),
    )

    return {
        "summary": rep_summary,
        "timeline": {
            "time_h": tl_time,
            "cumulative_unmet_demand_kl": tl_unmet,
            "total_system_stock_kl": tl_stock,
            "active_stockouts": tl_stockouts,
            "fleet_utilization": tl_util,
        },
        "events": events,
        "snapshots": snapshots,
        "edge_noise": sampled_edge_noise,
    }


def run_simulation(
    scenario_config: dict[str, Any],
    data_dir: Path | str = DEFAULT_DATA_DIR,
    policy: DispatchPolicy | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> SimulationResult:
    """Run N seeded Monte Carlo replications and aggregate KPIs & empirical percentiles."""
    sim_cfg = scenario_config["simulation"]
    n_reps = int(sim_cfg.get("replications", 30))
    horizon_h = float(sim_cfg.get("horizon_h", 96.0))

    rep_summaries: list[dict[str, Any]] = []
    edge_noise_by_rep: list[dict[str, float]] = []
    mat_unmet: list[list[float]] = []
    mat_stock: list[list[float]] = []
    mat_stockouts: list[list[float]] = []
    mat_util: list[list[float]] = []
    time_axis: list[float] = []
    rep0_events: list[dict[str, Any]] = []
    rep0_snapshots: dict[float, dict[str, Any]] = {}

    for r in range(n_reps):
        out = run_single_replication(
            config=scenario_config,
            replication_idx=r,
            data_dir=data_dir,
            policy=policy,
            record_details=(r == 0),
        )
        rep_summaries.append(out["summary"])
        edge_noise_by_rep.append(out["edge_noise"])
        tl = out["timeline"]
        if r == 0:
            time_axis = tl["time_h"]
            rep0_events = out["events"]
            rep0_snapshots = out["snapshots"]
        mat_unmet.append(tl["cumulative_unmet_demand_kl"])
        mat_stock.append(tl["total_system_stock_kl"])
        mat_stockouts.append(tl["active_stockouts"])
        mat_util.append(tl["fleet_utilization"])
        if progress_callback is not None:
            progress_callback(r + 1, n_reps)

    kpis = aggregate_simulation_kpis(rep_summaries, horizon_h=horizon_h)
    timeline = {
        "time_h": time_axis,
        "cumulative_unmet_demand_kl": aggregate_timeseries(mat_unmet),
        "total_system_stock_kl": aggregate_timeseries(mat_stock),
        "active_stockouts": aggregate_timeseries(mat_stockouts),
        "fleet_utilization": aggregate_timeseries(mat_util),
    }

    return SimulationResult(
        scenario_config=scenario_config,
        kpis=kpis,
        timeline=timeline,
        events=rep0_events,
        snapshots=rep0_snapshots,
        replication_summaries=rep_summaries,
        edge_noise_by_replication=edge_noise_by_rep,
    )
