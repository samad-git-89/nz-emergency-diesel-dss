"""Time-varying disruption models and infrastructure interdependency manager."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable
import math

import numpy as np
import simpy

from backend.engine.entities import SimState
from backend.engine.network import SupplyNetwork


def sample_duration(duration_dist: dict[str, Any], rng: np.random.Generator) -> float:
    """Sample a disruption duration (hours) once per replication using ``rng``."""
    dtype = str(duration_dist.get("type", "fixed")).lower()
    if dtype == "fixed":
        return max(0.0, float(duration_dist["value"]))
    if dtype == "uniform":
        low = float(duration_dist["low"])
        high = float(duration_dist["high"])
        return max(0.0, float(rng.uniform(low, high)))
    if dtype == "triangular":
        low = float(duration_dist["low"])
        mode = float(duration_dist["mode"])
        high = float(duration_dist["high"])
        return max(0.0, float(rng.triangular(low, mode, high)))
    if dtype == "lognormal":
        sigma = float(duration_dist.get("sigma", 0.3))
        if "mu" in duration_dist:
            mu = float(duration_dist["mu"])
        else:
            mean_val = max(1e-6, float(duration_dist.get("mean", 12.0)))
            mu = math.log(mean_val) - 0.5 * (sigma ** 2)
        return max(0.0, float(math.exp(mu + sigma * float(rng.normal()))))
    raise ValueError(f"Unsupported duration distribution type: '{dtype}'")


@dataclass(frozen=True)
class DisruptionSpec:
    """Configuration for a single scenario disruption."""

    disruption_id: str
    target_type: str  # "edge" | "node" | "zone"
    target_id: str
    disruption_type: str
    onset_h: float
    severity: float
    duration_dist: dict[str, Any]
    dispatch_delay_h: float = 0.0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DisruptionSpec:
        return cls(
            disruption_id=str(data["disruption_id"]),
            target_type=str(data["target_type"]),
            target_id=str(data["target_id"]),
            disruption_type=str(data["disruption_type"]),
            onset_h=float(data["onset_h"]),
            severity=float(data.get("severity", 1.0)),
            duration_dist=dict(data["duration_dist"]),
            dispatch_delay_h=float(data.get("dispatch_delay_h", 0.0)),
        )


@dataclass
class SampledDisruption:
    """Realized disruption window for a single replication."""

    spec: DisruptionSpec
    duration_h: float
    restoration_h: float


def _union_interval_hours(intervals: list[tuple[float, float]], horizon_h: float) -> float:
    """Return total covered duration within [0, horizon_h] for a list of (start, end) intervals."""
    clipped: list[tuple[float, float]] = []
    for start, end in intervals:
        s = max(0.0, min(horizon_h, start))
        e = max(0.0, min(horizon_h, end))
        if e > s:
            clipped.append((s, e))
    if not clipped:
        return 0.0
    clipped.sort()
    total = 0.0
    cur_s, cur_e = clipped[0]
    for s, e in clipped[1:]:
        if s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    total += cur_e - cur_s
    return total


class DisruptionManager:
    """Samples disruption durations once per replication and drives SimPy onset/restoration."""

    def __init__(
        self,
        disruption_dicts: list[dict[str, Any]],
        rng: np.random.Generator,
        horizon_h: float,
    ) -> None:
        self.horizon_h = float(horizon_h)
        specs = [DisruptionSpec.from_dict(d) for d in disruption_dicts]
        specs.sort(key=lambda s: s.disruption_id)

        self.sampled: list[SampledDisruption] = []
        for spec in specs:
            dur = sample_duration(spec.duration_dist, rng)
            self.sampled.append(
                SampledDisruption(
                    spec=spec,
                    duration_h=dur,
                    restoration_h=spec.onset_h + dur,
                )
            )

        self._active_edge: dict[str, dict[str, SampledDisruption]] = {}
        self._active_node: dict[str, dict[str, SampledDisruption]] = {}
        self._active_zone: dict[str, dict[str, SampledDisruption]] = {}

    def apply_summary_metrics(self, network: SupplyNetwork) -> None:
        """Compute exact union-of-intervals blocked_hours and degraded_hours on edges."""
        blocked_intervals: dict[str, list[tuple[float, float]]] = {}
        degraded_intervals: dict[str, list[tuple[float, float]]] = {}

        for item in self.sampled:
            spec = item.spec
            if spec.target_type != "edge":
                continue
            window = (spec.onset_h, item.restoration_h)
            if spec.disruption_type in ("road_blocked", "ferry_outage"):
                blocked_intervals.setdefault(spec.target_id, []).append(window)
            elif spec.disruption_type in ("road_degraded", "ferry_degraded"):
                degraded_intervals.setdefault(spec.target_id, []).append(window)

        for eid, edge in network.edges.items():
            edge.blocked_hours = _union_interval_hours(blocked_intervals.get(eid, []), self.horizon_h)
            edge.degraded_hours = _union_interval_hours(degraded_intervals.get(eid, []), self.horizon_h)

    def schedule_processes(
        self,
        env: simpy.Environment,
        state: SimState,
        network: SupplyNetwork,
        log_event: Callable[..., None],
    ) -> None:
        """Register SimPy onset and restoration processes for every sampled disruption."""
        for item in self.sampled:
            env.process(self._run_disruption(env, item, state, network, log_event))

    def _run_disruption(
        self,
        env: simpy.Environment,
        item: SampledDisruption,
        state: SimState,
        network: SupplyNetwork,
        log_event: Callable[..., None],
    ):
        spec = item.spec
        if spec.onset_h > 0.0:
            yield env.timeout(spec.onset_h)

        self._activate(item, state, network)
        log_event(
            env.now,
            "disruption_onset",
            disruption_id=spec.disruption_id,
            target_type=spec.target_type,
            target_id=spec.target_id,
            disruption_type=spec.disruption_type,
            severity=spec.severity,
            duration_h=item.duration_h,
        )

        if item.duration_h > 0.0:
            yield env.timeout(item.duration_h)

        self._deactivate(item, state, network)
        log_event(
            env.now,
            "disruption_restored",
            disruption_id=spec.disruption_id,
            target_type=spec.target_type,
            target_id=spec.target_id,
            disruption_type=spec.disruption_type,
        )

    def _activate(self, item: SampledDisruption, state: SimState, network: SupplyNetwork) -> None:
        spec = item.spec
        if spec.target_type == "edge":
            bucket = self._active_edge.setdefault(spec.target_id, {})
            bucket[spec.disruption_id] = item
            self._recompute_edge(spec.target_id, network)
        elif spec.target_type == "node":
            bucket = self._active_node.setdefault(spec.target_id, {})
            bucket[spec.disruption_id] = item
            self._recompute_node(spec.target_id, state)
        elif spec.target_type == "zone":
            bucket = self._active_zone.setdefault(spec.target_id, {})
            bucket[spec.disruption_id] = item
            self._recompute_zone(spec.target_id, state)

    def _deactivate(self, item: SampledDisruption, state: SimState, network: SupplyNetwork) -> None:
        spec = item.spec
        if spec.target_type == "edge":
            bucket = self._active_edge.get(spec.target_id, {})
            bucket.pop(spec.disruption_id, None)
            self._recompute_edge(spec.target_id, network)
        elif spec.target_type == "node":
            bucket = self._active_node.get(spec.target_id, {})
            bucket.pop(spec.disruption_id, None)
            self._recompute_node(spec.target_id, state)
        elif spec.target_type == "zone":
            bucket = self._active_zone.get(spec.target_id, {})
            bucket.pop(spec.disruption_id, None)
            self._recompute_zone(spec.target_id, state)

    def _recompute_edge(self, edge_id: str, network: SupplyNetwork) -> None:
        edge = network.edges.get(edge_id)
        if edge is None:
            return
        active = self._active_edge.get(edge_id, {}).values()
        is_blocked = False
        is_degraded = False
        mult = 1.0
        for item in active:
            dtype = item.spec.disruption_type
            if dtype in ("road_blocked", "ferry_outage"):
                is_blocked = True
            elif dtype in ("road_degraded", "ferry_degraded"):
                is_degraded = True
                mult *= max(1.0, item.spec.severity)
        if is_blocked:
            edge.status = "blocked"
            edge.delay_multiplier = mult
        elif is_degraded:
            edge.status = "degraded"
            edge.delay_multiplier = mult
        else:
            edge.status = "open"
            edge.delay_multiplier = 1.0

    def _recompute_node(self, node_id: str, state: SimState) -> None:
        node = state.supply_nodes.get(node_id)
        if node is None:
            return
        active = self._active_node.get(node_id, {}).values()
        node.port_outage = any(item.spec.disruption_type == "port_outage" for item in active)

    def _recompute_zone(self, zone_id: str, state: SimState) -> None:
        zone = state.zones.get(zone_id)
        if zone is None:
            return
        active = list(self._active_zone.get(zone_id, {}).values())
        elec_out = any(item.spec.disruption_type == "electricity_outage" for item in active)
        tel_items = [item for item in active if item.spec.disruption_type == "telecom_outage"]
        zone.electricity_available = not elec_out
        zone.telecom_available = len(tel_items) == 0
        zone.telecom_dispatch_delay_h = (
            max((item.spec.dispatch_delay_h for item in tel_items), default=0.0)
            if tel_items
            else 0.0
        )

    def to_records(self) -> list[dict[str, Any]]:
        """Serialize realized disruptions for replication summaries and event checks."""
        return [
            {
                "disruption_id": item.spec.disruption_id,
                "target_type": item.spec.target_type,
                "target_id": item.spec.target_id,
                "disruption_type": item.spec.disruption_type,
                "onset_h": item.spec.onset_h,
                "severity": item.spec.severity,
                "duration_h": item.duration_h,
                "restoration_h": item.restoration_h,
                "dispatch_delay_h": item.spec.dispatch_delay_h,
            }
            for item in self.sampled
        ]
