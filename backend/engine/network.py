"""Multi-modal NetworkX supply network builder and travel-time router."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import math

import networkx as nx
import numpy as np
import simpy

from backend.engine.entities import load_geojson_entities

VALID_EDGE_TYPES: tuple[str, ...] = ("road", "ferry", "coastal_shipping")
VALID_STATUSES: tuple[str, ...] = ("open", "degraded", "blocked")


@dataclass
class EdgeState:
    """Mutable operational state of a multi-modal supply network edge."""

    edge_id: str
    source: str
    target: str
    edge_type: str
    length_km: float
    speed_kmh: float
    status: str = "open"
    delay_multiplier: float = 1.0
    bidirectional: bool = True
    active_by_default: bool = True
    active: bool = True
    capacity_tankers: int | None = None
    schedule_interval_h: float | None = None
    boarding_turnaround_h: float = 0.0
    capacity_kl: float | None = None
    ferry_resource: simpy.Resource | None = None
    blocked_hours: float = 0.0
    degraded_hours: float = 0.0
    detour_hours: float = 0.0
    blocked_attempt_count: int = 0
    ferry_wait_h: float = 0.0
    ferry_transits: int = 0
    coastal_voyages: int = 0


class SupplyNetwork:
    """Multi-modal NetworkX graph enforcing water-crossing and edge-blocking invariants."""

    def __init__(
        self,
        node_records: dict[str, dict[str, Any]] | list[dict[str, Any]],
        edge_records: list[dict[str, Any]],
        active_coastal_edges: list[str] | set[str] | None = None,
    ) -> None:
        if isinstance(node_records, list):
            self.nodes: dict[str, dict[str, Any]] = {str(n["node_id"]): dict(n) for n in node_records}
        else:
            self.nodes = {str(nid): dict(n) for nid, n in node_records.items()}

        coastal_allow = set(active_coastal_edges or [])
        self.edges: dict[str, EdgeState] = {}
        self.edge_noise: dict[str, float] = {}
        self.graph: nx.DiGraph = nx.DiGraph()
        self._nominal_time_cache: dict[tuple[str, str], float | None] = {}

        for nid, props in self.nodes.items():
            self.graph.add_node(nid, **props)

        for rec in edge_records:
            eid = str(rec["edge_id"])
            src = str(rec["source"])
            dst = str(rec["target"])
            etype = str(rec["edge_type"])

            if src not in self.nodes or dst not in self.nodes:
                raise ValueError(f"Edge {eid} references unknown endpoint ({src}, {dst})")
            if etype not in VALID_EDGE_TYPES:
                raise ValueError(f"Edge {eid} has invalid edge_type '{etype}'")

            src_island = self.nodes[src]["island"]
            dst_island = self.nodes[dst]["island"]
            if etype == "road" and src_island != dst_island:
                raise ValueError(
                    f"Road edge '{eid}' cannot connect distinct islands ({src_island} -> {dst_island}); "
                    "only 'ferry' edges may carry tankers across Cook Strait."
                )

            if etype == "coastal_shipping":
                if not self.nodes[src].get("maritime_access", False) or not self.nodes[dst].get(
                    "maritime_access", False
                ):
                    raise ValueError(
                        f"Coastal shipping edge '{eid}' requires maritime_access=True at both endpoints."
                    )

            length_km = float(rec["length_km"])
            speed_kmh = float(rec["speed_kmh"])
            status = str(rec.get("status", "open"))
            delay_mult = float(rec.get("delay_multiplier", 1.0))
            if length_km <= 0.0 or speed_kmh <= 0.0:
                raise ValueError(f"Edge {eid} must have positive length_km and speed_kmh")
            if status not in VALID_STATUSES:
                raise ValueError(f"Edge {eid} has invalid status '{status}'")
            if delay_mult < 1.0:
                raise ValueError(f"Edge {eid} delay_multiplier must be >= 1.0")

            active_by_default = bool(rec.get("active_by_default", etype != "coastal_shipping"))
            if etype == "coastal_shipping":
                active = eid in coastal_allow or active_by_default
            else:
                active = active_by_default

            bidirectional = bool(rec.get("bidirectional", True))
            edge_state = EdgeState(
                edge_id=eid,
                source=src,
                target=dst,
                edge_type=etype,
                length_km=length_km,
                speed_kmh=speed_kmh,
                status=status,
                delay_multiplier=delay_mult,
                bidirectional=bidirectional,
                active_by_default=active_by_default,
                active=active,
                capacity_tankers=(
                    int(rec["capacity_tankers"]) if rec.get("capacity_tankers") is not None else None
                ),
                schedule_interval_h=(
                    float(rec["schedule_interval_h"])
                    if rec.get("schedule_interval_h") is not None
                    else None
                ),
                boarding_turnaround_h=float(rec.get("boarding_turnaround_h", 0.0)),
                capacity_kl=float(rec["capacity_kl"]) if rec.get("capacity_kl") is not None else None,
            )
            self.edges[eid] = edge_state
            self.edge_noise[eid] = 1.0

            self.graph.add_edge(src, dst, edge_id=eid, edge_type=etype)
            if bidirectional:
                self.graph.add_edge(dst, src, edge_id=eid, edge_type=etype)

    @classmethod
    def from_geojson(
        cls,
        data_dir: Path | str,
        include_retail: bool = False,
        active_coastal_edges: list[str] | set[str] | None = None,
    ) -> SupplyNetwork:
        """Construct a validated SupplyNetwork directly from GeoJSON files."""
        ds = load_geojson_entities(data_dir, include_retail=include_retail)
        return cls(ds.node_records, ds.edge_records, active_coastal_edges=active_coastal_edges)

    def sample_edge_noise(
        self,
        rng: np.random.Generator,
        mean_multiplier: float = 1.0,
        sigma: float = 0.0,
        distribution: str = "lognormal",
    ) -> dict[str, float]:
        """Sample edge travel-time noise multipliers ONCE per edge per replication."""
        for eid in sorted(self.edges):
            if sigma <= 0.0 or distribution == "fixed":
                self.edge_noise[eid] = float(mean_multiplier)
            elif distribution == "lognormal":
                mu = math.log(mean_multiplier) - 0.5 * (sigma ** 2)
                self.edge_noise[eid] = float(math.exp(mu + sigma * float(rng.normal())))
            elif distribution == "normal":
                self.edge_noise[eid] = float(max(0.2, mean_multiplier + sigma * float(rng.normal())))
            else:
                raise ValueError(f"Unsupported travel_time_noise distribution '{distribution}'")
        return dict(self.edge_noise)

    def edge_travel_time(
        self,
        edge_id: str,
        vehicle_speed_kmh: float | None = None,
        include_ferry_overhead: bool = False,
    ) -> float:
        """Compute current effective travel time (h) on an active, unblocked edge."""
        edge = self.edges[edge_id]
        if not edge.active:
            raise ValueError(f"Edge {edge_id} is inactive")
        if edge.status == "blocked":
            raise ValueError(f"Edge {edge_id} is blocked")

        if edge.edge_type == "road" and vehicle_speed_kmh is not None:
            speed = min(edge.speed_kmh, float(vehicle_speed_kmh))
        else:
            speed = edge.speed_kmh

        travel_h = (edge.length_km / speed) * edge.delay_multiplier * self.edge_noise[edge_id]
        if include_ferry_overhead and edge.edge_type == "ferry":
            sched_wait = 0.5 * (edge.schedule_interval_h or 0.0)
            turnaround = edge.boarding_turnaround_h * edge.delay_multiplier
            travel_h += sched_wait + turnaround
        return travel_h

    def shortest_path(
        self,
        source: str,
        target: str,
        vehicle_speed_kmh: float | None = None,
        allowed_modes: tuple[str, ...] = ("road", "ferry"),
        allow_ferry: bool = True,
        blocked_nodes: set[str] | None = None,
    ) -> tuple[list[str], list[str], float] | None:
        """Return (node_path, edge_ids, total_time_h) or None if unreachable."""
        if source not in self.nodes or target not in self.nodes:
            return None
        if source == target:
            return ([source], [], 0.0)

        modes = set(allowed_modes)
        if not allow_ferry:
            modes.discard("ferry")
        blocked_set = blocked_nodes or set()

        def _weight(u: str, v: str, attrs: dict[str, Any]) -> float | None:
            if u in blocked_set or v in blocked_set:
                return None
            eid = attrs["edge_id"]
            edge = self.edges[eid]
            if not edge.active or edge.status == "blocked" or edge.edge_type not in modes:
                return None
            if self.nodes[u]["island"] != self.nodes[v]["island"] and edge.edge_type not in (
                "ferry",
                "coastal_shipping",
            ):
                return None
            return self.edge_travel_time(eid, vehicle_speed_kmh=vehicle_speed_kmh, include_ferry_overhead=True)

        try:
            node_path = nx.dijkstra_path(self.graph, source, target, weight=_weight)
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return None

        edge_ids: list[str] = []
        total_time_h = 0.0
        for u, v in zip(node_path[:-1], node_path[1:]):
            eid = self.graph[u][v]["edge_id"]
            edge_ids.append(eid)
            total_time_h += self.edge_travel_time(
                eid, vehicle_speed_kmh=vehicle_speed_kmh, include_ferry_overhead=True
            )
        return (node_path, edge_ids, total_time_h)

    def validate_route(
        self,
        edge_ids: list[str],
        allowed_modes: tuple[str, ...] = ("road", "ferry"),
    ) -> tuple[bool, str | None]:
        """Verify that a sequence of edges is active, unblocked, and obeys water-crossing rules."""
        modes = set(allowed_modes)
        for eid in edge_ids:
            edge = self.edges.get(eid)
            if edge is None:
                return (False, f"unknown edge {eid}")
            if not edge.active:
                return (False, f"inactive edge {eid}")
            if edge.status == "blocked":
                return (False, f"blocked edge {eid}")
            if edge.edge_type not in modes:
                return (False, f"disallowed mode {edge.edge_type} on {eid}")
            if self.nodes[edge.source]["island"] != self.nodes[edge.target]["island"]:
                if edge.edge_type not in ("ferry", "coastal_shipping"):
                    return (False, f"illegal inter-island non-ferry edge {eid}")
        return (True, None)

    def connected_components(
        self,
        allowed_modes: tuple[str, ...] = ("road", "ferry"),
        island: str | None = None,
        active_only: bool = True,
    ) -> list[set[str]]:
        """Return undirected connected components filtered by mode, island, and status."""
        modes = set(allowed_modes)
        sub = nx.Graph()
        for nid, props in self.nodes.items():
            if island is None or props["island"] == island:
                sub.add_node(nid)

        for edge in self.edges.values():
            if active_only and not edge.active:
                continue
            if edge.status == "blocked" or edge.edge_type not in modes:
                continue
            if edge.source in sub and edge.target in sub:
                sub.add_edge(edge.source, edge.target)
        return [set(c) for c in nx.connected_components(sub)]

    def inter_island_edges(self, active_only: bool = True) -> list[EdgeState]:
        """Return edges whose endpoints lie on distinct islands."""
        out: list[EdgeState] = []
        for edge in self.edges.values():
            if active_only and not edge.active:
                continue
            if self.nodes[edge.source]["island"] != self.nodes[edge.target]["island"]:
                out.append(edge)
        return out

    def active_edge_for_pair(self, u: str, v: str) -> EdgeState | None:
        """Return the EdgeState connecting u -> v if present in the directed graph."""
        if not self.graph.has_edge(u, v):
            return None
        eid = self.graph[u][v]["edge_id"]
        return self.edges[eid]

    def nominal_travel_time(
        self,
        source: str,
        target: str,
        allowed_modes: tuple[str, ...] = ("road", "ferry"),
    ) -> float | None:
        """Return nominal (undisrupted, noise-free) shortest travel time (h) between source and target."""
        if source == target:
            return 0.0
        key = (source, target)
        if key in self._nominal_time_cache:
            return self._nominal_time_cache[key]
        modes = set(allowed_modes)

        def _nom_weight(u: str, v: str, attrs: dict[str, Any]) -> float | None:
            edge = self.edges[attrs["edge_id"]]
            if not edge.active or edge.edge_type not in modes:
                return None
            if self.nodes[u]["island"] != self.nodes[v]["island"] and edge.edge_type != "ferry":
                return None
            t_h = edge.length_km / edge.speed_kmh
            if edge.edge_type == "ferry":
                t_h += edge.boarding_turnaround_h + 0.5 * (edge.schedule_interval_h or 0.0)
            return t_h

        try:
            length = float(nx.dijkstra_path_length(self.graph, source, target, weight=_nom_weight))
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            length = None
        self._nominal_time_cache[key] = length
        return length
