"""Supply chain entities, state containers, and GeoJSON loader.

All units are standardised:
- Fuel volume: kilolitres (kL)
- Distance: kilometres (km)
- Time: hours (h)
- Speed: kilometres per hour (km/h)
- Cost: New Zealand Dollars (NZD)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import json

import simpy

UNLOAD_THROUGHPUT_KL_PER_H: float = 60.0
SUPPLY_TIERS: tuple[str, ...] = ("import_terminal", "bulk_storage", "regional_depot")
DEMAND_TIERS: tuple[str, ...] = ("critical_customer", "retail")


@dataclass
class ZoneState:
    """Regional zone state tracking electricity and telecom availability."""

    zone_id: str
    name: str
    island: str
    electricity_available: bool = True
    telecom_available: bool = True
    telecom_dispatch_delay_h: float = 0.0


@dataclass
class SupplyNode:
    """Supply-tier node: import terminal, bulk storage, or regional depot."""

    node_id: str
    name: str
    tier: str
    zone_id: str
    island: str
    storage_capacity_kl: float
    initial_stock_kl: float
    stock_kl: float
    loading_bays: int = 1
    bay_throughput_kl_per_h: float = 40.0
    has_backup_power: bool = True
    ship_resupply_interval_h: float | None = None
    ship_resupply_qty_kl: float = 0.0
    maritime_access: bool = False
    ferry_terminal: bool = False
    port_outage: bool = False
    bay_resource: simpy.Resource | None = None
    bay_wait_h: float = 0.0
    stock_zero_hours: float = 0.0
    coords: tuple[float, float] = (0.0, 0.0)

    def ullage_kl(self) -> float:
        """Available tank headroom in kL."""
        return max(0.0, self.storage_capacity_kl - self.stock_kl)


@dataclass
class CustomerNode:
    """Demand-tier node: critical customer or optional retail forecourt."""

    node_id: str
    name: str
    tier: str
    sector: str
    priority_tier: int
    zone_id: str
    island: str
    hourly_demand_kl: float
    power_outage_demand_multiplier: float
    storage_capacity_kl: float
    initial_stock_kl: float
    stock_kl: float
    demanded_kl: float = 0.0
    consumed_kl: float = 0.0
    unmet_demand_kl: float = 0.0
    stockout_hours: float = 0.0
    first_delivery_h: float | None = None
    first_post_onset_delivery_h: float | None = None
    coords: tuple[float, float] = (0.0, 0.0)

    def ullage_kl(self) -> float:
        """Available on-site tank headroom in kL."""
        return max(0.0, self.storage_capacity_kl - self.stock_kl)

    def effective_demand_rate(self, zone: ZoneState | None) -> float:
        """Current hourly consumption rate (kL/h), accounting for zone electricity outage."""
        if zone is not None and not zone.electricity_available:
            return self.hourly_demand_kl * self.power_outage_demand_multiplier
        return self.hourly_demand_kl


@dataclass
class Tanker:
    """Road tanker resource with tank capacity, cruise speed, and driver duty tracking."""

    tanker_id: str
    home_node: str
    current_node: str
    island: str
    capacity_kl: float
    speed_kmh: float
    available_from_h: float = 0.0
    cargo_kl: float = 0.0
    duty_h: float = 0.0
    status: str = "idle"
    active_h: float = 0.0
    rest_h: float = 0.0
    trips_completed: int = 0
    cross_island_transits: int = 0
    is_extra_commercial: bool = False
    is_nzdf: bool = False
    target_node: str | None = None
    origin_node: str | None = None
    resting_for_customer: str | None = None
    transit_from: str | None = None
    transit_to: str | None = None
    transit_edge_id: str | None = None
    transit_start_h: float = 0.0
    transit_end_h: float = 0.0


@dataclass
class CoastalCargo:
    """Bulk diesel cargo currently aboard a coastal shipping vessel."""

    cargo_id: str
    edge_id: str
    source_node: str
    target_node: str
    cargo_kl: float
    status: str = "in_transit"


@dataclass
class DispatchOrder:
    """Validated tanker dispatch instruction returned by a DispatchPolicy."""

    order_id: str
    tanker_id: str
    origin_node: str
    destination_node: str
    qty_kl: float
    reposition_path: list[str]
    reposition_edges: list[str]
    delivery_path: list[str]
    delivery_edges: list[str]
    estimated_trip_h: float
    priority_tier: int
    is_depot_replenishment: bool = False
    created_at_h: float = 0.0
    telecom_delay_h: float = 0.0


@dataclass
class SimState:
    """Mutable simulation world state for a single replication."""

    zones: dict[str, ZoneState]
    supply_nodes: dict[str, SupplyNode]
    customers: dict[str, CustomerNode]
    tankers: dict[str, Tanker]
    coastal_cargos: dict[str, CoastalCargo]
    initial_supply_kl: float
    initial_customer_kl: float
    ship_resupply_kl: float = 0.0
    current_time_h: float = 0.0
    horizon_h: float = 96.0
    pending_inbound_kl: dict[str, float] = field(default_factory=dict)

    def is_node_pumping_operational(self, node_id: str) -> bool:
        """Return True if a supply node can pump/load diesel at the current state."""
        node = self.supply_nodes.get(node_id)
        if node is None or node.port_outage:
            return False
        if node.has_backup_power:
            return True
        zone = self.zones.get(node.zone_id)
        return zone.electricity_available if zone is not None else True

    def mass_balance_components(self) -> dict[str, float]:
        """Return exact diesel conservation quantities and absolute discrepancy in kL."""
        supply_stock_kl = sum(n.stock_kl for n in self.supply_nodes.values())
        customer_stock_kl = sum(c.stock_kl for c in self.customers.values())
        in_transit_kl = sum(t.cargo_kl for t in self.tankers.values()) + sum(
            cc.cargo_kl for cc in self.coastal_cargos.values()
        )
        consumed_kl = sum(c.consumed_kl for c in self.customers.values())
        lhs_kl = supply_stock_kl + customer_stock_kl + in_transit_kl + consumed_kl
        rhs_kl = self.initial_supply_kl + self.initial_customer_kl + self.ship_resupply_kl
        return {
            "supply_stock_kl": supply_stock_kl,
            "customer_stock_kl": customer_stock_kl,
            "in_transit_kl": in_transit_kl,
            "consumed_kl": consumed_kl,
            "initial_supply_kl": self.initial_supply_kl,
            "initial_customer_kl": self.initial_customer_kl,
            "ship_resupply_kl": self.ship_resupply_kl,
            "lhs_kl": lhs_kl,
            "rhs_kl": rhs_kl,
            "abs_error_kl": abs(lhs_kl - rhs_kl),
        }


@dataclass
class GeoJSONDataset:
    """Parsed entities and raw records loaded from GeoJSON files."""

    zones: dict[str, ZoneState]
    supply_nodes: dict[str, SupplyNode]
    customers: dict[str, CustomerNode]
    node_records: dict[str, dict[str, Any]]
    edge_records: list[dict[str, Any]]


def load_geojson_entities(data_dir: Path | str, include_retail: bool = False) -> GeoJSONDataset:
    """Load zones, supply nodes, customers, and edge records from GeoJSON files."""
    base = Path(data_dir)
    with (base / "synthetic_nz_zones.geojson").open("r", encoding="utf-8") as fh:
        zones_fc = json.load(fh)
    with (base / "synthetic_nz_nodes.geojson").open("r", encoding="utf-8") as fh:
        nodes_fc = json.load(fh)
    with (base / "synthetic_nz_edges.geojson").open("r", encoding="utf-8") as fh:
        edges_fc = json.load(fh)

    zones: dict[str, ZoneState] = {}
    for feat in zones_fc.get("features", []):
        props = feat["properties"]
        zid = str(props["zone_id"])
        zones[zid] = ZoneState(
            zone_id=zid,
            name=str(props.get("name", zid)),
            island=str(props["island"]),
            electricity_available=bool(props.get("baseline_electricity_available", True)),
            telecom_available=bool(props.get("baseline_telecom_available", True)),
            telecom_dispatch_delay_h=0.0,
        )

    supply_nodes: dict[str, SupplyNode] = {}
    customers: dict[str, CustomerNode] = {}
    node_records: dict[str, dict[str, Any]] = {}

    for feat in nodes_fc.get("features", []):
        props = dict(feat["properties"])
        tier = str(props["tier"])
        if tier == "retail" and not include_retail:
            continue

        nid = str(props["node_id"])
        coords_raw = feat.get("geometry", {}).get("coordinates", [0.0, 0.0])
        coords = (float(coords_raw[0]), float(coords_raw[1]))
        props["coords"] = coords
        node_records[nid] = props

        if tier in SUPPLY_TIERS:
            init_stock = float(props["initial_stock_kl"])
            supply_nodes[nid] = SupplyNode(
                node_id=nid,
                name=str(props.get("name", nid)),
                tier=tier,
                zone_id=str(props["zone_id"]),
                island=str(props["island"]),
                storage_capacity_kl=float(props["storage_capacity_kl"]),
                initial_stock_kl=init_stock,
                stock_kl=init_stock,
                loading_bays=int(props.get("loading_bays", 1)),
                bay_throughput_kl_per_h=float(props.get("bay_throughput_kl_per_h", 40.0)),
                has_backup_power=bool(props.get("has_backup_power", True)),
                ship_resupply_interval_h=(
                    float(props["ship_resupply_interval_h"])
                    if props.get("ship_resupply_interval_h") is not None
                    else None
                ),
                ship_resupply_qty_kl=float(props.get("ship_resupply_qty_kl", 0.0)),
                maritime_access=bool(props.get("maritime_access", False)),
                ferry_terminal=bool(props.get("ferry_terminal", False)),
                coords=coords,
            )
        elif tier in DEMAND_TIERS:
            init_stock = float(props["initial_stock_kl"])
            customers[nid] = CustomerNode(
                node_id=nid,
                name=str(props.get("name", nid)),
                tier=tier,
                sector=str(props.get("sector", tier)),
                priority_tier=int(props["priority_tier"]),
                zone_id=str(props["zone_id"]),
                island=str(props["island"]),
                hourly_demand_kl=float(props["hourly_demand_kl"]),
                power_outage_demand_multiplier=float(props.get("power_outage_demand_multiplier", 1.0)),
                storage_capacity_kl=float(props["storage_capacity_kl"]),
                initial_stock_kl=init_stock,
                stock_kl=init_stock,
                coords=coords,
            )
        else:
            raise ValueError(f"Unknown node tier '{tier}' on node {nid}")

    edge_records: list[dict[str, Any]] = []
    for feat in edges_fc.get("features", []):
        props = dict(feat["properties"])
        if str(props["source"]) in node_records and str(props["target"]) in node_records:
            edge_records.append(props)

    return GeoJSONDataset(
        zones=zones,
        supply_nodes=supply_nodes,
        customers=customers,
        node_records=node_records,
        edge_records=edge_records,
    )
