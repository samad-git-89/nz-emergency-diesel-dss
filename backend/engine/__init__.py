"""Discrete-event SimPy engine for emergency diesel supply logistics in New Zealand.

All units are standardised:
- Fuel volume: kilolitres (kL)
- Distance: kilometres (km)
- Time: hours (h)
- Speed: kilometres per hour (km/h)
- Cost: New Zealand Dollars (NZD)

This package is the single source of truth for all simulation calculations.
"""

from backend.engine.disruptions import DisruptionManager, DisruptionSpec, sample_duration
from backend.engine.entities import (
    UNLOAD_THROUGHPUT_KL_PER_H,
    CoastalCargo,
    CustomerNode,
    DispatchOrder,
    GeoJSONDataset,
    SimState,
    SupplyNode,
    Tanker,
    ZoneState,
    load_geojson_entities,
)
from backend.engine.kpis import (
    aggregate_simulation_kpis,
    aggregate_timeseries,
    compare_runs,
    compute_cvar90,
    compute_intervention_costs,
    compute_mass_balance,
    compute_mcse,
    compute_replication_kpis,
)
from backend.engine.network import EdgeState, SupplyNetwork
from backend.engine.policies import (
    BINDING_OFS_COMPONENTS,
    DispatchPolicy,
    GreedyPriorityDispatchPolicy,
    OFSTracker,
    OptimizationDispatchPolicy,
    validate_dispatch_feasibility,
)
from backend.engine.runner import (
    SimulationResult,
    load_scenario,
    run_simulation,
    run_single_replication,
)

__all__ = [
    "CoastalCargo",
    "CustomerNode",
    "DispatchOrder",
    "DispatchPolicy",
    "DisruptionManager",
    "DisruptionSpec",
    "EdgeState",
    "GeoJSONDataset",
    "GreedyPriorityDispatchPolicy",
    "OFSTracker",
    "OptimizationDispatchPolicy",
    "SimState",
    "SimulationResult",
    "SupplyNetwork",
    "SupplyNode",
    "Tanker",
    "UNLOAD_THROUGHPUT_KL_PER_H",
    "ZoneState",
    "aggregate_simulation_kpis",
    "aggregate_timeseries",
    "compare_runs",
    "compute_cvar90",
    "compute_intervention_costs",
    "compute_mass_balance",
    "compute_mcse",
    "compute_replication_kpis",
    "load_geojson_entities",
    "load_scenario",
    "run_simulation",
    "run_single_replication",
    "sample_duration",
    "validate_dispatch_feasibility",
]
