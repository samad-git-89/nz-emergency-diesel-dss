"""Spec tests for synthetic New Zealand supply network connectivity and data integrity."""

from __future__ import annotations

from pathlib import Path
import json
import yaml

from backend.engine.entities import load_geojson_entities
from backend.engine.network import SupplyNetwork
from backend.engine.runner import load_scenario

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"


def test_synthetic_node_counts_and_retail_toggle() -> None:
    ds_no_retail = load_geojson_entities(DATA_DIR, include_retail=False)
    ds_with_retail = load_geojson_entities(DATA_DIR, include_retail=True)

    assert len(ds_no_retail.node_records) == 20
    assert len(ds_no_retail.supply_nodes) == 10
    assert len(ds_no_retail.customers) == 10
    assert all(c.tier != "retail" for c in ds_no_retail.customers.values())

    assert len(ds_with_retail.node_records) == 22
    assert len(ds_with_retail.supply_nodes) == 10
    assert len(ds_with_retail.customers) == 12
    assert sum(1 for c in ds_with_retail.customers.values() if c.tier == "retail") == 2


def test_island_road_subgraphs_are_connected_and_never_cross_islands() -> None:
    for include_retail in (False, True):
        net = SupplyNetwork.from_geojson(DATA_DIR, include_retail=include_retail)

        # Zero road edges may connect distinct islands.
        for edge in net.edges.values():
            if edge.edge_type == "road":
                src_island = net.nodes[edge.source]["island"]
                dst_island = net.nodes[edge.target]["island"]
                assert src_island == dst_island, (
                    f"Road edge {edge.edge_id} crosses islands: {src_island} -> {dst_island}"
                )

        # North Island road-only subgraph is 1 connected component covering all NI nodes.
        ni_nodes = {nid for nid, n in net.nodes.items() if n["island"] == "north"}
        ni_comps = net.connected_components(allowed_modes=("road",), island="north")
        assert len(ni_comps) == 1
        assert ni_comps[0] == ni_nodes

        # South Island road-only subgraph is 1 connected component covering all SI nodes.
        si_nodes = {nid for nid, n in net.nodes.items() if n["island"] == "south"}
        si_comps = net.connected_components(allowed_modes=("road",), island="south")
        assert len(si_comps) == 1
        assert si_comps[0] == si_nodes


def test_active_road_and_ferry_graph_is_fully_connected() -> None:
    for include_retail in (False, True):
        net = SupplyNetwork.from_geojson(DATA_DIR, include_retail=include_retail)

        comps = net.connected_components(allowed_modes=("road", "ferry"))
        assert len(comps) == 1
        assert comps[0] == set(net.nodes.keys())

        inter_island_active = net.inter_island_edges(active_only=True)
        assert [e.edge_id for e in inter_island_active] == ["FERRY_COOK_STRAIT"]


def test_coastal_shipping_edges_metadata_and_maritime_access() -> None:
    net = SupplyNetwork.from_geojson(DATA_DIR, include_retail=False)
    coastal_edges = [e for e in net.edges.values() if e.edge_type == "coastal_shipping"]
    assert len(coastal_edges) == 4

    for edge in coastal_edges:
        assert edge.active_by_default is False
        assert edge.active is False
        assert net.nodes[edge.source].get("maritime_access") is True
        assert net.nodes[edge.target].get("maritime_access") is True


def test_every_customer_reachable_from_same_island_import_terminal_by_road() -> None:
    net = SupplyNetwork.from_geojson(DATA_DIR, include_retail=True)
    terminals_by_island = {
        "north": [
            nid for nid, n in net.nodes.items()
            if n["tier"] == "import_terminal" and n["island"] == "north"
        ],
        "south": [
            nid for nid, n in net.nodes.items()
            if n["tier"] == "import_terminal" and n["island"] == "south"
        ],
    }
    assert len(terminals_by_island["north"]) >= 1
    assert len(terminals_by_island["south"]) >= 1

    for nid, n in net.nodes.items():
        if n["tier"] in ("critical_customer", "retail"):
            island = n["island"]
            reachable = any(
                net.shortest_path(term_id, nid, allowed_modes=("road",), allow_ferry=False) is not None
                for term_id in terminals_by_island[island]
            )
            assert reachable, f"Customer {nid} on {island} unreachable by road from any terminal"


def test_zone_references_and_scenario_references_exist() -> None:
    ds = load_geojson_entities(DATA_DIR, include_retail=True)
    with (DATA_DIR / "synthetic_nz_edges.geojson").open("r", encoding="utf-8") as fh:
        raw_edges = {feat["properties"]["edge_id"]: feat["properties"] for feat in json.load(fh)["features"]}

    for nid, node in ds.node_records.items():
        zid = node["zone_id"]
        assert zid in ds.zones, f"Node {nid} references unknown zone {zid}"
        assert ds.zones[zid].island == node["island"]

    scenario_files = [
        DATA_DIR / "scenarios" / "baseline.yaml",
        DATA_DIR / "scenarios" / "north_island_cyclone.yaml",
        DATA_DIR / "scenarios" / "north_island_cyclone_interventions.yaml",
        DATA_DIR / "scenarios" / "alpine_fault_compound.yaml",
        DATA_DIR / "scenarios" / "alpine_fault_compound_interventions.yaml",
    ]
    for path in scenario_files:
        cfg = load_scenario(path)
        for tk in cfg["fleet"]["tankers"]:
            assert tk["home_node"] in ds.node_records
            assert ds.node_records[tk["home_node"]]["island"] == tk["island"]
        for dis in cfg.get("disruptions", []):
            ttype = dis["target_type"]
            tid = dis["target_id"]
            if ttype == "edge":
                assert tid in raw_edges
            elif ttype == "node":
                assert tid in ds.node_records
            elif ttype == "zone":
                assert tid in ds.zones
            else:
                raise AssertionError(f"Unexpected target_type {ttype}")

        interventions = cfg.get("interventions", {})
        for nid in interventions.get("stock_prepositioning", {}).get("allocations_kl", {}):
            assert nid in ds.node_records
        for eid in interventions.get("coastal_shipping", {}).get("edges", []):
            assert eid in raw_edges
            assert raw_edges[eid]["edge_type"] == "coastal_shipping"
        ec_cfg = interventions.get("extra_commercial_tankers", {})
        if "home_node_north" in ec_cfg:
            assert ec_cfg["home_node_north"] in ds.node_records
            assert ds.node_records[ec_cfg["home_node_north"]]["island"] == "north"
        if "home_node_south" in ec_cfg:
            assert ec_cfg["home_node_south"] in ds.node_records
            assert ds.node_records[ec_cfg["home_node_south"]]["island"] == "south"
