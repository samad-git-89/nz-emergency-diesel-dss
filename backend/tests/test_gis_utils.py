"""Tests for GIS ingestion, validation, reprojection, and SupplyNetwork conversion."""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
from pyproj import CRS, Transformer
import pytest
import shapefile

from backend.gis_utils import (
    GISValidationError,
    ingest_geojson,
    ingest_osmnx,
    ingest_shapefile,
    validate_geojson_directory,
)

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"


def _write_geojson(path: Path, features: list[dict], crs_name: str | None = "EPSG:4326") -> None:
    fc: dict = {"type": "FeatureCollection", "features": features}
    if crs_name is not None:
        fc["crs"] = {"type": "name", "properties": {"name": crs_name}}
    path.write_text(json.dumps(fc), encoding="utf-8")


def _sample_two_island_features(crs_name: str = "EPSG:4326") -> tuple[list[dict], list[dict]]:
    nodes_wgs = [
        ("N_AKL", 174.7633, -36.8485, "north", "import_terminal", "Z_NI", True),
        ("N_TRG", 176.1651, -37.6878, "north", "import_terminal", "Z_NI", True),
        ("N_WLG", 174.7762, -41.2865, "north", "import_terminal", "Z_NI", True),
        ("N_PIC", 174.0005, -41.2904, "south", "depot", "Z_SI", True),
    ]
    edges_wgs = [
        ("E_AKL_TRG", "N_AKL", "N_TRG", "road", 210.0, 75.0),
        ("E_TRG_WLG", "N_TRG", "N_WLG", "road", 520.0, 72.0),
        ("E_FERRY", "N_WLG", "N_PIC", "ferry", 92.0, 28.0),
    ]

    tf = (
        Transformer.from_crs(CRS.from_epsg(4326), CRS.from_user_input(crs_name), always_xy=True)
        if crs_name != "EPSG:4326"
        else None
    )
    coords_map: dict[str, tuple[float, float]] = {}
    node_feats: list[dict] = []
    for nid, lon, lat, isl, tier, zid, maritime in nodes_wgs:
        x, y = tf.transform(lon, lat) if tf is not None else (lon, lat)
        coords_map[nid] = (x, y)
        node_feats.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [x, y]},
                "properties": {
                    "node_id": nid,
                    "island": isl,
                    "tier": tier,
                    "zone_id": zid,
                    "maritime_access": maritime,
                },
            }
        )

    edge_feats: list[dict] = []
    for eid, u, v, etype, length_km, speed_kmh in edges_wgs:
        edge_feats.append(
            {
                "type": "Feature",
                "geometry": {"type": "LineString", "coordinates": [list(coords_map[u]), list(coords_map[v])]},
                "properties": {
                    "edge_id": eid,
                    "source": u,
                    "target": v,
                    "edge_type": etype,
                    "length_km": length_km,
                    "speed_kmh": speed_kmh,
                    "bidirectional": True,
                    "active_by_default": True,
                },
            }
        )
    return node_feats, edge_feats


def test_ingest_synthetic_geojson_valid_and_nzta_warning() -> None:
    net, report = ingest_geojson(
        DATA_DIR / "synthetic_nz_nodes.geojson",
        DATA_DIR / "synthetic_nz_edges.geojson",
        DATA_DIR / "synthetic_nz_zones.geojson",
        include_retail=False,
    )
    assert report.valid is True
    assert report.crs == "EPSG:4326"
    assert report.node_count == 20
    assert report.edge_count == 27
    assert report.zone_count == 6
    assert report.connected_components_by_island == {"north": 1, "south": 1}
    assert any("NZTA National Road Centreline" in w for w in report.warnings)
    assert "FERRY_COOK_STRAIT" in net.edges

    summary = validate_geojson_directory(DATA_DIR)
    assert summary["valid"] is True
    assert summary["errors"] == []


def test_geojson_reprojects_nztm2000_epsg2193_to_wgs84(tmp_path: Path) -> None:
    node_feats, edge_feats = _sample_two_island_features(crs_name="EPSG:2193")
    n_path = tmp_path / "nodes_2193.geojson"
    e_path = tmp_path / "edges_2193.geojson"
    _write_geojson(n_path, node_feats, crs_name="EPSG:2193")
    _write_geojson(e_path, edge_feats, crs_name="EPSG:2193")

    net, report = ingest_geojson(n_path, e_path)
    assert report.valid is True
    assert "2193" in report.original_crs
    assert report.crs == "EPSG:4326"
    akl_lon, akl_lat = net.nodes["N_AKL"]["coords"]
    assert abs(akl_lon - 174.7633) < 1e-3
    assert abs(akl_lat - (-36.8485)) < 1e-3


def test_rejects_projected_coords_claimed_as_wgs84(tmp_path: Path) -> None:
    node_feats, edge_feats = _sample_two_island_features(crs_name="EPSG:2193")
    n_path = tmp_path / "nodes_bad_crs.geojson"
    e_path = tmp_path / "edges_bad_crs.geojson"
    _write_geojson(n_path, node_feats, crs_name="EPSG:4326")
    _write_geojson(e_path, edge_feats, crs_name="EPSG:4326")

    with pytest.raises(GISValidationError) as exc_info:
        ingest_geojson(n_path, e_path)
    assert any("outside WGS84 bounds" in err for err in exc_info.value.report.errors)


def test_rejects_road_edge_crossing_islands_without_ferry(tmp_path: Path) -> None:
    node_feats, edge_feats = _sample_two_island_features(crs_name="EPSG:4326")
    # Convert Cook Strait ferry into an illegal inter-island road edge.
    edge_feats[2]["properties"]["edge_type"] = "road"
    n_path = tmp_path / "nodes.geojson"
    e_path = tmp_path / "edges.geojson"
    _write_geojson(n_path, node_feats)
    _write_geojson(e_path, edge_feats)

    with pytest.raises(GISValidationError) as exc_info:
        ingest_geojson(n_path, e_path)
    assert any("without a ferry" in err for err in exc_info.value.report.errors)


def test_rejects_invalid_geometry_duplicates_and_disconnected_network(tmp_path: Path) -> None:
    node_feats, edge_feats = _sample_two_island_features(crs_name="EPSG:4326")

    # 1. Duplicate coordinates with distinct IDs + bad edge geometry + disconnected road.
    node_feats.append(
        {
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": list(node_feats[0]["geometry"]["coordinates"])},
            "properties": {
                "node_id": "N_AKL_DUP",
                "island": "north",
                "tier": "depot",
                "zone_id": "Z_NI",
            },
        }
    )
    node_feats.append(
        {
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [175.28, -37.78]},
            "properties": {
                "node_id": "N_ISO_HAM",
                "island": "north",
                "tier": "depot",
                "zone_id": "Z_NI",
            },
        }
    )
    edge_feats[0]["geometry"] = {"type": "Point", "coordinates": [174.76, -36.85]}

    n_path = tmp_path / "nodes.geojson"
    e_path = tmp_path / "edges.geojson"
    _write_geojson(n_path, node_feats)
    _write_geojson(e_path, edge_feats)

    with pytest.raises(GISValidationError) as exc_info:
        ingest_geojson(n_path, e_path)
    errors = exc_info.value.report.errors
    assert any("Duplicate node coordinates" in err for err in errors)
    assert any("invalid geometry type" in err for err in errors)
    assert any("disconnected" in err.lower() for err in errors)


def test_rejects_nzta_file_bundled_in_data_dir(tmp_path: Path) -> None:
    node_feats, edge_feats = _sample_two_island_features(crs_name="EPSG:4326")
    n_path = tmp_path / "nodes.geojson"
    e_path = tmp_path / "edges.geojson"
    _write_geojson(n_path, node_feats)
    _write_geojson(e_path, edge_feats)
    (tmp_path / "nzta_national_road_centreline.geojson").write_text("{}", encoding="utf-8")

    with pytest.raises(GISValidationError) as exc_info:
        ingest_geojson(n_path, e_path)
    assert any("NZTA National Road Centreline" in err for err in exc_info.value.report.errors)


def test_ingest_shapefile_with_prj_reprojection_and_missing_prj_error(tmp_path: Path) -> None:
    node_feats, edge_feats = _sample_two_island_features(crs_name="EPSG:2193")
    n_shp = tmp_path / "nodes.shp"
    e_shp = tmp_path / "edges.shp"

    with shapefile.Writer(str(n_shp), shapeType=shapefile.POINT) as nw:
        nw.field("node_id", "C", size=32)
        nw.field("island", "C", size=16)
        nw.field("tier", "C", size=24)
        nw.field("zone_id", "C", size=16)
        nw.field("maritime_a", "N", decimal=0)
        for feat in node_feats:
            x, y = feat["geometry"]["coordinates"]
            p = feat["properties"]
            nw.point(x, y)
            nw.record(p["node_id"], p["island"], p["tier"], p["zone_id"], int(p["maritime_access"]))

    # Note: shapefile field names truncate at 10 chars; give nodes explicit maritime_access via GeoJSON or test road/ferry.
    with shapefile.Writer(str(e_shp), shapeType=shapefile.POLYLINE) as ew:
        ew.field("edge_id", "C", size=32)
        ew.field("source", "C", size=32)
        ew.field("target", "C", size=32)
        ew.field("edge_type", "C", size=20)
        ew.field("length_km", "F", decimal=3)
        ew.field("speed_kmh", "F", decimal=3)
        for feat in edge_feats:
            coords = feat["geometry"]["coordinates"]
            p = feat["properties"]
            ew.line([coords])
            ew.record(
                p["edge_id"],
                p["source"],
                p["target"],
                p["edge_type"],
                p["length_km"],
                p["speed_kmh"],
            )

    # Missing .prj must raise validation error unless caller overrides source_crs.
    with pytest.raises(GISValidationError) as exc_info:
        ingest_shapefile(n_shp, e_shp)
    assert any(".prj CRS" in err for err in exc_info.value.report.errors)

    # Write valid EPSG:2193 WKT into .prj files and verify reprojection succeeds.
    wkt_2193 = CRS.from_epsg(2193).to_wkt("WKT1_ESRI")
    (tmp_path / "nodes.prj").write_text(wkt_2193, encoding="utf-8")
    (tmp_path / "edges.prj").write_text(wkt_2193, encoding="utf-8")

    net, report = ingest_shapefile(n_shp, e_shp)
    assert report.valid is True
    assert report.source_format == "shapefile"
    assert report.crs == "EPSG:4326"
    lon, lat = net.nodes["N_WLG"]["coords"]
    assert abs(lon - 174.7762) < 1e-3
    assert abs(lat - (-41.2865)) < 1e-3


def test_ingest_osmnx_graph_odbl_warning_and_island_crossing_rejection() -> None:
    g = nx.MultiDiGraph(crs="EPSG:4326")
    g.add_node("1", x=174.7633, y=-36.8485, tier="import_terminal", zone_id="Z_NI")
    g.add_node("2", x=175.2793, y=-37.7870, tier="depot", zone_id="Z_NI")
    g.add_edge("1", "2", length=125000.0, maxspeed="80 km/h", highway="trunk")

    net, report = ingest_osmnx(g)
    assert report.valid is True
    assert report.source_format == "osmnx"
    assert any("ODbL" in w for w in report.warnings)
    assert any("NZTA National Road Centreline" in w for w in report.warnings)
    assert net.nodes["1"]["island"] == "north"
    assert len(net.edges) == 1

    # Add a South Island node joined by a non-ferry OSMnx road edge -> must reject.
    g.add_node("3", x=172.6362, y=-43.5321, tier="depot", zone_id="Z_SI")
    g.add_edge("2", "3", length=700000.0, maxspeed="80 km/h")
    with pytest.raises(GISValidationError) as exc_info:
        ingest_osmnx(g)
    assert any("without a ferry" in err for err in exc_info.value.report.errors)
