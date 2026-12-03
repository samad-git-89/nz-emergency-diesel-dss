"""GIS ingestion, validation, and network construction utilities.

Supports GeoJSON, ESRI Shapefile, and OSMnx NetworkX/GraphML extracts, validates CRS,
geometry types, duplicate nodes, required attributes, network connectivity, and the
inter-island water-crossing invariant before constructing a ``SupplyNetwork``.

Licensing Note:
- OSMnx / OpenStreetMap road extracts carry Open Database License (ODbL) attribution
  requirements.
- NZTA National Road Centreline data must NOT be bundled inside ``/data``; keep external
  licensed downloads out of the repository (e.g., ignored local cache) and pass paths
  explicitly at runtime.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Callable

import networkx as nx
from pyproj import CRS, Transformer
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, shape
from shapely import wkt as shapely_wkt

from backend.engine.network import SupplyNetwork, VALID_EDGE_TYPES

NZTA_WARNING = (
    "NZTA National Road Centreline data must not be bundled in /data; keep external downloads "
    "out of the repository and validate paths explicitly."
)
OSMNX_ODBL_WARNING = (
    "OSMnx / OpenStreetMap extracts are governed by the Open Database License (ODbL 1.0); "
    "preserve OSM attribution and do not redistribute restricted third-party layers."
)

FORBIDDEN_NZTA_TOKENS: tuple[str, ...] = (
    "nzta",
    "national_road_centreline",
    "road_centreline",
    "nz_state_highways_official",
)

REQUIRED_NODE_ATTRS: tuple[str, ...] = ("node_id", "island", "tier", "zone_id")
REQUIRED_EDGE_ATTRS: tuple[str, ...] = (
    "edge_id",
    "source",
    "target",
    "edge_type",
    "length_km",
    "speed_kmh",
)


@dataclass
class GISValidationReport:
    """Structured validation and ingestion report for GIS datasets."""

    valid: bool
    source_format: str
    original_crs: str
    crs: str = "EPSG:4326"
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    node_count: int = 0
    edge_count: int = 0
    zone_count: int = 0
    connected_components_by_island: dict[str, int] = field(default_factory=dict)
    node_records: dict[str, dict[str, Any]] = field(default_factory=dict, repr=False)
    edge_records: list[dict[str, Any]] = field(default_factory=list, repr=False)

    def to_dict(self) -> dict[str, Any]:
        """Serialize metadata and diagnostics (without full entity payloads) for API responses."""
        return {
            "valid": bool(self.valid),
            "source_format": self.source_format,
            "original_crs": self.original_crs,
            "crs": self.crs,
            "node_count": int(self.node_count),
            "edge_count": int(self.edge_count),
            "zone_count": int(self.zone_count),
            "connected_components_by_island": dict(self.connected_components_by_island),
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }


class GISValidationError(ValueError):
    """Raised when GIS validation detects one or more blocking errors."""

    def __init__(self, report: GISValidationReport) -> None:
        self.report = report
        msg = "; ".join(report.errors) if report.errors else "GIS validation failed."
        super().__init__(msg)


def _check_nzta_bundling(data_dir: Path | None, errors: list[str], warnings: list[str]) -> None:
    """Emit the mandatory NZTA non-bundling warning and flag matching files in ``/data``."""
    warnings.append(NZTA_WARNING)
    if data_dir is None or not data_dir.exists():
        return
    for path in sorted(data_dir.rglob("*")):
        if not path.is_file():
            continue
        lower_name = path.name.lower()
        if any(token in lower_name for token in FORBIDDEN_NZTA_TOKENS):
            errors.append(
                f"Prohibited NZTA National Road Centreline asset detected in '{path}'; "
                "NZTA centreline data must not be bundled in /data."
            )


def _parse_crs(crs_input: Any, errors: list[str], label: str) -> CRS | None:
    """Parse a CRS specification with pyproj, appending an error if invalid."""
    if crs_input is None or str(crs_input).strip() == "":
        errors.append(f"Missing CRS definition for {label}.")
        return None
    try:
        return CRS.from_user_input(crs_input)
    except Exception as exc:  # pragma: no cover - defensive wrapper
        errors.append(f"Invalid CRS for {label} ({crs_input!r}): {exc}")
        return None


def _reproject_geom(geom: Any, transformer: Transformer | None) -> Any:
    """Reproject a Shapely Point, LineString, or Polygon/MultiPolygon via pyproj."""
    if transformer is None or geom is None:
        return geom
    if isinstance(geom, Point):
        x, y = transformer.transform(geom.x, geom.y)
        return Point(float(x), float(y))
    if isinstance(geom, LineString):
        pts = [transformer.transform(float(c[0]), float(c[1])) for c in geom.coords]
        return LineString([(float(x), float(y)) for x, y in pts])
    if isinstance(geom, Polygon):
        ext = [transformer.transform(float(c[0]), float(c[1])) for c in geom.exterior.coords]
        holes = [
            [transformer.transform(float(c[0]), float(c[1])) for c in ring.coords]
            for ring in geom.interiors
        ]
        return Polygon(ext, holes)
    if isinstance(geom, MultiPolygon):
        return MultiPolygon([_reproject_geom(poly, transformer) for poly in geom.geoms])
    return geom


def _coords_in_wgs84_bounds(lon: float, lat: float) -> bool:
    return (
        isinstance(lon, (int, float))
        and isinstance(lat, (int, float))
        and not (lon != lon or lat != lat)  # NaN guard
        and -180.0 <= float(lon) <= 180.0
        and -90.0 <= float(lat) <= 90.0
    )


def _build_transformer(
    src_crs: CRS | None,
    target_crs: CRS,
    errors: list[str],
) -> Transformer | None:
    if src_crs is None or src_crs == target_crs:
        return None
    try:
        return Transformer.from_crs(src_crs, target_crs, always_xy=True)
    except Exception as exc:
        errors.append(f"Unable to build CRS transformer from '{src_crs}' to 'EPSG:4326': {exc}")
        return None


def _extract_geojson_crs(fc: dict[str, Any], default_crs: str | None = "EPSG:4326") -> str | None:
    """Extract CRS string from a GeoJSON FeatureCollection or fall back cleanly."""
    crs_obj = fc.get("crs")
    if isinstance(crs_obj, dict):
        props = crs_obj.get("properties")
        if isinstance(props, dict) and props.get("name"):
            return str(props["name"])
    return default_crs


def validate_and_build_network(
    raw_nodes: list[dict[str, Any]],
    raw_edges: list[dict[str, Any]],
    raw_zones: list[dict[str, Any]] | None = None,
    *,
    source_format: str,
    original_crs: str = "EPSG:4326",
    data_dir_for_license_check: Path | None = None,
    require_zone_polygons: bool = False,
    require_connected: bool = True,
    require_node_attrs: tuple[str, ...] = REQUIRED_NODE_ATTRS,
    require_edge_attrs: tuple[str, ...] = REQUIRED_EDGE_ATTRS,
    extra_warnings: list[str] | None = None,
    extra_errors: list[str] | None = None,
    active_coastal_edges: list[str] | set[str] | None = None,
) -> tuple[SupplyNetwork, GISValidationReport]:
    """Validate normalized geometries and records and build a ``SupplyNetwork``."""
    errors: list[str] = list(extra_errors or [])
    warnings: list[str] = list(extra_warnings or [])

    _check_nzta_bundling(data_dir_for_license_check, errors, warnings)

    target_crs = CRS.from_epsg(4326)
    src_crs = _parse_crs(original_crs, errors, f"{source_format} dataset")
    transformer = _build_transformer(src_crs, target_crs, errors)
    src_crs_str = src_crs.to_string() if src_crs is not None else str(original_crs)

    # Validate optional zone polygons first.
    zone_count = 0
    for idx, zrec in enumerate(raw_zones or []):
        props = dict(zrec.get("properties", {}))
        geom = zrec.get("geometry")
        zid = props.get("zone_id") or f"zone[{idx}]"
        if not props.get("zone_id"):
            errors.append(f"Zone feature {idx} is missing required attribute 'zone_id'.")
        if not isinstance(geom, (Polygon, MultiPolygon)):
            errors.append(
                f"Zone '{zid}' has invalid geometry type '{type(geom).__name__}'; "
                "expected Polygon or MultiPolygon."
            )
            continue
        geom_wgs = _reproject_geom(geom, transformer)
        if geom_wgs.is_empty or not geom_wgs.is_valid:
            errors.append(f"Zone '{zid}' geometry is empty or invalid.")
            continue
        zone_count += 1

    if require_zone_polygons and zone_count == 0:
        errors.append("Zones dataset contains no valid zone polygons.")

    # Validate nodes: required attributes, geometry, duplicate IDs, duplicate coordinates.
    node_records: dict[str, dict[str, Any]] = {}
    seen_coords: dict[tuple[float, float], str] = {}

    for idx, nrec in enumerate(raw_nodes):
        props = dict(nrec.get("properties", {}))
        geom = nrec.get("geometry")
        nid_raw = props.get("node_id")
        nid = str(nid_raw) if nid_raw is not None and str(nid_raw).strip() != "" else ""

        missing = [
            attr
            for attr in require_node_attrs
            if props.get(attr) is None or str(props.get(attr)).strip() == ""
        ]
        if missing:
            label = nid or f"node[{idx}]"
            errors.append(f"Node '{label}' missing required attributes: {', '.join(missing)}.")

        if nid:
            if nid in node_records:
                errors.append(f"Duplicate node_id detected: '{nid}'.")
                continue
        else:
            continue

        if not isinstance(geom, Point):
            errors.append(
                f"Node '{nid}' has invalid geometry type '{type(geom).__name__}'; expected Point."
            )
            continue

        geom_wgs = _reproject_geom(geom, transformer)
        if geom_wgs.is_empty or not geom_wgs.is_valid:
            errors.append(f"Node '{nid}' Point geometry is empty or invalid.")
            continue

        lon = float(geom_wgs.x)
        lat = float(geom_wgs.y)
        if not _coords_in_wgs84_bounds(lon, lat):
            errors.append(
                f"Node '{nid}' coordinates ({lon}, {lat}) are outside WGS84 bounds; "
                "verify CRS metadata (projected units cannot be tagged as EPSG:4326)."
            )
            continue

        coord_key = (round(lon, 6), round(lat, 6))
        if coord_key in seen_coords:
            errors.append(
                f"Duplicate node coordinates {coord_key} shared by nodes "
                f"'{seen_coords[coord_key]}' and '{nid}'."
            )
            continue
        seen_coords[coord_key] = nid

        island = str(props.get("island", "")).lower()
        if island not in {"north", "south"}:
            errors.append(f"Node '{nid}' has invalid island '{island}'; expected 'north' or 'south'.")

        props["node_id"] = nid
        props["island"] = island
        props["lon"] = lon
        props["lat"] = lat
        props["coords"] = (lon, lat)
        node_records[nid] = props

    # Validate edges: required attributes, geometry, duplicate IDs, endpoints, water crossing.
    edge_records: list[dict[str, Any]] = []
    seen_edge_ids: set[str] = set()

    for idx, erec in enumerate(raw_edges):
        props = dict(erec.get("properties", {}))
        geom = erec.get("geometry")
        eid_raw = props.get("edge_id")
        eid = str(eid_raw) if eid_raw is not None and str(eid_raw).strip() != "" else ""

        missing = [
            attr
            for attr in require_edge_attrs
            if props.get(attr) is None or str(props.get(attr)).strip() == ""
        ]
        if missing:
            label = eid or f"edge[{idx}]"
            errors.append(f"Edge '{label}' missing required attributes: {', '.join(missing)}.")

        if not eid:
            continue
        if eid in seen_edge_ids:
            errors.append(f"Duplicate edge_id detected: '{eid}'.")
            continue
        seen_edge_ids.add(eid)

        if not isinstance(geom, LineString):
            errors.append(
                f"Edge '{eid}' has invalid geometry type '{type(geom).__name__}'; expected LineString."
            )
            continue

        geom_wgs = _reproject_geom(geom, transformer)
        if geom_wgs.is_empty or not geom_wgs.is_valid or len(geom_wgs.coords) < 2:
            errors.append(f"Edge '{eid}' LineString geometry is empty, invalid, or has < 2 vertices.")
            continue

        for cx, cy in [(c[0], c[1]) for c in geom_wgs.coords]:
            if not _coords_in_wgs84_bounds(float(cx), float(cy)):
                errors.append(
                    f"Edge '{eid}' contains out-of-range coordinates ({cx}, {cy}) for EPSG:4326."
                )
                break

        src = str(props.get("source", ""))
        dst = str(props.get("target", ""))
        if src == dst and src != "":
            errors.append(f"Edge '{eid}' is a self-loop on node '{src}'.")
        if src not in node_records or dst not in node_records:
            errors.append(f"Edge '{eid}' references unknown endpoint node(s): ({src!r}, {dst!r}).")
            continue

        etype = str(props.get("edge_type", ""))
        if etype not in VALID_EDGE_TYPES:
            errors.append(
                f"Edge '{eid}' has invalid edge_type '{etype}'; expected one of {VALID_EDGE_TYPES}."
            )
            continue

        src_island = node_records[src]["island"]
        dst_island = node_records[dst]["island"]
        if etype == "road" and src_island != dst_island:
            errors.append(
                f"Road edge '{eid}' crosses between islands ({src_island} -> {dst_island}) "
                "without a ferry."
            )

        if etype == "coastal_shipping":
            if not node_records[src].get("maritime_access", False) or not node_records[dst].get(
                "maritime_access", False
            ):
                errors.append(
                    f"Coastal shipping edge '{eid}' requires maritime_access=True at both endpoints."
                )

        try:
            length_km = float(props["length_km"])
            speed_kmh = float(props["speed_kmh"])
            if length_km <= 0.0 or speed_kmh <= 0.0:
                errors.append(f"Edge '{eid}' must have positive length_km and speed_kmh.")
        except (KeyError, TypeError, ValueError):
            errors.append(f"Edge '{eid}' has non-numeric length_km or speed_kmh.")
            continue

        props["edge_id"] = eid
        props["source"] = src
        props["target"] = dst
        props["edge_type"] = etype
        props["length_km"] = length_km
        props["speed_kmh"] = speed_kmh
        edge_records.append(props)

    # Connectivity checks by island on active road edges.
    components_by_island: dict[str, int] = {}
    for island in ("north", "south"):
        isl_nodes = [nid for nid, props in node_records.items() if props.get("island") == island]
        if not isl_nodes:
            continue
        g = nx.Graph()
        g.add_nodes_from(isl_nodes)
        for edge in edge_records:
            if edge["edge_type"] != "road":
                continue
            if not bool(edge.get("active_by_default", True)):
                continue
            u, v = edge["source"], edge["target"]
            if u in g and v in g:
                g.add_edge(u, v)
        n_comp = nx.number_connected_components(g)
        components_by_island[island] = int(n_comp)
        if require_connected and n_comp > 1:
            comps = [sorted(list(c)) for c in nx.connected_components(g)]
            errors.append(
                f"{island.title()} Island road network is disconnected ({n_comp} components): {comps}"
            )

    if require_connected and not node_records:
        errors.append("Dataset contains zero valid nodes.")
    if require_connected and not edge_records:
        errors.append("Dataset contains zero valid edges.")

    report = GISValidationReport(
        valid=len(errors) == 0,
        source_format=source_format,
        original_crs=src_crs_str,
        crs="EPSG:4326",
        errors=errors,
        warnings=warnings,
        node_count=len(node_records),
        edge_count=len(edge_records),
        zone_count=zone_count,
        connected_components_by_island=components_by_island,
        node_records=node_records,
        edge_records=edge_records,
    )

    if not report.valid:
        raise GISValidationError(report)

    network = SupplyNetwork(
        node_records=node_records,
        edge_records=edge_records,
        active_coastal_edges=active_coastal_edges,
    )
    return network, report


def _geojson_features_to_raw(fc: dict[str, Any]) -> tuple[list[dict[str, Any]], str | None]:
    crs_name = _extract_geojson_crs(fc)
    items: list[dict[str, Any]] = []
    for feat in fc.get("features", []):
        props = dict(feat.get("properties") or {})
        geom_raw = feat.get("geometry")
        geom = shape(geom_raw) if geom_raw is not None else None
        items.append({"properties": props, "geometry": geom})
    return items, crs_name


def _filter_retail_nodes_and_edges(
    raw_nodes: list[dict[str, Any]],
    raw_edges: list[dict[str, Any]],
    include_retail: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Exclude tier='retail' nodes and edges attached to them when ``include_retail`` is False."""
    if include_retail:
        return raw_nodes, raw_edges
    skipped_retail_ids = {
        str(rec["properties"].get("node_id"))
        for rec in raw_nodes
        if str(rec["properties"].get("tier", "")) == "retail"
        and rec["properties"].get("node_id") is not None
    }
    filtered_nodes = [
        rec for rec in raw_nodes if str(rec["properties"].get("tier", "")) != "retail"
    ]
    filtered_edges = [
        rec
        for rec in raw_edges
        if str(rec["properties"].get("source", "")) not in skipped_retail_ids
        and str(rec["properties"].get("target", "")) not in skipped_retail_ids
    ]
    return filtered_nodes, filtered_edges


def ingest_geojson(
    nodes_path: Path | str,
    edges_path: Path | str,
    zones_path: Path | str | None = None,
    *,
    source_crs: str | None = None,
    include_retail: bool = False,
    require_connected: bool = True,
    active_coastal_edges: list[str] | set[str] | None = None,
) -> tuple[SupplyNetwork, GISValidationReport]:
    """Ingest and validate GeoJSON nodes, edges, and optional zones into a ``SupplyNetwork``."""
    n_path = Path(nodes_path)
    e_path = Path(edges_path)
    z_path = Path(zones_path) if zones_path is not None else None

    with n_path.open("r", encoding="utf-8") as fh:
        nodes_fc = json.load(fh)
    with e_path.open("r", encoding="utf-8") as fh:
        edges_fc = json.load(fh)
    zones_fc = None
    if z_path is not None:
        with z_path.open("r", encoding="utf-8") as fh:
            zones_fc = json.load(fh)

    raw_nodes, nodes_crs = _geojson_features_to_raw(nodes_fc)
    raw_edges, edges_crs = _geojson_features_to_raw(edges_fc)
    raw_nodes, raw_edges = _filter_retail_nodes_and_edges(raw_nodes, raw_edges, include_retail)
    raw_zones: list[dict[str, Any]] = []
    zones_crs = None
    if zones_fc is not None:
        raw_zones, zones_crs = _geojson_features_to_raw(zones_fc)

    extra_errors: list[str] = []
    resolved_crs = source_crs or nodes_crs or edges_crs or "EPSG:4326"
    if source_crs is None:
        crs_candidates = {c for c in (nodes_crs, edges_crs, zones_crs) if c is not None}
        if len(crs_candidates) > 1:
            extra_errors.append(f"Mismatched CRS across GeoJSON layers: {sorted(crs_candidates)}.")

    return validate_and_build_network(
        raw_nodes,
        raw_edges,
        raw_zones,
        source_format="geojson",
        original_crs=resolved_crs,
        data_dir_for_license_check=n_path.parent,
        require_zone_polygons=z_path is not None,
        require_connected=require_connected,
        extra_errors=extra_errors,
        active_coastal_edges=active_coastal_edges,
    )


def _read_shapefile_layer(
    shp_path: Path,
    extra_errors: list[str],
    layer_label: str,
) -> tuple[list[dict[str, Any]], str | None]:
    import shapefile  # pyshp

    if not shp_path.exists():
        extra_errors.append(f"Shapefile not found for {layer_label}: '{shp_path}'.")
        return [], None

    prj_path = shp_path.with_suffix(".prj")
    layer_crs: str | None = None
    if prj_path.exists():
        layer_crs = prj_path.read_text(encoding="utf-8").strip()
    else:
        extra_errors.append(f"Missing .prj CRS file for Shapefile {layer_label}: '{prj_path}'.")

    items: list[dict[str, Any]] = []
    with shapefile.Reader(str(shp_path)) as reader:
        field_names = [f[0] for f in reader.fields[1:]]
        for sr in reader.iterShapeRecords():
            props = dict(zip(field_names, sr.record))
            geom = shape(sr.shape.__geo_interface__)
            items.append({"properties": props, "geometry": geom})
    return items, layer_crs


def ingest_shapefile(
    nodes_shp_path: Path | str,
    edges_shp_path: Path | str,
    zones_shp_path: Path | str | None = None,
    *,
    source_crs: str | None = None,
    include_retail: bool = False,
    require_connected: bool = True,
    active_coastal_edges: list[str] | set[str] | None = None,
) -> tuple[SupplyNetwork, GISValidationReport]:
    """Ingest and validate ESRI Shapefile nodes, edges, and optional zones."""
    n_path = Path(nodes_shp_path)
    e_path = Path(edges_shp_path)
    z_path = Path(zones_shp_path) if zones_shp_path is not None else None

    extra_errors: list[str] = []
    raw_nodes, n_crs = _read_shapefile_layer(n_path, extra_errors, "nodes")
    raw_edges, e_crs = _read_shapefile_layer(e_path, extra_errors, "edges")
    raw_nodes, raw_edges = _filter_retail_nodes_and_edges(raw_nodes, raw_edges, include_retail)
    raw_zones: list[dict[str, Any]] = []
    z_crs = None
    if z_path is not None:
        raw_zones, z_crs = _read_shapefile_layer(z_path, extra_errors, "zones")

    if source_crs is not None:
        # Clear missing-.prj errors when caller explicitly overrides CRS.
        extra_errors = [err for err in extra_errors if not err.startswith("Missing .prj CRS file")]
        resolved_crs = source_crs
    else:
        resolved_crs = n_crs or e_crs or ""
        if n_crs and e_crs and CRS.from_user_input(n_crs) != CRS.from_user_input(e_crs):
            extra_errors.append("Mismatched CRS between nodes and edges Shapefile .prj definitions.")
        if z_crs and n_crs and CRS.from_user_input(z_crs) != CRS.from_user_input(n_crs):
            extra_errors.append("Mismatched CRS between zones and nodes Shapefile .prj definitions.")

    return validate_and_build_network(
        raw_nodes,
        raw_edges,
        raw_zones,
        source_format="shapefile",
        original_crs=resolved_crs,
        data_dir_for_license_check=n_path.parent,
        require_zone_polygons=z_path is not None,
        require_connected=require_connected,
        extra_errors=extra_errors,
        active_coastal_edges=active_coastal_edges,
    )


def _infer_nz_island_from_lat(lat: float) -> str:
    """Fallback island classifier around Cook Strait (-41.35 deg) when island attr omitted."""
    return "north" if lat >= -41.35 else "south"


def _parse_osmnx_speed(val: Any, default_speed: float) -> float:
    if val is None:
        return float(default_speed)
    if isinstance(val, list):
        val = val[0] if val else default_speed
    if isinstance(val, (int, float)):
        return float(val)
    text = str(val).lower().replace("km/h", "").replace("kph", "").strip()
    try:
        return float(text)
    except ValueError:
        return float(default_speed)


def _coerce_bool_attr(val: Any, default: bool = True) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    text = str(val).strip().lower()
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no"}:
        return False
    return default


def ingest_osmnx(
    graph_or_path: nx.Graph | Path | str,
    *,
    source_crs: str | None = None,
    default_speed_kmh: float = 70.0,
    island_resolver: Callable[[float, float], str] | None = None,
    require_connected: bool = True,
    active_coastal_edges: list[str] | set[str] | None = None,
) -> tuple[SupplyNetwork, GISValidationReport]:
    """Ingest and validate an OSMnx graph or ``.graphml`` extract into a ``SupplyNetwork``."""
    data_dir: Path | None = None
    if isinstance(graph_or_path, (str, Path)):
        g_path = Path(graph_or_path)
        data_dir = g_path.parent
        graph = nx.read_graphml(g_path)
    else:
        graph = graph_or_path

    graph_crs = source_crs or str(graph.graph.get("crs", "EPSG:4326"))
    extra_warnings = [OSMNX_ODBL_WARNING]

    crs_for_island = None
    island_transformer = None
    try:
        crs_for_island = CRS.from_user_input(graph_crs)
        if crs_for_island != CRS.from_epsg(4326):
            island_transformer = Transformer.from_crs(crs_for_island, CRS.from_epsg(4326), always_xy=True)
    except Exception:
        island_transformer = None

    raw_nodes: list[dict[str, Any]] = []
    node_xy: dict[str, tuple[float, float]] = {}
    for raw_id, data in graph.nodes(data=True):
        props = dict(data)
        nid = str(props.get("node_id") or raw_id)
        x = props.get("x", props.get("lon"))
        y = props.get("y", props.get("lat"))
        geom = None
        if x is not None and y is not None:
            fx, fy = float(x), float(y)
            geom = Point(fx, fy)
            node_xy[nid] = (fx, fy)

        island = props.get("island")
        if island is None and x is not None and y is not None:
            wgs_lon, wgs_lat = (
                island_transformer.transform(float(x), float(y))
                if island_transformer is not None
                else (float(x), float(y))
            )
            resolver = island_resolver or (lambda _lon, lat_v: _infer_nz_island_from_lat(lat_v))
            island = resolver(float(wgs_lon), float(wgs_lat))

        props.setdefault("node_id", nid)
        props.setdefault("tier", "waypoint")
        props.setdefault("zone_id", "OSM_EXTRACT")
        if island is not None:
            props["island"] = island
        raw_nodes.append({"properties": props, "geometry": geom})

    raw_edges: list[dict[str, Any]] = []
    if graph.is_multigraph():
        edge_iter = graph.edges(keys=True, data=True)
    else:
        edge_iter = ((u, v, 0, data) for u, v, data in graph.edges(data=True))

    for idx, (u, v, k, data) in enumerate(edge_iter):
        props = dict(data)
        u_id = str(u)
        v_id = str(v)
        eid = str(props.get("edge_id") or f"OSM_E_{u_id}_{v_id}_{k}_{idx}")
        etype = str(props.get("edge_type") or ("ferry" if props.get("route") == "ferry" else "road"))

        if props.get("length_km") is not None:
            length_km = float(props["length_km"])
        elif props.get("length") is not None:
            length_km = float(props["length"]) / 1000.0
        else:
            length_km = 0.0

        speed_kmh = _parse_osmnx_speed(
            props.get("speed_kmh", props.get("maxspeed")), default_speed=default_speed_kmh
        )

        geom_val = props.get("geometry")
        geom = None
        if isinstance(geom_val, str):
            try:
                geom = shapely_wkt.loads(geom_val)
            except Exception:
                geom = None
        elif geom_val is not None:
            geom = geom_val
        elif u_id in node_xy and v_id in node_xy:
            geom = LineString([node_xy[u_id], node_xy[v_id]])

        props["edge_id"] = eid
        props["source"] = u_id
        props["target"] = v_id
        props["edge_type"] = etype
        props["length_km"] = length_km
        props["speed_kmh"] = speed_kmh
        props["bidirectional"] = _coerce_bool_attr(props.get("bidirectional"), default=True)
        props["active_by_default"] = _coerce_bool_attr(props.get("active_by_default"), default=True)
        raw_edges.append({"properties": props, "geometry": geom})

    return validate_and_build_network(
        raw_nodes,
        raw_edges,
        raw_zones=None,
        source_format="osmnx",
        original_crs=graph_crs,
        data_dir_for_license_check=data_dir,
        require_zone_polygons=False,
        require_connected=require_connected,
        extra_warnings=extra_warnings,
        active_coastal_edges=active_coastal_edges,
    )


def _resolve_contained_geojson(base_dir: Path, filename: str) -> Path:
    """Resolve a known synthetic GeoJSON asset and verify containment inside ``base_dir``."""
    base_resolved = base_dir.resolve()
    candidate = (base_resolved / filename).resolve()
    if candidate.parent != base_resolved or not candidate.is_file():
        raise FileNotFoundError(f"GIS file '{filename}' not found inside '{base_resolved}'.")
    return candidate


def load_geojson_layers(data_dir: Path | str, include_retail: bool = False) -> dict[str, Any]:
    """Load synthetic GeoJSON layers (EPSG:4326) strictly from ``data_dir`` for map display."""
    base = Path(data_dir)
    nodes_path = _resolve_contained_geojson(base, "synthetic_nz_nodes.geojson")
    edges_path = _resolve_contained_geojson(base, "synthetic_nz_edges.geojson")
    zones_path = _resolve_contained_geojson(base, "synthetic_nz_zones.geojson")

    with zones_path.open("r", encoding="utf-8") as fh:
        zones_fc = json.load(fh)
    with nodes_path.open("r", encoding="utf-8") as fh:
        nodes_fc = json.load(fh)
    with edges_path.open("r", encoding="utf-8") as fh:
        edges_fc = json.load(fh)

    if not include_retail:
        skipped_retail_ids = {
            str((feat.get("properties") or {}).get("node_id"))
            for feat in nodes_fc.get("features", [])
            if str((feat.get("properties") or {}).get("tier", "")) == "retail"
            and (feat.get("properties") or {}).get("node_id") is not None
        }
        nodes_fc["features"] = [
            feat
            for feat in nodes_fc.get("features", [])
            if str((feat.get("properties") or {}).get("tier", "")) != "retail"
        ]
        edges_fc["features"] = [
            feat
            for feat in edges_fc.get("features", [])
            if str((feat.get("properties") or {}).get("source", "")) not in skipped_retail_ids
            and str((feat.get("properties") or {}).get("target", "")) not in skipped_retail_ids
        ]

    return {
        "crs": "EPSG:4326",
        "zones": zones_fc,
        "nodes": nodes_fc,
        "edges": edges_fc,
    }


def validate_geojson_directory(data_dir: Path | str) -> dict[str, Any]:
    """Validate synthetic GIS assets strictly inside ``data_dir`` without raising."""
    base = Path(data_dir)
    try:
        nodes_path = _resolve_contained_geojson(base, "synthetic_nz_nodes.geojson")
        edges_path = _resolve_contained_geojson(base, "synthetic_nz_edges.geojson")
        zones_path = _resolve_contained_geojson(base, "synthetic_nz_zones.geojson")
        _, report = ingest_geojson(
            nodes_path,
            edges_path,
            zones_path,
            include_retail=False,
        )
        return report.to_dict()
    except GISValidationError as exc:
        return exc.report.to_dict()
    except FileNotFoundError as exc:
        return GISValidationReport(
            valid=False,
            source_format="geojson",
            original_crs="unknown",
            errors=[str(exc)],
            warnings=[NZTA_WARNING],
        ).to_dict()
