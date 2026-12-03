# Synthetic Data Directory (`/data`)

> **IMPORTANT — SYNTHETIC & ILLUSTRATIVE DATA ONLY**  
> All GeoJSON geometries, node attributes, storage capacities, demand rates, fleet parameters, disruption timings, and NZD cost figures in this directory are **SYNTHETIC** and **ILLUSTRATIVE** placeholders created for PhD research software development and testing. They do **not** represent real-world New Zealand fuel terminal inventories, hospital fuel burn rates, NZTA road geometries, or calibrated hazard probabilities.

---

## 1. Files Included

| File | Geometry / Format | Description |
| --- | --- | --- |
| `synthetic_nz_zones.geojson` | `Polygon` (`EPSG:4326`) | 6 synthetic North & South Island zones (`NI_UPPER`, `NI_CENTRAL`, `NI_LOWER`, `SI_UPPER`, `SI_CANTERBURY`, `SI_LOWER`) with baseline electricity/telecom flags. |
| `synthetic_nz_nodes.geojson` | `Point` (`EPSG:4326`) | 22 synthetic nodes: 3 import terminals, 2 bulk storage sites, 5 regional depots, 10 critical customers (Priorities 1–3), and 2 optional retail nodes. |
| `synthetic_nz_edges.geojson` | `LineString` (`EPSG:4326`) | 29 synthetic edges: 14 North Island `road` links, 10 South Island `road` links, 1 Cook Strait `ferry` link (`FERRY_COOK_STRAIT`), and 4 `coastal_shipping` links (inactive by default). |
| `scenarios/baseline.yaml` | YAML | Nominal operating baseline (no major disruptions; Common Random Numbers reference seed `1001`). |
| `scenarios/north_island_cyclone.yaml` | YAML | Illustrative North Island severe storm/cyclone disruption (road blockages/degradation + Central NI electricity & telecom outages). |
| `scenarios/alpine_fault_compound.yaml` | YAML | Illustrative South-Central compound seismic shock (Lyttelton terminal outage, Picton–Christchurch blockage, ferry degradation, Canterbury power & telecom outages). |

---

## 2. Node & Edge Attribute Reference

### Nodes (`synthetic_nz_nodes.geojson`)
- Common: `node_id`, `name`, `tier`, `zone_id`, `island` (`"north"` or `"south"`), `storage_capacity_kl`, `initial_stock_kl`, `synthetic: true`, `illustrative: true`.
- Supply nodes (`import_terminal`, `bulk_storage`, `regional_depot`): `loading_bays`, `bay_throughput_kl_per_h`, `has_backup_power`, plus optional `ship_resupply_interval_h`, `ship_resupply_qty_kl`, `maritime_access`, `ferry_terminal`.
- Demand nodes (`critical_customer`, `retail`): `sector`, `priority_tier` (`1`, `2`, or `3`), `hourly_demand_kl`, `power_outage_demand_multiplier`.

### Edges (`synthetic_nz_edges.geojson`)
- Common: `edge_id`, `source`, `target`, `edge_type` (`"road"`, `"ferry"`, `"coastal_shipping"`), `length_km`, `speed_kmh`, `status` (`"open"` / `"degraded"` / `"blocked"`), `delay_multiplier`, `bidirectional`, `active_by_default`, `synthetic: true`, `illustrative: true`.
- Ferry-specific: `capacity_tankers`, `schedule_interval_h`, `boarding_turnaround_h`.
- Coastal-shipping-specific: `capacity_kl`, `schedule_interval_h`.

---

## 3. GIS Data Licensing Rules

When replacing synthetic layers with external GIS data via `backend/gis_utils.py`:
- **OpenStreetMap / OSMnx Extracts:** Subject to the **Open Database License (ODbL)**. Attribution to OpenStreetMap contributors and share-alike obligations apply.
- **NZTA National Road Centreline:** Licensed for **non-commercial use only** and **must not be redistributed**. Never commit or bundle NZTA data into this repository.
