/**
 * Leaflet.js EPSG:4326 map controller with offline-first GeoJSON rendering,
 * optional online OSM tiles, dual-encoded state styling, and polyline-snapped tankers.
 */

import { OKABE_ITO, edgeStateStyle, escapeHtml, fmtNum, nodeVisualMeta } from "./format.js";
import { buildEdgeGeometryIndex, resolveTankerLatLng } from "./polyline.js";

function shapeSvgHtml(meta, fillFrac, size) {
  const s = size;
  const cx = s / 2;
  const cy = s / 2;
  const fillColor = meta.color;
  const stroke = meta.stroke;
  let glyph = "";

  if (meta.shape === "diamond") {
    const r = cx - 2;
    glyph = `<polygon points="${cx},${cy - r} ${cx + r},${cy} ${cx},${cy + r} ${cx - r},${cy}" fill="${fillColor}" stroke="${stroke}" stroke-width="2"/>`;
  } else if (meta.shape === "square") {
    const d = s - 5;
    glyph = `<rect x="2.5" y="2.5" width="${d}" height="${d}" rx="2" fill="${fillColor}" stroke="${stroke}" stroke-width="2"/>`;
  } else if (meta.shape === "triangle") {
    glyph = `<polygon points="${cx},2 ${s - 2},${s - 3} 2,${s - 3}" fill="${fillColor}" stroke="${stroke}" stroke-width="2"/>`;
  } else if (meta.shape === "circle-double") {
    const r = cx - 2;
    glyph = `<circle cx="${cx}" cy="${cy}" r="${r}" fill="${fillColor}" stroke="${stroke}" stroke-width="2"/>
             <circle cx="${cx}" cy="${cy}" r="${Math.max(3, r - 4)}" fill="none" stroke="#FFFFFF" stroke-width="1.6"/>`;
  } else {
    const r = cx - 2;
    glyph = `<circle cx="${cx}" cy="${cy}" r="${r}" fill="${fillColor}" stroke="${stroke}" stroke-width="1.8"/>`;
  }

  const pct = Math.max(0, Math.min(100, Math.round((fillFrac ?? 1) * 100)));
  const barW = Math.round(((s - 4) * pct) / 100);

  return `
    <div class="node-marker-wrap" title="${escapeHtml(meta.stateText)}">
      <svg width="${s}" height="${s}" viewBox="0 0 ${s} ${s}" aria-hidden="true">${glyph}</svg>
      <span class="node-code-tag">${escapeHtml(meta.code)}</span>
      <span class="node-fill-track"><span class="node-fill-bar" style="width:${barW}%"></span></span>
    </div>
  `;
}

function tankerIconHtml(tankerId, tanker) {
  const st = String(tanker?.status || "idle");
  let bg = OKABE_ITO.blue;
  let shortTag = "IDL";
  if (st === "in_transit" || st === "dispatched") {
    bg = OKABE_ITO.bluishGreen;
    shortTag = tanker?.transit_edge_id === "FERRY_COOK_STRAIT" ? "FRY" : "TRN";
  } else if (st === "resting") {
    bg = OKABE_ITO.purple;
    shortTag = "RST";
  } else if (st === "loading" || st === "unloading") {
    bg = OKABE_ITO.amber;
    shortTag = st === "loading" ? "LOD" : "UNL";
  }
  const cargo = fmtNum(tanker?.cargo_kl || 0, 0);
  const shortId = String(tankerId).replace(/^TK_/, "");
  return `
    <div class="tanker-pill" style="border-color:${OKABE_ITO.ink};background:${bg}">
      <span class="tanker-state-code">${shortTag}</span>
      <span class="tanker-label">${escapeHtml(shortId)} (${cargo}kL)</span>
    </div>
  `;
}

export class DieselMapController {
  constructor(containerId) {
    const L = window.L;
    if (!L) {
      throw new Error("Local Leaflet library (window.L) failed to load.");
    }
    this.L = L;
    this.map = L.map(containerId, {
      center: [-41.3, 173.8],
      zoom: 5,
      minZoom: 4,
      maxZoom: 12,
      attributionControl: true,
      preferCanvas: false,
    });

    this.osmLayer = L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
      attribution: "&copy; OpenStreetMap contributors",
      maxZoom: 18,
    });
    this.tilesEnabled = false;

    this.zoneLayerGroup = L.layerGroup().addTo(this.map);
    this.edgeLayerGroup = L.layerGroup().addTo(this.map);
    this.nodeLayerGroup = L.layerGroup().addTo(this.map);
    this.tankerLayerGroup = L.layerGroup().addTo(this.map);

    this.layersData = null;
    this.edgeIndex = new Map();
    this.nodeLonLatIndex = new Map();
    this.currentSnapshot = null;
  }

  setOnlineTilesEnabled(enabled) {
    this.tilesEnabled = Boolean(enabled);
    if (this.tilesEnabled) {
      if (!this.map.hasLayer(this.osmLayer)) {
        this.osmLayer.addTo(this.map);
      }
    } else if (this.map.hasLayer(this.osmLayer)) {
      this.map.removeLayer(this.osmLayer);
    }
  }

  setBaseLayers(layersPayload) {
    this.layersData = layersPayload;
    this.edgeIndex = buildEdgeGeometryIndex(layersPayload?.edges);
    this.nodeLonLatIndex = new Map();
    for (const feat of layersPayload?.nodes?.features || []) {
      const nid = feat?.properties?.node_id;
      const coords = feat?.geometry?.coordinates;
      if (nid && Array.isArray(coords) && coords.length >= 2) {
        this.nodeLonLatIndex.set(String(nid), [Number(coords[0]), Number(coords[1])]);
      }
    }
    this.renderSnapshot(this.currentSnapshot);
    const bounds = this._computeDataBounds();
    if (bounds) {
      this.map.fitBounds(bounds, { padding: [24, 24] });
    }
  }

  _computeDataBounds() {
    const pts = [];
    for (const [lon, lat] of this.nodeLonLatIndex.values()) {
      pts.push([lat, lon]);
    }
    return pts.length > 0 ? this.L.latLngBounds(pts) : null;
  }

  renderSnapshot(snapshot) {
    this.currentSnapshot = snapshot || null;
    if (!this.layersData) return;

    this._renderZones(snapshot);
    this._renderEdges(snapshot);
    this._renderNodes(snapshot);
    this._renderTankers(snapshot);
  }

  _renderZones(snapshot) {
    this.zoneLayerGroup.clearLayers();
    const dynZones = snapshot?.zones || {};
    const zoneLayer = this.L.geoJSON(this.layersData.zones, {
      style: (feat) => {
        const zid = feat?.properties?.zone_id;
        const dz = dynZones[zid];
        const elecOff = dz && dz.electricity_available === false;
        const telOff = dz && dz.telecom_available === false;
        let fillColor = "#DCE7F3";
        let color = "#64748B";
        let dashArray = "4 4";
        if (elecOff) {
          fillColor = OKABE_ITO.vermilion;
          color = OKABE_ITO.vermilion;
          dashArray = "6 3";
        } else if (telOff) {
          fillColor = OKABE_ITO.amber;
          color = OKABE_ITO.amber;
          dashArray = "8 4";
        }
        return {
          color,
          weight: elecOff || telOff ? 2 : 1.2,
          dashArray,
          fillColor,
          fillOpacity: elecOff || telOff ? 0.16 : 0.25,
        };
      },
      onEachFeature: (feat, layer) => {
        const p = feat.properties || {};
        const dz = dynZones[p.zone_id];
        const statusLines = [];
        if (dz) {
          statusLines.push(`Power: ${dz.electricity_available ? "ON" : "OUTAGE (demand ×1.35)"}`);
          statusLines.push(
            `Telecom: ${dz.telecom_available ? "OK" : `OUTAGE (+${fmtNum(dz.telecom_dispatch_delay_h, 1)}h delay)`}`
          );
        }
        layer.bindTooltip(
          `<strong>${escapeHtml(p.name || p.zone_id)}</strong>${statusLines.length ? `<br>${statusLines.join("<br>")}` : ""}`,
          { sticky: true }
        );
      },
    });
    this.zoneLayerGroup.addLayer(zoneLayer);
  }

  _renderEdges(snapshot) {
    this.edgeLayerGroup.clearLayers();
    const dynEdges = snapshot?.edges || {};

    for (const feat of this.layersData.edges?.features || []) {
      const p = feat.properties || {};
      const coords = feat.geometry?.coordinates || [];
      if (coords.length < 2) continue;
      const latLngs = coords.map(([lon, lat]) => [Number(lat), Number(lon)]);
      const dyn = dynEdges[p.edge_id];
      const st = edgeStateStyle(p, dyn);

      const poly = this.L.polyline(latLngs, {
        color: st.color,
        weight: st.weight,
        opacity: st.opacity,
        dashArray: st.dashArray,
      });

      const queueText =
        (dyn?.edge_type || p.edge_type) === "ferry"
          ? `<br>Ferry queue: ${dyn?.ferry_queue_len ?? 0} tankers`
          : "";
      poly.bindTooltip(
        `<strong>${escapeHtml(p.edge_id)}</strong> (${escapeHtml(p.edge_type)})<br>State: <strong>${escapeHtml(st.statusTag)}</strong><br>${fmtNum(p.length_km, 0)} km @ ${fmtNum(p.speed_kmh, 0)} km/h${queueText}`,
        { sticky: true }
      );
      this.edgeLayerGroup.addLayer(poly);
    }
  }

  _renderNodes(snapshot) {
    this.nodeLayerGroup.clearLayers();
    const dynSupply = snapshot?.supply_nodes || {};
    const dynCust = snapshot?.customers || {};

    for (const feat of this.layersData.nodes?.features || []) {
      const p = feat.properties || {};
      const coords = feat.geometry?.coordinates;
      if (!Array.isArray(coords) || coords.length < 2) continue;
      const nid = String(p.node_id);
      const sState = dynSupply[nid];
      const cState = dynCust[nid];
      const meta = nodeVisualMeta(p, sState, cState);

      let fillFrac = 1.0;
      let detailHtml = "";
      if (sState) {
        fillFrac = sState.storage_capacity_kl > 0 ? sState.stock_kl / sState.storage_capacity_kl : 0;
        detailHtml = `<br>Stock: ${fmtNum(sState.stock_kl, 1)} / ${fmtNum(sState.storage_capacity_kl, 0)} kL<br>Bay queue: ${sState.bay_queue_len ?? 0} | Pumping: ${sState.pumping_operational ? "OK" : "DOWN"}`;
      } else if (cState) {
        fillFrac = cState.storage_capacity_kl > 0 ? cState.stock_kl / cState.storage_capacity_kl : 0;
        detailHtml = `<br>Stock: ${fmtNum(cState.stock_kl, 1)} / ${fmtNum(cState.storage_capacity_kl, 0)} kL<br>Unmet: ${fmtNum(cState.unmet_demand_kl, 1)} kL | Stockout hrs: ${fmtNum(cState.stockout_hours, 1)} h`;
      }

      const icon = this.L.divIcon({
        className: "dss-node-divicon",
        html: shapeSvgHtml(meta, fillFrac, meta.size),
        iconSize: [meta.size + 14, meta.size + 18],
        iconAnchor: [(meta.size + 14) / 2, meta.size / 2],
      });

      const marker = this.L.marker([Number(coords[1]), Number(coords[0])], { icon });
      marker.bindPopup(
        `<strong>${escapeHtml(p.name || nid)}</strong><br>ID: <code>${escapeHtml(nid)}</code> (${escapeHtml(p.tier)})<br>State: <strong>${escapeHtml(meta.stateText)}</strong>${detailHtml}`
      );
      marker.bindTooltip(`${escapeHtml(nid)}: ${escapeHtml(meta.stateText)}`);
      this.nodeLayerGroup.addLayer(marker);
    }
  }

  _renderTankers(snapshot) {
    this.tankerLayerGroup.clearLayers();
    const tankers = snapshot?.tankers || {};
    const entries = Object.entries(tankers);
    entries.forEach(([tid, t], idx) => {
      const [lat, lon] = resolveTankerLatLng(t, this.edgeIndex, this.nodeLonLatIndex);
      // Small deterministic visual jitter only when multiple tankers sit idle at the exact same depot
      const isInTransit = Boolean(t.transit_edge_id && t.transit_progress !== null && t.transit_progress !== undefined);
      const jitterLat = isInTransit ? 0 : ((idx % 3) - 1) * 0.045;
      const jitterLon = isInTransit ? 0 : (Math.floor((idx % 6) / 3) - 0.5) * 0.055;

      const icon = this.L.divIcon({
        className: "dss-tanker-divicon",
        html: tankerIconHtml(tid, t),
        iconSize: [108, 22],
        iconAnchor: [54, 11],
      });
      const marker = this.L.marker([lat + jitterLat, lon + jitterLon], { icon, zIndexOffset: 500 });
      const routeText = t.transit_edge_id
        ? `<br>Route: ${escapeHtml(t.transit_from)} &rarr; ${escapeHtml(t.transit_to)} via <code>${escapeHtml(t.transit_edge_id)}</code> (${Math.round((t.transit_progress || 0) * 100)}%)`
        : `<br>At node: <code>${escapeHtml(t.current_node)}</code>`;
      marker.bindTooltip(
        `<strong>${escapeHtml(tid)}</strong> (${escapeHtml(t.status)})<br>Cargo: ${fmtNum(t.cargo_kl, 1)} kL | Duty: ${fmtNum(t.duty_h, 1)} h${routeText}`
      );
      this.tankerLayerGroup.addLayer(marker);
    });
  }
}
