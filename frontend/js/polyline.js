/**
 * Polyline snapping and coordinate helpers for Leaflet map animation (EPSG:4326).
 * Strictly geometric interpolation along existing GeoJSON vertex chains.
 */

/**
 * Euclidean degree distance helper between two [lon, lat] vertices.
 * For edge polyline visual interpolation at national/regional scale, cumulative
 * planar distance over vertex segments keeps points strictly on each edge polyline.
 *
 * @param {[number, number]} a
 * @param {[number, number]} b
 * @returns {number}
 */
function segmentLength(a, b) {
  const dx = Number(b[0]) - Number(a[0]);
  const dy = Number(b[1]) - Number(a[1]);
  return Math.hypot(dx, dy);
}

/**
 * Interpolate a [lat, lon] position along a GeoJSON LineString ([lon, lat][])
 * using normalized transit progress in [0, 1].
 *
 * @param {Array<[number, number]>} lonLatCoords GeoJSON coordinate chain ([lon, lat])
 * @param {number} progress Progress in [0, 1] along travel direction
 * @param {boolean} [reversed=false] True when tanker traverses target -> source
 * @returns {[number, number]} Leaflet-ordered [lat, lon]
 */
export function interpolateAlongPolyline(lonLatCoords, progress, reversed = false) {
  if (!Array.isArray(lonLatCoords) || lonLatCoords.length === 0) {
    return [0, 0];
  }
  const ordered = reversed ? [...lonLatCoords].reverse() : lonLatCoords;
  if (ordered.length === 1) {
    return [Number(ordered[0][1]), Number(ordered[0][0])];
  }

  const clamped = Math.max(0, Math.min(1, Number.isFinite(progress) ? Number(progress) : 0));
  if (clamped <= 0) {
    return [Number(ordered[0][1]), Number(ordered[0][0])];
  }
  if (clamped >= 1) {
    const last = ordered[ordered.length - 1];
    return [Number(last[1]), Number(last[0])];
  }

  const segLengths = [];
  let totalLen = 0;
  for (let i = 0; i < ordered.length - 1; i += 1) {
    const len = segmentLength(ordered[i], ordered[i + 1]);
    segLengths.push(len);
    totalLen += len;
  }

  if (totalLen <= 1e-12) {
    return [Number(ordered[0][1]), Number(ordered[0][0])];
  }

  const targetDist = clamped * totalLen;
  let traversed = 0;
  for (let i = 0; i < segLengths.length; i += 1) {
    const segLen = segLengths[i];
    if (traversed + segLen >= targetDist - 1e-12 || i === segLengths.length - 1) {
      const localFrac = segLen > 1e-12 ? Math.max(0, Math.min(1, (targetDist - traversed) / segLen)) : 0;
      const p0 = ordered[i];
      const p1 = ordered[i + 1];
      const lon = Number(p0[0]) + localFrac * (Number(p1[0]) - Number(p0[0]));
      const lat = Number(p0[1]) + localFrac * (Number(p1[1]) - Number(p0[1]));
      return [Number(lat.toFixed(6)), Number(lon.toFixed(6))];
    }
    traversed += segLen;
  }

  const fallback = ordered[ordered.length - 1];
  return [Number(fallback[1]), Number(fallback[0])];
}

/**
 * Build a lookup map edge_id -> { source, target, coords } from GeoJSON FeatureCollection.
 *
 * @param {object} edgesFeatureCollection
 * @returns {Map<string, {source: string, target: string, coords: Array<[number, number]>}>}
 */
export function buildEdgeGeometryIndex(edgesFeatureCollection) {
  const index = new Map();
  for (const feat of edgesFeatureCollection?.features || []) {
    const props = feat?.properties || {};
    const coords = feat?.geometry?.coordinates;
    if (props.edge_id && Array.isArray(coords) && coords.length >= 2) {
      index.set(String(props.edge_id), {
        source: String(props.source),
        target: String(props.target),
        coords,
      });
    }
  }
  return index;
}

/**
 * Resolve Leaflet [lat, lon] for a tanker snapshot entry, snapping to its active edge
 * polyline whenever transit_edge_id and transit_progress are present.
 *
 * @param {object} tanker
 * @param {Map<string, {source: string, target: string, coords: Array<[number, number]>}>} edgeIndex
 * @param {Map<string, [number, number]>} nodeLonLatIndex
 * @returns {[number, number]} Leaflet [lat, lon]
 */
export function resolveTankerLatLng(tanker, edgeIndex, nodeLonLatIndex) {
  if (
    tanker &&
    tanker.transit_edge_id &&
    tanker.transit_progress !== null &&
    tanker.transit_progress !== undefined &&
    edgeIndex instanceof Map &&
    edgeIndex.has(tanker.transit_edge_id)
  ) {
    const edgeMeta = edgeIndex.get(tanker.transit_edge_id);
    const reversed =
      Boolean(tanker.transit_from) &&
      edgeMeta.source !== tanker.transit_from &&
      edgeMeta.target === tanker.transit_from;
    return interpolateAlongPolyline(edgeMeta.coords, tanker.transit_progress, reversed);
  }

  if (tanker && Array.isArray(tanker.position) && tanker.position.length >= 2) {
    return [Number(tanker.position[1]), Number(tanker.position[0])];
  }
  if (tanker && tanker.current_node && nodeLonLatIndex instanceof Map && nodeLonLatIndex.has(tanker.current_node)) {
    const [lon, lat] = nodeLonLatIndex.get(tanker.current_node);
    return [Number(lat), Number(lon)];
  }
  return [-41.29, 174.4];
}
