/**
 * Pure SVG timeline charts rendering mean, median (p50), and the p05-p95 band
 * explicitly labelled "spread across replications, not a confidence interval".
 */

import { OKABE_ITO, escapeHtml, fmtNum } from "./format.js";

const SERIES_SPECS = [
  {
    key: "cumulative_unmet_demand_kl",
    title: "Cumulative Unmet Demand (kL)",
    unit: "kL",
    decimals: 1,
    color: OKABE_ITO.vermilion,
  },
  {
    key: "total_system_stock_kl",
    title: "Total System Diesel Stock (kL)",
    unit: "kL",
    decimals: 0,
    color: OKABE_ITO.blue,
  },
  {
    key: "active_stockouts",
    title: "Active Customer Stockouts (discrete count — compare with median)",
    unit: "sites",
    decimals: 1,
    color: OKABE_ITO.amber,
  },
  {
    key: "fleet_utilization",
    title: "Cumulative Fleet Utilization (fraction)",
    unit: "",
    decimals: 2,
    color: OKABE_ITO.bluishGreen,
  },
];

/**
 * Build a self-contained SVG string for one timeline series.
 */
export function buildTimelineChartSvg(title, timeAxis, series, color, currentTimeH = null, decimals = 1, unit = "") {
  const width = 460;
  const height = 210;
  const pad = { top: 20, right: 16, bottom: 30, left: 52 };
  const innerW = width - pad.left - pad.right;
  const innerH = height - pad.top - pad.bottom;

  if (!Array.isArray(timeAxis) || timeAxis.length < 2 || !series || !Array.isArray(series.mean)) {
    return `<div class="empty-state">No timeline data for ${escapeHtml(title)}</div>`;
  }

  const meanArr = series.mean || [];
  const p05Arr = series.p05 || meanArr;
  const p50Arr = series.p50 || meanArr;
  const p95Arr = series.p95 || meanArr;
  const minArr = series.min || p05Arr;
  const maxArr = series.max || p95Arr;

  const tMin = Number(timeAxis[0]);
  const tMax = Math.max(tMin + 1e-6, Number(timeAxis[timeAxis.length - 1]));

  const bandMax = Math.max(...p95Arr.map(Number), ...meanArr.map(Number), ...p50Arr.map(Number), 1e-6);
  const bandMin = Math.min(0, ...p05Arr.map(Number), ...meanArr.map(Number));
  const ySpan = Math.max(1e-6, bandMax - bandMin);

  const sx = (t) => pad.left + ((Number(t) - tMin) / (tMax - tMin)) * innerW;
  const sy = (v) => pad.top + innerH - ((Number(v) - bandMin) / ySpan) * innerH;

  const polyPoints = (arr) =>
    timeAxis.map((t, idx) => `${sx(t).toFixed(1)},${sy(arr[idx]).toFixed(1)}`).join(" ");

  const upperPts = timeAxis.map((t, idx) => `${sx(t).toFixed(1)},${sy(p95Arr[idx]).toFixed(1)}`);
  const lowerPts = [...timeAxis]
    .reverse()
    .map((t, rIdx) => {
      const idx = timeAxis.length - 1 - rIdx;
      return `${sx(t).toFixed(1)},${sy(p05Arr[idx]).toFixed(1)}`;
    });
  const bandPolygon = [...upperPts, ...lowerPts].join(" ");

  const latestIdx = timeAxis.length - 1;
  const latestSummary = `End: mean ${fmtNum(meanArr[latestIdx], decimals)} | p50 ${fmtNum(p50Arr[latestIdx], decimals)} | min–max ${fmtNum(minArr[latestIdx], decimals)}–${fmtNum(maxArr[latestIdx], decimals)}${unit ? ` ${unit}` : ""}`;

  const cursorLine =
    currentTimeH !== null && currentTimeH !== undefined
      ? `<line x1="${sx(currentTimeH).toFixed(1)}" y1="${pad.top}" x2="${sx(currentTimeH).toFixed(1)}" y2="${pad.top + innerH}" stroke="${OKABE_ITO.ink}" stroke-width="1.5" stroke-dasharray="3 3" />`
      : "";

  const midY = bandMin + 0.5 * ySpan;

  return `
    <div class="chart-card">
      <div class="chart-header">
        <div class="chart-title">${escapeHtml(title)}</div>
        <div class="chart-band-note">p05–p95 band: spread across replications, not a confidence interval</div>
      </div>
      <svg viewBox="0 0 ${width} ${height}" class="timeline-svg" role="img" aria-label="${escapeHtml(title)}">
        <line x1="${pad.left}" y1="${pad.top}" x2="${pad.left}" y2="${pad.top + innerH}" stroke="#94A3B8" stroke-width="1" />
        <line x1="${pad.left}" y1="${pad.top + innerH}" x2="${pad.left + innerW}" y2="${pad.top + innerH}" stroke="#94A3B8" stroke-width="1" />
        <line x1="${pad.left}" y1="${sy(midY).toFixed(1)}" x2="${pad.left + innerW}" y2="${sy(midY).toFixed(1)}" stroke="#E2E8F0" stroke-width="1" />
        <polygon points="${bandPolygon}" fill="${color}" fill-opacity="0.18" />
        <polyline fill="none" stroke="${color}" stroke-width="1.8" stroke-dasharray="5 4" points="${polyPoints(p50Arr)}" />
        <polyline fill="none" stroke="${color}" stroke-width="2.5" points="${polyPoints(meanArr)}" />
        ${cursorLine}
        <text x="${pad.left - 6}" y="${pad.top + 4}" text-anchor="end" class="svg-axis">${fmtNum(bandMax, decimals)}</text>
        <text x="${pad.left - 6}" y="${sy(midY).toFixed(1)}" text-anchor="end" class="svg-axis">${fmtNum(midY, decimals)}</text>
        <text x="${pad.left - 6}" y="${pad.top + innerH}" text-anchor="end" class="svg-axis">${fmtNum(bandMin, decimals)}</text>
        <text x="${pad.left}" y="${height - 8}" text-anchor="start" class="svg-axis">${fmtNum(tMin, 0)}h</text>
        <text x="${pad.left + innerW * 0.5}" y="${height - 8}" text-anchor="middle" class="svg-axis">${fmtNum((tMin + tMax) * 0.5, 0)}h</text>
        <text x="${pad.left + innerW}" y="${height - 8}" text-anchor="end" class="svg-axis">${fmtNum(tMax, 0)}h</text>
      </svg>
      <div class="chart-legend">
        <span><span class="leg-line" style="background:${color}"></span> Mean</span>
        <span><span class="leg-dash" style="border-color:${color}"></span> Median (p50)</span>
        <span><span class="leg-band" style="background:${color}"></span> p05–p95 replication spread</span>
        <span class="chart-minmax">${escapeHtml(latestSummary)}</span>
      </div>
    </div>
  `;
}

export function renderTimelinesHtml(timelineResponse, currentTimeH = null) {
  if (!timelineResponse || !timelineResponse.timeline) {
    return `<div class="empty-state">Timeline charts will appear once the simulation run completes.</div>`;
  }
  const tl = timelineResponse.timeline;
  const timeAxis = tl.time_h || [];
  return SERIES_SPECS.map((spec) =>
    buildTimelineChartSvg(
      spec.title,
      timeAxis,
      tl[spec.key],
      spec.color,
      currentTimeH,
      spec.decimals,
      spec.unit
    )
  ).join("");
}

export function renderTimelines(container, timelineResponse, currentTimeH = null) {
  if (!container) return;
  container.innerHTML = renderTimelinesHtml(timelineResponse, currentTimeH);
}
