/**
 * CRN paired scenario comparison table renderer driven by POST /compare.
 */

import { deltaDirectionMeta, escapeHtml, fmtNum, formatPolicyLabel } from "./format.js";

const METRIC_LABELS = [
  { key: "unmet_demand_total_kl", label: "Total Unmet Diesel (kL)", decimals: 2, scale: 1 },
  { key: "p1_unmet_kl", label: "Priority 1 Unmet Diesel (kL)", decimals: 2, scale: 1 },
  { key: "p1_stockout_hours", label: "Priority 1 Stockout Hours (h)", decimals: 2, scale: 1 },
  { key: "stockout_hours_total", label: "Total Stockout Hours (h)", decimals: 2, scale: 1 },
  { key: "operational_feasibility_score", label: "Operational Feasibility Score (pp)", decimals: 2, scale: 100 },
  { key: "fleet_utilization", label: "Fleet Utilization (pp)", decimals: 2, scale: 100 },
  { key: "intervention_cost_total_nzd", label: "Intervention Cost (NZD)", decimals: 0, scale: 1 },
];

export function renderCompareTableHtml(compareResponse) {
  if (!compareResponse || !compareResponse.comparison) {
    return `<div class="empty-state">Select Run A and Run B (at least 2 completed runs) and click Compare Runs to inspect CRN paired deltas.</div>`;
  }

  const { run_a = {}, run_b = {}, crn_paired, warnings = [], comparison } = compareResponse;
  const summary = comparison.summary || {};

  const crnBadge = crn_paired
    ? `<span class="badge badge-ok">CRN PAIRED (seed=${escapeHtml(run_a.base_seed)}, N=${escapeHtml(comparison.paired_replications)})</span>`
    : `<span class="badge badge-warn">SEEDS DIFFER (${escapeHtml(run_a.base_seed)} vs ${escapeHtml(run_b.base_seed)})</span>`;

  const warningHtml = warnings.length
    ? `<div class="compare-warning">${warnings.map((w) => escapeHtml(w)).join(" ")}</div>`
    : "";

  const rowsHtml = METRIC_LABELS.map((m) => {
    const row = summary[m.key];
    if (!row) return "";
    const meanDelta = Number(row.mean_delta) * m.scale;
    const mcseDelta = Number(row.mcse_delta) * m.scale;
    const p05Delta = Number(row.p05_delta) * m.scale;
    const p90Delta = Number(row.p90_delta) * m.scale;
    const p95Delta = Number(row.p95_delta) * m.scale;
    const dir = deltaDirectionMeta(m.key, meanDelta);
    const signPrefix = meanDelta > 0 ? "+" : "";

    return `
      <tr>
        <td><strong>${escapeHtml(m.label)}</strong></td>
        <td class="num">${signPrefix}${fmtNum(meanDelta, m.decimals)} ± ${fmtNum(mcseDelta, m.decimals)}</td>
        <td class="num">${fmtNum(p05Delta, m.decimals)} to ${fmtNum(p95Delta, m.decimals)}</td>
        <td class="num">${fmtNum(p90Delta, m.decimals)}</td>
        <td><span class="delta-pill ${dir.badgeClass}">${escapeHtml(dir.text)}</span></td>
      </tr>
    `;
  }).join("");

  return `
    <div class="compare-header">
      <div>
        <strong>Run A:</strong> ${escapeHtml(run_a.scenario_name || run_a.run_id)} [${escapeHtml(formatPolicyLabel(run_a.policy))}] (<code>${escapeHtml(run_a.run_id)}</code>)
        &rarr;
        <strong>Run B:</strong> ${escapeHtml(run_b.scenario_name || run_b.run_id)} [${escapeHtml(formatPolicyLabel(run_b.policy))}] (<code>${escapeHtml(run_b.run_id)}</code>)
      </div>
      <div>${crnBadge}</div>
    </div>
    ${warningHtml}
    <div class="table-wrap">
      <table class="compare-table">
        <thead>
          <tr>
            <th>Metric (Run B − Run A)</th>
            <th class="num">Mean Delta ± MCSE</th>
            <th class="num">P05–P95 Paired Spread</th>
            <th class="num">P90 Delta</th>
            <th>Direction</th>
          </tr>
        </thead>
        <tbody>${rowsHtml}</tbody>
      </table>
    </div>
  `;
}

export function renderComparison(container, compareResponse) {
  if (!container) return;
  container.innerHTML = renderCompareTableHtml(compareResponse);
}
