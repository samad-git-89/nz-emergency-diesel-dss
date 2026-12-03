/**
 * KPI cards renderer showing MCSE, P90, CVaR90, onset-relative delivery times,
 * OFS & blocking diagnostics, metadata, and export links.
 */

import { escapeHtml, fmtCurrencyNzd, fmtMeanMcse, fmtNum, formatPolicyLabel } from "./format.js";
import { getExportUrl } from "./api.js";

/**
 * Render HTML markup for the headline KPI cards and operational feasibility panel.
 *
 * @param {object} kpisResponse Payload from GET /runs/{id}/kpis
 * @returns {string}
 */
export function renderKpiCardsHtml(kpisResponse) {
  if (!kpisResponse || !kpisResponse.kpis) {
    return `<div class="empty-state">Run a scenario to view Monte Carlo KPI summaries, MCSE, P90, CVaR90, and OFS diagnostics.</div>`;
  }

  const { metadata = {}, statistical_notes = {}, kpis } = kpisResponse;
  const unmet = kpis.unmet_demand_total_kl || {};
  const p1 = (kpis.demand_by_priority && kpis.demand_by_priority["1"]) || {};
  const stockout = kpis.stockout_hours || {};
  const soByPrio = stockout.by_priority_mean || {};
  const soMcseByPrio = stockout.by_priority_mcse || {};
  const ttfd = kpis.time_to_first_delivery || {};
  const ofs = kpis.operational_feasibility_score || {};
  const blocked = ofs.blocked_origin_counts_mean || {};
  const costs = kpis.intervention_cost_nzd || {};
  const util = kpis.fleet_utilization || {};
  const mb = kpis.mass_balance || {};

  const p1OnsetText =
    ttfd.p1_mean_time_from_hazard_onset_h !== null &&
    ttfd.p1_mean_time_from_hazard_onset_h !== undefined
      ? fmtMeanMcse(
          ttfd.p1_mean_time_from_hazard_onset_h,
          ttfd.p1_mean_time_from_hazard_onset_mcse,
          "h"
        )
      : "No hazard onset (nominal)";

  const runId = escapeHtml(metadata.run_id || "");
  const csvHref = runId ? escapeHtml(getExportUrl(metadata.run_id, "csv")) : "#";
  const jsonHref = runId ? escapeHtml(getExportUrl(metadata.run_id, "json")) : "#";

  const cards = [
    {
      title: "Total Unmet Diesel Demand",
      primary: fmtMeanMcse(unmet.mean, unmet.mcse, "kL"),
      sublines: [
        `P90 (worst 10% threshold): <strong>${fmtNum(unmet.p90, 1)} kL</strong>`,
        `CVaR90 (upper 10% tail mean): <strong>${fmtNum(unmet.cvar90, 1)} kL</strong>`,
        `Demanded total (mean): ${fmtNum(kpis.demanded_total_kl_mean, 1)} kL`,
      ],
      accent: "accent-blue",
    },
    {
      title: "Priority 1 (Critical) Unmet Diesel",
      primary: fmtMeanMcse(p1.unmet_kl_mean, p1.unmet_kl_mcse, "kL"),
      sublines: [
        `P90: <strong>${fmtNum(p1.unmet_kl_p90, 1)} kL</strong> | CVaR90: <strong>${fmtNum(p1.unmet_kl_cvar90, 1)} kL</strong>`,
        `P1 unmet share: ${fmtMeanMcse((p1.unmet_share_mean || 0) * 100, (p1.unmet_share_mcse || 0) * 100, "%", 2)}`,
        `P1 demanded (mean): ${fmtNum(p1.demanded_kl_mean, 1)} kL`,
      ],
      accent: Number(p1.unmet_kl_mean || 0) > 0.05 ? "accent-vermilion" : "accent-green",
    },
    {
      title: "P1 Stockout Hours",
      primary: fmtMeanMcse(soByPrio["1"], soMcseByPrio["1"], "h"),
      sublines: [
        `All tiers mean: ${fmtMeanMcse(stockout.total_mean, stockout.total_mcse, "h")}`,
        `All tiers P90: <strong>${fmtNum(stockout.total_p90, 1)} h</strong> | CVaR90: <strong>${fmtNum(stockout.total_cvar90, 1)} h</strong>`,
        `P2: ${fmtNum(soByPrio["2"], 1)} h | P3: ${fmtNum(soByPrio["3"], 1)} h`,
      ],
      accent: Number(soByPrio["1"] || 0) > 0.05 ? "accent-amber" : "accent-green",
    },
    {
      title: "P1 Time Since Hazard Onset",
      primary: p1OnsetText,
      sublines: [
        `Hazard onset: ${ttfd.hazard_onset_h !== null && ttfd.hazard_onset_h !== undefined ? `${fmtNum(ttfd.hazard_onset_h, 1)} h` : "None"}`,
        `Secondary diagnostic (from t=0): ${fmtMeanMcse(ttfd.p1_mean_time_from_t0_h, ttfd.p1_mean_time_from_t0_mcse, "h")}`,
        `Mean undelivered customers: ${fmtNum(ttfd.undelivered_count_mean, 2)}`,
      ],
      accent: "accent-sky",
    },
    {
      title: "Operational Feasibility Score (OFS)",
      primary: fmtMeanMcse((ofs.mean || 0) * 100, (ofs.mcse || 0) * 100, "%", 1),
      sublines: [
        `Worst replication min: <strong>${fmtNum((ofs.min || 0) * 100, 1)}%</strong> | Unserved attempts: ${fmtNum(ofs.unserved_attempts_mean, 1)}`,
        `Blocked (${escapeHtml(ofs.blocked_origin_counts_unit || "customer_origin_epochs_per_replication")}): Shift <strong>${fmtNum(blocked.driver_shift, 1)}</strong>, Power <strong>${fmtNum(blocked.loading_bay_power, 1)}</strong>, Corridor <strong>${fmtNum(blocked.corridor_island, 1)}</strong>`,
        `Tanker capacity satisfied by construction: ${ofs.capacity_constraint?.satisfied_by_construction ? "Yes" : "No"}`,
      ],
      accent: "accent-purple",
    },
    {
      title: "Intervention Cost & Fleet Utilization",
      primary: `${fmtCurrencyNzd(costs.total_mean)} <span class="mcse-inline">± ${fmtCurrencyNzd(costs.total_mcse)}</span>`,
      sublines: [
        `Stock prep: ${fmtCurrencyNzd(costs.stock_prepositioning_mean)} | Coastal: ${fmtCurrencyNzd(costs.coastal_shipping_mean)}`,
        `Extra tankers: ${fmtCurrencyNzd(costs.extra_commercial_tankers_mean)} | NZDF: ${fmtCurrencyNzd(costs.nzdf_assets_mean)}`,
        `Fleet util: <strong>${fmtNum((util.mean || 0) * 100, 1)}%</strong> ± ${fmtNum((util.mcse || 0) * 100, 1)}% (spread p05–p95: ${fmtNum((util.p05 || 0) * 100, 1)}–${fmtNum((util.p95 || 0) * 100, 1)}%)`,
      ],
      accent: "accent-blue",
    },
  ];

  const cardsHtml = cards
    .map(
      (c) => `
      <article class="kpi-card ${c.accent}">
        <div class="kpi-title">${escapeHtml(c.title)}</div>
        <div class="kpi-value">${c.primary}</div>
        <ul class="kpi-sublines">
          ${c.sublines.map((line) => `<li>${line}</li>`).join("")}
        </ul>
      </article>`
    )
    .join("");

  const massBadge = mb.all_passed
    ? `<span class="badge badge-ok">MASS BALANCE OK (max error ${fmtNum(mb.max_abs_error_kl, 6)} kL)</span>`
    : `<span class="badge badge-warn">MASS BALANCE ALERT (${fmtNum(mb.max_abs_error_kl, 4)} kL)</span>`;

  return `
    <div class="kpi-header-bar">
      <div class="run-meta-strip">
        <span><strong>Run:</strong> ${runId}</span>
        <span><strong>Scenario:</strong> ${escapeHtml(metadata.scenario_title || metadata.scenario_name || "")}</span>
        <span><strong>Policy:</strong> <span class="badge badge-policy">${escapeHtml(formatPolicyLabel(metadata.policy))}</span></span>
        <span><strong>Reps:</strong> ${escapeHtml(metadata.replications)}</span>
        <span><strong>Seed:</strong> ${escapeHtml(metadata.base_seed)}</span>
        <span><strong>Horizon:</strong> ${fmtNum(metadata.horizon_h, 0)} h</span>
        <span title="${escapeHtml(metadata.config_hash || "")}"><strong>Hash:</strong> <code>${escapeHtml(String(metadata.config_hash || "").slice(0, 12))}</code></span>
        ${massBadge}
      </div>
      <div class="export-actions">
        <a class="btn btn-secondary" href="${csvHref}" download>Export CSV</a>
        <a class="btn btn-secondary" href="${jsonHref}" download>Export JSON</a>
      </div>
    </div>
    <div class="kpi-grid">${cardsHtml}</div>
    <div class="stat-notes">
      <strong>Statistical definitions:</strong>
      ${escapeHtml(statistical_notes.mcse_definition || "")}
      ${escapeHtml(statistical_notes.cvar90_definition || "")}
    </div>
  `;
}

export function renderKpis(container, kpisResponse) {
  if (!container) return;
  container.innerHTML = renderKpiCardsHtml(kpisResponse);
}
