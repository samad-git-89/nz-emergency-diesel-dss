/**
 * Control-panel hydration and request-payload builder.
 */

import { escapeHtml } from "./format.js";

export function populateSupplyNodeOptions(selectEl, nodeIds, selectedValue) {
  if (!selectEl) return;
  selectEl.innerHTML = (nodeIds || [])
    .map((nid) => `<option value="${escapeHtml(nid)}">${escapeHtml(nid)}</option>`)
    .join("");
  if (selectedValue && (nodeIds || []).includes(selectedValue)) {
    selectEl.value = selectedValue;
  }
}

export function renderDisruptionList(container, disruptions) {
  if (!container) return;
  if (!Array.isArray(disruptions) || disruptions.length === 0) {
    container.innerHTML = `<div class="muted-small">No scheduled hazards in this scenario (nominal baseline).</div>`;
    return;
  }
  container.innerHTML = disruptions
    .map(
      (d) => `
      <label class="disruption-toggle">
        <input type="checkbox" class="disruption-item-check" data-disruption-id="${escapeHtml(d.disruption_id)}" checked />
        <span>
          <strong>${escapeHtml(d.disruption_id)}</strong>
          <small>${escapeHtml(d.target_id)} · ${escapeHtml(d.disruption_type)} (t=${escapeHtml(d.onset_h)}h)</small>
        </span>
      </label>`
    )
    .join("");
}

export function hydrateControlsFromScenario(dom, detail) {
  if (!detail) return;
  dom.scenarioDesc.textContent = detail.description || "";
  dom.seedInput.value = String(detail.default_base_seed ?? 1001);
  dom.horizonInput.value = String(detail.horizon_h ?? 96);
  // Keep user's replications default of 100 on initial load unless manually altered.
  if (!dom.repsInput.dataset.userEdited) {
    dom.repsInput.value = "100";
  }

  const iv = detail.interventions || {};
  const dp = iv.demand_prioritisation || {};
  const sp = iv.stock_prepositioning || {};
  const cs = iv.coastal_shipping || {};
  const ec = iv.extra_commercial_tankers || {};
  const nz = iv.nzdf_assets || {};

  const rawPol = dp.policy_name || "priority_greedy";
  dom.policySelect.value = rawPol === "optimization_stub" ? "optimization_milp" : rawPol;
  dom.ivPreposCheck.checked = Boolean(sp.enabled);
  dom.ivCoastalCheck.checked = Boolean(cs.enabled);
  dom.ivExtraTankersCheck.checked = Boolean(ec.enabled);
  dom.extraNorthCount.value = String(ec.count_north ?? 2);
  dom.extraSouthCount.value = String(ec.count_south ?? 0);
  dom.ivNzdfCheck.checked = Boolean(nz.enabled);
  dom.nzdfNorthCount.value = String(nz.count_north ?? 2);
  dom.nzdfSouthCount.value = String(nz.count_south ?? 0);

  const byIsland = detail.supply_nodes_by_island || { north: [], south: [] };
  populateSupplyNodeOptions(dom.extraNorthHome, byIsland.north, ec.home_node_north || "TERM_WLG");
  populateSupplyNodeOptions(dom.extraSouthHome, byIsland.south, ec.home_node_south || "DEP_CHC");

  dom.sevMultInput.value = "1.0";
  dom.sevMultValue.textContent = "1.0x";
  dom.durMultInput.value = "1.0";
  dom.durMultValue.textContent = "1.0x";
  renderDisruptionList(dom.disruptionList, detail.disruptions || []);
}

export function buildScenarioRunPayload(dom, currentScenarioDetail) {
  const scenarioName = dom.scenarioSelect.value;
  const replications = Math.max(1, Math.min(500, Number(dom.repsInput.value || 100)));
  const baseSeed = Math.max(0, Math.round(Number(dom.seedInput.value || 1001)));
  const horizonH = Math.max(1, Math.min(720, Number(dom.horizonInput.value || 96)));
  const policy = dom.policySelect.value;

  const sevMult = Number(dom.sevMultInput.value || 1.0);
  const durMult = Number(dom.durMultInput.value || 1.0);

  const itemChecks = [...dom.disruptionList.querySelectorAll(".disruption-item-check")];
  const disabledItems = itemChecks
    .filter((cb) => !cb.checked)
    .map((cb) => ({ disruption_id: cb.dataset.disruptionId, enabled: false }));

  const hasDisruptions = Array.isArray(currentScenarioDetail?.disruptions) && currentScenarioDetail.disruptions.length > 0;
  let disruptionsPayload = null;
  if (hasDisruptions && (Math.abs(sevMult - 1.0) > 1e-6 || Math.abs(durMult - 1.0) > 1e-6 || disabledItems.length > 0)) {
    disruptionsPayload = {};
    if (Math.abs(sevMult - 1.0) > 1e-6) disruptionsPayload.severity_multiplier = sevMult;
    if (Math.abs(durMult - 1.0) > 1e-6) disruptionsPayload.duration_multiplier = durMult;
    if (disabledItems.length > 0) disruptionsPayload.items = disabledItems;
  }

  const payload = {
    scenario_name: scenarioName,
    replications,
    base_seed: baseSeed,
    horizon_h: horizonH,
    policy,
    interventions: {
      demand_prioritisation: { enabled: true, policy_name: policy },
      stock_prepositioning: { enabled: dom.ivPreposCheck.checked },
      coastal_shipping: { enabled: dom.ivCoastalCheck.checked },
      extra_commercial_tankers: {
        enabled: dom.ivExtraTankersCheck.checked,
        count_north: Math.max(0, Math.min(50, Number(dom.extraNorthCount.value || 0))),
        count_south: Math.max(0, Math.min(50, Number(dom.extraSouthCount.value || 0))),
        home_node_north: dom.extraNorthHome.value || "TERM_WLG",
        home_node_south: dom.extraSouthHome.value || "DEP_CHC",
      },
      nzdf_assets: {
        enabled: dom.ivNzdfCheck.checked,
        count_north: Math.max(0, Math.min(50, Number(dom.nzdfNorthCount.value || 0))),
        count_south: Math.max(0, Math.min(50, Number(dom.nzdfSouthCount.value || 0))),
      },
    },
  };
  if (disruptionsPayload) {
    payload.disruptions = disruptionsPayload;
  }
  return payload;
}
