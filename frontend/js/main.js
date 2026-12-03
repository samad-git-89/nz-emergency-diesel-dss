/**
 * Main frontend orchestrator: wires controls, job polling, map animation, KPIs, charts, and CRN compare.
 */

import {
  compareRunsApi,
  fetchGisLayers,
  fetchGisValidation,
  fetchRunEvents,
  fetchRunKpis,
  fetchRunState,
  fetchRunStatus,
  fetchRunTimeline,
  fetchScenarioDetail,
  fetchScenarios,
  submitScenarioRun,
} from "./api.js";
import { renderTimelines } from "./charts.js";
import { renderComparison } from "./compare.js";
import { buildScenarioRunPayload, hydrateControlsFromScenario } from "./controls.js";
import { escapeHtml, fmtNum, formatPolicyLabel } from "./format.js";
import { renderKpis } from "./kpis.js";
import { DieselMapController } from "./map.js";

const state = {
  scenarios: [],
  scenarioDetail: null,
  activeRunId: null,
  activeKpis: null,
  activeTimeline: null,
  completedRuns: [],
  snapshotCache: new Map(), // run_id -> Map<number, statePayload>
  currentTimeH: 0,
  maxHorizonH: 96,
  playTimer: null,
  mapCtrl: null,
};

function getDom() {
  return {
    gisBanner: document.getElementById("gisStatusPill"),
    scenarioSelect: document.getElementById("scenarioSelect"),
    scenarioDesc: document.getElementById("scenarioDesc"),
    repsInput: document.getElementById("repsInput"),
    seedInput: document.getElementById("seedInput"),
    horizonInput: document.getElementById("horizonInput"),
    policySelect: document.getElementById("policySelect"),
    sevMultInput: document.getElementById("sevMultInput"),
    sevMultValue: document.getElementById("sevMultValue"),
    durMultInput: document.getElementById("durMultInput"),
    durMultValue: document.getElementById("durMultValue"),
    disruptionList: document.getElementById("disruptionList"),
    ivPreposCheck: document.getElementById("ivPreposCheck"),
    ivCoastalCheck: document.getElementById("ivCoastalCheck"),
    ivExtraTankersCheck: document.getElementById("ivExtraTankersCheck"),
    extraNorthCount: document.getElementById("extraNorthCount"),
    extraSouthCount: document.getElementById("extraSouthCount"),
    extraNorthHome: document.getElementById("extraNorthHome"),
    extraSouthHome: document.getElementById("extraSouthHome"),
    ivNzdfCheck: document.getElementById("ivNzdfCheck"),
    nzdfNorthCount: document.getElementById("nzdfNorthCount"),
    nzdfSouthCount: document.getElementById("nzdfSouthCount"),
    runBtn: document.getElementById("runSimulationBtn"),
    runErrorBox: document.getElementById("runErrorBox"),
    progressWrap: document.getElementById("progressWrap"),
    progressBarFill: document.getElementById("progressBarFill"),
    progressLabel: document.getElementById("progressLabel"),
    osmToggle: document.getElementById("osmTilesToggle"),
    playBtn: document.getElementById("playMapBtn"),
    timeSlider: document.getElementById("timeSlider"),
    timeReadout: document.getElementById("timeReadout"),
    hazardsReadout: document.getElementById("activeHazardsReadout"),
    kpiContainer: document.getElementById("kpiContainer"),
    chartsContainer: document.getElementById("chartsContainer"),
    eventsContainer: document.getElementById("eventsContainer"),
    compareSelectA: document.getElementById("compareRunA"),
    compareSelectB: document.getElementById("compareRunB"),
    compareBtn: document.getElementById("compareRunsBtn"),
    compareContainer: document.getElementById("compareContainer"),
  };
}

function stopPlayback(dom) {
  if (state.playTimer !== null) {
    clearInterval(state.playTimer);
    state.playTimer = null;
  }
  dom.playBtn.textContent = "▶ Play";
}

async function loadStateAtHour(dom, t) {
  state.currentTimeH = Number(t);
  dom.timeSlider.value = String(state.currentTimeH);
  dom.timeReadout.textContent = `t = ${fmtNum(state.currentTimeH, 0)} h / ${fmtNum(state.maxHorizonH, 0)} h`;

  if (state.activeTimeline) {
    renderTimelines(dom.chartsContainer, state.activeTimeline, state.currentTimeH);
  }

  if (!state.activeRunId) return;
  let runMap = state.snapshotCache.get(state.activeRunId);
  if (!runMap) {
    runMap = new Map();
    state.snapshotCache.set(state.activeRunId, runMap);
  }

  let snap = runMap.get(state.currentTimeH);
  if (!snap) {
    const res = await fetchRunState(state.activeRunId, state.currentTimeH);
    snap = res.state;
    runMap.set(state.currentTimeH, snap);
  }

  state.mapCtrl.renderSnapshot(snap);
  const hazards = snap?.active_hazards || [];
  dom.hazardsReadout.textContent =
    hazards.length > 0
      ? `Active hazards (${hazards.length}): ${hazards.map((h) => `${h.disruption_id} (${h.target_id})`).join(", ")}`
      : "Active hazards: None at this hour";
}

function renderEventsSnippet(dom, eventsPayload) {
  const events = eventsPayload?.events || [];
  if (events.length === 0) {
    dom.eventsContainer.innerHTML = `<div class="muted-small">No replication-0 discrete events recorded.</div>`;
    return;
  }
  const rows = events
    .slice(0, 40)
    .map(
      (ev) => `
      <tr>
        <td class="num">${fmtNum(ev.time_h, 2)} h</td>
        <td><code>${escapeHtml(ev.event_type)}</code></td>
        <td><code>${escapeHtml(ev.tanker_id || ev.node_id || ev.edge_id || ev.target_id || "-")}</code></td>
        <td>${escapeHtml(ev.destination_node || ev.edge_id || ev.disruption_id || "")}</td>
      </tr>`
    )
    .join("");
  dom.eventsContainer.innerHTML = `
    <div class="muted-small">Showing first ${Math.min(40, events.length)} of ${eventsPayload.total_events} Sample Replication 0 events:</div>
    <div class="table-wrap events-scroll">
      <table class="events-table">
        <thead><tr><th class="num">Time</th><th>Event</th><th>Entity</th><th>Target / Context</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>
    </div>
  `;
}

function updateCompareSelectors(dom) {
  const opts = state.completedRuns
    .map(
      (r) =>
        `<option value="${escapeHtml(r.run_id)}">${escapeHtml(r.scenario_name)} | ${escapeHtml(formatPolicyLabel(r.policy))} | seed=${escapeHtml(r.base_seed)} | N=${escapeHtml(r.replications)} (${escapeHtml(r.run_id.slice(0, 8))})</option>`
    )
    .join("");
  const prevA = dom.compareSelectA.value;
  const prevB = dom.compareSelectB.value;
  dom.compareSelectA.innerHTML = opts;
  dom.compareSelectB.innerHTML = opts;
  if (state.completedRuns.length >= 2) {
    dom.compareSelectA.value = prevA || state.completedRuns[state.completedRuns.length - 2].run_id;
    dom.compareSelectB.value = prevB || state.completedRuns[state.completedRuns.length - 1].run_id;
  } else if (state.completedRuns.length === 1) {
    dom.compareSelectA.value = state.completedRuns[0].run_id;
    dom.compareSelectB.value = state.completedRuns[0].run_id;
  }
}

async function activateCompletedRun(dom, runMeta) {
  stopPlayback(dom);
  state.activeRunId = runMeta.run_id;
  state.maxHorizonH = Number(runMeta.horizon_h || 96);
  dom.timeSlider.max = String(state.maxHorizonH);

  const [kpisPayload, tlPayload, eventsPayload] = await Promise.all([
    fetchRunKpis(runMeta.run_id),
    fetchRunTimeline(runMeta.run_id),
    fetchRunEvents(runMeta.run_id, 120),
  ]);

  state.activeKpis = kpisPayload;
  state.activeTimeline = tlPayload;
  renderKpis(dom.kpiContainer, kpisPayload);
  renderTimelines(dom.chartsContainer, tlPayload, 0);
  renderEventsSnippet(dom, eventsPayload);

  if (!state.completedRuns.some((r) => r.run_id === runMeta.run_id)) {
    state.completedRuns.push(runMeta);
  }
  updateCompareSelectors(dom);
  await loadStateAtHour(dom, 0);
}

async function handleRunSubmit(dom) {
  dom.runErrorBox.textContent = "";
  dom.runBtn.disabled = true;
  dom.progressWrap.hidden = false;
  dom.progressBarFill.style.width = "0%";
  dom.progressLabel.textContent = "Submitting simulation job...";

  try {
    const payload = buildScenarioRunPayload(dom, state.scenarioDetail);
    const submitted = await submitScenarioRun(payload);
    const runId = submitted.run_id;

    while (true) {
      const st = await fetchRunStatus(runId);
      const done = st.replications_completed ?? 0;
      const total = st.replications_total ?? payload.replications;
      const pct = Math.round((st.progress ?? 0) * 100);
      dom.progressBarFill.style.width = `${pct}%`;
      dom.progressLabel.textContent =
        st.status === "completed"
          ? `Completed ${total} / ${total} replications${submitted.cached ? " (cached)" : ""}`
          : `Running: ${done} / ${total} replications (${pct}%)`;

      if (st.status === "completed") {
        await activateCompletedRun(dom, st.metadata);
        break;
      }
      if (st.status === "failed") {
        throw new Error(st.error || "Simulation job failed.");
      }
      await new Promise((resolve) => setTimeout(resolve, 250));
    }
  } catch (err) {
    dom.runErrorBox.textContent = err?.message || String(err);
  } finally {
    dom.runBtn.disabled = false;
  }
}

async function init() {
  const dom = getDom();
  state.mapCtrl = new DieselMapController("nzMap");

  try {
    const [layers, gisReport, scList] = await Promise.all([
      fetchGisLayers(),
      fetchGisValidation(),
      fetchScenarios(),
    ]);
    state.mapCtrl.setBaseLayers(layers);
    dom.gisBanner.textContent = gisReport.valid
      ? `GIS OK (${gisReport.crs}, ${gisReport.node_count} nodes, ${gisReport.edge_count} edges)`
      : `GIS Warning: ${gisReport.errors?.join("; ")}`;

    state.scenarios = scList.scenarios || [];
    dom.scenarioSelect.innerHTML = state.scenarios
      .map((s) => `<option value="${escapeHtml(s.scenario_name)}">${escapeHtml(s.name)}</option>`)
      .join("");

    if (state.scenarios.length > 0) {
      dom.scenarioSelect.value = state.scenarios[0].scenario_name;
      state.scenarioDetail = await fetchScenarioDetail(dom.scenarioSelect.value);
      hydrateControlsFromScenario(dom, state.scenarioDetail);
    }
  } catch (err) {
    dom.runErrorBox.textContent = `Initialization error: ${err?.message || err}`;
  }

  dom.repsInput.addEventListener("input", () => {
    dom.repsInput.dataset.userEdited = "1";
  });

  dom.scenarioSelect.addEventListener("change", async () => {
    try {
      state.scenarioDetail = await fetchScenarioDetail(dom.scenarioSelect.value);
      hydrateControlsFromScenario(dom, state.scenarioDetail);
    } catch (err) {
      dom.runErrorBox.textContent = err?.message || String(err);
    }
  });

  dom.sevMultInput.addEventListener("input", () => {
    dom.sevMultValue.textContent = `${Number(dom.sevMultInput.value).toFixed(2)}x`;
  });
  dom.durMultInput.addEventListener("input", () => {
    dom.durMultValue.textContent = `${Number(dom.durMultInput.value).toFixed(2)}x`;
  });

  dom.osmToggle.addEventListener("change", () => {
    state.mapCtrl.setOnlineTilesEnabled(dom.osmToggle.checked);
  });

  dom.timeSlider.addEventListener("input", () => {
    stopPlayback(dom);
    loadStateAtHour(dom, Number(dom.timeSlider.value)).catch((e) => {
      dom.runErrorBox.textContent = e?.message || String(e);
    });
  });

  dom.playBtn.addEventListener("click", () => {
    if (!state.activeRunId) return;
    if (state.playTimer !== null) {
      stopPlayback(dom);
      return;
    }
    dom.playBtn.textContent = "❚❚ Pause";
    state.playTimer = setInterval(() => {
      const next = state.currentTimeH + 1 >= state.maxHorizonH ? 0 : state.currentTimeH + 1;
      loadStateAtHour(dom, next).catch((e) => {
        stopPlayback(dom);
        dom.runErrorBox.textContent = e?.message || String(e);
      });
    }, 350);
  });

  dom.runBtn.addEventListener("click", () => handleRunSubmit(dom));

  dom.compareBtn.addEventListener("click", async () => {
    const idA = dom.compareSelectA.value;
    const idB = dom.compareSelectB.value;
    if (!idA || !idB) return;
    try {
      const res = await compareRunsApi(idA, idB);
      renderComparison(dom.compareContainer, res);
    } catch (err) {
      dom.runErrorBox.textContent = err?.message || String(err);
    }
  });

  renderKpis(dom.kpiContainer, null);
  renderTimelines(dom.chartsContainer, null);
  renderComparison(dom.compareContainer, null);
}

window.addEventListener("DOMContentLoaded", init);
