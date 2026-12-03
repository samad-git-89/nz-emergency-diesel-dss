/**
 * Thin HTTP client wrapper over FastAPI backend endpoints.
 */

async function requestJson(url, options = {}) {
  const resp = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  const text = await resp.text();
  let body = null;
  if (text) {
    try {
      body = JSON.parse(text);
    } catch {
      body = { detail: text };
    }
  }
  if (!resp.ok) {
    const detail = body?.detail
      ? typeof body.detail === "string"
        ? body.detail
        : JSON.stringify(body.detail)
      : `HTTP ${resp.status}`;
    throw new Error(detail);
  }
  return body;
}

export async function fetchHealth() {
  return requestJson("/health");
}

export async function fetchScenarios() {
  return requestJson("/scenarios");
}

export async function fetchScenarioDetail(scenarioName) {
  return requestJson(`/scenarios/${encodeURIComponent(scenarioName)}`);
}

export async function fetchGisLayers() {
  return requestJson("/gis/layers");
}

export async function fetchGisValidation() {
  return requestJson("/gis/validate");
}

export async function submitScenarioRun(payload) {
  return requestJson("/scenarios/run", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export async function fetchRunStatus(runId) {
  return requestJson(`/runs/${encodeURIComponent(runId)}/status`);
}

export async function fetchRunKpis(runId) {
  return requestJson(`/runs/${encodeURIComponent(runId)}/kpis`);
}

export async function fetchRunTimeline(runId) {
  return requestJson(`/runs/${encodeURIComponent(runId)}/timeline`);
}

export async function fetchRunState(runId, t) {
  const qs = new URLSearchParams({ t: String(t) });
  return requestJson(`/runs/${encodeURIComponent(runId)}/state?${qs.toString()}`);
}

export async function fetchRunEvents(runId, limit = 150) {
  const qs = new URLSearchParams({ limit: String(limit) });
  return requestJson(`/runs/${encodeURIComponent(runId)}/events?${qs.toString()}`);
}

export async function compareRunsApi(runIdA, runIdB) {
  return requestJson("/compare", {
    method: "POST",
    body: JSON.stringify({ run_id_a: runIdA, run_id_b: runIdB }),
  });
}

export function getExportUrl(runId, format = "csv") {
  const qs = new URLSearchParams({ format });
  return `/runs/${encodeURIComponent(runId)}/export?${qs.toString()}`;
}
