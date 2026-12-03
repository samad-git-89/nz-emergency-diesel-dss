/**
 * Practitioner evaluation view controller (/evaluation).
 * Strictly isolated from the simulation dashboard and controls.
 * Never pre-selects ratings or applies default focus to any rating radio button.
 */

import { escapeHtml } from "./format.js";
import { DOMAIN_KEYS, createEmptyEvaluationState, validateEvaluationState } from "./evaluation_logic.js";

const evalState = {
  config: null,
  sessionId: null,
  scenarioId: null,
  runId: null,
  participantCode: null,
  consentAt: null,
  form: createEmptyEvaluationState(),
  submitted: false,
};

async function evalApi(url, options = {}) {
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

function showStage(stageName) {
  for (const id of ["stageSessionGate", "stageConsentGate", "stageQuestionnaire", "stageComplete"]) {
    const el = document.getElementById(id);
    if (el) el.hidden = id !== stageName;
  }
}

function renderLikertRadiosHtml(groupName, dataAttr) {
  const labels = evalState.config?.likert_scale?.labels || {
    "1": "Strongly disagree",
    "2": "Disagree",
    "3": "Neither agree nor disagree",
    "4": "Agree",
    "5": "Strongly agree",
  };
  return [1, 2, 3, 4, 5]
    .map(
      (score) => `
      <label class="likert-choice">
        <input type="radio" name="${escapeHtml(groupName)}" value="${score}" ${dataAttr} />
        <span class="likert-num">${score}</span>
        <span class="likert-caption">${escapeHtml(labels[String(score)] || "")}</span>
      </label>`
    )
    .join("");
}

function renderQuestionnaireItems() {
  const roleSelect = document.getElementById("participantRoleSelect");
  const roles = evalState.config?.participant_roles || [];
  roleSelect.innerHTML =
    `<option value="" selected>-- Select your practitioner / sector role --</option>` +
    roles.map((r) => `<option value="${escapeHtml(r)}">${escapeHtml(r)}</option>`).join("");
  roleSelect.value = "";

  const susContainer = document.getElementById("susItemsContainer");
  susContainer.innerHTML = (evalState.config?.sus_items || [])
    .map(
      (item, idx) => `
      <fieldset class="likert-fieldset" data-sus-index="${idx}">
        <legend><strong>SUS ${item.index}.</strong> ${escapeHtml(item.text)}</legend>
        <div class="likert-row">
          ${renderLikertRadiosHtml(`sus_q_${item.index}`, `data-kind="sus" data-idx="${idx}"`)}
        </div>
      </fieldset>`
    )
    .join("");

  const domContainer = document.getElementById("domainItemsContainer");
  domContainer.innerHTML = (evalState.config?.domain_items || [])
    .map(
      (item, idx) => `
      <fieldset class="likert-fieldset" data-domain-key="${escapeHtml(item.key)}">
        <legend><strong>D${idx + 1}. ${escapeHtml(item.label)}:</strong> ${escapeHtml(item.text)}</legend>
        <div class="likert-row">
          ${renderLikertRadiosHtml(`dom_${item.key}`, `data-kind="domain" data-key="${escapeHtml(item.key)}"`)}
        </div>
      </fieldset>`
    )
    .join("");

  // Explicitly bind change handlers without setting any default checked or focused radio.
  document.getElementById("evaluationForm").addEventListener("change", (ev) => {
    const target = ev.target;
    if (!(target instanceof HTMLInputElement || target instanceof HTMLSelectElement)) return;
    if (target.id === "participantRoleSelect") {
      evalState.form.participant_role = target.value || null;
      return;
    }
    if (target.dataset.kind === "sus") {
      const idx = Number(target.dataset.idx);
      evalState.form.sus_responses[idx] = Number(target.value);
    } else if (target.dataset.kind === "domain") {
      const key = target.dataset.key;
      if (DOMAIN_KEYS.includes(key)) {
        evalState.form.domain_responses[key] = Number(target.value);
      }
    }
  });
}

async function initEvaluation() {
  const errSession = document.getElementById("sessionGateError");
  const errConsent = document.getElementById("consentGateError");
  const errForm = document.getElementById("formSubmitError");

  try {
    evalState.config = await evalApi("/api/evaluation/config");
    document.getElementById("consentPlaceholderText").textContent =
      evalState.config.consent_placeholder_text;
    document.getElementById("ethicsNoticeBanner").textContent = evalState.config.ethics_notice;
    renderQuestionnaireItems();

    // Optional URL prefill of session_id / scenario_id / run_id text references ONLY (never skips gates).
    const params = new URLSearchParams(window.location.search);
    const qsSession = params.get("session_id");
    const qsScenario = params.get("scenario_id");
    const qsRun = params.get("run_id");
    if (qsSession) document.getElementById("sessionIdInput").value = qsSession;
    if (qsScenario) document.getElementById("scenarioRefInput").value = qsScenario;
    if (qsRun) document.getElementById("runRefInput").value = qsRun;
  } catch (err) {
    errSession.textContent = `Unable to load evaluation configuration: ${err?.message || err}`;
  }

  // Gate 1: Session Verification
  document.getElementById("verifySessionBtn").addEventListener("click", async () => {
    errSession.textContent = "";
    const sid = document.getElementById("sessionIdInput").value.trim();
    if (!sid) {
      errSession.textContent = "Please enter the facilitator-provided Session ID.";
      return;
    }
    try {
      const res = await evalApi("/api/evaluation/sessions/verify", {
        method: "POST",
        body: JSON.stringify({ session_id: sid }),
      });
      evalState.sessionId = res.session.session_id;
      evalState.scenarioId =
        document.getElementById("scenarioRefInput").value.trim() || res.session.scenario_id || null;
      evalState.runId =
        document.getElementById("runRefInput").value.trim() || res.session.run_id || null;
      document.getElementById("consentSessionLabel").textContent = evalState.sessionId;
      document.getElementById("consentAckCheck").checked = false;
      showStage("stageConsentGate");
    } catch (err) {
      errSession.textContent = err?.message || String(err);
    }
  });

  // Gate 2: Informed Consent Acknowledgement
  document.getElementById("proceedConsentBtn").addEventListener("click", async () => {
    errConsent.textContent = "";
    const ackBox = document.getElementById("consentAckCheck");
    if (!ackBox.checked) {
      errConsent.textContent = "You must tick the consent acknowledgement box to continue.";
      return;
    }
    try {
      const res = await evalApi("/api/evaluation/consent", {
        method: "POST",
        body: JSON.stringify({ session_id: evalState.sessionId, consent_acknowledged: true }),
      });
      evalState.participantCode = res.participant_code;
      evalState.consentAt = res.consent_acknowledged_at;
      document.getElementById("qSessionBadge").textContent = evalState.sessionId;
      document.getElementById("qScenarioBadge").textContent = evalState.scenarioId || "N/A";
      document.getElementById("qRunIdBadge").textContent = evalState.runId || "N/A";
      document.getElementById("qParticipantBadge").textContent = evalState.participantCode;
      document.getElementById("qConsentAtBadge").textContent = evalState.consentAt;
      showStage("stageQuestionnaire");
    } catch (err) {
      errConsent.textContent = err?.message || String(err);
    }
  });

  // Step 3: Form Submission with strict client-side validation
  document.getElementById("evaluationForm").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    errForm.textContent = "";
    if (evalState.submitted) {
      errForm.textContent = "Your response for this participant code has already been submitted.";
      return;
    }

    evalState.form.comments = document.getElementById("evalCommentsInput").value;
    const allowedRoles = evalState.config?.participant_roles || [];
    const check = validateEvaluationState(evalState.form, allowedRoles);
    if (!check.valid) {
      errForm.textContent = check.errors[0];
      return;
    }

    const submitBtn = document.getElementById("submitEvaluationBtn");
    submitBtn.disabled = true;

    try {
      const res = await evalApi("/api/evaluation/responses", {
        method: "POST",
        body: JSON.stringify({
          session_id: evalState.sessionId,
          participant_code: evalState.participantCode,
          scenario_id: evalState.scenarioId,
          run_id: evalState.runId,
          participant_role: evalState.form.participant_role,
          sus_responses: evalState.form.sus_responses,
          domain_responses: evalState.form.domain_responses,
          comments: evalState.form.comments || null,
        }),
      });
      evalState.submitted = true;
      document.getElementById("doneParticipantCode").textContent = res.participant_code;
      document.getElementById("doneSessionId").textContent = res.session_id;
      document.getElementById("doneSusScore").textContent = String(res.sus_score);
      document.getElementById("doneSubmittedAt").textContent = res.submitted_at;
      showStage("stageComplete");
    } catch (err) {
      errForm.textContent = err?.message || String(err);
      submitBtn.disabled = false;
    }
  });
}

window.addEventListener("DOMContentLoaded", initEvaluation);
