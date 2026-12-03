/**
 * Pure evaluation state initialization and strict client-side validation helpers.
 * Zero pre-filled rating defaults: all 10 SUS ratings, 4 domain ratings, and role start null.
 */

export const DOMAIN_KEYS = [
  "decision_realism",
  "algorithmic_transparency",
  "institutional_fit",
  "decision_usefulness",
];

/**
 * Create a clean, completely unselected evaluation payload state.
 */
export function createEmptyEvaluationState() {
  return {
    participant_role: null,
    sus_responses: Array(10).fill(null),
    domain_responses: {
      decision_realism: null,
      algorithmic_transparency: null,
      institutional_fit: null,
      decision_usefulness: null,
    },
    comments: "",
  };
}

function isValidLikert(value) {
  return Number.isInteger(value) && value >= 1 && value <= 5;
}

/**
 * Validate complete evaluation form state before enabling/sending POST /api/evaluation/responses.
 *
 * @param {object} state
 * @param {string[]} allowedRoles
 * @returns {{ valid: boolean, errors: string[] }}
 */
export function validateEvaluationState(state, allowedRoles = []) {
  const errors = [];
  if (!state || typeof state !== "object") {
    return { valid: false, errors: ["Evaluation state is missing."] };
  }

  const role = state.participant_role;
  if (!role || typeof role !== "string" || (allowedRoles.length > 0 && !allowedRoles.includes(role))) {
    errors.push("Please select your participant role category.");
  }

  const sus = state.sus_responses;
  if (!Array.isArray(sus) || sus.length !== 10) {
    errors.push("All 10 System Usability Scale (SUS) items are required.");
  } else {
    sus.forEach((val, idx) => {
      if (!isValidLikert(val)) {
        errors.push(`SUS item ${idx + 1} must have a rating from 1 to 5 selected.`);
      }
    });
  }

  const dom = state.domain_responses || {};
  for (const key of DOMAIN_KEYS) {
    if (!isValidLikert(dom[key])) {
      errors.push(`Domain item '${key}' must have a rating from 1 to 5 selected.`);
    }
  }

  return {
    valid: errors.length === 0,
    errors,
  };
}
