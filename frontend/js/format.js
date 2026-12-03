/**
 * Display formatting, Okabe-Ito colour-blind-safe styles, and non-colour visual encodings.
 * Pure presentation utilities only; zero simulation calculations.
 */

export const OKABE_ITO = {
  blue: "#0072B2",
  sky: "#56B4E9",
  bluishGreen: "#009E73",
  amber: "#E69F00",
  vermilion: "#D55E00",
  purple: "#CC79A7",
  ink: "#0F172A",
  muted: "#64748B",
  slateLight: "#CBD5E1",
};

export function escapeHtml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

export function fmtNum(val, decimals = 1, fallback = "N/A") {
  if (val === null || val === undefined || Number.isNaN(Number(val))) {
    return fallback;
  }
  return Number(val).toLocaleString("en-NZ", {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  });
}

export function fmtMeanMcse(mean, mcse, unit = "", decimals = 1) {
  if (mean === null || mean === undefined || Number.isNaN(Number(mean))) {
    return "N/A";
  }
  const suffix = unit ? ` ${unit}` : "";
  const mText = fmtNum(mean, decimals);
  if (mcse === null || mcse === undefined || Number.isNaN(Number(mcse))) {
    return `${mText}${suffix}`;
  }
  return `${mText} ± ${fmtNum(mcse, decimals)}${suffix}`;
}

export function fmtCurrencyNzd(val) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) {
    return "N/A";
  }
  return `NZ$${Math.round(Number(val)).toLocaleString("en-NZ")}`;
}

/**
 * Dual-encoded (colour + stroke dash + text tag) styling for network edges.
 *
 * @param {object} props Static edge GeoJSON properties
 * @param {object | undefined} dynState Dynamic replication-0 edge state at time t
 */
export function edgeStateStyle(props, dynState) {
  const edgeType = String(dynState?.edge_type || props?.edge_type || "road");
  const status = String(dynState?.status || props?.status || "open");
  const active = dynState ? Boolean(dynState.active) : Boolean(props?.active_by_default ?? true);
  const delayMult = Number(dynState?.delay_multiplier ?? props?.delay_multiplier ?? 1.0);
  const ferryQueue = Number(dynState?.ferry_queue_len ?? 0);

  if (!active) {
    return {
      color: OKABE_ITO.muted,
      weight: 2,
      opacity: 0.45,
      dashArray: "4 8",
      statusTag: edgeType === "coastal_shipping" ? "COASTAL INACTIVE" : "INACTIVE",
    };
  }

  if (status === "blocked") {
    return {
      color: OKABE_ITO.vermilion,
      weight: 4.5,
      opacity: 0.95,
      dashArray: "3 7",
      statusTag: "BLOCKED [X]",
    };
  }

  if (status === "degraded" || delayMult > 1.05) {
    return {
      color: OKABE_ITO.amber,
      weight: 4.5,
      opacity: 0.95,
      dashArray: "10 6",
      statusTag: `DELAYED ×${delayMult.toFixed(1)}`,
    };
  }

  if (edgeType === "ferry") {
    return {
      color: OKABE_ITO.purple,
      weight: 4,
      opacity: 0.95,
      dashArray: "12 4 3 4",
      statusTag: ferryQueue > 0 ? `FERRY OPEN (Q=${ferryQueue})` : "FERRY OPEN",
    };
  }

  if (edgeType === "coastal_shipping") {
    return {
      color: OKABE_ITO.bluishGreen,
      weight: 3.5,
      opacity: 0.9,
      dashArray: "14 6",
      statusTag: "COASTAL ACTIVE",
    };
  }

  return {
    color: OKABE_ITO.blue,
    weight: 3,
    opacity: 0.85,
    dashArray: null,
    statusTag: "OPEN",
  };
}

/**
 * Dual-encoded (shape + label code + colour) metadata for supply and customer nodes.
 */
export function nodeVisualMeta(props, dynSupply, dynCustomer) {
  const tier = String(props?.tier || "customer");
  const priority = Number(props?.priority_tier || 2);

  if (tier === "import_terminal") {
    const out = dynSupply && (!dynSupply.pumping_operational || dynSupply.port_outage);
    return {
      shape: "diamond",
      code: out ? "TM!" : "TERM",
      color: out ? OKABE_ITO.vermilion : OKABE_ITO.blue,
      stroke: OKABE_ITO.ink,
      size: 24,
      stateText: out ? (dynSupply.port_outage ? "PORT OUTAGE" : "POWER OFF") : "OPERATIONAL",
    };
  }

  if (tier === "bulk_storage") {
    const out = dynSupply && !dynSupply.pumping_operational;
    return {
      shape: "square",
      code: out ? "BK!" : "BULK",
      color: out ? OKABE_ITO.vermilion : OKABE_ITO.sky,
      stroke: OKABE_ITO.ink,
      size: 21,
      stateText: out ? "POWER OFF" : "OPERATIONAL",
    };
  }

  if (tier === "depot") {
    const out = dynSupply && !dynSupply.pumping_operational;
    return {
      shape: "triangle",
      code: out ? "DP!" : "DEP",
      color: out ? OKABE_ITO.amber : OKABE_ITO.bluishGreen,
      stroke: OKABE_ITO.ink,
      size: 21,
      stateText: out ? "NO BACKUP PWR" : "OPERATIONAL",
    };
  }

  const inStockout = Boolean(dynCustomer?.in_stockout);
  const stockFrac =
    dynCustomer && dynCustomer.storage_capacity_kl > 0
      ? dynCustomer.stock_kl / dynCustomer.storage_capacity_kl
      : 1;
  const lowStock = !inStockout && stockFrac < 0.25;

  let color = OKABE_ITO.blue;
  let stateText = "ADEQUATE";
  if (inStockout) {
    color = OKABE_ITO.vermilion;
    stateText = "STOCKOUT [!]";
  } else if (lowStock) {
    color = OKABE_ITO.amber;
    stateText = "LOW STOCK [<25%]";
  } else if (priority === 1) {
    color = OKABE_ITO.purple;
  }

  return {
    shape: priority === 1 ? "circle-double" : "circle",
    code: inStockout ? `P${priority}!` : `P${priority}`,
    color,
    stroke: OKABE_ITO.ink,
    size: priority === 1 ? 22 : 17,
    stateText,
  };
}

/**
 * Build directional badge metadata for CRN paired comparison deltas (run_b - run_a).
 * Never encodes direction by colour alone: always pairs glyph + explicit word.
 */
export function deltaDirectionMeta(metricKey, deltaVal) {
  const val = Number(deltaVal);
  if (!Number.isFinite(val) || Math.abs(val) < 1e-6) {
    return { badgeClass: "delta-neutral", text: "= No change" };
  }
  const higherIsBetter = metricKey === "operational_feasibility_score" || metricKey === "fleet_utilization";
  if (metricKey === "intervention_cost_total_nzd") {
    return {
      badgeClass: val > 0 ? "delta-cost-up" : "delta-improved",
      text: val > 0 ? "+ Added cost" : "- Lower cost",
    };
  }
  const improved = higherIsBetter ? val > 0 : val < 0;
  return improved
    ? { badgeClass: "delta-improved", text: higherIsBetter ? "▲ Higher (better)" : "▼ Reduced (better)" }
    : { badgeClass: "delta-worse", text: higherIsBetter ? "▼ Lower (worse)" : "▲ Increased (worse)" };
}

export function formatPolicyLabel(policyCode) {
  if (policyCode === "optimization_milp" || policyCode === "optimization_stub") {
    return "Rolling-Horizon MILP (PuLP/CBC)";
  }
  return "Priority Greedy (Baseline)";
}
