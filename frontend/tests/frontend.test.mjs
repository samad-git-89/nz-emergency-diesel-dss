/**
 * Offline frontend unit tests (Node 22 built-in node:test runner).
 * Tests polyline snapping (including curved road & Cook Strait ferry segments),
 * formatting/colour-blind-safe badges, KPI cards, timeline SVG labels, and compare table.
 */

import test from "node:test";
import assert from "node:assert/strict";

import { buildEdgeGeometryIndex, interpolateAlongPolyline, resolveTankerLatLng } from "../js/polyline.js";
import { deltaDirectionMeta, edgeStateStyle, nodeVisualMeta } from "../js/format.js";
import { buildTimelineChartSvg } from "../js/charts.js";
import { renderKpiCardsHtml } from "../js/kpis.js";
import { renderCompareTableHtml } from "../js/compare.js";
import { createEmptyEvaluationState, validateEvaluationState } from "../js/evaluation_logic.js";

test("interpolateAlongPolyline snaps strictly along curved multi-vertex polyline (forward & reversed)", () => {
  // Dogleg route curving North before going East
  const curvedEdge = [
    [174.0, -40.0],
    [174.0, -39.0],
    [175.0, -39.0],
  ];

  // At progress=0.5 along equal 1-deg + 1-deg segments, tanker MUST sit right at the bend [lat=-39.0, lon=174.0],
  // NOT on the straight chord midpoint [-39.5, 174.5].
  const mid = interpolateAlongPolyline(curvedEdge, 0.5, false);
  assert.deepEqual(mid, [-39, 174]);

  // Quarter progress forward -> midpoint of vertical leg (-39.5, 174.0)
  const q1 = interpolateAlongPolyline(curvedEdge, 0.25, false);
  assert.deepEqual(q1, [-39.5, 174]);

  // Reversed direction at progress=0.25 starts from [175.0, -39.0] moving West to [174.5, -39.0]
  const revQ1 = interpolateAlongPolyline(curvedEdge, 0.25, true);
  assert.deepEqual(revQ1, [-39, 174.5]);
});

test("resolveTankerLatLng snaps tankers across curved Cook Strait ferry polyline", () => {
  const edgesFc = {
    type: "FeatureCollection",
    features: [
      {
        type: "Feature",
        properties: { edge_id: "FERRY_COOK_STRAIT", source: "TERM_WLG", target: "DEP_PIC" },
        geometry: {
          type: "LineString",
          coordinates: [
            [174.8, -41.28],
            [174.35, -41.15], // curved sea-lane waypoint
            [174.0, -41.29],
          ],
        },
      },
    ],
  };
  const edgeIndex = buildEdgeGeometryIndex(edgesFc);
  const nodeIndex = new Map([
    ["TERM_WLG", [174.8, -41.28]],
    ["DEP_PIC", [174.0, -41.29]],
  ]);

  const posForward = resolveTankerLatLng(
    {
      current_node: "TERM_WLG",
      transit_from: "TERM_WLG",
      transit_to: "DEP_PIC",
      transit_edge_id: "FERRY_COOK_STRAIT",
      transit_progress: 0.55,
      position: [174.4, -41.285], // straight-chord fallback that should be ignored
    },
    edgeIndex,
    nodeIndex
  );
  // Curved waypoint pulls latitude north around -41.15..-41.20 instead of straight chord -41.285
  assert.ok(posForward[0] > -41.22, `Expected ferry point along sea-lane curve, got lat=${posForward[0]}`);

  const posIdle = resolveTankerLatLng(
    { current_node: "DEP_PIC", transit_edge_id: null, transit_progress: null },
    edgeIndex,
    nodeIndex
  );
  assert.deepEqual(posIdle, [-41.29, 174]);
});

test("dual visual encodings never rely on colour alone", () => {
  const blocked = edgeStateStyle({ edge_type: "road" }, { edge_type: "road", status: "blocked", active: true, delay_multiplier: 1.0 });
  assert.ok(blocked.dashArray);
  assert.match(blocked.statusTag, /BLOCKED/);

  const delayed = edgeStateStyle({ edge_type: "road" }, { edge_type: "road", status: "degraded", active: true, delay_multiplier: 1.8 });
  assert.ok(delayed.dashArray);
  assert.match(delayed.statusTag, /DELAYED ×1\.8/);

  const p1Stockout = nodeVisualMeta(
    { tier: "customer", priority_tier: 1 },
    undefined,
    { in_stockout: true, stock_kl: 0, storage_capacity_kl: 50 }
  );
  assert.equal(p1Stockout.shape, "circle-double");
  assert.equal(p1Stockout.code, "P1!");
  assert.match(p1Stockout.stateText, /STOCKOUT/);

  const delta = deltaDirectionMeta("p1_unmet_kl", -12.5);
  assert.match(delta.text, /Reduced \(better\)/);
});

test("timeline SVG includes mean, median, and non-CI p05-p95 spread label", () => {
  const svgHtml = buildTimelineChartSvg(
    "Cumulative Unmet Demand (kL)",
    [0, 1, 2],
    {
      mean: [0, 5, 10],
      p05: [0, 1, 2],
      p50: [0, 4, 9],
      p95: [0, 12, 24],
      min: [0, 0, 0],
      max: [0, 15, 30],
    },
    "#D55E00",
    1,
    1,
    "kL"
  );
  assert.match(svgHtml, /spread across replications, not a confidence interval/);
  assert.match(svgHtml, /Median \(p50\)/);
  assert.match(svgHtml, /<polygon/);
  assert.match(svgHtml, /<polyline/);
});

test("KPI cards and comparison table render MCSE, P90, CVaR90, onset time, and paired deltas", () => {
  const kpiHtml = renderKpiCardsHtml({
    metadata: {
      run_id: "abc123def456",
      scenario_name: "north_island_cyclone",
      scenario_title: "North Island Cyclone",
      policy: "optimization_milp",
      replications: 100,
      base_seed: 1001,
      horizon_h: 96,
      config_hash: "0123456789abcdef0123456789abcdef",
    },
    statistical_notes: {
      mcse_definition: "MCSE = s / sqrt(N).",
      cvar90_definition: "CVaR90 = worst ceil(0.1*N) tail mean.",
    },
    kpis: {
      demanded_total_kl_mean: 420.5,
      unmet_demand_total_kl: { mean: 35.2, mcse: 2.1, p90: 68.0, cvar90: 79.5 },
      demand_by_priority: {
        "1": { unmet_kl_mean: 12.4, unmet_kl_mcse: 1.3, unmet_kl_p90: 25.0, unmet_kl_cvar90: 31.0, unmet_share_mean: 0.08, unmet_share_mcse: 0.01, demanded_kl_mean: 155.0 },
      },
      stockout_hours: {
        total_mean: 18.0,
        total_mcse: 1.4,
        total_p90: 34.0,
        total_cvar90: 41.0,
        by_priority_mean: { "1": 4.2, "2": 8.1, "3": 5.7 },
        by_priority_mcse: { "1": 0.5, "2": 0.8, "3": 0.6 },
      },
      time_to_first_delivery: {
        hazard_onset_h: 4.0,
        p1_mean_time_from_hazard_onset_h: 19.3,
        p1_mean_time_from_hazard_onset_mcse: 0.9,
        p1_mean_time_from_t0_h: 23.3,
        p1_mean_time_from_t0_mcse: 0.9,
        undelivered_count_mean: 0.1,
      },
      operational_feasibility_score: {
        mean: 0.86,
        mcse: 0.02,
        min: 0.72,
        unserved_attempts_mean: 3.4,
        blocked_origin_counts_unit: "customer_origin_epochs_per_replication",
        blocked_origin_counts_mean: { driver_shift: 12.0, loading_bay_power: 4.0, corridor_island: 8.5, tanker_capacity: 0.0 },
        capacity_constraint: { satisfied_by_construction: true },
      },
      intervention_cost_nzd: {
        total_mean: 85000,
        total_mcse: 1200,
        stock_prepositioning_mean: 39400,
        coastal_shipping_mean: 0,
        extra_commercial_tankers_mean: 45600,
        nzdf_assets_mean: 0,
      },
      fleet_utilization: { mean: 0.61, mcse: 0.02, p05: 0.48, p95: 0.74 },
      mass_balance: { all_passed: true, max_abs_error_kl: 0.0 },
    },
  });

  assert.match(kpiHtml, /79\.5 kL/);
  assert.match(kpiHtml, /68\.0 kL/);
  assert.match(kpiHtml, /19\.3 ± 0\.9 h/);
  assert.match(kpiHtml, /customer_origin_epochs_per_replication/);
  assert.match(kpiHtml, /Export CSV/);
  assert.match(kpiHtml, /Export JSON/);
  assert.match(kpiHtml, /Rolling-Horizon MILP \(PuLP\/CBC\)/);

  const cmpHtml = renderCompareTableHtml({
    run_a: { run_id: "r1", scenario_name: "north_island_cyclone", policy: "priority_greedy", base_seed: 1001 },
    run_b: { run_id: "r2", scenario_name: "north_island_cyclone", policy: "optimization_milp", base_seed: 1001 },
    crn_paired: true,
    warnings: [],
    comparison: {
      paired_replications: 100,
      summary: {
        p1_unmet_kl: { mean_delta: -10.5, mcse_delta: 0.8, p05_delta: -22.0, p90_delta: -1.0, p95_delta: 0.0 },
        intervention_cost_total_nzd: { mean_delta: 85000, mcse_delta: 500, p05_delta: 80000, p90_delta: 88000, p95_delta: 90000 },
      },
    },
  });
  assert.match(cmpHtml, /CRN PAIRED/);
  assert.match(cmpHtml, /Priority Greedy \(Baseline\)/);
  assert.match(cmpHtml, /Rolling-Horizon MILP \(PuLP\/CBC\)/);
  assert.match(cmpHtml, /-10\.50 ± 0\.80/);
  assert.match(cmpHtml, /Reduced \(better\)/);
  assert.match(cmpHtml, /Added cost/);
});

test("evaluation form initializes all ratings strictly to null and blocks incomplete or invalid entries", () => {
  const state = createEmptyEvaluationState();
  assert.equal(state.participant_role, null);
  assert.equal(state.sus_responses.length, 10);
  assert.ok(state.sus_responses.every((v) => v === null));
  assert.deepEqual(state.domain_responses, {
    decision_realism: null,
    algorithmic_transparency: null,
    institutional_fit: null,
    decision_usefulness: null,
  });

  const allowedRoles = ["CDEM / Emergency Management", "Other"];
  const emptyCheck = validateEvaluationState(state, allowedRoles);
  assert.equal(emptyCheck.valid, false);
  assert.ok(emptyCheck.errors.length >= 14);

  // Out-of-range rating blocked
  const badState = {
    participant_role: "CDEM / Emergency Management",
    sus_responses: [5, 1, 5, 1, 5, 1, 5, 1, 5, 6],
    domain_responses: {
      decision_realism: 4,
      algorithmic_transparency: 4,
      institutional_fit: 4,
      decision_usefulness: 4,
    },
  };
  assert.equal(validateEvaluationState(badState, allowedRoles).valid, false);

  // Valid complete payload passes
  const goodState = {
    participant_role: "CDEM / Emergency Management",
    sus_responses: [5, 1, 5, 1, 5, 1, 5, 1, 5, 1],
    domain_responses: {
      decision_realism: 4,
      algorithmic_transparency: 5,
      institutional_fit: 4,
      decision_usefulness: 5,
    },
  };
  const okCheck = validateEvaluationState(goodState, allowedRoles);
  assert.equal(okCheck.valid, true);
  assert.equal(okCheck.errors.length, 0);
});
