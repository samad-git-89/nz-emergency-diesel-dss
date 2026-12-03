# Modelling Assumptions & Formal Specification

**Project:** Aotearoa Emergency Diesel Supply Decision-Support System (PhD Research Software)  
**Single Source of Truth:** Python SimPy discrete-event engine (`backend/engine/`)

---

## 1. Scope & Research Integrity Rules

1. **Diesel Only:** The model tracks automotive/industrial diesel fuel exclusively. No petrol, aviation fuel, or multi-product pipeline blending is modelled.
2. **Standardised Units:**
   - Fuel volume: **kilolitres (`kL`)**
   - Distance: **kilometres (`km`)**
   - Time: **hours (`h`)** relative to simulation start `t = 0`
   - Speed: **kilometres per hour (`km/h`)**
   - Cost: **New Zealand Dollars (`NZD`)**
   - Coordinate Reference System (GIS): **WGS 84 (`EPSG:4326`)**, coordinates in `[longitude, latitude]`.
3. **Zero Simulation Math in Frontend:** The web dashboard performs zero simulation, routing, stochastic sampling, or KPI calculations. All values originate from the Python engine via the FastAPI API.
4. **No LLM or External AI Calls:** Neither the backend nor the frontend calls any Large Language Model or external AI service.
5. **Illustrative Placeholders Only:** Every numerical parameter, capacity, hourly demand rate, disruption duration, fleet size, and NZD cost in `/data` is marked **ILLUSTRATIVE**. No annual exceedance probabilities (AEPs) are hard-coded, and no literature citations are invented.

---

## 2. Supply Chain Tiers & Network Topology

### 2.1 Tiers
1. **Import Terminals (`import_terminal`):** Primary maritime entry points (`TERM_TRG`, `TERM_WLG`, `TERM_LYT`). Receive scheduled ship resupply arrivals, hold large tank reserves, and operate multi-bay tanker loading racks.
2. **Bulk Storage (`bulk_storage`):** Intermediate high-volume storage hubs (`BULK_AKL`, `BULK_DUN`). May receive road transfers (or coastal shipping if `maritime_access: true`).
3. **Regional Depots (`regional_depot`):** Regional distribution hubs (`DEP_HAM`, `DEP_NPL`, `DEP_NAP`, `DEP_PIC`, `DEP_CHC`). Replenished from terminals/bulk storage and dispatch tankers to customers.
4. **Critical Customers (`critical_customer`):** End-user sites with continuous hourly diesel consumption and on-site tanks:
   - **Priority 1:** Hospitals, emergency services, core telecom exchanges.
   - **Priority 2:** Freight and food distribution hubs.
   - **Priority 3:** Other essential municipal/infrastructure services.
5. **Optional Retail Tier (`retail`, Priority 3):** Disabled by default (`include_retail: false`). When enabled via scenario config, synthetic retail forecourts are included as Priority 3 demand nodes.

### 2.2 Multi-Modal Graph & Water-Crossing Invariant
- Represented as a `networkx` graph with three explicit edge types:
  1. `road`: Connects nodes on the **same island** (`north`–`north` or `south`–`south`).
  2. `ferry`: Inter-island Cook Strait link (`TERM_WLG`–`DEP_PIC`). Carries `capacity_tankers`, `schedule_interval_h`, and `boarding_turnaround_h`.
  3. `coastal_shipping`: Maritime bulk transfer links between maritime-capable ports (`TERM_*`, `BULK_DUN`). Disabled by default (`active_by_default: false`) and activated only when the `coastal_shipping` intervention is enabled.
- **Strict Water-Crossing Rule:** Road tankers **must never** cross between the North Island and South Island except by traversing an active `ferry` edge (subject to ferry schedule waiting time, turnaround overhead, and concurrent tanker capacity). Tankers never traverse `coastal_shipping` edges, and `road` edges are validated to never span distinct islands.
- **Shortest Travel-Time Routing:** At dispatch time `t`, effective edge travel time is:
  $$\tau_e(t) = \frac{L_e}{v_e} \cdot m_e(t) \cdot \varepsilon_e$$
  where $L_e$ is `length_km`, $v_e$ is `speed_kmh` (capped if necessary by vehicle speed), $m_e(t)$ is the active disruption `delay_multiplier` ($\ge 1.0$), and $\varepsilon_e$ is the replication-level travel-time noise multiplier. Edges with `status == "blocked"` (or whose endpoints suffer a blocking terminal outage when disallowed) are excluded from routing.

---

## 3. SimPy Resources & Physical Mechanics

1. **Loading Bays:** Each terminal, bulk storage, and regional depot has a `simpy.Resource(capacity=loading_bays)`. Loading a quantity $Q$ (kL) occupies one bay for:
   $$t_{\text{load}} = t_{\text{setup}} + \frac{Q}{\text{bay\_throughput\_kl\_per\_h}}$$
   where $t_{\text{setup}}$ is `load_turnaround_h` (ILLUSTRATIVE: 0.75 h).
2. **Ship Arrivals:** Each operational import terminal receives scheduled resupply ships every `ship_resupply_interval_h` hours delivering `min(ship_resupply_qty_kl, storage_capacity_kl - current_stock_kl)` unless the terminal is experiencing a `port_outage`. Overflow beyond tank capacity is not injected (preserving exact mass balance).
3. **Tanker Fleet & Driver Shift/Rest Limits:**
   - Each tanker has tank capacity $C_k$ (kL), nominal cruise speed, island assignment, and availability time `available_from_h`.
   - Each driver tracks cumulative duty hours since the last rest period (`duty_h`). Mandatory off-duty rest of `driver_mandatory_rest_h` (ILLUSTRATIVE default: `10.0` h, resetting `duty_h = 0.0` upon completion and excluded from `fleet_utilization`) is triggered under three explicit rules, all parameterised via scenario `assumptions:` (with ILLUSTRATIVE engine defaults):
     1. **Post-trip shift completion:** Immediately after completing a trip when `duty_h >= driver_max_shift_h` (ILLUSTRATIVE default: `11.0` h).
     2. **Proactive high-duty idle rest:** When an idle, undispatched tanker has accumulated `duty_h >= proactive_rest_duty_fraction * driver_max_shift_h` (`proactive_rest_duty_fraction` ILLUSTRATIVE default: `0.55`).
     3. **Demand-driven shift-blocked idle rest:** When a needy customer has no shift-feasible dispatch at the current step, yet an idle tanker with `duty_h > 0` could legally execute the trip on a fresh shift (`est_trip_h <= driver_max_shift_h`) and is blocked solely by accumulated duty (`duty_h + est_trip_h > driver_max_shift_h`), the single best such idle tanker enters mandatory `driver_mandatory_rest_h` rest so it resets to `duty_h = 0.0` for the next cycle. Trips whose single-leg duration `est_trip_h` exceeds `driver_max_shift_h` even on a fresh shift remain infeasible and are never waived.
   - **Configurable Dispatch & Rest Thresholds (all ILLUSTRATIVE defaults under `assumptions:`):**
     - `driver_max_shift_h`: `11.0` h
     - `driver_mandatory_rest_h`: `10.0` h
     - `proactive_rest_duty_fraction`: `0.55`
     - `urgent_autonomy_threshold_h`: `12.0` h
     - `reorder_autonomy_threshold_h`: `24.0` h
     - `reorder_fill_fraction`: `0.65`
4. **Customer Consumption & Stockout:**
   - Customers consume diesel continuously (discretised at `time_step_h = 1.0` h or event boundaries) at rate $d_i(t)$ (kL/h):
     $$d_i(t) = d_{i,\text{base}} \cdot \begin{cases} \mu_{i,\text{power}} & \text{if zone electricity is out at } t \\ 1.0 & \text{otherwise} \end{cases}$$
   - If on-site tank stock $S_i(t)$ reaches 0 while $d_i(t) > 0$, unmet demand accumulates as `unmet_demand_kl` and `stockout_hours` increments for the duration $S_i(t) = 0$.
   - Deliveries to a customer are capped by available tank ullage (`storage_capacity_kl - S_i(t)`) so tanks never overfill.

---

## 4. Infrastructure Interdependencies & Disruptions

1. **Regional Electricity Outage (`electricity_outage` on `zone_id`):**
   - Multiplies hourly demand of all customers in that zone by `power_outage_demand_multiplier` (backup generator load).
   - Disables loading-bay pumping at any terminal/depot in that zone where `has_backup_power == false` (tankers cannot load there until power restores).
2. **Regional Telecom Outage (`telecom_outage` on `zone_id`):**
   - Adds a configurable `dispatch_delay_h` communication delay before dispatch orders targeting customers or depots in the affected zone can be confirmed and initiated.
3. **Time-Varying Disruptions:**
   - Each disruption specifies `onset_h`, `severity`, and a `duration_dist` (`fixed`, `uniform`, `triangular`, `lognormal`) sampled once per replication using the replication's `numpy.random.Generator`.
   - Restoration occurs at `onset_h + sampled_duration_h`.

---

## 5. Fuel Mass-Balance Invariant

At the end of every replication (and at any snapshot time $t$), exact diesel conservation holds within floating-point tolerance ($10^{-6}$ kL):

$$\sum_{v \in \text{Supply}} S_v(t) + \sum_{c \in \text{Customers}} S_c(t) + \sum_{k \in \text{InTransit}} Q_k(t) + \sum_{c \in \text{Customers}} D_{c,\text{consumed}}(t) = \sum_{v \in \text{Supply}} S_v(0) + \sum_{c \in \text{Customers}} S_c(0) + R_{\text{ship}}(t)$$

where:
- $S_v(t)$ = stock at supply nodes (terminals, bulk storage, depots) at time $t$,
- $S_c(t)$ = on-site tank stock at customers at time $t$,
- $Q_k(t)$ = fuel currently loaded on tankers or coastal vessels in transit at time $t$,
- $D_{c,\text{consumed}}(t)$ = cumulative fuel physically burned/consumed by customers up to time $t$ (excluding unmet demand during stockout),
- $R_{\text{ship}}(t)$ = cumulative fuel actually unloaded into terminals from resupply ships up to time $t$.

---

## 6. Stochastic Design & Reproducibility

1. **Explicit `numpy.random.Generator` Seeds:** Every replication $r \in \{0, \dots, N-1\}$ creates an isolated `np.random.default_rng(base_seed + r * 1009)` (or deterministic `SeedSequence` child streams).
2. **Common Random Numbers (CRN):** Comparing Scenario A vs Scenario B with the same `base_seed` uses paired replication streams (`r = 0..N-1`), so paired differences $\Delta_r = \text{KPI}_{B,r} - \text{KPI}_{A,r}$ cancel Monte Carlo variance.
3. **Travel-Time Noise Sampling Rule:** Edge travel-time noise multipliers $\varepsilon_e$ are sampled **once per edge per replication** (or once per scheduled period if configured), **never** inside candidate dispatch evaluations. This guarantees route comparisons within a replication do not gain artificial variance or bias from repeated sampling.
4. **Empirical Percentile Time Series:** Every time series (e.g., cumulative unmet demand, total system stock, active stockouts, fleet utilization) is recorded at every time step $t$ for each replication $r$. Across the $N$ replications, the engine reports the exact empirical `mean`, `p05` (`np.percentile(..., 5)`), `p50` (median, `np.percentile(..., 50)`), `p95` (`np.percentile(..., 95)`), `min`, and `max` at each $t$. Final-state standard deviations are **never** scaled to fabricate bands.
   - **Interpretation of `[p05, p95]`:** The `p05`–`p95` band represents the empirical **spread across Monte Carlo replications** (a 90% inter-replication prediction interval), **not** a confidence interval of the mean.
   - **Zero-inflated, discrete count, and degenerate point-mass series:** For discrete count metrics such as `active_stockouts`—and for **zero-inflated continuous series** such as `cumulative_unmet_demand_kl` in near-nominal baseline runs (where $\ge 90\%$ of replications are `0.0 kL` and only 1–2 replications incur a positive tail)—the arithmetic mean is pulled above the 95th percentile (`mean > p95`) whenever tail mass exceeds the small or zero `p95` value. Discrete count and zero-inflated series should therefore be displayed with the **median (`p50`)** as the central line, which universally satisfies `p05 <= p50 <= p95` (while `min <= mean <= max` holds universally for all series).

---

## 7. KPI Definitions

1. **Met & Unmet Demand by Priority Tier ($p \in \{1, 2, 3\}$):**
   - For replication $r$ and tier $p$: total demanded $D_{p,r}$ (kL), total consumed/met $M_{p,r}$ (kL), total unmet $U_{p,r} = D_{p,r} - M_{p,r}$ (kL), and unmet share $u_{p,r} = U_{p,r} / D_{p,r}$.
   - Reported across replications: **Mean**, **MCSE** (Monte Carlo Standard Error $= s / \sqrt{N}$ with $s = \text{std}(\cdot, \text{ddof}=1)$), **P90** (`np.percentile(..., 90)`), and **CVaR90** (exact empirical worst-10% tail expectation): with replications sorted descending $x_{(0)} \ge x_{(1)} \ge \dots \ge x_{(N-1)}$, tail mass $q = 0.1 N$, $k = \lfloor q \rfloor$, and fractional weight $f = q - k \in [0, 1)$,
     $$\text{CVaR}_{90} = \frac{\sum_{i=0}^{k-1} x_{(i)} + f \cdot x_{(k)}}{q}$$
     (handling ties and zero-inflated distributions without distorting the 10% tail mass, e.g., 29 zeros and one `1.0` in $N = 30$ replications yields $\text{CVaR}_{90} = 1/3 \approx 0.333$).
2. **Time to First Delivery per Customer ($T_{c,\text{first}}$):**
   - **Headline intervention KPIs** are total unmet diesel (kL), Priority-1 unmet diesel (kL), stockout hours, and **time to Priority-1 first delivery since earliest hazard onset** (`p1_mean_time_from_hazard_onset_h` $\pm$ `mcse`, hours elapsed from `hazard_onset_h = min(onset_h)` to the first delivery arriving at `t >= hazard_onset_h`). Time to first delivery from `t = 0` (`p1_mean_time_from_t0_h`) is retained as a **secondary diagnostic**.
   - If a customer receives no delivery within the horizon $H$, it is flagged `delivered: false` (right-censored at $H$ for `censored_mean_time_h` and counted explicitly in `undelivered_count_mean`).
   - **Initial Customer Tank Fill (ILLUSTRATIVE):** Customers start at realistic pre-event fill levels (70–85% of `storage_capacity_kl`, above `reorder_fill_fraction = 0.65` and `reorder_autonomy_threshold_h = 24.0 h`) so baseline and hazard runs are not driven by an artificial `t = 0` shortage.
3. **Stockout Hours:**
   - Total customer-hours where $S_c(t) \le 10^{-6}$ kL while $d_c(t) > 0$, reported in aggregate and by priority tier (with `mcse`).
4. **Intervention Cost (NZD) & Configurable Placement:**
   - Sum of enabled intervention fixed mobilisation costs plus variable costs (prepositioned kL $\times$ per-kL cost, coastal voyages $\times$ voyage cost, active hours $\times$ hourly tanker/NZDF charter rate), reported with `total_mcse`. All unit costs are **ILLUSTRATIVE**.
   - `extra_commercial_tankers` and `nzdf_assets` accept configurable staging nodes (`home_node_north`, `home_node_south`, or per-unit lists `home_nodes_north`, `home_nodes_south`).
5. **Operational Feasibility Score ($\text{OFS} \in [0, 1]$) & Blocked-Origin Diagnostics:**
   - Overall OFS is defined with a single, consistent dispatch-attempt denominator across executed dispatches and unserved urgent dispatch attempts (reported with `mean`, `mcse`, and `min`):
     $$\text{OFS}_r = \frac{N_{\text{feasible\_dispatches}, r}}{\max(1, N_{\text{feasible\_dispatches}, r} + N_{\text{unserved\_urgent\_attempts}, r})}$$
   - **Blocked-Origin Diagnostic Counts (`blocked_origin_counts_unit = "customer_origin_epochs_per_replication"`):** Rather than mixing customer-attempt and origin-count denominators into inconsistent component ratios, the engine reports explicit blocked-origin diagnostic counts (`blocked_origin_counts_mean` and `blocked_origin_counts_by_customer_mean`). **Exact counting unit:** at each hourly dispatch decision epoch $t \in [0, H]$, for every **unserved urgent customer** (evaluating all stocked same-island origins) and every **delayed customer** (evaluating all stocked same-island origins strictly faster under nominal open-road travel time than the fallback origin used), each `(customer, candidate_origin, decision_epoch)` tuple blocked by constraint $k$ increments the count by 1, summed over $[0, H]$ per replication and averaged across the $N$ replications:
     1. **Driver Shift/Rest (`driver_shift`):** Origin is operational and reachable, yet every idle tanker exceeds `driver_max_shift_h`.
     2. **Loading Bay / Asset Power (`loading_bay_power`):** Origin facility is experiencing a `port_outage` or lacks pumping power (`has_backup_power == false` during a zone `electricity_outage`).
     3. **Corridor & Island (`corridor_island`):** No active unblocked island-respecting path (`road` / `ferry`) connects tanker, origin, and customer.
     4. **Tanker Capacity (`tanker_capacity`, flagged `satisfied_by_construction: true`):** Validated in `validate_dispatch_feasibility` ($Q \le C_k$), but satisfied by construction in `GreedyPriorityDispatchPolicy` (which clamps $Q \le C_k$) and reported under `capacity_constraint`.
6. **Fleet Utilization:**
   - Ratio of total tanker active hours (loading + loaded transit + unloading + return transit, excluding mandatory off-shift rest) to total available fleet-hours over $[0, H]$.
7. **Bottleneck Identification:**
   - Automated diagnostic ranking the top constrained assets across replications:
     - Loading bays with highest mean queue wait hours (`bay_wait_h`),
     - Blocked/degraded edges causing largest cumulative detour hours or blocked shortest paths,
     - Depots hitting stock depletion (`stock_zero_hours`),
     - Ferry/coastal links with highest queue or utilisation saturation.

---

## 8. Pluggable Dispatch Policy Interface

- `DispatchPolicy` defines `select_dispatches(state, network, rng_or_config)` returning validated dispatch orders.
- **`GreedyPriorityDispatchPolicy` (Baseline):** Identifies needy customers when projected autonomy $\le$ `reorder_autonomy_threshold_h` (ILLUSTRATIVE default: `24.0` h) or tank fill fraction $\le$ `reorder_fill_fraction` (ILLUSTRATIVE default: `0.65`). Separates needy customers into an imminent-stockout band (projected autonomy $\le$ `urgent_autonomy_threshold_h`, ILLUSTRATIVE default: `12.0` h) and a routine top-up band ($>$ `urgent_autonomy_threshold_h`), ranking each band strictly by priority tier ($1 \succ 2 \succ 3$), projected time-to-stockout urgency, and shortest valid travel time (incorporating telecom delay and driver shift availability), assigning the highest-scoring feasible `(tanker, origin_depot, customer, route, qty_kl)` tuples. Only one idle shift-blocked tanker is reserved for mandatory rest per unserved needy customer at a time.
- **`OptimizationDispatchPolicy` (Rolling-Horizon MILP via SciPy HiGHS / PuLP + CBC):** Replaces the stub with a deterministic rolling-horizon MILP solved at each decision epoch $t$ over lookahead $H = \min(\text{opt\_lookahead\_h}, \max(1.0, T_{\text{horizon}} - t))$ using in-process `scipy.optimize.milp` (HiGHS, `opt_solver = "highs"`, default) or `pulp.PULP_CBC_CMD` (`opt_solver = "cbc"` fallback; single-threaded with fixed random seeds and per-epoch `opt_solver_time_limit_s = 2.0` s safeguard fallback to `GreedyPriorityDispatchPolicy`, logging every fallback). Switching to in-process HiGHS avoids spawning external `cbc.exe` processes across thousands of rolling epochs (~3.3–4.2$\times$ faster full-simulation runtime) while yielding identical optima on non-degenerate hand-solvable instances; on hazard-scenario rollouts with alternative (tied) epoch optima, solver tie-breaking can diverge downstream shift and queue timings across multi-epoch DES runs.
  - **Sets:**
    - $K$: idle tankers currently available ($t \ge \text{available\_from\_h}$)
    - $I$: operational supply origins (`stock_kl >= 5.0` for customers; `stock_kl >= 0.40 * storage_capacity_kl` for regional depot replenishment)
    - $J = J_C \cup J_D$: eligible needy customers ($J_C$) and low regional depots ($J_D$, fill $< 0.35$)
    - $\mathcal{F} \subseteq K \times I \times J$: tuples $(k,i,j)$ passing pre-solved shortest-path `("road", "ferry")` routing and `validate_dispatch_feasibility`
  - **Parameters (with ILLUSTRATIVE defaults in `config.assumptions`):**
    - Priority weights $w_j$ (from `priority_weights`; boosted `1.25x` when projected autonomy $\le$ `urgent_autonomy_threshold_h` under base defaults, or boosted by `opt_urgency_band_multiplier = 20.0` when `opt_urgency_rules = true`; depot weight $0.02 \min w$)
    - Ullage $U_j = \max(0, \text{Cap}_j - (S_j + P_j))$, lookahead projected deficit $D_j(H) = \min(U_j, \max(0, r_j(t) H - (S_j + P_j)))$, buffer target $B_j = \max(0, U_j - D_j(H))$
    - Minimum delivery $q_{\min, j}$ (`5.0` kL or `U_j` for customers; `15.0` kL for depots), maximum feasible quantity $q^{\max}_{k,i,j} = \min(C_k, U_j, A_{i,j})$, trip duration $\tau_{k,i,j}$ (reposition + load + delivery + unload), transport cost proxy $c_{k,i,j} = 3.5\,\text{km} + 450\,\text{ferry\_crossings}$, cross-island flag count $m_{k,i,j} \in \{0,1,2\}$
    - Objective & policy rule defaults (base Phase 5): `opt_solver = "highs"`, `opt_lookahead_h = 24.0` h, `opt_solver_time_limit_s = 2.0` s, `opt_buffer_weight_fraction = 0.05`, `opt_travel_time_weight = 0.05`, `opt_cost_weight = 1e-4`, `opt_cross_island_penalty = 2.0`, `opt_urgency_rules = false`, `opt_urgency_band_multiplier = 20.0`, `opt_match_greedy_rest = false`
  - **Decision Variables:**
    - $x_{k,i,j} \in \{0,1\}$: binary dispatch assignment for feasible tuple $(k,i,j) \in \mathcal{F}$
    - $q_{k,i,j} \in [0, q^{\max}_{k,i,j}]$: continuous delivery volume (kL)
    - $u_j \in [0, D_j(H)]$ ($j \in J_C$): projected unmet demand shortfall over $H$ (kL)
    - $b_j \in [0, B_j]$ ($j \in J$): remaining preventive buffer shortfall below full ullage (kL)
  - **Objective:**
    $$\min \sum_{j \in J_C} w_j u_j + \sum_{j \in J} \alpha_{\text{buf}} w_j b_j + \sum_{(k,i,j) \in \mathcal{F}} \bigl(\beta_{\text{time}} \tau_{k,i,j} + \beta_{\text{cost}} c_{k,i,j} + \gamma_{\text{island}} m_{k,i,j}\bigr) x_{k,i,j}$$
  - **Constraints:**
    1. $\sum_{(i,j)\in\mathcal{F}_k} x_{k,i,j} \le 1 \quad \forall k \in K$ (at most one trip per idle tanker at epoch $t$)
    2. $q_{\min,j} x_{k,i,j} \le q_{k,i,j} \le q^{\max}_{k,i,j} x_{k,i,j} \quad \forall (k,i,j) \in \mathcal{F}$ (capacity and minimum load coupling)
    3. $\sum_{(k,j)\in\mathcal{F}_i} q_{k,i,j} \le A_i \quad \forall i \in I$ and $\sum_{(k,j\in J_D)\in\mathcal{F}_i} q_{k,i,j} \le \max(0, A_i - 0.30\,\text{Cap}_i)$ (depot stock & reserve limits)
    4. $\sum_{(k,i)\in\mathcal{F}_j} q_{k,i,j} \le U_j$ and $u_j + b_j + \sum_{(k,i)\in\mathcal{F}_j} q_{k,i,j} \ge U_j \quad \forall j \in J$ ($u_j = 0$ for depots)
    5. Feasibility by arc filtering + post-solve guard (`validate_dispatch_feasibility`): tanker capacity, driver shift (`duty_h + est_trip_h <= driver_max_shift_h`), pumping operational/power, unblocked `road`/`ferry` paths only, strictly no non-ferry water crossings.
  - **Phase 5.1 Diagnostic, Fairness-Ablation, and Calibration Findings ($N=100$, CRN):**
    - *Why Phase 5 base MILP trailed Greedy on `alpine_fault_compound.yaml` (`45.542` vs `12.690` kL unmet on `base_seed = 1001`):* Diagnostics show zero idle-urgent missed feasible dispatches (`0.0` h) and identical P1 first-dispatch times, ruling out solver timeouts (`0` fallbacks) or delayed P1 start. Instead, without Greedy's proactive rest rule (`duty_h >= 0.55 * driver_max_shift_h` when no urgent `<= 12` h customer exists), the base MILP exhausted South Island driver shifts on routine trips—causing `12.94` h/rep of tankers idle with urgent demand (`2.15` h Greedy) and heavy unmet demand at `CUST_TIM_ESS` (`28.794` vs `6.746` kL) and `CUST_DUN_FRT` (`14.968` vs `4.800` kL), alongside near-zero depot replenishment (`0.08` vs `3.40` road replenishment dispatches/rep).
    - *Fairness ablation (`opt_urgency_rules = true`, `opt_match_greedy_rest = true`):* Giving the MILP the same proactive rest and urgency-band separation rules collapses its `alpine_fault_compound` unmet demand from `45.542` to `14.350` kL (`+1.660 +/- 0.981` kL vs Greedy, within `2 * MCSE`).
    - *Separate-seed calibration & holdout uncertainty:* Weight/horizon sensitivity (`opt_buffer_weight_fraction`, `opt_cross_island_penalty`, `opt_lookahead_h`) was conducted strictly on calibration seeds (`base_seed = 5001`, $N=100$), selecting `(0.25, 0.0, 48.0)` with rest/urgency rules enabled, and evaluated ONCE on the holdout seed set (`base_seed = 1001`, $N=100$). On holdout CRN comparison vs Greedy, paired total unmet deltas are all within `2 * MCSE` (`-0.187 +/- 0.233` baseline, `-1.366 +/- 1.625` cyclone, `-1.283 +/- 1.278` alpine), and paired bootstrap 95% CIs (2,000 resamples) for `CVaR90` cross zero in all three scenarios—meaning neither policy dominates on total unmet fuel or tail risk under $N=100$. Conversely, on `alpine_fault_compound`, P1 unmet remains higher for calibrated MILP than Greedy (`1.394` vs `0.337` kL, delta `+1.057 +/- 0.457` kL $> 2\,\text{MCSE}$) because finite linear tier weights allow lower-tier/buffer dispatches to delay occasional P1 dispatches relative to Greedy's strict lexicographic tier order.
  - **What the Rolling-Horizon MILP Does NOT Model:**
    - *No multi-trip chaining across future epochs:* Each epoch solves single-trip assignments over lookahead $H$ (`myopic` receding horizon); it does not schedule return legs, future driver rests, or multi-stop tours inside the MILP.
    - *Certainty-equivalent snapshot only (no two-stage stochastic recourse):* Disruption restoration times, power loss durations, and edge noise follow realized simulation states at epoch $t$ without explicit future uncertainty scenarios inside the solver.
    - *No endogenous bay or Cook Strait ferry queuing inside the MILP:* Resource contention at loading bays and ferry sailings is enforced by the SimPy discrete-event engine after dispatch, not constrained jointly across tankers inside the epoch LP.
    - *Exogenous coastal shipping:* Bulk coastal resupply voyages continue on their separate scheduled vessel process and are not MILP decision variables.

---

## 9. GIS Validation & Data Licensing

- `backend/gis_utils.py` validates CRS (`EPSG:4326`), geometry types, required attributes, duplicate node IDs/coordinates, and island/edge connectivity, returning structured errors before graph conversion.
- **OpenStreetMap (OSM / OSMnx):** Licensed under the **Open Database License (ODbL)**. Any derived map or dataset using OSM data must carry attribution and respect ODbL share-alike obligations.
- **NZTA National Road Centreline:** Licensed for **non-commercial use only** and **must not be redistributed**. It is **never** bundled in this repository; users wishing to use it locally must supply their own lawfully obtained copy outside version control.

---

## 10. Separate Practitioner Evaluation Module (`/evaluation`)

- Served on a distinct `/evaluation` route, isolated from the simulation dashboard.
- Gated by a participant **Session ID** and an **informed-consent acknowledgment screen** (marked *"replace with ethics-approved wording"*).
- Collects categorical **participant role** and optional free text; **no personal names** or PII are recorded.
- Administers the validated **10-item System Usability Scale (SUS)** plus **4 domain items** (decision realism, algorithmic transparency, institutional fit, decision usefulness), all 5-point Likert (`1` to `5`) **initialised to `null`** with submission strictly blocked until every item is answered.
- **SUS Score Formula:**
  $$\text{SUS} = 2.5 \times \left[ \sum_{i \in \{1,3,5,7,9\}} (s_i - 1) + \sum_{i \in \{2,4,6,8,10\}} (5 - s_i) \right] \in [0, 100]$$
- Evaluation records are stored in a dedicated evaluation store separate from simulation run artefacts, linked only by `scenario_id`, and exportable as anonymised CSV/JSON.

---

## 11. Known Synthetic-Data Limitations

- **Scenario severity ordering is an artefact of synthetic assumptions:** The relative severity of bundled scenarios (for example, `alpine_fault_compound.yaml` vs `north_island_cyclone.yaml`) depends directly on synthetic choices for depot locations, backup-power flags (e.g., `DEP_CHC` having backup power and `360 kL` initial stock vs `DEP_NAP` lacking backup power), fleet home nodes (e.g., `TK_SI_04` stationed at `DEP_PIC`), and illustrative initial tank fill levels (`70–85%`). Results must **not** be interpreted as an empirical ranking of New Zealand hazard impacts.
- **Geographic omissions (West Coast and remote corridors):** The six simplified synthetic zones (`NI_UPPER`, `NI_CENTRAL`, `NI_LOWER`, `SI_UPPER`, `SI_CANTERBURY`, `SI_LOWER`) **omit the West Coast of the South Island** (as well as Northland, East Cape/Gisborne, and remote alpine/Fiordland corridors), which are among New Zealand's highest-vulnerability single-corridor fuel isolation regions during Alpine Fault and severe storm events.
- **Unvalidated illustrative parameters:** All tank capacities, hourly demand rates, electricity-outage demand multipliers, restoration duration distributions, fleet sizes, and NZD intervention costs are illustrative research placeholders and require domain calibration before operational or policy use.

---

## 11. Known Synthetic-Data Limitations

1. **Scenario Severity Ordering Is Synthetic-Topology Dependent:** Relative impact rankings between bundled hazard scenarios (for example, `alpine_fault_compound.yaml` versus `north_island_cyclone.yaml`) depend directly on illustrative synthetic choices—specifically regional depot placement, which facilities are assigned `has_backup_power: true` (e.g., `DEP_CHC` vs `DEP_NAP`), tanker home-node assignments (e.g., `TK_SI_04` at `DEP_PIC`), and initial tank inventories. Bundled outputs **must not** be interpreted as an empirical ranking of New Zealand natural-hazard fuel risks.
2. **Geographic Omissions (Including the West Coast):** The 6 simplified synthetic polygons (`NI_UPPER`, `NI_CENTRAL`, `NI_LOWER`, `SI_UPPER`, `SI_CANTERBURY`, `SI_LOWER`) and 22 nodes omit major real-world single-corridor fuel vulnerability regions—most notably the **South Island West Coast** (along with Northland, East Cape / Gisborne, and remote alpine / Fiordland passes), which are primary isolation corridors in real Alpine Fault and severe storm events.
3. **Illustrative Calibration Only:** All tank capacities, burn rates, power-outage demand multipliers, disruption durations, fleet counts, rest/urgency thresholds, and NZD costs are uncalibrated illustrative placeholders created for software verification and methodological prototyping.
