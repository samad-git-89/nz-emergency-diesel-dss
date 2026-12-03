"""FastAPI backend for the NZ Emergency Diesel Supply Chain Resilience DSS."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import copy
import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import io
import json
import math
import os
from pathlib import Path
import re
import sys
import threading
from typing import Any, Literal
import uuid

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend.engine.entities import load_geojson_entities
from backend.engine.kpis import compare_runs
from backend.engine.runner import DEFAULT_DATA_DIR, SimulationResult, load_scenario, run_simulation
from backend.evaluation import DEFAULT_EVALUATION_DB_PATH, register_evaluation_routes
from backend.gis_utils import load_geojson_layers, validate_geojson_directory

DEFAULT_BASE_DIR: Path = DEFAULT_DATA_DIR.parent
DEFAULT_SCENARIOS_DIR: Path = DEFAULT_DATA_DIR / "scenarios"
DEFAULT_FRONTEND_DIR: Path = DEFAULT_BASE_DIR / "frontend"
MAX_REPLICATIONS: int = 500
DEFAULT_REPLICATIONS: int = 100
MIN_HORIZON_H: float = 1.0
MAX_HORIZON_H: float = 720.0
SCENARIO_NAME_RE = re.compile(r"^[A-Za-z0-9_-]+(?:\.ya?ml)?$")

STATISTICAL_NOTES: dict[str, str] = {
    "mcse_definition": (
        "Monte Carlo standard error estimated across N replications as sample std (ddof=1) / sqrt(N)."
    ),
    "cvar90_definition": (
        "Conditional Value at Risk (upper 10% tail mean): mean of the worst ceil(0.1 * N) "
        "replications with fractional boundary weighting when 0.1 * N is non-integer."
    ),
    "blocked_origin_counts_unit": "customer_origin_epochs_per_replication",
    "band_interpretation_note": (
        "The p05-p95 band shows inter-replication empirical spread across Monte Carlo runs, "
        "not a confidence interval of the mean; discrete count series should be interpreted "
        "alongside the median (p50) and min-max bounds."
    ),
}


def _collect_package_versions() -> dict[str, str]:
    packages = (
        "fastapi",
        "pydantic",
        "simpy",
        "networkx",
        "numpy",
        "scipy",
        "pyyaml",
        "shapely",
        "pyproj",
    )
    versions: dict[str, str] = {"python": sys.version.split()[0]}
    for pkg in packages:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "unavailable"
    return versions


class DemandPrioritisationOverride(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool | None = None
    policy_name: Literal["priority_greedy", "optimization_milp", "optimization_stub"] | None = None
    priority_weights: dict[int, float] | None = None
    fixed_cost_nzd: float | None = Field(default=None, ge=0.0)
    hourly_cost_nzd: float | None = Field(default=None, ge=0.0)


class StockPrepositioningOverride(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool | None = None
    allocations_kl: dict[str, float] | None = None
    fixed_cost_nzd: float | None = Field(default=None, ge=0.0)
    cost_per_kl_nzd: float | None = Field(default=None, ge=0.0)


class CoastalShippingOverride(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool | None = None
    edges: list[str] | None = None
    fixed_cost_nzd: float | None = Field(default=None, ge=0.0)
    cost_per_voyage_nzd: float | None = Field(default=None, ge=0.0)


class ExtraCommercialTankersOverride(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool | None = None
    count_north: int | None = Field(default=None, ge=0, le=50)
    count_south: int | None = Field(default=None, ge=0, le=50)
    home_node_north: str | None = None
    home_node_south: str | None = None
    home_nodes_north: list[str] | None = None
    home_nodes_south: list[str] | None = None
    capacity_kl: float | None = Field(default=None, gt=0.0, le=100.0)
    speed_kmh: float | None = Field(default=None, gt=0.0, le=120.0)
    arrival_h: float | None = Field(default=None, ge=0.0, le=MAX_HORIZON_H)
    fixed_cost_per_tanker_nzd: float | None = Field(default=None, ge=0.0)
    hourly_cost_per_tanker_nzd: float | None = Field(default=None, ge=0.0)


class NzdfAssetsOverride(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool | None = None
    count_north: int | None = Field(default=None, ge=0, le=50)
    count_south: int | None = Field(default=None, ge=0, le=50)
    home_node_north: str | None = None
    home_node_south: str | None = None
    home_nodes_north: list[str] | None = None
    home_nodes_south: list[str] | None = None
    capacity_kl: float | None = Field(default=None, gt=0.0, le=100.0)
    speed_kmh: float | None = Field(default=None, gt=0.0, le=120.0)
    arrival_h: float | None = Field(default=None, ge=0.0, le=MAX_HORIZON_H)
    fixed_cost_per_asset_nzd: float | None = Field(default=None, ge=0.0)
    hourly_cost_per_asset_nzd: float | None = Field(default=None, ge=0.0)


class InterventionsOverride(BaseModel):
    model_config = ConfigDict(extra="forbid")

    demand_prioritisation: DemandPrioritisationOverride | None = None
    stock_prepositioning: StockPrepositioningOverride | None = None
    coastal_shipping: CoastalShippingOverride | None = None
    extra_commercial_tankers: ExtraCommercialTankersOverride | None = None
    nzdf_assets: NzdfAssetsOverride | None = None


class AssumptionsOverride(BaseModel):
    model_config = ConfigDict(extra="forbid")

    driver_max_shift_h: float | None = Field(default=None, ge=4.0, le=24.0)
    driver_mandatory_rest_h: float | None = Field(default=None, ge=1.0, le=24.0)
    proactive_rest_duty_fraction: float | None = Field(default=None, ge=0.0, le=1.0)
    urgent_autonomy_threshold_h: float | None = Field(default=None, ge=1.0, le=72.0)
    reorder_autonomy_threshold_h: float | None = Field(default=None, ge=1.0, le=120.0)
    reorder_fill_fraction: float | None = Field(default=None, ge=0.05, le=1.0)
    opt_solver: Literal["highs", "cbc"] | None = None
    opt_lookahead_h: float | None = Field(default=None, ge=1.0, le=120.0)
    opt_buffer_weight_fraction: float | None = Field(default=None, ge=0.0, le=2.0)
    opt_cross_island_penalty: float | None = Field(default=None, ge=0.0, le=50.0)
    opt_urgency_rules: bool | None = None
    opt_match_greedy_rest: bool | None = None


class DisruptionItemOverride(BaseModel):
    model_config = ConfigDict(extra="forbid")

    disruption_id: str = Field(..., min_length=1, max_length=80)
    enabled: bool | None = None
    severity: float | None = Field(default=None, ge=0.1, le=10.0)
    duration_multiplier: float | None = Field(default=None, ge=0.1, le=5.0)
    onset_h: float | None = Field(default=None, ge=0.0, le=MAX_HORIZON_H)


class DisruptionsOverride(BaseModel):
    model_config = ConfigDict(extra="forbid")

    severity_multiplier: float | None = Field(default=None, ge=0.25, le=4.0)
    duration_multiplier: float | None = Field(default=None, ge=0.25, le=4.0)
    items: list[DisruptionItemOverride] | None = Field(default=None, max_length=50)


class ScenarioRunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scenario_name: str = Field(..., min_length=1, max_length=100)
    replications: int = Field(default=DEFAULT_REPLICATIONS, ge=1, le=MAX_REPLICATIONS)
    base_seed: int | None = Field(default=None, ge=0, le=2_147_483_647)
    horizon_h: float | None = Field(default=None, ge=MIN_HORIZON_H, le=MAX_HORIZON_H)
    policy: Literal["priority_greedy", "optimization_milp", "optimization_stub"] | None = None
    interventions: InterventionsOverride | None = None
    assumptions: AssumptionsOverride | None = None
    disruptions: DisruptionsOverride | None = None


class CompareRunsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id_a: str = Field(..., min_length=1, max_length=64)
    run_id_b: str = Field(..., min_length=1, max_length=64)

    @model_validator(mode="after")
    def _distinct_or_valid(self) -> CompareRunsRequest:
        return self


@dataclass
class RunJob:
    """Mutable job state tracked for an asynchronous simulation run."""

    run_id: str
    scenario_name: str
    scenario_title: str
    base_seed: int
    config_hash: str
    replications: int
    horizon_h: float
    policy: str
    package_versions: dict[str, str]
    status: str = "queued"  # queued | running | completed | failed
    replications_completed: int = 0
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    completed_at: str | None = None
    error: str | None = None
    result: SimulationResult | None = None

    def metadata(self, *, cached: bool = False) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "scenario_name": self.scenario_name,
            "scenario_title": self.scenario_title,
            "base_seed": int(self.base_seed),
            "config_hash": self.config_hash,
            "replications": int(self.replications),
            "replications_completed": int(self.replications_completed),
            "horizon_h": float(self.horizon_h),
            "policy": self.policy,
            "package_versions": dict(self.package_versions),
            "status": self.status,
            "cached": bool(cached),
            "created_at": self.created_at,
            "completed_at": self.completed_at,
        }


def _scale_duration_dist(dist: dict[str, Any], mult: float) -> dict[str, Any]:
    """Scale a disruption duration distribution dictionary in place by ``mult``."""
    scaled = copy.deepcopy(dist)
    dtype = str(scaled.get("type", "fixed")).lower()
    if dtype == "fixed":
        scaled["value"] = round(max(0.0, float(scaled["value"]) * mult), 4)
    elif dtype == "uniform":
        scaled["low"] = round(max(0.0, float(scaled["low"]) * mult), 4)
        scaled["high"] = round(max(scaled["low"], float(scaled["high"]) * mult), 4)
    elif dtype == "triangular":
        scaled["low"] = round(max(0.0, float(scaled["low"]) * mult), 4)
        scaled["mode"] = round(max(scaled["low"], float(scaled["mode"]) * mult), 4)
        scaled["high"] = round(max(scaled["mode"], float(scaled["high"]) * mult), 4)
    elif dtype == "lognormal":
        if "mu" in scaled:
            scaled["mu"] = round(float(scaled["mu"]) + math.log(mult), 6)
        else:
            scaled["mean"] = round(max(1e-3, float(scaled.get("mean", 12.0)) * mult), 4)
    return scaled


def _apply_disruptions_override(config: dict[str, Any], override: DisruptionsOverride) -> None:
    """Apply validated severity, duration, and per-item disruption overrides to ``config``."""
    items = [copy.deepcopy(d) for d in config.get("disruptions", [])]
    by_id: dict[str, dict[str, Any]] = {str(d["disruption_id"]): d for d in items}

    if override.severity_multiplier is not None:
        sev_mult = float(override.severity_multiplier)
        for d in items:
            dtype = str(d.get("disruption_type", ""))
            if dtype in {"road_degraded", "ferry_degraded"}:
                d["severity"] = max(1.0, round(float(d.get("severity", 1.0)) * sev_mult, 4))
            elif dtype == "telecom_outage" and "dispatch_delay_h" in d:
                d["dispatch_delay_h"] = round(max(0.0, float(d["dispatch_delay_h"]) * sev_mult), 4)

    if override.duration_multiplier is not None:
        dur_mult = float(override.duration_multiplier)
        for d in items:
            if isinstance(d.get("duration_dist"), dict):
                d["duration_dist"] = _scale_duration_dist(d["duration_dist"], dur_mult)

    disabled_ids: set[str] = set()
    for item_ov in override.items or []:
        if item_ov.disruption_id not in by_id:
            raise HTTPException(
                status_code=422,
                detail=f"Unknown disruption_id '{item_ov.disruption_id}' for scenario.",
            )
        target = by_id[item_ov.disruption_id]
        if item_ov.enabled is False:
            disabled_ids.add(item_ov.disruption_id)
            continue
        if item_ov.onset_h is not None:
            target["onset_h"] = float(item_ov.onset_h)
        if item_ov.severity is not None:
            dtype = str(target.get("disruption_type", ""))
            if dtype == "telecom_outage":
                target["dispatch_delay_h"] = float(item_ov.severity)
            else:
                target["severity"] = float(item_ov.severity)
        if item_ov.duration_multiplier is not None and isinstance(target.get("duration_dist"), dict):
            target["duration_dist"] = _scale_duration_dist(
                target["duration_dist"], float(item_ov.duration_multiplier)
            )

    config["disruptions"] = [d for d in items if str(d["disruption_id"]) not in disabled_ids]


class JobManager:
    """Thread-safe background job runner and ``(config_hash, base_seed)`` result cache."""

    def __init__(
        self,
        data_dir: Path,
        scenarios_dir: Path,
        max_workers: int = 2,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.scenarios_dir = Path(scenarios_dir)
        self.package_versions = _collect_package_versions()
        self._lock = threading.RLock()
        self._jobs: dict[str, RunJob] = {}
        self._cache: dict[tuple[str, int], str] = {}
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="sim-run")

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=False)

    def resolve_scenario_path(self, scenario_name: str) -> tuple[str, Path]:
        raw = str(scenario_name).strip()
        if (
            not raw
            or "/" in raw
            or "\\" in raw
            or ".." in raw
            or "\x00" in raw
            or not SCENARIO_NAME_RE.match(raw)
        ):
            raise HTTPException(
                status_code=400,
                detail="Invalid scenario_name; only basenames inside data/scenarios are permitted.",
            )

        stem = raw[:-5] if raw.lower().endswith(".yaml") else (
            raw[:-4] if raw.lower().endswith(".yml") else raw
        )
        base_resolved = self.scenarios_dir.resolve()
        for ext in (".yaml", ".yml"):
            candidate = (base_resolved / f"{stem}{ext}").resolve()
            if candidate.parent == base_resolved and candidate.is_file():
                return stem, candidate

        raise HTTPException(status_code=404, detail=f"Scenario '{scenario_name}' not found.")

    def list_scenarios(self) -> list[dict[str, Any]]:
        if not self.scenarios_dir.exists():
            return []
        entries: list[dict[str, Any]] = []
        seen_stems: set[str] = set()
        for path in sorted(self.scenarios_dir.iterdir()):
            if not path.is_file() or path.suffix.lower() not in {".yaml", ".yml"}:
                continue
            if path.stem in seen_stems:
                continue
            seen_stems.add(path.stem)
            cfg = load_scenario(path)
            sim_cfg = cfg.get("simulation", {})
            entries.append(
                {
                    "scenario_name": path.stem,
                    "filename": path.name,
                    "name": str(cfg.get("name", path.stem)),
                    "description": str(cfg.get("description", "")).strip(),
                    "horizon_h": float(sim_cfg.get("horizon_h", 96.0)),
                    "default_replications": int(sim_cfg.get("replications", 30)),
                    "default_base_seed": int(sim_cfg.get("base_seed", 1001)),
                }
            )
        return entries

    def get_supply_nodes_by_island(self) -> dict[str, list[str]]:
        dataset = load_geojson_entities(self.data_dir, include_retail=False)
        north = sorted(
            nid for nid, node in dataset.supply_nodes.items() if node.island == "north"
        )
        south = sorted(
            nid for nid, node in dataset.supply_nodes.items() if node.island == "south"
        )
        return {"north": north, "south": south}

    def get_scenario_detail(self, scenario_name: str) -> dict[str, Any]:
        stem, yaml_path = self.resolve_scenario_path(scenario_name)
        cfg = load_scenario(yaml_path)
        sim_cfg = cfg.get("simulation", {})
        return {
            "scenario_name": stem,
            "filename": yaml_path.name,
            "name": str(cfg.get("name", stem)),
            "description": str(cfg.get("description", "")).strip(),
            "horizon_h": float(sim_cfg.get("horizon_h", 96.0)),
            "default_replications": int(sim_cfg.get("replications", 30)),
            "default_base_seed": int(sim_cfg.get("base_seed", 1001)),
            "disruptions": list(cfg.get("disruptions", [])),
            "interventions": copy.deepcopy(cfg.get("interventions", {})),
            "assumptions": copy.deepcopy(cfg.get("assumptions", {})),
            "supply_nodes_by_island": self.get_supply_nodes_by_island(),
        }

    def _validate_home_nodes(self, iv_updates: dict[str, Any]) -> None:
        valid_by_island = self.get_supply_nodes_by_island()
        for section_key in ("extra_commercial_tankers", "nzdf_assets"):
            section = iv_updates.get(section_key)
            if not isinstance(section, dict):
                continue
            for island, single_key, list_key in (
                ("north", "home_node_north", "home_nodes_north"),
                ("south", "home_node_south", "home_nodes_south"),
            ):
                allowed = set(valid_by_island[island])
                single_val = section.get(single_key)
                if single_val is not None and single_val not in allowed:
                    raise HTTPException(
                        status_code=422,
                        detail=(
                            f"Invalid {single_key} '{single_val}' for {section_key}; "
                            f"expected {island} island supply node in {sorted(allowed)}."
                        ),
                    )
                list_val = section.get(list_key)
                if isinstance(list_val, list):
                    for node_id in list_val:
                        if node_id not in allowed:
                            raise HTTPException(
                                status_code=422,
                                detail=(
                                    f"Invalid node '{node_id}' in {list_key} for {section_key}; "
                                    f"expected {island} island supply node in {sorted(allowed)}."
                                ),
                            )

    @staticmethod
    def _deep_merge(dst: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
        for key, val in updates.items():
            if val is None:
                continue
            if isinstance(val, dict) and isinstance(dst.get(key), dict):
                JobManager._deep_merge(dst[key], val)
            else:
                dst[key] = copy.deepcopy(val)
        return dst

    def _prepare_config(self, req: ScenarioRunRequest) -> tuple[str, dict[str, Any], int, str]:
        stem, yaml_path = self.resolve_scenario_path(req.scenario_name)
        config = load_scenario(yaml_path)

        sim_cfg = config.setdefault("simulation", {})
        sim_cfg["replications"] = int(req.replications)
        if req.horizon_h is not None:
            sim_cfg["horizon_h"] = float(req.horizon_h)
        horizon_h = float(sim_cfg.get("horizon_h", 96.0))
        if not (MIN_HORIZON_H <= horizon_h <= MAX_HORIZON_H):
            raise HTTPException(
                status_code=422,
                detail=f"horizon_h must be between {MIN_HORIZON_H} and {MAX_HORIZON_H} hours.",
            )

        base_seed = int(req.base_seed if req.base_seed is not None else sim_cfg.get("base_seed", 1001))
        sim_cfg["base_seed"] = base_seed

        if req.assumptions is not None:
            assumptions_updates = req.assumptions.model_dump(exclude_none=True)
            config.setdefault("assumptions", {}).update(assumptions_updates)

        if req.interventions is not None:
            iv_updates = req.interventions.model_dump(exclude_none=True)
            self._validate_home_nodes(iv_updates)
            self._deep_merge(config.setdefault("interventions", {}), iv_updates)

        if req.disruptions is not None:
            _apply_disruptions_override(config, req.disruptions)

        if req.policy is not None:
            dp_cfg = config.setdefault("interventions", {}).setdefault("demand_prioritisation", {})
            dp_cfg["policy_name"] = (
                "optimization_milp" if req.policy == "optimization_stub" else req.policy
            )
        else:
            dp_cfg = config.get("interventions", {}).get("demand_prioritisation", {})
            if dp_cfg.get("policy_name") == "optimization_stub":
                dp_cfg["policy_name"] = "optimization_milp"

        # Canonical config hash over the full resolved configuration (excluding base_seed,
        # which is paired alongside config_hash as the (config_hash, base_seed) cache key).
        canonical_cfg = copy.deepcopy(config)
        canonical_cfg.get("simulation", {}).pop("base_seed", None)
        canonical_payload = {"scenario_name": stem, "config": canonical_cfg}
        canonical_bytes = json.dumps(canonical_payload, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
        config_hash = hashlib.sha256(canonical_bytes).hexdigest()
        return stem, config, base_seed, config_hash

    def submit_run(self, req: ScenarioRunRequest) -> tuple[RunJob, bool]:
        stem, config, base_seed, config_hash = self._prepare_config(req)
        cache_key = (config_hash, base_seed)

        with self._lock:
            existing_id = self._cache.get(cache_key)
            if existing_id is not None and existing_id in self._jobs:
                existing_job = self._jobs[existing_id]
                if existing_job.status != "failed":
                    return existing_job, True

            run_id = uuid.uuid4().hex[:12]
            policy_name = str(
                config.get("interventions", {})
                .get("demand_prioritisation", {})
                .get("policy_name", "priority_greedy")
            )
            job = RunJob(
                run_id=run_id,
                scenario_name=stem,
                scenario_title=str(config.get("name", stem)),
                base_seed=base_seed,
                config_hash=config_hash,
                replications=int(config["simulation"]["replications"]),
                horizon_h=float(config["simulation"]["horizon_h"]),
                policy=policy_name,
                package_versions=self.package_versions,
                status="queued",
            )
            self._jobs[run_id] = job
            self._cache[cache_key] = run_id

        self._executor.submit(self._execute_job, run_id, config)
        return job, False

    def _execute_job(self, run_id: str, config: dict[str, Any]) -> None:
        with self._lock:
            job = self._jobs.get(run_id)
            if job is None:
                return
            job.status = "running"

        def _on_progress(done: int, _total: int) -> None:
            with self._lock:
                cur = self._jobs.get(run_id)
                if cur is not None:
                    cur.replications_completed = int(done)

        try:
            res = run_simulation(config, data_dir=self.data_dir, progress_callback=_on_progress)
        except Exception as exc:  # pragma: no cover - defensive runtime isolation
            with self._lock:
                job = self._jobs[run_id]
                job.status = "failed"
                job.error = str(exc)
                job.completed_at = datetime.now(timezone.utc).isoformat()
            return

        with self._lock:
            job = self._jobs[run_id]
            job.result = res
            job.status = "completed"
            job.completed_at = datetime.now(timezone.utc).isoformat()

    def get_job(self, run_id: str) -> RunJob:
        with self._lock:
            job = self._jobs.get(run_id)
            if job is None:
                raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
            return job

    def get_completed_job(self, run_id: str) -> RunJob:
        job = self.get_job(run_id)
        if job.status in {"queued", "running"}:
            raise HTTPException(
                status_code=409,
                detail=f"Run '{run_id}' is currently '{job.status}'; poll /runs/{run_id}/status.",
            )
        if job.status == "failed" or job.result is None:
            raise HTTPException(
                status_code=500,
                detail=f"Run '{run_id}' failed: {job.error or 'unknown error'}.",
            )
        return job


def _build_csv_export(job: RunJob) -> str:
    """Serialize run metadata, statistical notes, and headline KPIs into RFC-4180 CSV."""
    assert job.result is not None
    kpis = job.result.kpis
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["section", "metric", "value", "mcse", "p90", "cvar90", "unit_or_note"])

    meta = job.metadata()
    for key in (
        "run_id",
        "scenario_name",
        "scenario_title",
        "base_seed",
        "config_hash",
        "replications",
        "horizon_h",
        "policy",
        "created_at",
        "completed_at",
    ):
        writer.writerow(["metadata", key, meta[key], "", "", "", ""])

    for note_key, note_val in STATISTICAL_NOTES.items():
        writer.writerow(["statistical_note", note_key, note_val, "", "", "", ""])

    unmet = kpis["unmet_demand_total_kl"]
    writer.writerow(
        [
            "kpi",
            "unmet_demand_total_kl",
            unmet["mean"],
            unmet["mcse"],
            unmet["p90"],
            unmet["cvar90"],
            "kL",
        ]
    )
    p1 = kpis["demand_by_priority"]["1"]
    writer.writerow(
        ["kpi", "p1_unmet_kl", p1["unmet_kl_mean"], p1["unmet_kl_mcse"], p1["unmet_kl_p90"], p1["unmet_kl_cvar90"], "kL"]
    )
    writer.writerow(
        [
            "kpi",
            "p1_stockout_hours",
            kpis["stockout_hours"]["by_priority_mean"]["1"],
            kpis["stockout_hours"]["by_priority_mcse"]["1"],
            "",
            "",
            "h",
        ]
    )
    ttfd = kpis["time_to_first_delivery"]
    writer.writerow(
        [
            "kpi",
            "p1_mean_time_from_hazard_onset_h",
            ttfd["p1_mean_time_from_hazard_onset_h"],
            ttfd["p1_mean_time_from_hazard_onset_mcse"],
            "",
            "",
            "h (primary onset-relative)",
        ]
    )
    ofs = kpis["operational_feasibility_score"]
    writer.writerow(
        [
            "kpi",
            "operational_feasibility_score",
            ofs["mean"],
            ofs["mcse"],
            "",
            "",
            f"blocked_origin_counts_unit={ofs['blocked_origin_counts_unit']}",
        ]
    )
    writer.writerow(
        [
            "kpi",
            "intervention_cost_total_nzd",
            kpis["intervention_cost_nzd"]["total_mean"],
            kpis["intervention_cost_nzd"]["total_mcse"],
            "",
            "",
            "NZD",
        ]
    )
    writer.writerow(
        [
            "kpi",
            "fleet_utilization",
            kpis["fleet_utilization"]["mean"],
            kpis["fleet_utilization"]["mcse"],
            "",
            "",
            "fraction (continuous band p05-p95)",
        ]
    )
    return buf.getvalue()


def create_app(
    data_dir: Path | str = DEFAULT_DATA_DIR,
    scenarios_dir: Path | str = DEFAULT_SCENARIOS_DIR,
    frontend_dir: Path | str = DEFAULT_FRONTEND_DIR,
    evaluation_db_path: Path | str | None = None,
    facilitator_token: str | None = None,
    max_workers: int = 2,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    resolved_data_dir = Path(data_dir)
    resolved_scenarios_dir = Path(scenarios_dir)
    resolved_frontend_dir = Path(frontend_dir)
    env_eval_db = os.environ.get("EVALUATION_DB_PATH")
    resolved_eval_db = Path(
        evaluation_db_path
        if evaluation_db_path is not None
        else (env_eval_db if env_eval_db else DEFAULT_EVALUATION_DB_PATH)
    )

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        manager = JobManager(
            data_dir=resolved_data_dir,
            scenarios_dir=resolved_scenarios_dir,
            max_workers=max_workers,
        )
        app_instance.state.job_manager = manager
        try:
            yield
        finally:
            manager.shutdown()

    application = FastAPI(
        title="NZ Emergency Diesel Supply Chain Resilience DSS API",
        version="0.2.0",
        description=(
            "Monte Carlo discrete-event simulation API for New Zealand emergency diesel "
            "logistics, road/Cook Strait resilience, and operational feasibility assessment."
        ),
        lifespan=lifespan,
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:3000",
            "http://127.0.0.1:3000",
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:8000",
            "http://127.0.0.1:8000",
        ],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _mgr(request: Request) -> JobManager:
        return request.app.state.job_manager

    @application.get("/health")
    def health(request: Request) -> dict[str, Any]:
        mgr = _mgr(request)
        return {
            "status": "ok",
            "package_versions": mgr.package_versions,
        }

    @application.get("/scenarios")
    def list_scenarios(request: Request) -> dict[str, Any]:
        mgr = _mgr(request)
        return {"scenarios": mgr.list_scenarios()}

    @application.get("/scenarios/{scenario_name}")
    def get_scenario(scenario_name: str, request: Request) -> dict[str, Any]:
        mgr = _mgr(request)
        return mgr.get_scenario_detail(scenario_name)

    @application.post("/scenarios/run", status_code=202)
    def run_scenario_endpoint(req: ScenarioRunRequest, request: Request) -> dict[str, Any]:
        mgr = _mgr(request)
        job, cached = mgr.submit_run(req)
        return {
            "run_id": job.run_id,
            "status": job.status,
            "cached": cached,
            "metadata": job.metadata(cached=cached),
        }

    @application.get("/runs/{run_id}/status")
    def run_status(run_id: str, request: Request) -> dict[str, Any]:
        job = _mgr(request).get_job(run_id)
        total = max(1, int(job.replications))
        done = int(job.replications_completed)
        return {
            "run_id": job.run_id,
            "status": job.status,
            "replications_completed": done,
            "replications_total": int(job.replications),
            "progress": round(min(1.0, done / total), 4),
            "error": job.error,
            "metadata": job.metadata(),
        }

    @application.get("/runs/{run_id}/kpis")
    def run_kpis(run_id: str, request: Request) -> dict[str, Any]:
        job = _mgr(request).get_completed_job(run_id)
        assert job.result is not None
        return {
            "metadata": job.metadata(),
            "statistical_notes": dict(STATISTICAL_NOTES),
            "kpis": job.result.kpis,
        }

    @application.get("/runs/{run_id}/timeline")
    def run_timeline(run_id: str, request: Request) -> dict[str, Any]:
        job = _mgr(request).get_completed_job(run_id)
        assert job.result is not None
        return {
            "metadata": job.metadata(),
            "statistical_notes": dict(STATISTICAL_NOTES),
            "timeline": job.result.timeline,
        }

    @application.get("/runs/{run_id}/state")
    def run_state(
        run_id: str,
        request: Request,
        t: float = Query(default=0.0, ge=0.0, description="Simulation hour for replication 0 snapshot"),
    ) -> dict[str, Any]:
        job = _mgr(request).get_completed_job(run_id)
        assert job.result is not None
        if t > job.horizon_h + 1e-6:
            raise HTTPException(
                status_code=400,
                detail=f"Requested time t={t} exceeds scenario horizon_h={job.horizon_h}.",
            )
        state_snap = job.result.get_state_at(float(t))
        return {
            "metadata": job.metadata(),
            "replication": 0,
            "requested_t_h": float(t),
            "snapshot_time_h": float(state_snap.get("time_h", t)),
            "state": state_snap,
        }

    @application.get("/runs/{run_id}/events")
    def run_events(
        run_id: str,
        request: Request,
        event_type: str | None = Query(default=None),
        since_h: float | None = Query(default=None, ge=0.0),
        until_h: float | None = Query(default=None, ge=0.0),
        limit: int = Query(default=500, ge=1, le=5000),
    ) -> dict[str, Any]:
        job = _mgr(request).get_completed_job(run_id)
        assert job.result is not None
        events = job.result.events
        filtered: list[dict[str, Any]] = []
        for ev in events:
            t_ev = float(ev.get("time_h", 0.0))
            if event_type is not None and ev.get("event_type") != event_type:
                continue
            if since_h is not None and t_ev < since_h - 1e-9:
                continue
            if until_h is not None and t_ev > until_h + 1e-9:
                continue
            filtered.append(ev)

        return {
            "metadata": job.metadata(),
            "replication": 0,
            "total_events": len(filtered),
            "returned_events": min(len(filtered), limit),
            "events": filtered[:limit],
        }

    @application.post("/compare")
    def compare_runs_endpoint(req: CompareRunsRequest, request: Request) -> dict[str, Any]:
        mgr = _mgr(request)
        job_a = mgr.get_completed_job(req.run_id_a)
        job_b = mgr.get_completed_job(req.run_id_b)
        assert job_a.result is not None and job_b.result is not None
        try:
            comp = compare_runs(job_a.result, job_b.result)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        crn_paired = job_a.base_seed == job_b.base_seed
        warnings: list[str] = []
        if not crn_paired:
            warnings.append(
                f"Base seeds differ ({job_a.base_seed} vs {job_b.base_seed}); paired deltas are not CRN-aligned."
            )
        return {
            "run_a": job_a.metadata(),
            "run_b": job_b.metadata(),
            "crn_paired": crn_paired,
            "warnings": warnings,
            "statistical_notes": dict(STATISTICAL_NOTES),
            "comparison": comp,
        }

    @application.get("/runs/{run_id}/export")
    def export_run(
        run_id: str,
        request: Request,
        format: Literal["json", "csv"] = Query(default="json"),
    ) -> Response:
        job = _mgr(request).get_completed_job(run_id)
        assert job.result is not None
        if format == "csv":
            csv_body = _build_csv_export(job)
            return Response(
                content=csv_body,
                media_type="text/csv",
                headers={"Content-Disposition": f'attachment; filename="run_{job.run_id}_kpis.csv"'},
            )

        payload = {
            "metadata": job.metadata(),
            "statistical_notes": dict(STATISTICAL_NOTES),
            "kpis": job.result.kpis,
            "timeline": job.result.timeline,
        }
        return Response(
            content=json.dumps(payload, indent=2),
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="run_{job.run_id}.json"'},
        )

    @application.get("/gis/validate")
    def gis_validate(request: Request) -> dict[str, Any]:
        mgr = _mgr(request)
        return validate_geojson_directory(mgr.data_dir)

    @application.get("/gis/layers")
    def gis_layers(request: Request) -> dict[str, Any]:
        mgr = _mgr(request)
        return load_geojson_layers(mgr.data_dir, include_retail=False)

    for subdir in ("css", "js", "vendor"):
        asset_dir = resolved_frontend_dir / subdir
        if asset_dir.is_dir():
            application.mount(
                f"/{subdir}",
                StaticFiles(directory=str(asset_dir)),
                name=f"frontend-{subdir}",
            )

    @application.get("/", include_in_schema=False)
    def serve_index() -> Response:
        index_path = resolved_frontend_dir / "index.html"
        if not index_path.is_file():
            raise HTTPException(status_code=404, detail="Frontend index.html not found.")
        return FileResponse(str(index_path), media_type="text/html")

    register_evaluation_routes(
        application,
        db_path=resolved_eval_db,
        frontend_dir=resolved_frontend_dir,
        facilitator_token=facilitator_token,
    )

    return application


app = create_app()


if __name__ == "__main__":  # pragma: no cover - CLI convenience entry point
    import uvicorn

    uvicorn.run("backend.api:app", host="127.0.0.1", port=8000)
