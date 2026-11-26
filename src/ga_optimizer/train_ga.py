# -*- coding: utf-8 -*-
"""
Genetic Algorithm trainer for DionController using Kessler Game scenarios.
Supports Stage 1 (core), Stage 2 (FIS boundaries/arbitration), and Stage 3 (enemy awareness).
"""

from __future__ import annotations

import os

# Set single-threaded BLAS before importing numpy to avoid CPU contention across workers.
for _env_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_var, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import inspect
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

_ROOT_DIR = Path(__file__).resolve().parent.parent
_CTRL_DIR = _ROOT_DIR / "controller"
for _p in (str(_ROOT_DIR), str(_CTRL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
from kesslergame import GraphicsType, KesslerGame, Scenario, TrainerEnvironment

from dion_controller import DionController

@dataclass(frozen=True)
class FitnessWeights:
    accuracy_weight: float = 25.0
    death_penalty: float = 50.0
    clear_bonus_weight: float = 10.0
    enemy_death_bonus: float = 25.0
    score_margin_weight: float = 0.5


# Per-worker state initialized once per process in ProcessPoolExecutor
_WORKER_TRAINER: Optional[TrainerEnvironment] = None
_WORKER_SCENARIOS: Optional[Sequence[Scenario]] = None
_WORKER_WEIGHTS: FitnessWeights = FitnessWeights()
_WORKER_OPPONENT_CHROM: Optional[Tuple[float, ...]] = None

_SCENARIO_SUPPORTS_SEED = "seed" in inspect.signature(Scenario.__init__).parameters

# Ordered (low_gene, high_gene, min_gap) FIS membership constraints
_ORDERED_GENE_PAIRS: Tuple[Tuple[str, str, float], ...] = (
    ("aim_zero_width", "aim_small_peak", 1e-3),
    ("aim_small_peak", "aim_large_peak", 1e-3),
    ("evade_close_d_max", "evade_mid_d_peak", 1.0),
    ("evade_soon_t_max", "evade_later_t_peak", 0.05),
    ("evade_lat_deadband", "evade_lat_peak", 0.02),
    ("btime_long_min", "btime_short_max", 0.05),
    ("aim_turn_z_half", "aim_turn_small_peak", 1.0),
    ("aim_turn_small_peak", "aim_turn_large_start", 1.0),
    ("thrust_z_half", "thrust_small_peak", 5.0),
    ("thrust_small_peak", "thrust_large_start", 5.0),
    ("enemy_mine_close_d", "enemy_mine_mid_d", 10.0),
)

_FROZEN_GENES: Tuple[Tuple[str, str, float], ...] = []

_STAGE_1_GENES = frozenset(DionController.GA_PARAM_NAMES[:17])
_STAGE_2_GENES = frozenset(DionController.GA_PARAM_NAMES[17:31])
_STAGE_3_GENES = frozenset(DionController.GA_PARAM_NAMES[31:])


def _validate_controller_schema() -> None:
    n_names = len(DionController.GA_PARAM_NAMES)
    n_bounds = len(DionController.GA_PARAM_BOUNDS)
    n_defaults = len(DionController.DEFAULT_CHROMOSOME)
    if not (n_names == n_bounds == n_defaults):
        raise ValueError(
            f"Controller chromosome mismatch: names={n_names}, bounds={n_bounds}, defaults={n_defaults}"
        )

def _build_active_mask(train_stage: str) -> np.ndarray:
    names = DionController.GA_PARAM_NAMES
    valid_names = set(names)
    # unknown = _FROZEN_GENES - valid_names
    # if unknown:
    #     raise ValueError(f"Unknown gene(s) in _FROZEN_GENES: {sorted(unknown)}")

    if train_stage == "all":
        allowed = valid_names
    elif train_stage == "stage1":
        allowed = set(_STAGE_1_GENES)
    elif train_stage == "stage2":
        allowed = set(_STAGE_2_GENES)
    elif train_stage == "stage3":
        allowed = set(_STAGE_3_GENES)
    elif train_stage == "stage23":
        allowed = set(_STAGE_2_GENES | _STAGE_3_GENES)
    else:
        raise ValueError(f"Unknown train_stage '{train_stage}'.")

    active_names = allowed #- _FROZEN_GENES
    if not active_names:
        raise ValueError(f"All genes for train_stage='{train_stage}' are frozen.")

    return np.asarray([n in active_names for n in names], dtype=bool)


def _default_train_settings() -> Dict[str, Any]:
    return {
        "perf_tracker": True,
        "graphics_type": None,
        "graphics_obj": None,
        "realtime_multiplier": 0,
        "frequency": 30,
    }


def _make_scenario(seed: int, **kwargs: Any) -> Scenario:
    if _SCENARIO_SUPPORTS_SEED:
        kwargs["seed"] = seed
    return Scenario(**kwargs)


def build_training_scenarios(base_seed: int = 42, mode: str = "all") -> List[Scenario]:
    """
    Creates deterministic training scenarios covering both solo asteroid clearing
    (Stages 1 & 2) and 2-ship competitive duels (Stage 3 Enemy Awareness).
    """
    solo_scenarios = [
        _make_scenario(
            seed=base_seed + 1,
            name="GA_Sparse_Drift",
            num_asteroids=10,
            ship_states=[
                {"position": (500.0, 400.0), "angle": 90.0, "lives": 3, "team": 1, "mines_remaining": 3}
            ],
            map_size=(1000, 800),
            time_limit=30.0,
            ammo_limit_multiplier=0,
            stop_if_no_ammo=False,
        ),
        _make_scenario(
            seed=base_seed + 2,
            name="GA_Dense_Cluster",
            num_asteroids=25,
            ship_states=[
                {"position": (500.0, 400.0), "angle": 0.0, "lives": 3, "team": 1, "mines_remaining": 3}
            ],
            map_size=(1000, 800),
            time_limit=30.0,
            ammo_limit_multiplier=0,
            stop_if_no_ammo=False,
        ),
        _make_scenario(
            seed=base_seed + 3,
            name="GA_High_Tempo_Sprint",
            num_asteroids=18,
            ship_states=[
                {"position": (250.0, 200.0), "angle": 45.0, "lives": 3, "team": 1, "mines_remaining": 3}
            ],
            map_size=(1000, 800),
            time_limit=20.0,
            ammo_limit_multiplier=0,
            stop_if_no_ammo=False,
        ),
    ]

    duel_scenarios = [
        # Wide separation: exercises enemy_stalk_weight, lead-time mine trapping, and score race.
        _make_scenario(
            seed=base_seed + 101,
            name="GA_Duel_Open",
            num_asteroids=18,
            ship_states=[
                {"position": (250.0, 400.0), "angle": 0.0, "lives": 3, "team": 1, "mines_remaining": 3},
                {"position": (750.0, 400.0), "angle": 180.0, "lives": 3, "team": 2, "mines_remaining": 3},
            ],
            map_size=(1000, 800),
            time_limit=30.0,
            ammo_limit_multiplier=0,
            stop_if_no_ammo=False,
        ),
        # Close-quarters dense field: heavily stresses enemy_ship_buffer and close/mid enemy mine distances.
        _make_scenario(
            seed=base_seed + 102,
            name="GA_Duel_Close_Dense",
            num_asteroids=24,
            ship_states=[
                {"position": (420.0, 400.0), "angle": 45.0, "lives": 3, "team": 1, "mines_remaining": 3},
                {"position": (580.0, 400.0), "angle": 225.0, "lives": 3, "team": 2, "mines_remaining": 3},
            ],
            map_size=(1000, 800),
            time_limit=25.0,
            ammo_limit_multiplier=0,
            stop_if_no_ammo=False,
        ),
    ]

    if mode == "solo":
        return solo_scenarios
    if mode == "duel":
        return duel_scenarios
    return solo_scenarios + duel_scenarios


def _is_multi_ship(scenario: Scenario) -> bool:
    return len(getattr(scenario, "ship_states", [])) > 1


def _extract_metrics(
    score: Any,
    team_score: Any,
    scenario: Scenario,
    team_id: int = 1,
) -> Dict[str, float]:
    """
    Safely pulls performance metrics from Kessler Game score and team objects across versions.
    """
    asteroids_hit = float(
        getattr(team_score, "asteroids_hit", getattr(team_score, "asteroids_destroyed", 0.0))
    )
    bullets_hit = float(getattr(team_score, "bullets_hit", 0.0))
    bullets_fired = float(
        getattr(team_score, "bullets_fired", getattr(team_score, "shots_fired", 0.0))
    )
    mines_dropped = float(
        getattr(team_score, "mines_dropped", getattr(team_score, "mines_fired", 0.0))
    )
    deaths = float(getattr(team_score, "deaths", 0.0))

    sim_time = float(
        getattr(score, "sim_time", getattr(team_score, "sim_time", scenario.time_limit))
    )
    accuracy = float(
        getattr(team_score, "accuracy", bullets_hit / bullets_fired if bullets_fired > 0.0 else 0.0)
    )

    # Only award the clear-time bonus when all asteroids were cleared, not on early death.
    stop_reason = getattr(score, "stop_reason", None)
    if stop_reason is not None:
        cleared = "no_asteroids" in str(stop_reason).lower()
    else:
        team_ships = [
            s for s in getattr(scenario, "ship_states", []) if int(s.get("team", 1)) == team_id
        ]
        initial_lives = sum(int(s.get("lives", 3)) for s in team_ships) or 3
        cleared = sim_time < float(scenario.time_limit) and deaths < initial_lives

    time_remaining_ratio = (
        max(0.0, (float(scenario.time_limit) - sim_time) / max(float(scenario.time_limit), 1e-6))
        if cleared
        else 0.0
    )

    return {
        "asteroids_hit": asteroids_hit,
        "bullets_fired": bullets_fired,
        "bullets_hit": bullets_hit,
        "mines_dropped": mines_dropped,
        "accuracy": accuracy,
        "deaths": deaths,
        "time_remaining_ratio": time_remaining_ratio,
    }


def _select_team_scores(score: Any) -> Tuple[Any, Optional[Any]]:
    teams = list(score.teams)
    if len(teams) == 1:
        return teams[0], None
    my_team = next((t for t in teams if getattr(t, "team_id", None) == 1), teams[0])
    enemy_team = next((t for t in teams if t is not my_team), teams[1])
    return my_team, enemy_team


def evaluate_chromosome(
    chromosome: Sequence[float],
    trainer: TrainerEnvironment,
    scenarios: Sequence[Scenario],
    weights: FitnessWeights = FitnessWeights(),
    opponent_chromosome: Optional[Sequence[float]] = None,
) -> float:
    """
    Evaluates DionController(chromosome) across solo and duel scenarios and returns mean fitness.
    """
    opp_chrom = (
        opponent_chromosome
        if opponent_chromosome is not None
        else DionController.DEFAULT_CHROMOSOME
    )
    total_fitness = 0.0

    for scenario in scenarios:
        candidate = DionController(chromosome=chromosome)
        if _is_multi_ship(scenario):
            opponent = DionController(chromosome=opp_chrom)
            controllers = [candidate, opponent]
        else:
            controllers = [candidate]

        score, _ = trainer.run(scenario=scenario, controllers=controllers)
        my_team, enemy_team = _select_team_scores(score)
        metrics = _extract_metrics(score, my_team, scenario, team_id=1)

        scenario_fitness = (
            metrics["asteroids_hit"]
            + weights.accuracy_weight * metrics["accuracy"]
            - weights.death_penalty * metrics["deaths"]
            + weights.clear_bonus_weight * metrics["time_remaining_ratio"]
        )

        if enemy_team is not None:
            enemy_metrics = _extract_metrics(score, enemy_team, scenario, team_id=2)
            scenario_fitness += (
                weights.enemy_death_bonus * enemy_metrics["deaths"]
                + weights.score_margin_weight
                * (metrics["asteroids_hit"] - enemy_metrics["asteroids_hit"])
            )

        total_fitness += scenario_fitness

    return float(total_fitness / max(len(scenarios), 1))


def _init_worker(
    scenarios: Sequence[Scenario],
    trainer_settings: Dict[str, Any],
    weights: FitnessWeights,
    opponent_chromosome: Tuple[float, ...],
) -> None:
    """
    Initializes process-local trainer and scenario data once per worker process.
    """
    global _WORKER_TRAINER, _WORKER_SCENARIOS, _WORKER_WEIGHTS, _WORKER_OPPONENT_CHROM

    for _p in (str(_ROOT_DIR), str(_CTRL_DIR)):
        if _p not in sys.path:
            sys.path.insert(0, _p)

    _WORKER_TRAINER = TrainerEnvironment(settings=trainer_settings)
    _WORKER_SCENARIOS = scenarios
    _WORKER_WEIGHTS = weights
    _WORKER_OPPONENT_CHROM = opponent_chromosome


def _eval_worker_chromosome(chromosome: List[float]) -> float:
    """
    Worker entry point used by ProcessPoolExecutor to score a single chromosome.
    """
    assert _WORKER_TRAINER is not None and _WORKER_SCENARIOS is not None
    return evaluate_chromosome(
        chromosome=chromosome,
        trainer=_WORKER_TRAINER,
        scenarios=_WORKER_SCENARIOS,
        weights=_WORKER_WEIGHTS,
        opponent_chromosome=_WORKER_OPPONENT_CHROM,
    )

def _generate_asteroid_states(
    rng: np.random.Generator,
    num_asteroids: int,
    map_size: Tuple[int, int],
    ship_states: Sequence[Dict[str, Any]],
    speed_range: Tuple[float, float] = (45.0, 130.0),
    min_ship_clearance: float = 140.0,
) -> List[Dict[str, Any]]:
    W, H = float(map_size[0]), float(map_size[1])
    ship_positions = [s["position"] for s in ship_states]
    asteroids: List[Dict[str, Any]] = []

    for _ in range(num_asteroids):
        for _attempt in range(50):
            x = float(rng.uniform(0.0, W))
            y = float(rng.uniform(0.0, H))
            if all(
                np.hypot((x - sx + W * 0.5) % W - W * 0.5, (y - sy + H * 0.5) % H - H * 0.5)
                >= min_ship_clearance
                for sx, sy in ship_positions
            ):
                break
        asteroids.append(
            {
                "position": (x, y),
                "angle": float(rng.uniform(0.0, 360.0)),
                "speed": float(rng.uniform(speed_range[0], speed_range[1])),
                "size": int(rng.integers(2, 5)),  # Sizes 2-4 split on hit
            }
        )
    return asteroids


def _make_seeded_scenario(
    seed: int,
    name: str,
    num_asteroids: int,
    ship_states: List[Dict[str, Any]],
    map_size: Tuple[int, int] = (1000, 800),
    time_limit: float = 30.0,
    speed_range: Tuple[float, float] = (45.0, 130.0),
) -> Scenario:
    rng = np.random.default_rng(seed)
    asteroid_states = _generate_asteroid_states(
        rng=rng,
        num_asteroids=num_asteroids,
        map_size=map_size,
        ship_states=ship_states,
        speed_range=speed_range,
    )
    return Scenario(
        name=name,
        asteroid_states=asteroid_states,
        ship_states=ship_states,
        map_size=map_size,
        time_limit=time_limit,
        ammo_limit_multiplier=0,
        stop_if_no_ammo=False,
    )

def _save_checkpoint(
    checkpoint_path: str,
    generation: int,
    gen_best_fitness: float,
    best_fitness: float,
    best_chromosome: np.ndarray,
    population: np.ndarray,
    scenario_names: Sequence[str],
    train_stage: str,
    rng_state: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Persists full GA progress every generation (atomic-friendly write via temp file).
    """
    ckpt_file = Path(checkpoint_path)
    ckpt_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = ckpt_file.with_suffix(ckpt_file.suffix + ".tmp")

    payload: Dict[str, Any] = {
        "last_completed_generation": int(generation),
        "generation_best_fitness": float(gen_best_fitness),
        "best_fitness": float(best_fitness),
        "train_stage": train_stage,
        "scenario_names": list(scenario_names),
        "param_names": list(DionController.GA_PARAM_NAMES),
        "chromosome": best_chromosome.tolist(),
        "best_chromosome": best_chromosome.tolist(),
        "population": population.tolist(),
    }
    if rng_state is not None:
        payload["rng_state"] = rng_state

    with open(tmp_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp_file, ckpt_file)


def _load_checkpoint(resume_path: str) -> Optional[Dict[str, Any]]:
    """
    Loads an existing checkpoint JSON if present; returns None if not found.
    Supports both exact matches and older stage schemas (migrated by param name).
    """
    ckpt_file = Path(resume_path)
    if not ckpt_file.exists():
        print(f"Checkpoint not found at '{resume_path}' — starting fresh.")
        return None

    with open(ckpt_file, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_chromosome_from_file(path: str) -> Tuple[float, ...]:
    ckpt = _load_checkpoint(path)
    if ckpt is None:
        raise FileNotFoundError(f"Opponent checkpoint not found: '{path}'")
    raw = ckpt.get("best_chromosome", ckpt.get("chromosome"))
    saved_names = ckpt.get("param_names")
    if raw is None:
        raise ValueError(f"No chromosome found in '{path}'.")

    # Map by name if checkpoint came from an earlier stage
    base = list(DionController.DEFAULT_CHROMOSOME)
    if saved_names and len(saved_names) == len(raw):
        by_name = dict(zip(saved_names, raw))
        for idx, name in enumerate(DionController.GA_PARAM_NAMES):
            if name in by_name:
                base[idx] = float(by_name[name])
        return tuple(base)

    if len(raw) != len(base):
        raise ValueError(
            f"Opponent chromosome length {len(raw)} does not match {len(base)} and has no param_names."
        )
    return tuple(float(v) for v in raw)


class ChromosomeGA:
    """
    Real-valued Genetic Algorithm for evolving DionController chromosomes.
    """

    def __init__(
        self,
        bounds: Sequence[Tuple[float, float]],
        param_names: Sequence[str] = DionController.GA_PARAM_NAMES,
        seed_chromosome: Sequence[float] | None = None,
        active_mask: Optional[np.ndarray] = None,
        pop_size: int = 24,
        generations: int = 25,
        crossover_rate: float = 0.8,
        mutation_rate: float = 0.20,
        mutation_sigma: float = 0.15,
        elite_count: int = 2,
        tournament_size: int = 3,
        rng_seed: int = 42,
        num_workers: int | None = None,
    ):
        self.bounds = np.asarray(bounds, dtype=float)
        self.lower = self.bounds[:, 0]
        self.upper = self.bounds[:, 1]
        self.span = np.maximum(self.upper - self.lower, 1e-9)
        self.num_genes = len(bounds)
        self.param_names = tuple(param_names)
        self._name_to_idx = {name: i for i, name in enumerate(self.param_names)}

        self.active_mask = (
            np.asarray(active_mask, dtype=bool)
            if active_mask is not None
            else np.ones(self.num_genes, dtype=bool)
        )
        if self.active_mask.shape != (self.num_genes,):
            raise ValueError("active_mask length must match number of genes.")

        self._ordered_pairs: List[Tuple[int, int, float]] = [
            (self._name_to_idx[lo], self._name_to_idx[hi], gap)
            for lo, hi, gap in _ORDERED_GENE_PAIRS
            if lo in self._name_to_idx and hi in self._name_to_idx
        ]

        self.seed_chromosome = (
            self._repair(np.asarray(seed_chromosome, dtype=float))
            if seed_chromosome is not None
            else None
        )
        self.pop_size = max(1, pop_size)
        self.generations = generations
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.mutation_sigma = mutation_sigma
        self.elite_count = max(0, min(elite_count, self.pop_size - 1))
        self.tournament_size = max(1, min(tournament_size, self.pop_size))
        self.rng = np.random.default_rng(rng_seed)

        cpu_total = os.cpu_count() or 1
        self.num_workers = max(1, min(num_workers or cpu_total, self.pop_size))

    def _repair(self, individual: np.ndarray) -> np.ndarray:
        """
        Clips genes to bounds and enforces strict ordering on FIS membership pairs
        without modifying frozen genes.
        """
        chrom = np.clip(individual.copy(), self.lower, self.upper)
        for lo_idx, hi_idx, gap in self._ordered_pairs:
            lo_active = bool(self.active_mask[lo_idx])
            hi_active = bool(self.active_mask[hi_idx])
            if lo_active and hi_active and chrom[lo_idx] > chrom[hi_idx]:
                # Swap only if values lie within each other's bounds
                if (
                    self.lower[lo_idx] <= chrom[hi_idx] <= self.upper[lo_idx]
                    and self.lower[hi_idx] <= chrom[lo_idx] <= self.upper[hi_idx]
                ):
                    chrom[lo_idx], chrom[hi_idx] = chrom[hi_idx], chrom[lo_idx]
            if chrom[lo_idx] + gap <= chrom[hi_idx]:
                continue
            elif hi_active:
                chrom[hi_idx] = min(self.upper[hi_idx], max(self.lower[hi_idx], chrom[lo_idx] + gap))
            elif lo_active:
                chrom[lo_idx] = max(self.lower[lo_idx], min(self.upper[lo_idx], chrom[hi_idx] - gap))
        return np.clip(chrom, self.lower, self.upper)

    def _apply_frozen(self, individual: np.ndarray, anchor: Optional[np.ndarray] = None) -> np.ndarray:
        ref = anchor if anchor is not None else self.seed_chromosome
        if ref is None or np.all(self.active_mask):
            return self._repair(individual)
        out = individual.copy()
        out[~self.active_mask] = ref[~self.active_mask]
        return self._repair(out)

    def init_population(self, anchor: Optional[np.ndarray] = None) -> np.ndarray:
        ref = anchor if anchor is not None else self.seed_chromosome
        if ref is None or len(ref) != self.num_genes:
            pop = self.rng.uniform(self.lower, self.upper, size=(self.pop_size, self.num_genes))
            return np.asarray([self._repair(ind) for ind in pop], dtype=float)

        ref_clean = self._repair(ref)
        pop = np.empty((self.pop_size, self.num_genes), dtype=float)
        pop[0] = ref_clean.copy()

        active_idx = np.flatnonzero(self.active_mask)
        if len(active_idx) == 0:
            pop[:] = ref_clean
            return pop

        n_fine = max(1, (self.pop_size - 1) // 2)
        for i in range(1, self.pop_size):
            cand = ref_clean.copy()
            if i <= n_fine:
                # Fine local neighbors: perturb only 1-2 active genes with small sigma
                k = int(self.rng.integers(1, min(3, len(active_idx)) + 1))
                sigma = 0.04
            else:
                # Medium exploration: perturb 2-4 active genes with moderate sigma
                k = int(self.rng.integers(2, min(5, len(active_idx)) + 1))
                sigma = 0.10
            chosen = self.rng.choice(active_idx, size=k, replace=False)
            cand[chosen] += self.rng.normal(0.0, sigma * self.span[chosen])
            pop[i] = self._apply_frozen(cand, anchor=ref_clean)

        return pop

    def _map_vector_by_names(
        self,
        raw_vec: Sequence[float],
        saved_names: Optional[Sequence[str]],
        fallback: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Maps a saved chromosome vector into the current schema.
        Returns (mapped_vector, mask_of_migrated_genes).
        """
        mapped = fallback.copy()
        present_mask = np.zeros(self.num_genes, dtype=bool)

        if saved_names is not None and len(saved_names) == len(raw_vec):
            by_name = dict(zip(saved_names, raw_vec))
            for idx, name in enumerate(self.param_names):
                if name in by_name:
                    mapped[idx] = float(by_name[name])
                    present_mask[idx] = True
            return self._repair(mapped), present_mask

        if len(raw_vec) == self.num_genes:
            return self._repair(np.asarray(raw_vec, dtype=float)), np.ones(self.num_genes, dtype=bool)

        raise ValueError(
            f"Cannot migrate checkpoint vector of length {len(raw_vec)} to {self.num_genes} genes "
            "without matching 'param_names'."
        )

    def _restore_state(
        self,
        checkpoint: Dict[str, Any],
        scenario_names: Sequence[str],
        train_stage: Optional[str] = None,
        trainable_param_names: Optional[Sequence[str]] = None,
        warm_start: bool = False,
    ) -> Tuple[int, np.ndarray, np.ndarray, float]:
        """
        Restores GA state from a checkpoint. Automatically migrates older stage checkpoints
        (e.g., 17-gene or 31-gene) into the current 36-gene schema, and warm-starts a fresh
        diverse population whenever the training stage or trainable gene set changes.
        """
        saved_names = checkpoint.get("param_names")
        exact_schema = saved_names is None or list(saved_names) == list(self.param_names)

        saved_stage = checkpoint.get("train_stage")
        same_stage = (
            train_stage is None
            or saved_stage is None
            or saved_stage == train_stage
        )

        saved_trainable = checkpoint.get("trainable_param_names")
        same_trainable = (
            trainable_param_names is None
            or saved_trainable is None
            or set(saved_trainable) == set(trainable_param_names)
        )

        saved_scenarios = checkpoint.get("scenario_names")
        same_scenarios = saved_scenarios is None or list(saved_scenarios) == list(scenario_names)

        fallback = (
            self.seed_chromosome.copy()
            if self.seed_chromosome is not None
            else self.rng.uniform(self.lower, self.upper)
        )

        raw_best = checkpoint.get("best_chromosome", checkpoint.get("chromosome"))
        if raw_best is not None:
            best_chrom, migrated_mask = self._map_vector_by_names(raw_best, saved_names, fallback)
        else:
            best_chrom = fallback.copy()
            migrated_mask = np.zeros(self.num_genes, dtype=bool)

        if not exact_schema:
            added = [n for n, present in zip(self.param_names, migrated_mask) if not present]
            print(
                f"Migrated checkpoint ({int(np.sum(migrated_mask))}/{self.num_genes} genes matched). "
                f"Initialized new genes from defaults/bounds: {added}"
            )
            pop = self.init_population(anchor=best_chrom)
            # Re-evaluate from generation 0 because chromosome space changed
            return 0, pop, best_chrom, -float("inf")

        if warm_start or not same_stage or not same_trainable:
            print(
                f"Stage/trainable-set transition ({saved_stage} -> {train_stage}, "
                f"warm_start={warm_start}): warm-starting fresh population around checkpoint best "
                "and resetting generation counter and fitness baseline."
            )
            pop = self.init_population(anchor=best_chrom)
            return 0, pop, best_chrom, -float("inf")

        rng_state = checkpoint.get("rng_state")
        if isinstance(rng_state, dict):
            try:
                self.rng.bit_generator.state = rng_state
            except (KeyError, TypeError, ValueError):
                pass

        start_gen = int(checkpoint.get("last_completed_generation", -1)) + 1
        best_fit = (
            float(checkpoint.get("best_fitness", checkpoint.get("fitness", -float("inf"))))
            if same_scenarios
            else -float("inf")
        )
        if not same_scenarios:
            print(
                "Scenario suite changed since checkpoint — keeping population/best chromosome "
                "but resetting best fitness baseline."
            )

        raw_pop = checkpoint.get("population")
        if raw_pop is not None:
            restored_pop = np.asarray(raw_pop, dtype=float)
            if restored_pop.ndim == 2 and restored_pop.shape[1] == self.num_genes:
                restored_pop = np.asarray(
                    [self._apply_frozen(ind, anchor=best_chrom) for ind in restored_pop],
                    dtype=float,
                )
                # Catch legacy checkpoints (no stage metadata) whose rows collapse to
                # identical clones once the previous stage's genes are frozen.
                is_collapsed = (
                    restored_pop.shape[0] > 1
                    and float(np.max(np.ptp(restored_pop, axis=0))) <= 1e-12
                )
                if is_collapsed:
                    print(
                        "Restored population has zero diversity on active genes "
                        "(likely a stage transition from a legacy checkpoint) — "
                        "warm-starting fresh population from generation 0."
                    )
                    pop = self.init_population(anchor=best_chrom)
                    return 0, pop, best_chrom, -float("inf")

                if restored_pop.shape[0] > self.pop_size:
                    restored_pop = restored_pop[: self.pop_size]
                elif restored_pop.shape[0] < self.pop_size:
                    pad = self.init_population(anchor=best_chrom)[: self.pop_size - restored_pop.shape[0]]
                    restored_pop = np.vstack([restored_pop, pad])
                return start_gen, restored_pop, best_chrom, best_fit

        pop = self.init_population(anchor=best_chrom)
        return 0, pop, best_chrom, -float("inf")

    def _tournament_select(self, pop: np.ndarray, fitnesses: np.ndarray) -> np.ndarray:
        idx = self.rng.integers(0, len(pop), size=self.tournament_size)
        best_idx = idx[int(np.argmax(fitnesses[idx]))]
        return pop[best_idx].copy()

    def _crossover(
        self, parent_a: np.ndarray, parent_b: np.ndarray, anchor: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        if self.rng.random() > self.crossover_rate:
            return parent_a.copy(), parent_b.copy()

        alpha = 0.05
        diff = np.abs(parent_a - parent_b)
        low = np.minimum(parent_a, parent_b) - alpha * diff
        high = np.maximum(parent_a, parent_b) + alpha * diff

        child_a = self.rng.uniform(low, high)
        child_b = self.rng.uniform(low, high)
        return (
            self._apply_frozen(child_a, anchor=anchor),
            self._apply_frozen(child_b, anchor=anchor),
        )

    def _mutate(self, individual: np.ndarray, generation: int, anchor: np.ndarray) -> np.ndarray:
        mutated = individual.copy()
        progress = generation / max(self.generations - 1, 1)
        scale = self.mutation_sigma * (1.0 - 0.5 * progress)

        mask = (self.rng.random(self.num_genes) < self.mutation_rate) & self.active_mask
        if not np.any(mask) and np.any(self.active_mask):
            # Guarantee occasional movement on small active subspaces (e.g. 5-gene Stage 3)
            active_indices = np.flatnonzero(self.active_mask)
            if self.rng.random() < self.mutation_rate:
                mask[int(self.rng.choice(active_indices))] = True

        noise = self.rng.normal(0.0, scale * self.span, size=self.num_genes)
        mutated[mask] += noise[mask]
        return self._apply_frozen(mutated, anchor=anchor)

    def _score_population(
        self,
        pop: np.ndarray,
        trainer: TrainerEnvironment,
        scenarios: Sequence[Scenario],
        weights: FitnessWeights,
        opponent_chromosome: Tuple[float, ...],
        executor: Optional[ProcessPoolExecutor],
    ) -> np.ndarray:
        if executor is not None and self.num_workers > 1:
            chrom_list = [ind.tolist() for ind in pop]
            scores = list(executor.map(_eval_worker_chromosome, chrom_list))
            return np.asarray(scores, dtype=float)

        return np.asarray(
            [
                evaluate_chromosome(
                    ind,
                    trainer,
                    scenarios,
                    weights=weights,
                    opponent_chromosome=opponent_chromosome,
                )
                for ind in pop
            ],
            dtype=float,
        )

    def evolve(
        self,
        trainer: TrainerEnvironment,
        scenarios: Sequence[Scenario],
        checkpoint_path: str = "best_dion_chromosome.json",
        resume_from: Optional[str] = None,
        trainer_settings: Optional[Dict[str, Any]] = None,
        weights: FitnessWeights = FitnessWeights(),
        opponent_chromosome: Optional[Sequence[float]] = None,
        train_stage: str = "all",
    ) -> Tuple[np.ndarray, float]:
        scenario_names = [getattr(s, "name", f"scenario_{i}") for i, s in enumerate(scenarios)]
        start_gen = 0
        pop = self.init_population()
        best_overall_chrom = pop[0].copy()
        best_overall_fit = -float("inf")

        if resume_from:
            ckpt = _load_checkpoint(resume_from)
            if ckpt is not None:
                start_gen, pop, best_overall_chrom, best_overall_fit = self._restore_state(
                    ckpt, scenario_names
                )
                print(
                    f"Resumed from '{resume_from}' at generation {start_gen}/{self.generations} "
                    f"(best fitness so far: {best_overall_fit:.3f})."
                )

        if start_gen >= self.generations:
            print(
                f"Checkpoint already reached generation {start_gen} (>= target {self.generations}). "
                "Increase --generations to run more generations."
            )
            return best_overall_chrom, best_overall_fit

        effective_settings = trainer_settings or _default_train_settings()
        opp_chrom_tuple = tuple(
            float(v)
            for v in (
                opponent_chromosome
                if opponent_chromosome is not None
                else DionController.DEFAULT_CHROMOSOME
            )
        )

        s_check_1 = evaluate_chromosome(best_overall_chrom, trainer, scenarios[:1], weights, opp_chrom_tuple)
        s_check_2 = evaluate_chromosome(best_overall_chrom, trainer, scenarios[:1], weights, opp_chrom_tuple)
        if abs(s_check_1 - s_check_2) > 1e-6:
            raise RuntimeError(
                f"Non-deterministic scenario evaluation detected ({s_check_1:.4f} vs {s_check_2:.4f}). "
                "Pass explicit asteroid_states instead of num_asteroids."
            )

        executor: Optional[ProcessPoolExecutor] = None
        if self.num_workers > 1:
            executor = ProcessPoolExecutor(
                max_workers=self.num_workers,
                initializer=_init_worker,
                initargs=(scenarios, effective_settings, weights, opp_chrom_tuple),
            )

        try:
            for gen in range(start_gen, self.generations):
                gen_start = time.perf_counter()
                fitnesses = self._score_population(
                    pop=pop,
                    trainer=trainer,
                    scenarios=scenarios,
                    weights=weights,
                    opponent_chromosome=opp_chrom_tuple,
                    executor=executor,
                )

                gen_best_idx = int(np.argmax(fitnesses))
                gen_best_fit = float(fitnesses[gen_best_idx])
                if gen_best_fit > best_overall_fit:
                    best_overall_fit = gen_best_fit
                    best_overall_chrom = pop[gen_best_idx].copy()

                elite_indices = np.argsort(fitnesses)[::-1][: self.elite_count]
                next_pop: List[np.ndarray] = [pop[i].copy() for i in elite_indices]
                
                # Local hill-climbing: perturb 1-2 active genes around elites with decaying small step
                active_idx = np.flatnonzero(self.active_mask)
                progress = gen / max(self.generations - 1, 1)
                local_sigma = 0.05 * (1.0 - 0.7 * progress)  # 0.05 -> 0.015
                n_local_slots = min(max(4, self.pop_size // 4), self.pop_size - len(next_pop))
                if len(active_idx) > 0:
                    for k in range(n_local_slots):
                        base = pop[elite_indices[k % len(elite_indices)]].copy()
                        n_pick = int(self.rng.integers(1, min(3, len(active_idx)) + 1))
                        chosen = self.rng.choice(active_idx, size=n_pick, replace=False)
                        base[chosen] += self.rng.normal(0.0, local_sigma * self.span[chosen])
                        next_pop.append(self._apply_frozen(base, anchor=best_overall_chrom))

                while len(next_pop) < self.pop_size:
                    p1 = self._tournament_select(pop, fitnesses)
                    p2 = self._tournament_select(pop, fitnesses)
                    c1, c2 = self._crossover(p1, p2, anchor=best_overall_chrom)
                    next_pop.append(self._mutate(c1, gen, anchor=best_overall_chrom))
                    if len(next_pop) < self.pop_size:
                        next_pop.append(self._mutate(c2, gen, anchor=best_overall_chrom))

                while len(next_pop) < self.pop_size:
                    p1 = self._tournament_select(pop, fitnesses)
                    p2 = self._tournament_select(pop, fitnesses)
                    c1, c2 = self._crossover(p1, p2, anchor=best_overall_chrom)
                    next_pop.append(self._mutate(c1, gen, anchor=best_overall_chrom))
                    if len(next_pop) < self.pop_size:
                        next_pop.append(self._mutate(c2, gen, anchor=best_overall_chrom))

                pop = np.asarray(next_pop, dtype=float)

                _save_checkpoint(
                    checkpoint_path=checkpoint_path,
                    generation=gen,
                    gen_best_fitness=gen_best_fit,
                    best_fitness=best_overall_fit,
                    best_chromosome=best_overall_chrom,
                    population=pop,
                    scenario_names=scenario_names,
                    train_stage=train_stage,
                    rng_state=self.rng.bit_generator.state,
                )

                elapsed = time.perf_counter() - gen_start
                print(
                    f"Gen {gen + 1:02d}/{self.generations:02d} | "
                    f"Best: {gen_best_fit:6.2f} | "
                    f"Mean: {float(np.mean(fitnesses)):6.2f} | "
                    f"All-Time Best: {best_overall_fit:6.2f} | "
                    f"{elapsed:.1f}s"
                )
        finally:
            if executor is not None:
                executor.shutdown(wait=True)

        return best_overall_chrom, best_overall_fit


def visualize_best(
    chromosome: Sequence[float],
    scenario: Scenario,
    opponent_chromosome: Optional[Sequence[float]] = None,
) -> None:
    """
    Runs a single visual match with GraphicsType.Tkinter using the best evolved chromosome.
    """
    vis_settings = {
        "perf_tracker": True,
        "graphics_type": GraphicsType.Tkinter,
        "realtime_multiplier": 1,
        "graphics_obj": None,
        "frequency": 30,
    }
    game = KesslerGame(settings=vis_settings)
    candidate = DionController(chromosome=chromosome)
    controllers = [candidate]
    if _is_multi_ship(scenario):
        opp = opponent_chromosome or DionController.DEFAULT_CHROMOSOME
        controllers.append(DionController(chromosome=opp))

    pre = time.perf_counter()
    score, _ = game.run(scenario=scenario, controllers=controllers)

    print("Scenario eval time: " + str(time.perf_counter() - pre))
    print(score.stop_reason)
    print("Asteroids hit: " + str([team.asteroids_hit for team in score.teams]))
    print("Deaths: " + str([team.deaths for team in score.teams]))
    print("Accuracy: " + str([team.accuracy for team in score.teams]))
    print("Mean eval time: " + str([team.mean_eval_time for team in score.teams]))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train DionController with a Genetic Algorithm.")
    parser.add_argument(
        "--checkpoint",
        default=os.environ.get("DION_CHECKPOINT_PATH", "best_dion_chromosome.json"),
        help="Path to save per-generation checkpoint JSON.",
    )
    parser.add_argument(
        "--resume",
        default=os.environ.get("DION_RESUME_CHECKPOINT"),
        help="Optional path to an existing checkpoint JSON to resume/migrate from.",
    )
    parser.add_argument(
        "--train-stage",
        choices=("all", "stage1", "stage2", "stage3", "stage23"),
        default="all",
        help="Subset of chromosome genes to evolve (others stay frozen at seed/resumed values).",
    )
    parser.add_argument(
        "--scenarios",
        choices=("auto", "all", "solo", "duel"),
        default="auto",
        help="Scenario suite ('auto' uses duel-only for stage3, solo+duel otherwise).",
    )
    parser.add_argument(
        "--opponent-checkpoint",
        default=None,
        help="Optional checkpoint JSON for the Team 2 sparring opponent in duel scenarios.",
    )
    parser.add_argument("--pop-size", type=int, default=24, help="GA population size.")
    parser.add_argument("--generations", type=int, default=25, help="Target total generations.")
    parser.add_argument("--mutation-rate", type=float, default=0.20, help="Per-gene mutation probability.")
    parser.add_argument("--mutation-sigma", type=float, default=0.15, help="Initial mutation scale (fraction of span).")
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of worker processes (defaults to CPU count, capped at pop-size).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Base RNG seed for GA and scenarios.")
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Run a local Tkinter visualization match after evolution finishes.",
    )
    return parser.parse_args()


def main() -> None:
    _validate_controller_schema()
    args = _parse_args()

    scenario_mode = (
        ("duel" if args.train_stage == "stage3" else "all")
        if args.scenarios == "auto"
        else args.scenarios
    )
    active_mask = _build_active_mask(args.train_stage)
    opponent_chrom = (
        _load_chromosome_from_file(args.opponent_checkpoint)
        if args.opponent_checkpoint
        else DionController.DEFAULT_CHROMOSOME
    )

    train_settings = _default_train_settings()
    trainer = TrainerEnvironment(settings=train_settings)
    scenarios = build_training_scenarios(base_seed=args.seed, mode=scenario_mode)

    print(
        f"Training stage='{args.train_stage}' ({int(np.sum(active_mask))}/{len(active_mask)} active genes) "
        f"| Scenarios ({scenario_mode}): {[s.name for s in scenarios]}"
    )

    ga = ChromosomeGA(
        bounds=DionController.GA_PARAM_BOUNDS,
        param_names=DionController.GA_PARAM_NAMES,
        seed_chromosome=DionController.DEFAULT_CHROMOSOME,
        active_mask=active_mask,
        pop_size=args.pop_size,
        generations=args.generations,
        mutation_rate=args.mutation_rate,
        mutation_sigma=args.mutation_sigma,
        rng_seed=args.seed,
        num_workers=args.workers,
    )

    best_chrom, best_fit = ga.evolve(
        trainer=trainer,
        scenarios=scenarios,
        checkpoint_path=args.checkpoint,
        resume_from=args.resume,
        trainer_settings=train_settings,
        opponent_chromosome=opponent_chrom,
        train_stage=args.train_stage,
    )

    print("\n=== GA Optimization Complete ===")
    print(f"Best Fitness: {best_fit:.3f}")
    for name, val in zip(DionController.GA_PARAM_NAMES, best_chrom):
        print(f"  {name}: {val:.4f}")

    if args.visualize:
        visualize_best(best_chrom, scenarios[-1], opponent_chromosome=opponent_chrom)


if __name__ == "__main__":
    main()