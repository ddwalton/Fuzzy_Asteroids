# -*- coding: utf-8 -*-
"""
Genetic Algorithm trainer (v3) for DionController using Kessler Game scenarios.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

_ROOT_DIR = Path(__file__).resolve().parent.parent
_CTRL_DIR = _ROOT_DIR / "controller"
for _p in (str(_ROOT_DIR), str(_CTRL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
from kesslergame import GraphicsType, KesslerGame, Scenario, TrainerEnvironment

from dion_controller import DionController
from graphics_both import GraphicsBoth  # noqa: F401

FITNESS_VERSION = "v3_full_fis_tuning"

# Ordered MF gene pairs: (lower_gene, upper_gene, min_gap)
# Keep chains ordered from lowest to highest gene.
ORDERED_GENE_PAIRS: Tuple[Tuple[str, str, float], ...] = (
    # Stage 1 kinematic & aiming MFs
    ("evade_close_d_max", "evade_mid_d_peak", 10.0),
    ("evade_soon_t_max", "evade_later_t_peak", 0.35),
    ("aim_zero_width", "aim_small_peak", 0.05),
    ("aim_small_peak", "aim_large_peak", 0.10),
    ("evade_lat_deadband", "evade_lat_peak", 0.15),
    # Stage 2 FIS boundary MFs
    ("btime_long_min", "btime_short_max", 0.15),
    ("aim_turn_z_half", "aim_turn_small_peak", 10.0),
    ("aim_turn_small_peak", "aim_turn_large_start", 15.0),
    ("thrust_z_half", "thrust_small_peak", 25.0),
    ("thrust_small_peak", "thrust_large_start", 40.0),
)

# All genes unfrozen in v3
FROZEN_GENES: Set[str] = set()

# Per-worker state initialized once per process in ProcessPoolExecutor
_WORKER_TRAINER: Optional[TrainerEnvironment] = None
_WORKER_SCENARIOS: Optional[Sequence[Scenario]] = None


def _default_train_settings() -> Dict[str, Any]:
    return {
        "perf_tracker": False,
        "graphics_type": None,
        "graphics_obj": None,
        "realtime_multiplier": 0,
        "frequency": 30,
    }


def _make_seeded_asteroids(
    count: int,
    seed: int,
    map_size: Tuple[int, int] = (1000, 800),
    ship_pos: Tuple[float, float] = (500.0, 400.0),
    min_ship_dist: float = 170.0,
    sizes: Tuple[int, ...] = (2, 3, 4),
    speed_range: Tuple[float, float] = (60.0, 150.0),
) -> List[Dict[str, Any]]:
    """Generates deterministic asteroid states with a guaranteed safe spawn radius around the ship."""
    rng = np.random.default_rng(seed)
    width, height = map_size
    asteroids: List[Dict[str, Any]] = []

    while len(asteroids) < count:
        x = float(rng.uniform(0.0, width))
        y = float(rng.uniform(0.0, height))
        dx = (x - ship_pos[0] + width / 2.0) % width - width / 2.0
        dy = (y - ship_pos[1] + height / 2.0) % height - height / 2.0
        if math.hypot(dx, dy) < min_ship_dist:
            continue
        asteroids.append(
            {
                "position": (x, y),
                "angle": float(rng.uniform(0.0, 360.0)),
                "speed": float(rng.uniform(*speed_range)),
                "size": int(rng.choice(sizes)),
            }
        )
    return asteroids


def _make_large_headon_asteroids(
    ship_pos: Tuple[float, float] = (500.0, 400.0),
    map_size: Tuple[int, int] = (1000, 800),
) -> List[Dict[str, Any]]:
    """Staggered size-4 asteroids aimed directly at the ship from multiple bearings."""
    width, height = map_size
    specs = [
        # (bearing_deg, distance_px, speed_px_s, offset_deg)
        (0.0, 280.0, 135.0, 0.0),
        (90.0, 340.0, 145.0, 2.0),
        (205.0, 310.0, 125.0, -2.0),
        (310.0, 390.0, 155.0, 0.0),
        (135.0, 430.0, 160.0, 3.0),
        (45.0, 460.0, 140.0, -3.0),
        (260.0, 360.0, 120.0, 1.0),
        (175.0, 480.0, 165.0, 0.0),
    ]
    asteroids: List[Dict[str, Any]] = []
    for bearing, dist, speed, offset in specs:
        rad = math.radians(bearing)
        ax = (ship_pos[0] + dist * math.cos(rad)) % width
        ay = (ship_pos[1] + dist * math.sin(rad)) % height
        aim_back = (bearing + 180.0 + offset) % 360.0
        asteroids.append(
            {
                "position": (ax, ay),
                "angle": aim_back,
                "speed": speed,
                "size": 4,
            }
        )
    return asteroids


def build_training_scenarios() -> List[Scenario]:
    """
    Five deterministic scenarios covering large head-on dodging, splitting,
    high-speed combat, dense mine clusters, and tight-arena wraparound aiming.
    """
    base_ship = {
        "position": (500.0, 400.0),
        "angle": 90.0,
        "lives": 3,
        "team": 1,
        "mines_remaining": 3,
    }

    return [
        Scenario(
            name="GA_Large_HeadOn",
            asteroid_states=_make_large_headon_asteroids(),
            ship_states=[dict(base_ship)],
            map_size=(1000, 800),
            time_limit=45.0,
            ammo_limit_multiplier=0,
            stop_if_no_ammo=False,
        ),
        Scenario(
            name="GA_Fast_Mixed",
            asteroid_states=_make_seeded_asteroids(
                count=12, seed=101, sizes=(3, 4), speed_range=(110.0, 185.0)
            ),
            ship_states=[dict(base_ship)],
            map_size=(1000, 800),
            time_limit=50.0,
            ammo_limit_multiplier=0,
            stop_if_no_ammo=False,
        ),
        Scenario(
            name="GA_Balanced_Medium",
            asteroid_states=_make_seeded_asteroids(
                count=15, seed=202, sizes=(2, 3, 4), speed_range=(70.0, 140.0)
            ),
            ship_states=[dict(base_ship)],
            map_size=(1000, 800),
            time_limit=60.0,
            ammo_limit_multiplier=0,
            stop_if_no_ammo=False,
        ),
        Scenario(
            name="GA_Dense_Cluster",
            asteroid_states=_make_seeded_asteroids(
                count=25, seed=303, sizes=(2, 3, 4), speed_range=(55.0, 125.0)
            ),
            ship_states=[dict(base_ship)],
            map_size=(1000, 800),
            time_limit=60.0,
            ammo_limit_multiplier=0,
            stop_if_no_ammo=False,
        ),
        Scenario(
            name="GA_Tight_Arena",
            asteroid_states=_make_seeded_asteroids(
                count=10,
                seed=404,
                map_size=(750, 600),
                ship_pos=(375.0, 300.0),
                min_ship_dist=140.0,
                sizes=(3, 4),
                speed_range=(85.0, 155.0),
            ),
            ship_states=[
                {
                    "position": (375.0, 300.0),
                    "angle": 90.0,
                    "lives": 3,
                    "team": 1,
                    "mines_remaining": 3,
                }
            ],
            map_size=(750, 600),
            time_limit=45.0,
            ammo_limit_multiplier=0,
            stop_if_no_ammo=False,
        ),
    ]


def score_scenario_result(score: Any, scenario: Scenario) -> float:
    """
    Computes fitness for a single KesslerGame / TrainerEnvironment run.
    Balances lethality, accuracy, survival, and genuine full-clear speed.
    """
    team = score.teams[0]
    hits = float(getattr(team, "asteroids_hit", getattr(team, "asteroids_destroyed", 0.0)))
    bullets_hit = float(getattr(team, "bullets_hit", 0.0))
    bullets_fired = float(getattr(team, "bullets_fired", getattr(team, "shots_fired", 0.0)))
    accuracy = float(
        getattr(team, "accuracy", bullets_hit / bullets_fired if bullets_fired > 0.0 else 0.0)
    )
    deaths = int(getattr(team, "deaths", 0))

    sim_time = float(
        getattr(score, "sim_time", getattr(team, "sim_time", scenario.time_limit))
    )
    time_limit = float(max(scenario.time_limit, 1e-6))

    stop_reason_str = str(getattr(score, "stop_reason", "")).lower()
    cleared_all = "no_asteroids" in stop_reason_str
    time_remaining_ratio = (
        max(0.0, (time_limit - sim_time) / time_limit) if cleared_all else 0.0
    )

    survival_ratio = 1.0 if cleared_all else min(1.0, sim_time / time_limit)

    raw_score = (
        1.0 * hits
        + 20.0 * accuracy
        + 15.0 * survival_ratio
        + 35.0 * time_remaining_ratio
        + (25.0 if cleared_all else 0.0)
        - 45.0 * deaths
    )

    survival_multiplier = 0.75 ** deaths
    return raw_score * survival_multiplier if raw_score > 0.0 else raw_score


def evaluate_chromosome(
    chromosome: Sequence[float],
    trainer: TrainerEnvironment,
    scenarios: Sequence[Scenario],
) -> float:
    """
    Evaluates DionController(chromosome) across training scenarios and returns mean fitness.
    """
    total_fitness = 0.0

    for scenario in scenarios:
        controller = DionController(chromosome=chromosome)
        score, _ = trainer.run(scenario=scenario, controllers=[controller])
        total_fitness += score_scenario_result(score, scenario)

    return float(total_fitness / max(len(scenarios), 1))


def _init_worker(
    scenarios: Sequence[Scenario],
    trainer_settings: Dict[str, Any],
) -> None:
    """Initializes process-local trainer and scenario data once per worker process."""
    global _WORKER_TRAINER, _WORKER_SCENARIOS

    for _p in (str(_ROOT_DIR), str(_CTRL_DIR)):
        if _p not in sys.path:
            sys.path.insert(0, _p)

    _WORKER_TRAINER = TrainerEnvironment(settings=trainer_settings)
    _WORKER_SCENARIOS = scenarios


def _eval_worker_chromosome(chromosome: List[float]) -> float:
    """Worker entry point used by ProcessPoolExecutor to score a single chromosome."""
    assert _WORKER_TRAINER is not None and _WORKER_SCENARIOS is not None
    return evaluate_chromosome(
        chromosome=chromosome,
        trainer=_WORKER_TRAINER,
        scenarios=_WORKER_SCENARIOS,
    )


def _save_checkpoint(
    checkpoint_path: str,
    generation: int,
    gen_best_fitness: float,
    best_fitness: float,
    best_chromosome: np.ndarray,
    population: np.ndarray,
) -> None:
    """Persists full GA progress every generation (atomic write via temp file)."""
    ckpt_file = Path(checkpoint_path)
    ckpt_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = ckpt_file.with_suffix(ckpt_file.suffix + ".tmp")

    payload: Dict[str, Any] = {
        "fitness_version": FITNESS_VERSION,
        "last_completed_generation": int(generation),
        "generation_best_fitness": float(gen_best_fitness),
        "best_fitness": float(best_fitness),
        "param_names": list(DionController.GA_PARAM_NAMES),
        "chromosome": best_chromosome.tolist(),
        "best_chromosome": best_chromosome.tolist(),
        "population": population.tolist(),
    }

    with open(tmp_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp_file, ckpt_file)


def _load_checkpoint(resume_path: str) -> Optional[Dict[str, Any]]:
    """Loads an existing checkpoint JSON if present; returns None if not found."""
    ckpt_file = Path(resume_path)
    if not ckpt_file.exists():
        print(f"Checkpoint not found at '{resume_path}' — starting fresh.")
        return None

    with open(ckpt_file, "r", encoding="utf-8") as f:
        return json.load(f)


class ChromosomeGA:
    """Real-valued Genetic Algorithm for evolving DionController chromosomes."""

    def __init__(
        self,
        bounds: Sequence[Tuple[float, float]],
        param_names: Optional[Sequence[str]] = None,
        seed_chromosome: Optional[Sequence[float]] = None,
        pop_size: int = 40,
        generations: int = 35,
        crossover_rate: float = 0.85,
        mutation_rate: float = 0.12,
        mutation_sigma_start: float = 0.10,
        mutation_sigma_end: float = 0.02,
        blx_alpha: float = 0.20,
        elite_count: int = 4,
        tournament_size: int = 3,
        rng_seed: int = 42,
        num_workers: Optional[int] = None,
    ):
        self.bounds = np.asarray(bounds, dtype=float)
        self.lower = self.bounds[:, 0]
        self.upper = self.bounds[:, 1]
        self.span = np.maximum(self.upper - self.lower, 1e-9)
        self.num_genes = len(bounds)
        self.param_names = list(param_names) if param_names is not None else []
        self._name_to_idx = {name: i for i, name in enumerate(self.param_names)}

        # Propagate effective upper bounds backward so multi-gene chains always stay feasible
        self.upper_eff = self.upper.copy()
        for _ in range(len(ORDERED_GENE_PAIRS)):
            for low_name, high_name, min_gap in ORDERED_GENE_PAIRS:
                i_lo = self._name_to_idx.get(low_name)
                i_hi = self._name_to_idx.get(high_name)
                if i_lo is None or i_hi is None:
                    continue
                self.upper_eff[i_lo] = min(
                    self.upper_eff[i_lo], self.upper_eff[i_hi] - min_gap
                )

        self.seed_chromosome = (
            np.asarray(seed_chromosome, dtype=float) if seed_chromosome is not None else None
        )
        self.pop_size = max(2, int(pop_size))
        self.generations = max(1, int(generations))
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.mutation_sigma_start = mutation_sigma_start
        self.mutation_sigma_end = mutation_sigma_end
        self.blx_alpha = blx_alpha
        self.elite_count = max(1, min(elite_count, self.pop_size - 1))
        self.tournament_size = max(2, min(tournament_size, self.pop_size))
        self.rng = np.random.default_rng(rng_seed)

        cpu_total = os.cpu_count() or 1
        self.num_workers = max(1, min(num_workers or cpu_total, self.pop_size))

    def _repair(self, individual: np.ndarray) -> np.ndarray:
        """
        Clips to bounds, locks any frozen genes to seed values, and enforces
        minimum separation across ordered (and chained) membership-function gene pairs.
        """
        fixed = np.clip(np.asarray(individual, dtype=float), self.lower, self.upper_eff)

        if self.seed_chromosome is not None and len(self.seed_chromosome) == self.num_genes:
            for gene_name in FROZEN_GENES:
                idx = self._name_to_idx.get(gene_name)
                if idx is not None:
                    fixed[idx] = float(
                        np.clip(self.seed_chromosome[idx], self.lower[idx], self.upper[idx])
                    )

        for low_name, high_name, min_gap in ORDERED_GENE_PAIRS:
            i_lo = self._name_to_idx.get(low_name)
            i_hi = self._name_to_idx.get(high_name)
            if i_lo is None or i_hi is None:
                continue
            fixed[i_lo] = float(np.clip(fixed[i_lo], self.lower[i_lo], self.upper_eff[i_lo]))
            hi_floor = max(self.lower[i_hi], fixed[i_lo] + min_gap)
            fixed[i_hi] = float(np.clip(fixed[i_hi], hi_floor, self.upper_eff[i_hi]))

        return fixed

    def _migrate_vector(
        self, raw_vec: Sequence[float], saved_names: Sequence[str]
    ) -> np.ndarray:
        """Maps a checkpoint vector from an older gene schema onto the current gene list."""
        if self.seed_chromosome is not None and len(self.seed_chromosome) == self.num_genes:
            migrated = self.seed_chromosome.copy()
        else:
            migrated = 0.5 * (self.lower + self.upper)

        for name, val in zip(saved_names, raw_vec):
            idx = self._name_to_idx.get(name)
            if idx is not None:
                migrated[idx] = float(val)

        return self._repair(migrated)

    def init_population(self) -> np.ndarray:
        """
        Gen 0 composition when a seed chromosome is provided:
        - index 0: exact seed chromosome (baseline)
        - ~50%: local Gaussian perturbations around seed (sigma = 8% of gene span)
        - ~50%: uniform random exploration across full bounds
        """
        pop = self.rng.uniform(self.lower, self.upper, size=(self.pop_size, self.num_genes))

        if self.seed_chromosome is not None and len(self.seed_chromosome) == self.num_genes:
            seed = self._repair(self.seed_chromosome)
            pop[0] = seed
            n_local = max(1, int(0.50 * (self.pop_size - 1)))
            for idx in range(1, min(1 + n_local, self.pop_size)):
                noise = self.rng.normal(0.0, 0.08 * self.span, size=self.num_genes)
                pop[idx] = seed + noise

        for idx in range(self.pop_size):
            pop[idx] = self._repair(pop[idx])

        return pop

    def _restore_state(
        self, checkpoint: Dict[str, Any]
    ) -> Tuple[int, np.ndarray, np.ndarray, float]:
        """Restores state, automatically migrating older v2 checkpoints to the v3 gene schema."""
        saved_names = checkpoint.get("param_names")
        schema_changed = (
            saved_names is not None and list(saved_names) != self.param_names
        )
        version_changed = checkpoint.get("fitness_version") != FITNESS_VERSION

        raw_best = checkpoint.get("best_chromosome", checkpoint.get("chromosome"))
        if raw_best is not None:
            if schema_changed:
                best_chrom = self._migrate_vector(raw_best, saved_names)
            elif len(raw_best) == self.num_genes:
                best_chrom = self._repair(np.asarray(raw_best, dtype=float))
            else:
                best_chrom = self.init_population()[0]
        else:
            best_chrom = self.init_population()[0]

        if schema_changed or version_changed:
            print(
                f"Migrating checkpoint (version='{checkpoint.get('fitness_version')}', "
                f"genes={len(saved_names) if saved_names else 'unknown'}) -> "
                f"'{FITNESS_VERSION}' ({self.num_genes} genes); resetting generation counter to 0."
            )
            start_gen = 0
            best_fit = -float("inf")
        else:
            start_gen = int(checkpoint.get("last_completed_generation", -1)) + 1
            best_fit = float(
                checkpoint.get("best_fitness", checkpoint.get("fitness", -float("inf")))
            )

        raw_pop = checkpoint.get("population")
        if raw_pop is not None:
            if schema_changed and saved_names is not None:
                saved_set = set(saved_names)
                new_indices = [
                    i for i, name in enumerate(self.param_names) if name not in saved_set
                ]
                migrated_rows: List[np.ndarray] = [best_chrom.copy()]
                for row in raw_pop:
                    if len(migrated_rows) >= self.pop_size:
                        break
                    ind = self._migrate_vector(row, saved_names)
                    if new_indices:
                        # Perturb newly added Stage 2 genes so Gen 0 explores them immediately
                        if len(migrated_rows) < self.pop_size // 2:
                            for idx in new_indices:
                                ind[idx] += float(self.rng.normal(0.0, 0.12 * self.span[idx]))
                        else:
                            for idx in new_indices:
                                ind[idx] = float(
                                    self.rng.uniform(self.lower[idx], self.upper[idx])
                                )
                    migrated_rows.append(self._repair(ind))
                while len(migrated_rows) < self.pop_size:
                    noise = self.rng.normal(0.0, 0.08 * self.span, size=self.num_genes)
                    migrated_rows.append(self._repair(best_chrom + noise))
                return start_gen, np.asarray(migrated_rows, dtype=float), best_chrom, best_fit

            restored_pop = np.asarray(raw_pop, dtype=float)
            if restored_pop.ndim == 2 and restored_pop.shape[1] == self.num_genes:
                restored_pop = np.asarray(
                    [self._repair(ind) for ind in restored_pop], dtype=float
                )
                if restored_pop.shape[0] > self.pop_size:
                    restored_pop = restored_pop[: self.pop_size]
                elif restored_pop.shape[0] < self.pop_size:
                    pad = self.init_population()[: self.pop_size - restored_pop.shape[0]]
                    restored_pop = np.vstack([restored_pop, pad])
                restored_pop[0] = best_chrom.copy()
                return start_gen, restored_pop, best_chrom, best_fit

        pop = self.init_population()
        pop[0] = best_chrom.copy()
        return start_gen, pop, best_chrom, best_fit

    def _tournament_select(self, pop: np.ndarray, fitnesses: np.ndarray) -> np.ndarray:
        idx = self.rng.integers(0, len(pop), size=self.tournament_size)
        best_idx = idx[int(np.argmax(fitnesses[idx]))]
        return pop[best_idx].copy()

    def _crossover(
        self, parent_a: np.ndarray, parent_b: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        if self.rng.random() > self.crossover_rate:
            return parent_a.copy(), parent_b.copy()

        diff = np.abs(parent_a - parent_b)
        low = np.minimum(parent_a, parent_b) - self.blx_alpha * diff
        high = np.maximum(parent_a, parent_b) + self.blx_alpha * diff

        child_a = self._repair(self.rng.uniform(low, high))
        child_b = self._repair(self.rng.uniform(low, high))
        return child_a, child_b

    def _mutate(self, individual: np.ndarray, generation: int) -> np.ndarray:
        mutated = individual.copy()
        progress = generation / max(self.generations - 1, 1)
        scale = (
            self.mutation_sigma_start * (1.0 - progress)
            + self.mutation_sigma_end * progress
        )

        mask = self.rng.random(self.num_genes) < self.mutation_rate
        noise = self.rng.normal(0.0, scale * self.span, size=self.num_genes)
        mutated[mask] += noise[mask]
        return self._repair(mutated)

    def _score_population(
        self,
        pop: np.ndarray,
        trainer: TrainerEnvironment,
        scenarios: Sequence[Scenario],
        executor: Optional[ProcessPoolExecutor],
    ) -> np.ndarray:
        chrom_list = [ind.tolist() for ind in pop]
        if executor is not None and self.num_workers > 1:
            scores = list(executor.map(_eval_worker_chromosome, chrom_list))
            return np.asarray(scores, dtype=float)

        return np.asarray(
            [evaluate_chromosome(ind, trainer, scenarios) for ind in pop],
            dtype=float,
        )

    def evolve(
        self,
        trainer: TrainerEnvironment,
        scenarios: Sequence[Scenario],
        checkpoint_path: str = "best_dion_chromosome_v3.json",
        resume_from: Optional[str] = None,
        trainer_settings: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, float]:
        start_gen = 0
        pop = self.init_population()
        best_overall_chrom = pop[0].copy()
        best_overall_fit = -float("inf")

        if resume_from:
            ckpt = _load_checkpoint(resume_from)
            if ckpt is not None:
                start_gen, pop, best_overall_chrom, best_overall_fit = self._restore_state(ckpt)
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

        executor: Optional[ProcessPoolExecutor] = None
        if self.num_workers > 1:
            executor = ProcessPoolExecutor(
                max_workers=self.num_workers,
                initializer=_init_worker,
                initargs=(scenarios, effective_settings),
            )

        try:
            for gen in range(start_gen, self.generations):
                gen_start = time.perf_counter()
                fitnesses = self._score_population(
                    pop=pop,
                    trainer=trainer,
                    scenarios=scenarios,
                    executor=executor,
                )

                if gen == 0 and self.seed_chromosome is not None:
                    print(f"Gen 00 Seed Baseline (pop[0]): {float(fitnesses[0]):6.2f}")

                gen_best_idx = int(np.argmax(fitnesses))
                gen_best_fit = float(fitnesses[gen_best_idx])
                if gen_best_fit > best_overall_fit:
                    best_overall_fit = gen_best_fit
                    best_overall_chrom = pop[gen_best_idx].copy()

                # Keep top elites plus guarantee all-time best survives
                elite_indices = np.argsort(fitnesses)[::-1][: self.elite_count]
                next_pop: List[np.ndarray] = [best_overall_chrom.copy()]
                for i in elite_indices:
                    if len(next_pop) >= self.elite_count:
                        break
                    cand = pop[i].copy()
                    if not np.allclose(cand, best_overall_chrom):
                        next_pop.append(cand)

                while len(next_pop) < self.pop_size:
                    p1 = self._tournament_select(pop, fitnesses)
                    p2 = self._tournament_select(pop, fitnesses)
                    c1, c2 = self._crossover(p1, p2)
                    next_pop.append(self._mutate(c1, gen))
                    if len(next_pop) < self.pop_size:
                        next_pop.append(self._mutate(c2, gen))

                pop = np.asarray(next_pop, dtype=float)

                _save_checkpoint(
                    checkpoint_path=checkpoint_path,
                    generation=gen,
                    gen_best_fitness=gen_best_fit,
                    best_fitness=best_overall_fit,
                    best_chromosome=best_overall_chrom,
                    population=pop,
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


def visualize_best(chromosome: Sequence[float], scenario: Scenario) -> None:
    """Runs a single visual match with GraphicsType.Tkinter using the best evolved chromosome."""
    vis_settings = {
        "perf_tracker": True,
        "graphics_type": GraphicsType.Tkinter,
        "realtime_multiplier": 1,
        "graphics_obj": None,
        "frequency": 30,
    }
    game = KesslerGame(settings=vis_settings)
    controller = DionController(chromosome=chromosome)

    pre = time.perf_counter()
    score, _ = game.run(scenario=scenario, controllers=[controller])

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
        default=os.environ.get("DION_CHECKPOINT_PATH", "best_dion_chromosome_v3.json"),
        help="Path to save per-generation checkpoint JSON.",
    )
    parser.add_argument(
        "--resume",
        default=os.environ.get("DION_RESUME_CHECKPOINT"),
        help="Optional path to an existing checkpoint JSON to resume or migrate from.",
    )
    parser.add_argument("--pop-size", type=int, default=40, help="GA population size.")
    parser.add_argument("--generations", type=int, default=40, help="Target total generations.")
    parser.add_argument("--workers", type=int, default=None, help="Parallel worker processes.")
    parser.add_argument("--seed", type=int, default=42, help="GA RNG seed.")
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Run a local Tkinter visualization match after evolution finishes.",
    )
    return parser.parse_args()


def main() -> None:
    for env_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(env_var, "1")

    args = _parse_args()

    train_settings = _default_train_settings()
    trainer = TrainerEnvironment(settings=train_settings)
    scenarios = build_training_scenarios()

    ga = ChromosomeGA(
        bounds=DionController.GA_PARAM_BOUNDS,
        param_names=DionController.GA_PARAM_NAMES,
        seed_chromosome=DionController.DEFAULT_CHROMOSOME,
        pop_size=args.pop_size,
        generations=args.generations,
        rng_seed=args.seed,
        num_workers=args.workers,
    )

    best_chrom, best_fit = ga.evolve(
        trainer=trainer,
        scenarios=scenarios,
        checkpoint_path=args.checkpoint,
        resume_from=args.resume,
        trainer_settings=train_settings,
    )

    print("\n=== GA Optimization Complete ===")
    print(f"Best Fitness: {best_fit:.3f}")
    for name, val in zip(DionController.GA_PARAM_NAMES, best_chrom):
        print(f"  {name}: {val:.4f}")

    if args.visualize:
        visualize_best(best_chrom, scenarios[0])


if __name__ == "__main__":
    main()