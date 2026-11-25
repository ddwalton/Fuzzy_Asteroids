# -*- coding: utf-8 -*-
"""
Genetic Algorithm trainer for DionController using Kessler Game scenarios.
"""

from __future__ import annotations

import os

# Set single-threaded BLAS before importing numpy to avoid CPU contention across workers.
for _env_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_var, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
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

# Per-worker state initialized once per process in ProcessPoolExecutor
_WORKER_TRAINER: Optional[TrainerEnvironment] = None
_WORKER_SCENARIOS: Optional[Sequence[Scenario]] = None
_WORKER_WEIGHTS: Tuple[float, float, float] = (5.0, 8.0, 10.0)

_SCENARIO_SUPPORTS_SEED = "seed" in inspect.signature(Scenario.__init__).parameters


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


def build_training_scenarios(base_seed: int = 42) -> List[Scenario]:
    """
    Creates a diverse, deterministic set of training scenarios with explicit mine counts
    so the 4-node FIS tree (including Mine Deployment FIS) is evaluated across regimes.
    """
    return [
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


def _extract_metrics(score: Any, team_score: Any, scenario: Scenario) -> Dict[str, float]:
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
        initial_lives = sum(int(s.get("lives", 3)) for s in getattr(scenario, "ship_states", []))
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


def evaluate_chromosome(
    chromosome: Sequence[float],
    trainer: TrainerEnvironment,
    scenarios: Sequence[Scenario],
    accuracy_weight: float = 5.0,
    death_penalty: float = 8.0,
    clear_bonus_weight: float = 10.0,
) -> float:
    """
    Evaluates DionController(chromosome) across training scenarios and returns mean fitness.
    """
    total_fitness = 0.0

    for scenario in scenarios:
        controller = DionController(chromosome=chromosome)
        score, _ = trainer.run(scenario=scenario, controllers=[controller])

        team = score.teams[0]
        metrics = _extract_metrics(score, team, scenario)

        scenario_fitness = (
            metrics["asteroids_hit"]
            + accuracy_weight * metrics["accuracy"]
            - death_penalty * metrics["deaths"]
            + clear_bonus_weight * metrics["time_remaining_ratio"]
        )
        total_fitness += scenario_fitness

    return float(total_fitness / max(len(scenarios), 1))


def _init_worker(
    scenarios: Sequence[Scenario],
    trainer_settings: Dict[str, Any],
    weights: Tuple[float, float, float],
) -> None:
    """
    Initializes process-local trainer and scenario data once per worker process.
    """
    global _WORKER_TRAINER, _WORKER_SCENARIOS, _WORKER_WEIGHTS

    for _p in (str(_ROOT_DIR), str(_CTRL_DIR)):
        if _p not in sys.path:
            sys.path.insert(0, _p)

    _WORKER_TRAINER = TrainerEnvironment(settings=trainer_settings)
    _WORKER_SCENARIOS = scenarios
    _WORKER_WEIGHTS = weights


def _eval_worker_chromosome(chromosome: List[float]) -> float:
    """
    Worker entry point used by ProcessPoolExecutor to score a single chromosome.
    """
    assert _WORKER_TRAINER is not None and _WORKER_SCENARIOS is not None
    acc_w, death_p, clear_w = _WORKER_WEIGHTS
    return evaluate_chromosome(
        chromosome=chromosome,
        trainer=_WORKER_TRAINER,
        scenarios=_WORKER_SCENARIOS,
        accuracy_weight=acc_w,
        death_penalty=death_p,
        clear_bonus_weight=clear_w,
    )


def _save_checkpoint(
    checkpoint_path: str,
    generation: int,
    gen_best_fitness: float,
    best_fitness: float,
    best_chromosome: np.ndarray,
    population: np.ndarray,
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
    """
    ckpt_file = Path(resume_path)
    if not ckpt_file.exists():
        print(f"Checkpoint not found at '{resume_path}' — starting fresh.")
        return None

    with open(ckpt_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    saved_names = data.get("param_names")
    if saved_names is not None and list(saved_names) != list(DionController.GA_PARAM_NAMES):
        raise ValueError(
            "Checkpoint parameter names do not match DionController.GA_PARAM_NAMES."
        )

    return data


class ChromosomeGA:
    """
    Real-valued Genetic Algorithm for evolving DionController chromosomes.
    """

    def __init__(
        self,
        bounds: Sequence[Tuple[float, float]],
        seed_chromosome: Sequence[float] | None = None,
        pop_size: int = 20,
        generations: int = 20,
        crossover_rate: float = 0.8,
        mutation_rate: float = 0.25,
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

        self.seed_chromosome = (
            np.asarray(seed_chromosome, dtype=float) if seed_chromosome is not None else None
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

    def init_population(self) -> np.ndarray:
        pop = self.rng.uniform(self.lower, self.upper, size=(self.pop_size, self.num_genes))
        if self.seed_chromosome is not None and len(self.seed_chromosome) == self.num_genes:
            pop[0] = np.clip(self.seed_chromosome, self.lower, self.upper)
        return pop

    def _restore_state(
        self, checkpoint: Dict[str, Any]
    ) -> Tuple[int, np.ndarray, np.ndarray, float]:
        """
        Restores start generation, RNG state, population, best chromosome, and best fitness
        from a loaded checkpoint dictionary.
        """
        rng_state = checkpoint.get("rng_state")
        if isinstance(rng_state, dict):
            try:
                self.rng.bit_generator.state = rng_state
            except (KeyError, TypeError, ValueError):
                pass

        start_gen = int(checkpoint.get("last_completed_generation", -1)) + 1

        raw_best = checkpoint.get("best_chromosome", checkpoint.get("chromosome"))
        if raw_best is not None and len(raw_best) == self.num_genes:
            best_chrom = np.clip(np.asarray(raw_best, dtype=float), self.lower, self.upper)
        else:
            best_chrom = self.init_population()[0]

        best_fit = float(checkpoint.get("best_fitness", checkpoint.get("fitness", -float("inf"))))

        raw_pop = checkpoint.get("population")
        if raw_pop is not None:
            restored_pop = np.asarray(raw_pop, dtype=float)
            if restored_pop.ndim == 2 and restored_pop.shape[1] == self.num_genes:
                restored_pop = np.clip(restored_pop, self.lower, self.upper)
                if restored_pop.shape[0] > self.pop_size:
                    restored_pop = restored_pop[: self.pop_size]
                elif restored_pop.shape[0] < self.pop_size:
                    pad = self.init_population()[: self.pop_size - restored_pop.shape[0]]
                    restored_pop = np.vstack([restored_pop, pad])
                return start_gen, restored_pop, best_chrom, best_fit

        # Fallback if checkpoint only stored best chromosome without full population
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

        alpha = 0.3
        diff = np.abs(parent_a - parent_b)
        low = np.minimum(parent_a, parent_b) - alpha * diff
        high = np.maximum(parent_a, parent_b) + alpha * diff

        child_a = self.rng.uniform(low, high)
        child_b = self.rng.uniform(low, high)
        return (
            np.clip(child_a, self.lower, self.upper),
            np.clip(child_b, self.lower, self.upper),
        )

    def _mutate(self, individual: np.ndarray, generation: int) -> np.ndarray:
        mutated = individual.copy()
        progress = generation / max(self.generations - 1, 1)
        scale = self.mutation_sigma * (1.0 - 0.5 * progress)

        mask = self.rng.random(self.num_genes) < self.mutation_rate
        noise = self.rng.normal(0.0, scale * self.span, size=self.num_genes)
        mutated[mask] += noise[mask]
        return np.clip(mutated, self.lower, self.upper)

    def _score_population(
        self,
        pop: np.ndarray,
        trainer: TrainerEnvironment,
        scenarios: Sequence[Scenario],
        weights: Tuple[float, float, float],
        executor: Optional[ProcessPoolExecutor],
    ) -> np.ndarray:
        if executor is not None and self.num_workers > 1:
            chrom_list = [ind.tolist() for ind in pop]
            scores = list(executor.map(_eval_worker_chromosome, chrom_list))
            return np.asarray(scores, dtype=float)

        acc_w, death_p, clear_w = weights
        return np.asarray(
            [
                evaluate_chromosome(
                    ind,
                    trainer,
                    scenarios,
                    accuracy_weight=acc_w,
                    death_penalty=death_p,
                    clear_bonus_weight=clear_w,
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
        weights: Tuple[float, float, float] = (5.0, 8.0, 10.0),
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
                initargs=(scenarios, effective_settings, weights),
            )

        try:
            for gen in range(start_gen, self.generations):
                gen_start = time.perf_counter()
                fitnesses = self._score_population(
                    pop=pop,
                    trainer=trainer,
                    scenarios=scenarios,
                    weights=weights,
                    executor=executor,
                )

                gen_best_idx = int(np.argmax(fitnesses))
                gen_best_fit = float(fitnesses[gen_best_idx])
                if gen_best_fit > best_overall_fit:
                    best_overall_fit = gen_best_fit
                    best_overall_chrom = pop[gen_best_idx].copy()

                # Produce next generation population first so the checkpoint captures the
                # ready-to-evaluate population for (gen + 1) if interrupted before next eval.
                elite_indices = np.argsort(fitnesses)[::-1][: self.elite_count]
                next_pop: List[np.ndarray] = [pop[i].copy() for i in elite_indices]

                while len(next_pop) < self.pop_size:
                    p1 = self._tournament_select(pop, fitnesses)
                    p2 = self._tournament_select(pop, fitnesses)
                    c1, c2 = self._crossover(p1, p2)
                    next_pop.append(self._mutate(c1, gen))
                    if len(next_pop) < self.pop_size:
                        next_pop.append(self._mutate(c2, gen))

                pop = np.asarray(next_pop, dtype=float)

                # Save checkpoint every generation
                _save_checkpoint(
                    checkpoint_path=checkpoint_path,
                    generation=gen,
                    gen_best_fitness=gen_best_fit,
                    best_fitness=best_overall_fit,
                    best_chromosome=best_overall_chrom,
                    population=pop,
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


def visualize_best(chromosome: Sequence[float], scenario: Scenario) -> None:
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
        default=os.environ.get("DION_CHECKPOINT_PATH", "best_dion_chromosome.json"),
        help="Path to save per-generation checkpoint JSON.",
    )
    parser.add_argument(
        "--resume",
        default=os.environ.get("DION_RESUME_CHECKPOINT"),
        help="Optional path to an existing checkpoint JSON to resume from.",
    )
    parser.add_argument("--pop-size", type=int, default=20, help="GA population size.")
    parser.add_argument("--generations", type=int, default=20, help="Target total generations.")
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
    args = _parse_args()

    train_settings = _default_train_settings()
    trainer = TrainerEnvironment(settings=train_settings)
    scenarios = build_training_scenarios(base_seed=args.seed)

    ga = ChromosomeGA(
        bounds=DionController.GA_PARAM_BOUNDS,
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