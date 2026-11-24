# -*- coding: utf-8 -*-
"""
Genetic Algorithm optimizer for DionController's chromosome in Kessler Game.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np
from kesslergame import Scenario, TrainerEnvironment

_ROOT_DIR = Path(__file__).resolve().parent.parent
_CTRL_DIR = _ROOT_DIR / "controller"
for _p in (str(_ROOT_DIR), str(_CTRL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dion_controller import DionController
from graphics_both import GraphicsBoth  # noqa: F401


def build_training_scenarios() -> List[Scenario]:
    """
    Creates a diverse set of training scenarios (asteroid counts, speeds, and time limits)
    so the GA generalizes instead of overfitting to a single layout.
    """
    return [
        Scenario(
            name="GA_Sparse_Drift",
            num_asteroids=10,
            ship_states=[{"position": (500.0, 400.0), "angle": 90.0, "lives": 3, "team": 1}],
            map_size=(1000, 800),
            time_limit=30.0,
            ammo_limit_multiplier=0,
            stop_if_no_ammo=False,
        ),
        Scenario(
            name="GA_Dense_Cluster",
            num_asteroids=25,
            ship_states=[{"position": (500.0, 400.0), "angle": 0.0, "lives": 3, "team": 1}],
            map_size=(1000, 800),
            time_limit=30.0,
            ammo_limit_multiplier=0,
            stop_if_no_ammo=False,
        ),
        Scenario(
            name="GA_High_Tempo_Sprint",
            num_asteroids=18,
            ship_states=[{"position": (250.0, 200.0), "angle": 45.0, "lives": 3, "team": 1}],
            map_size=(1000, 800),
            time_limit=20.0,
            ammo_limit_multiplier=0,
            stop_if_no_ammo=False,
        ),
    ]


def _extract_metrics(team_score, scenario: Scenario) -> Dict[str, float]:
    """
    Safely pulls performance metrics from a Kessler Game team score object across versions.
    """
    asteroids_hit = float(
        getattr(team_score, "asteroids_hit", getattr(team_score, "asteroids_destroyed", 0.0))
    )
    bullets_hit = float(getattr(team_score, "bullets_hit", 0.0))
    bullets_fired = float(getattr(team_score, "bullets_fired", 0.0))
    deaths = float(getattr(team_score, "deaths", 0.0))
    sim_time = float(getattr(team_score, "sim_time", scenario.time_limit))

    accuracy = float(getattr(team_score, "accuracy", bullets_hit / bullets_fired if bullets_fired > 0.0 else 0.0))
    time_remaining_ratio = max(0.0, (scenario.time_limit - sim_time) / max(float(scenario.time_limit), 1e-6))

    return {
        "asteroids_hit": asteroids_hit,
        "bullets_fired": bullets_fired,
        "bullets_hit": bullets_hit,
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
    verbose: bool = False,
) -> float:
    """
    Runs DionController(chromosome) across all training scenarios and returns mean fitness.
    """
    total_fitness = 0.0

    for scenario in scenarios:
        controller = DionController(chromosome=chromosome)
        score, _ = trainer.run(
            scenario=scenario,
            controllers=[controller],
        )

        teams = getattr(score, "teams", score)
        team_score = teams[0] if isinstance(teams, (list, tuple)) else teams
        metrics = _extract_metrics(team_score, scenario)

        scenario_fitness = (
            metrics["asteroids_hit"]
            + accuracy_weight * metrics["accuracy"]
            - death_penalty * metrics["deaths"]
            + clear_bonus_weight * metrics["time_remaining_ratio"]
        )
        total_fitness += scenario_fitness

        if verbose:
            print(
                f"  [{scenario.name}] hits={metrics['asteroids_hit']:.0f}, "
                f"shots={metrics['bullets_fired']:.0f}, acc={metrics['accuracy']:.2f}, "
                f"deaths={metrics['deaths']:.0f}, fit={scenario_fitness:.2f}"
            )

    return float(total_fitness / max(len(scenarios), 1))


class ChromosomeGA:
    """
    Real-valued Genetic Algorithm with tournament selection, BLX-alpha crossover,
    annealed Gaussian mutation, and elitism.
    """

    def __init__(
        self,
        bounds: Sequence[Tuple[float, float]],
        seed_chromosome: Sequence[float] | None = None,
        pop_size: int = 24,
        generations: int = 25,
        crossover_rate: float = 0.8,
        mutation_rate: float = 0.25,
        mutation_sigma: float = 0.15,
        elite_count: int = 2,
        tournament_size: int = 3,
        rng_seed: int = 42,
    ):
        self.bounds = np.asarray(bounds, dtype=float)
        self.lower = self.bounds[:, 0]
        self.upper = self.bounds[:, 1]
        self.span = np.maximum(self.upper - self.lower, 1e-9)
        self.num_genes = len(bounds)

        self.seed_chromosome = np.asarray(seed_chromosome, dtype=float) if seed_chromosome is not None else None
        self.pop_size = pop_size
        self.generations = generations
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.mutation_sigma = mutation_sigma
        self.elite_count = min(elite_count, max(pop_size - 1, 0))
        self.tournament_size = min(tournament_size, pop_size)
        self.rng = np.random.default_rng(rng_seed)

    def init_population(self) -> np.ndarray:
        pop = self.rng.uniform(self.lower, self.upper, size=(self.pop_size, self.num_genes))
        if self.seed_chromosome is not None and len(self.seed_chromosome) == self.num_genes:
            pop[0] = np.clip(self.seed_chromosome, self.lower, self.upper)
        return pop

    def _tournament_select(self, pop: np.ndarray, fitnesses: np.ndarray) -> np.ndarray:
        idx = self.rng.integers(0, len(pop), size=self.tournament_size)
        best_idx = idx[int(np.argmax(fitnesses[idx]))]
        return pop[best_idx].copy()

    def _crossover(self, parent_a: np.ndarray, parent_b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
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

    def evolve(
        self,
        trainer: TrainerEnvironment,
        scenarios: Sequence[Scenario],
        checkpoint_path: str = "best_dion_chromosome.json",
    ) -> Tuple[np.ndarray, float]:
        pop = self.init_population()
        best_overall_chrom = pop[0].copy()
        best_overall_fit = -float("inf")

        for gen in range(self.generations):
            gen_start = time.perf_counter()
            fitnesses = np.array(
                [evaluate_chromosome(ind, trainer, scenarios) for ind in pop],
                dtype=float,
            )

            gen_best_idx = int(np.argmax(fitnesses))
            gen_best_fit = float(fitnesses[gen_best_idx])
            if gen_best_fit > best_overall_fit:
                best_overall_fit = gen_best_fit
                best_overall_chrom = pop[gen_best_idx].copy()

                with open(checkpoint_path, "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "generation": gen,
                            "fitness": best_overall_fit,
                            "param_names": list(DionController.GA_PARAM_NAMES),
                            "chromosome": best_overall_chrom.tolist(),
                        },
                        f,
                        indent=2,
                    )

            elapsed = time.perf_counter() - gen_start
            print(
                f"Gen {gen + 1:02d}/{self.generations:02d} | "
                f"Best: {gen_best_fit:6.2f} | "
                f"Mean: {float(np.mean(fitnesses)):6.2f} | "
                f"All-Time Best: {best_overall_fit:6.2f} | "
                f"{elapsed:.1f}s"
            )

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

        return best_overall_chrom, best_overall_fit


def main() -> None:
    trainer = TrainerEnvironment(
        settings={
            "frequency": 30.0,
            "graphics_type": None,
            "graphics_obj": None,
            "realtime_multiplier": 0,
            "perf_tracker": True,
        }
    )
    scenarios = build_training_scenarios()

    print("Baseline DEFAULT_CHROMOSOME diagnostics:")
    evaluate_chromosome(DionController.DEFAULT_CHROMOSOME, trainer, scenarios, verbose=True)

    ga = ChromosomeGA(
        bounds=DionController.GA_PARAM_BOUNDS,
        seed_chromosome=DionController.DEFAULT_CHROMOSOME,
        pop_size=2,
        generations=1,
        crossover_rate=0.8,
        mutation_rate=0.25,
        mutation_sigma=0.15,
        elite_count=1,
        tournament_size=2,
        rng_seed=42,
    )

    best_chrom, best_fit = ga.evolve(trainer, scenarios)
    print("\n=== GA Optimization Complete ===")
    print(f"Best Fitness: {best_fit:.3f}")
    for name, val in zip(DionController.GA_PARAM_NAMES, best_chrom):
        print(f"  {name}: {val:.4f}")


if __name__ == "__main__":
    main()