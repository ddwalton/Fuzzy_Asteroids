# -*- coding: utf-8 -*-
"""
Genetic Algorithm trainer for DionController using Kessler Game scenarios.
"""

from __future__ import annotations

import json
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np
from kesslergame import GraphicsType, KesslerGame, Scenario, TrainerEnvironment

from dion_controller import DionController
from graphics_both import GraphicsBoth  # noqa: F401


def build_training_scenarios() -> List[Scenario]:
    """
    Defines the Kessler Game scenarios used to evaluate each GA chromosome.
    """
    return [
        Scenario(
            name="Test Scenario",
            num_asteroids=10,
            ship_states=[
                {"position": (400, 400), "angle": 90, "lives": 3, "team": 1, "mines_remaining": 3},
            ],
            map_size=(1000, 800),
            time_limit=60,
            ammo_limit_multiplier=0,
            stop_if_no_ammo=False,
        ),
        Scenario(
            name="Dense Training Scenario",
            num_asteroids=22,
            ship_states=[
                {"position": (500, 400), "angle": 90, "lives": 3, "team": 1, "mines_remaining": 3},
            ],
            map_size=(1000, 800),
            time_limit=45,
            ammo_limit_multiplier=0,
            stop_if_no_ammo=False,
        ),
    ]


def _extract_team_metrics(team, scenario: Scenario) -> Dict[str, float]:
    """
    Extracts score and performance metrics from a Kessler Game team score object.
    """
    asteroids_hit = float(getattr(team, "asteroids_hit", 0.0))
    accuracy = float(getattr(team, "accuracy", 0.0))
    deaths = float(getattr(team, "deaths", 0.0))
    sim_time = float(getattr(team, "sim_time", scenario.time_limit))
    time_remaining_ratio = max(0.0, (scenario.time_limit - sim_time) / max(float(scenario.time_limit), 1e-6))

    return {
        "asteroids_hit": asteroids_hit,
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
        metrics = _extract_team_metrics(team, scenario)

        scenario_fitness = (
            metrics["asteroids_hit"]
            + accuracy_weight * metrics["accuracy"]
            - death_penalty * metrics["deaths"]
            + clear_bonus_weight * metrics["time_remaining_ratio"]
        )
        total_fitness += scenario_fitness

    return float(total_fitness / max(len(scenarios), 1))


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
        self.elite_count = min(elite_count, pop_size - 1)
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


def main() -> None:
    train_settings = {
        "perf_tracker": True,
        "graphics_type": None,
        "graphics_obj": None,
        "realtime_multiplier": 0,
        "frequency": 30,
    }
    trainer = TrainerEnvironment(settings=train_settings)
    scenarios = build_training_scenarios()

    ga = ChromosomeGA(
        bounds=DionController.GA_PARAM_BOUNDS,
        seed_chromosome=DionController.DEFAULT_CHROMOSOME,
        pop_size=20,
        generations=20,
        crossover_rate=0.8,
        mutation_rate=0.25,
        mutation_sigma=0.15,
        elite_count=2,
        tournament_size=3,
        rng_seed=42,
    )

    best_chrom, best_fit = ga.evolve(trainer, scenarios)
    print("\n=== GA Optimization Complete ===")
    print(f"Best Fitness: {best_fit:.3f}")
    for name, val in zip(DionController.GA_PARAM_NAMES, best_chrom):
        print(f"  {name}: {val:.4f}")

    # Visualize the best chromosome on your test scenario
    visualize_best(best_chrom, scenarios[0])


if __name__ == "__main__":
    main()