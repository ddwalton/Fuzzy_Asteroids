# -*- coding: utf-8 -*-
"""
Genetic Algorithm optimizer for DionController's chromosome in Kessler Game.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from kesslergame import GraphicsType, KesslerGame, Scenario, TrainerEnvironment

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

    accuracy = float(
        getattr(team_score, "accuracy", bullets_hit / bullets_fired if bullets_fired > 0.0 else 0.0)
    )
    time_remaining_ratio = max(
        0.0, (scenario.time_limit - sim_time) / max(float(scenario.time_limit), 1e-6)
    )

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
                f"acc={metrics['accuracy']:.2f}, deaths={metrics['deaths']:.0f}, "
                f"fit={scenario_fitness:.2f}"
            )

    return float(total_fitness / max(len(scenarios), 1))


def _save_checkpoint(
    checkpoint_path: str,
    generation: int,
    gen_best_fitness: float,
    best_fitness: float,
    best_chromosome: np.ndarray,
    population: np.ndarray,
) -> None:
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

    with open(tmp_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp_file, ckpt_file)


def _load_checkpoint(resume_path: str) -> Optional[Dict[str, Any]]:
    """
    Loads an existing checkpoint JSON if present, migrating older checkpoints
    by name if new parameters (such as mine_trigger_radius) were added.
    """
    ckpt_file = Path(resume_path)
    if not ckpt_file.exists():
        print(f"Checkpoint not found at '{resume_path}' — starting fresh.")
        return None

    with open(ckpt_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    target_names = list(DionController.GA_PARAM_NAMES)
    default_map = dict(zip(target_names, DionController.DEFAULT_CHROMOSOME))
    saved_names = data.get("param_names")

    if saved_names is not None and list(saved_names) != target_names:
        saved_names = list(saved_names)

        def _migrate_vec(vec: Sequence[float]) -> List[float]:
            gene_map = dict(zip(saved_names, vec))
            return [float(gene_map.get(name, default_map[name])) for name in target_names]

        for key in ("chromosome", "best_chromosome"):
            if data.get(key) is not None:
                data[key] = _migrate_vec(data[key])
        if data.get("population") is not None:
            data["population"] = [_migrate_vec(ind) for ind in data["population"]]

        data["param_names"] = target_names
        print(
            f"Migrated checkpoint '{resume_path}' from {len(saved_names)} to {len(target_names)} parameters."
        )

    return data


class ChromosomeGA:
    """
    Real-valued Genetic Algorithm with tournament selection, BLX-alpha crossover,
    annealed Gaussian mutation, and elitism.
    """

    def __init__(
        self,
        bounds: Sequence[Tuple[float, float]],
        seed_chromosome: Sequence[float] | None = None,
        pop_size: int = 12,
        generations: int = 5,
        crossover_rate: float = 0.8,
        mutation_rate: float = 0.25,
        mutation_sigma: float = 0.15,
        elite_count: int = 1,
        tournament_size: int = 2,
        rng_seed: int = 42,
    ):
        self.bounds = np.asarray(bounds, dtype=float)
        self.lower = self.bounds[:, 0]
        self.upper = self.bounds[:, 1]
        self.span = np.maximum(self.upper - self.lower, 1e-9)
        self.num_genes = len(bounds)

        self.seed_chromosome = (
            np.asarray(seed_chromosome, dtype=float) if seed_chromosome is not None else None
        )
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

    def _restore_state(
        self, checkpoint: Dict[str, Any]
    ) -> Tuple[int, np.ndarray, np.ndarray, float]:
        start_gen = int(checkpoint.get("last_completed_generation", checkpoint.get("generation", -1))) + 1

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

    def evolve(
        self,
        trainer: TrainerEnvironment,
        scenarios: Sequence[Scenario],
        checkpoint_path: str = "best_dion_chromosome.json",
        resume_from: Optional[str] = None,
        accuracy_weight: float = 5.0,
        death_penalty: float = 8.0,
        clear_bonus_weight: float = 10.0,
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
                f"Checkpoint already at generation {start_gen} (>= target {self.generations}). "
                "Pass a higher --generations value to continue."
            )
            return best_overall_chrom, best_overall_fit

        for gen in range(start_gen, self.generations):
            gen_start = time.perf_counter()
            fitnesses = np.array(
                [
                    evaluate_chromosome(
                        ind,
                        trainer,
                        scenarios,
                        accuracy_weight=accuracy_weight,
                        death_penalty=death_penalty,
                        clear_bonus_weight=clear_bonus_weight,
                    )
                    for ind in pop
                ],
                dtype=float,
            )

            gen_best_idx = int(np.argmax(fitnesses))
            gen_best_fit = float(fitnesses[gen_best_idx])
            if gen_best_fit > best_overall_fit:
                best_overall_fit = gen_best_fit
                best_overall_chrom = pop[gen_best_idx].copy()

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

        return best_overall_chrom, best_overall_fit


def visualize_best(chromosome: Sequence[float], scenario: Scenario) -> None:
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
    parser = argparse.ArgumentParser(
        description="Optimize DionController's chromosome using a Genetic Algorithm."
    )
    parser.add_argument("--pop-size", type=int, default=12, help="Population size (default: 12).")
    parser.add_argument(
        "--generations", type=int, default=5, help="Target number of generations (default: 5)."
    )
    parser.add_argument(
        "--crossover-rate", type=float, default=0.8, help="BLX-alpha crossover probability (default: 0.8)."
    )
    parser.add_argument(
        "--mutation-rate", type=float, default=0.25, help="Per-gene mutation probability (default: 0.25)."
    )
    parser.add_argument(
        "--mutation-sigma", type=float, default=0.15, help="Initial mutation scale factor (default: 0.15)."
    )
    parser.add_argument(
        "--elite-count", type=int, default=1, help="Number of top elites carried over (default: 1)."
    )
    parser.add_argument(
        "--tournament-size", type=int, default=2, help="Tournament selection pool size (default: 2)."
    )
    parser.add_argument("--seed", type=int, default=42, help="RNG seed (default: 42).")
    parser.add_argument(
        "--checkpoint",
        default="best_dion_chromosome.json",
        help="Path to save per-generation checkpoint JSON (default: best_dion_chromosome.json).",
    )
    parser.add_argument(
        "--resume",
        default=None,
        help="Optional path to an existing checkpoint JSON to resume from.",
    )
    parser.add_argument(
        "--accuracy-weight", type=float, default=5.0, help="Fitness weight for accuracy (default: 5.0)."
    )
    parser.add_argument(
        "--death-penalty", type=float, default=8.0, help="Fitness penalty per death (default: 8.0)."
    )
    parser.add_argument(
        "--clear-bonus-weight",
        type=float,
        default=10.0,
        help="Fitness weight for time remaining ratio (default: 10.0).",
    )
    parser.add_argument(
        "--skip-baseline",
        action="store_true",
        help="Skip printing verbose baseline diagnostics before evolution starts.",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Run a visual match with GraphicsType.Tkinter for the best chromosome at the end.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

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

    if not args.skip_baseline:
        print("Baseline DEFAULT_CHROMOSOME diagnostics:")
        evaluate_chromosome(
            DionController.DEFAULT_CHROMOSOME,
            trainer,
            scenarios,
            accuracy_weight=args.accuracy_weight,
            death_penalty=args.death_penalty,
            clear_bonus_weight=args.clear_bonus_weight,
            verbose=True,
        )

    ga = ChromosomeGA(
        bounds=DionController.GA_PARAM_BOUNDS,
        seed_chromosome=DionController.DEFAULT_CHROMOSOME,
        pop_size=args.pop_size,
        generations=args.generations,
        crossover_rate=args.crossover_rate,
        mutation_rate=args.mutation_rate,
        mutation_sigma=args.mutation_sigma,
        elite_count=args.elite_count,
        tournament_size=args.tournament_size,
        rng_seed=args.seed,
    )

    best_chrom, best_fit = ga.evolve(
        trainer=trainer,
        scenarios=scenarios,
        checkpoint_path=args.checkpoint,
        resume_from=args.resume,
        accuracy_weight=args.accuracy_weight,
        death_penalty=args.death_penalty,
        clear_bonus_weight=args.clear_bonus_weight,
    )
    print("\n=== GA Optimization Complete ===")
    print(f"Best Fitness: {best_fit:.3f}")
    for name, val in zip(DionController.GA_PARAM_NAMES, best_chrom):
        print(f"  {name}: {val:.4f}")

    if args.visualize:
        visualize_best(best_chrom, scenarios[0])


if __name__ == "__main__":
    main()