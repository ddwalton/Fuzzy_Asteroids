# DionController & Fuzzy GA Optimizer (Kessler Game)

A Mamdani Fuzzy Inference System (FIS) controller (`DionController`) for the **Kessler Game**, paired with a real-valued Genetic Algorithm (`train_ga.py`) to optimize its 16-parameter chromosome.

`DionController` uses `skfuzzy` Mamdani control simulations for aiming and obstacle avoidance, toroidal-aware Closest Point of Approach (CPA) collision checks, mine deployment gating, and stationary mine repulsion in the CPA solver.

---

## Basic Commands

### 1. Quick Smoke Test (Fast Sanity Check)

Run a small population and generation count to verify imports, timing, and fitness output:

```bash
python ga_optimizer/train_ga.py --pop-size 4 --generations 2 --skip-baseline

```

### 2. Standard Training Run with Checkpointing

Save progress every generation (recommended for long runs or Google Colab / Google Drive):

```bash
python ga_optimizer/train_ga.py \
  --pop-size 16 \
  --generations 20 \
  --checkpoint /content/drive/MyDrive/kessler_ga/best_dion_chromosome.json

```

### 3. Resume from a Saved Checkpoint

Continue from an existing checkpoint JSON and optionally increase `--generations`:

```bash
python ga_optimizer/train_ga.py \
  --pop-size 16 \
  --generations 30 \
  --checkpoint /content/drive/MyDrive/kessler_ga/best_dion_chromosome.json \
  --resume /content/drive/MyDrive/kessler_ga/best_dion_chromosome.json

```

### 4. Local Visual Replay (`Tkinter`)

Run a visual match after training on a desktop environment with display support (avoid `--visualize` in headless Colab):

```bash
python ga_optimizer/train_ga.py --pop-size 4 --generations 1 --visualize

```

---

## CLI Arguments (`ga_optimizer/train_ga.py`)

| Argument | Type | Default | Description |
| --- | --- | --- | --- |
| `--pop-size` | `int` | `12` | Number of chromosomes per generation. |
| `--generations` | `int` | `5` | Target total generation count (`0` to `generations - 1`). |
| `--crossover-rate` | `float` | `0.8` | Probability of applying BLX-alpha crossover between selected parents. |
| `--mutation-rate` | `float` | `0.25` | Per-gene probability of applying annealed Gaussian mutation. |
| `--mutation-sigma` | `float` | `0.15` | Initial mutation standard deviation relative to each gene's parameter span. |
| `--elite-count` | `int` | `1` | Number of top-scoring individuals carried directly into the next generation. |
| `--tournament-size` | `int` | `2` | Candidate pool size for tournament parent selection. |
| `--seed` | `int` | `42` | Random number generator seed for reproducible runs. |
| `--checkpoint` | `str` | `best_dion_chromosome.json` | File path where per-generation state, best fitness, and best chromosome are saved. |
| `--resume` | `str` | `None` | Path to a checkpoint JSON file to restore population, best chromosome, and generation index. |
| `--accuracy-weight` | `float` | `5.0` | Weight applied to shot accuracy in the scenario fitness score. |
| `--death-penalty` | `float` | `8.0` | Penalty subtracted per ship death in the scenario fitness score. |
| `--clear-bonus-weight` | `float` | `10.0` | Weight applied to `time_remaining_ratio` when a scenario finishes early. |
| `--skip-baseline` | `flag` | `False` | Skips printing per-scenario baseline diagnostics for `DEFAULT_CHROMOSOME` before evolution starts. |
| `--visualize` | `flag` | `False` | Runs a single `GraphicsType.Tkinter` match with the best chromosome at the end of training. |

---

## Practical Notes

* **Headless vs. GUI:** Training uses `TrainerEnvironment` with `graphics_type=None` and `realtime_multiplier=0` for unthrottled simulation speed. Enable `--visualize` only when a GUI display is available.
* **Runtime & Colab:** Each `skfuzzy` Mamdani simulation evaluates rules and defuzzifies outputs every tick. Start with small `--pop-size` and `--generations` values to measure per-generation wall time before scaling up, and point `--checkpoint` to persistent storage (such as Google Drive) so mid-run interruptions don't lose progress.