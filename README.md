# AstDestroyer — Genetic Fuzzy Tree Controller for Kessler Game

**ECE 449: Intelligent Systems Engineering (Fall 2026) — Group Project**  
**Group #14:** Robert Chi, Sean William Janzen, Dion Daniel Gilbert Walton

`AstDestroyer` is an autonomous spacecraft controller for the **Kessler Game (v2.4.0)** implemented in `ast_destroyer.py`. It pairs deterministic geometric perception and short-horizon trajectory planning with a **five-system Mamdani Fuzzy Inference Tree** whose membership functions and perception weights are tuned via a **Genetic Algorithm (GA)**.

---

## Requirements

### Runtime Dependencies
* Python 3
* `kesslergame` (v2.4.0)
* `scikit-fuzzy`
* `numpy`

### Retraining Dependencies (Optional)
* `EasyGA` (only required when running the genetic algorithm via `--train`)

```bash
pip install kesslergame==2.4.0 scikit-fuzzy numpy
# Optional, for GA retraining:
pip install EasyGA
```

---

## Usage

### Running the Controller
Import `AstDestroyer` from `ast_destroyer.py` and pass it into your Kessler Game scenario's controller list:

```python
from ast_destroyer import AstDestroyer

# Uses the GA-derived, benchmark-refined BEST_GENES by default
controller = AstDestroyer()

# Pass into KesslerGame.run(...)
# controllers=[controller, ...]
```

You can also instantiate the controller with a custom 22-element normalized gene vector (values in $[0, 1]$), such as the hand-tuned baseline:

```python
from ast_destroyer import AstDestroyer, BASELINE_GENES

baseline_controller = AstDestroyer(genes=BASELINE_GENES)
```

### Retraining with the Genetic Algorithm
To re-run the genetic optimization defined in `ast_destroyer.py`:

```bash
python ast_destroyer.py --train
```

---

## Controller Architecture

Every simulation frame ($1/30\text{ s}$), `actions(ship_state, game_state)` executes a two-stage pipeline: **Perception** followed by **Fuzzy Decision-Making**.

```text
threat FIS -> danger --+--> turn FIS   -> turn_rate --> (bullet path) --> fire FIS -> fire
                       +--> thrust FIS -> thrust
                       +--> mine FIS   -> drop_mine
```

### 1. Perception (Geometry & Look-Ahead Planning)
The perception layer performs pure geometric estimation without making control decisions:

* **In-Flight Bullet Tracking (`_doom_times`):** Identifies asteroids that will already be struck by bullets currently in flight so the ship avoids wasting shots on doomed targets.
* **Wrap-Around Target Acquisition (`_aim_candidates`, `_pick_target`):** Evaluates every asteroid and its near-map wrap-around copies to compute required turning frames and intercept times, accounting for turn-rate limits and gun reload cooldown. Threatening asteroids on a collision course receive boosted targeting priority.
* **9-Manoeuvre Dodge Planner (`_plan`):** Simulates 9 candidate manoeuvres—combining thrust (`forward`, `none`, `back`) and turning (`left`, `keep aiming`, `right`)—over a look-ahead horizon using the game's drag and velocity physics.
  * Performs continuous closest-approach collision checks between time steps ($\Delta t_{\text{plan}} = 0.1\text{ s}$) so fast, small asteroids cannot slip between samples.
  * Accounts for opponent ship trajectories, active mine blast radii (applying an early escape buffer before detonation), and respawn invulnerability windows.
  * Commits to the highest-scoring manoeuvre with a confidence factor scaled by its advantage over coasting, preferring safe escapes that preserve aim when available.
* **Post-Turn Shot Evaluation (`_shot_quality`):** Evaluates the predicted miss distance of the bullet *after* applying the current frame's chosen `turn_rate`.
* **Mine Blast Valuation (`_blast_value`):** Estimates how many asteroids and weighted opponent ships a mine dropped at the current position would catch, while verifying that an escape manoeuvre can clear the blast radius.

### 2. Fuzzy Decision Tree (`scikit-fuzzy`)
Five compact Mamdani Fuzzy Inference Systems (FIS) translate perceived state into ship actions:

| Fuzzy System | Inputs | Output | Role |
| :--- | :--- | :--- | :--- |
| **`threat`** | `ttc` (coast time-to-collision), `escape` (best-escape TTC) | `danger` $\in [0, 1]$ | Evaluates immediate collision risk and whether the ship is trapped. Evaluated both with and without respawn invulnerability (since firing or dropping a mine cancels invulnerability). |
| **`turn`** | `aim` (error in turning frames), `danger`, `esc_turn` | `turn_rate` (fraction of max turn) | Blends precision target tracking during calm states with evasive turning during high danger. |
| **`thrust`** | `danger`, `esc_thrust`, `speed` (normalized) | `thrust` (fraction of max thrust) | Applies evasive acceleration under medium/high danger, or brakes/idles when safe. |
| **`fire`** | `miss` (miss distance / asteroid radius), `risk` (respawn risk) | `fire` ($> 0 \implies \text{True}$) | Fires only when the post-turn shot accuracy is acceptable and ending respawn invulnerability is safe. |
| **`mine`** | `blast` (effective targets in blast), `danger` | `drop_mine` ($> 0 \implies \text{True}$) | Deploys a mine when target density is high and danger is not critical. |

### 3. Runtime Speedup (`FuzzySurface`)
Evaluating `scikit-fuzzy` control simulations frame-by-frame is too slow for real-time evaluation across large GA populations. Instead:

1. Each fuzzy system is formally defined using `scikit-fuzzy`.
2. On initialization, `FuzzySurface` computes each system's output surface once across a discretized input grid (via a vectorized `ControlSystemSimulation` call, with a scalar fallback for older `scikit-fuzzy` versions).
3. During `actions()`, outputs are retrieved via 1D/2D/3D linear interpolation over the precomputed lookup tables, matching `scikit-fuzzy` at roughly $100\times$ the speed.
4. Built surfaces are cached (up to 64 gene vectors in `_SURFACE_CACHE`), and state extraction uses Kessler 2.4's `game_state.compact` fast path when available.

---

## Genetic Optimization

The controller exposes **22 normalized genes** in $[0, 1]$ (`GENE_SPEC`), decoded linearly to physical ranges by `decode(genes)`. The original `BEST_GENES` vector was evolved with `EasyGA` across four training stages (24 individuals $\times$ 25 generations per stage):

1. **Stage 1 (Bootstrapping):** Trained against `test_controller` and a frozen copy of `BASELINE_GENES`, improving fitness from $0.210$ to $0.338$.
2. **Stage 2 (Self-Play Fine-Tuning):** Fine-tuned against the Stage 1 champion; no further improvement was observed, so the champion was retained.
3. **Stage 3 (Practice League):** Trained against a league of independently built agents (holding out a Sonnet-built agent for validation).
4. **Stage 4 (Expanded League & Held-Out Exam):** Trained against an expanded league including the strongest opponent (*Opus Two*) across 10 map styles. The final `BEST_GENES` vector was chosen from the top 5 candidates based on a held-out evaluation exam featuring unseen agents (*Opus Three*, *Sonnet*), held-out map styles, and Thales' official example maps.

### Gene Specification (`GENE_SPEC`)

| Subsystem | Gene Name | Range | Description |
| :--- | :--- | :--- | :--- |
| **Threat FIS** | `thr_ttc_s` | $[0.2, 1.5]$ | Time-to-collision ($\text{s}$) that is fully "short" |
| | `thr_ttc_l` | $[0.3, 1.5]$ | Additional seconds past `thr_ttc_s` until "long" |
| | `thr_esc` | $[0.2, 1.5]$ | Best-escape time ($\text{s}$) below which the ship is "trapped" |
| **Turn FIS** | `turn_s` | $[0.3, 1.5]$ | Aim error (in turn frames) of the "small" peak |
| | `turn_m` | $[0.5, 4.0]$ | Additional width to the "large" shoulder |
| | `turn_out_s` | $[0.3, 1.2]$ | Turn output multiplier at the "small" peak |
| | `turn_esc` | $[0.3, 1.0]$ | Turn output when escaping (fraction of max turn rate) |
| **Thrust FIS** | `thrust_hi` | $[0.5, 1.0]$ | Thrust fraction under high danger |
| | `thrust_md` | $[0.0, 0.8]$ | Thrust fraction under medium danger |
| | `thrust_brake` | $[0.0, 0.6]$ | Braking thrust fraction when safe and moving |
| | `thrust_idle` | $[-0.3, 0.3]$ | Idle thrust fraction when safe and still |
| **Mine FIS** | `mine_lo` | $[0.5, 5.0]$ | Blast target count considered "low" |
| | `mine_hi` | $[0.5, 6.0]$ | Additional blast targets until "high" |
| **Fire FIS** | `fire_miss` | $[0.4, 1.3]$ | Miss distance / asteroid radius threshold for a "good" shot |
| | `fire_risk` | $[0.1, 0.9]$ | Respawn risk threshold above which fire is held |
| **Perception** | `w_threat` | $[0.0, 1.5]$ | Targeting priority ($\text{s}$) for asteroids on a collision course |
| | `plan_h` | $[1.0, 3.0]$ | Dodge-planner look-ahead horizon ($\text{s}$) |
| | `margin` | $[0.0, 40.0]$ | Extra collision clearance kept from asteroids ($\text{m}$) |
| | `opp_mine_w` | $[0.0, 5.0]$ | Asteroid-equivalent value of an opponent inside a mine blast |
| | `esc_temp` | $[0.05, 0.6]$ | Planner score gap ($\text{s}$) at which an escape reaches full confidence |
| | `w_flight` | $[0.0, 1.0]$ | Targeting weight of bullet flight time relative to turning time |
| | `keep_aim` | $[0.0, 0.6]$ | Planner bonus ($\text{s}$) for collision-free escapes that maintain aim |

---

## Kessler 2.4.0 Constants

Values not exposed directly in `game_state` are configured at the top of `ast_destroyer.py`:

* `BULLET_SPEED`: $800.0\text{ m/s}$
* `MINE_FUSE`: $3.0\text{ s}$
* `MINE_BLAST_RADIUS`: $150.0\text{ m}$
* `MINE_ESCAPE`: $2.0\text{ s}$ (lead time before detonation to begin escaping)
* `MINE_CLEARANCE`: $25.0\text{ m}$ (extra safety buffer outside blast radius)
* `PLAN_STEP`: $0.1\text{ s}$ (dodge-planner time discretization)

## Performance-tested V4-C controller

The default controller retains the original GA-derived fuzzy tree, with a periodic collision prediction correction and three perception genes refined through benchmark screening. See [Performance report](PERFORMANCE_REPORT.md) for results, trade-offs and verification; see [Benchmark documentation](benchmarks/README.md) for reproduction commands. The original GA training procedure remains available. V4-C is a proposed improvement for team review, not a claim of universal superiority.
