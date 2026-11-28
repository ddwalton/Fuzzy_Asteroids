# How our Kessler agent works

**Group #14:** Chi, Robert · Janzen, Sean William · Walton, Dion Daniel Gilbert

A one-file genetic fuzzy tree agent for Kessler 2.4.0: [team_controller.py](team_controller.py), class `TeamController`. **That one file is what we hand in.**

## Files

| File | What it is |
|---|---|
| `team_controller.py` | The agent, its tuned genes, and the GA that tuned them. **Hand this in.** |
| `scenario_test.py` | Opens a game window: our agent (ship 1) vs `test_controller` |
| `requirements.txt` | Packages to install |

## Running it

```bash
pip install -r requirements.txt

# watch a game (our agent is ship 1); change the `opponent =` line to try Dr. Dick's agent
python scenario_test.py

# retrain the genes with the genetic algorithm (~1 hour, uses all CPU cores but one)
pip install --no-deps EasyGA tabulate
python team_controller.py --train
```

To use it in any other script: `from team_controller import TeamController`, then `controllers=[TeamController(), ...]`. Playing only needs kesslergame, scikit-fuzzy and numpy.

## One frame (1/30 s)

```
 game state ──► PERCEPTION (plain geometry) ──────────────► DECISIONS (5 fuzzy systems)

  bullets in flight ─► "already doomed" asteroids
  every asteroid ────► turn needed + bullet time ─► target ─► aim error ─┐
  9-manoeuvre look-ahead ─► time to collision ─► threat FIS ─► danger ──┼─► turn FIS ─► turn_rate
                         └► best escape (thrust / turn)  ───────────────┤      │
                                                                         │      ▼ bullet path after the turn
                                                                         │   fire FIS ─► fire
                                                                         ├─► thrust FIS ─► thrust
  asteroids in a mine's blast + escape check ───────────────────────────┴─► mine FIS ─► drop_mine
```

**Perception never makes decisions.** It measures the situation (where to aim, what will hit us, where a bullet will go), the same way Dr. Dick's example computes the intercept angle with plain math before handing it to his fuzzy system. **The fuzzy systems make every decision** for all four outputs.

## The five fuzzy systems (29 rules)

All are Mamdani systems declared with scikit-fuzzy: triangular/trapezoidal membership functions, min for AND, max for OR, min implication, max aggregation, centroid defuzzification.

| System | Inputs (linguistic terms) | Output | Rules | Example rule |
|---|---|---|---|---|
| **Threat** | time to collision if we coast (short / medium / long), time to collision with our best escape (trapped / free) | danger (low / med / high) | 4 | IF ttc is medium AND escape is trapped THEN danger is high |
| **Turn** | aim error in frames of turning (NL / NS / Z / PS / PL), danger, escape turn (right / none / left) | turn_rate | 12 | IF danger is high AND escape is left THEN turn is PE (escape left) |
| **Thrust** | danger, escape thrust (back / none / fwd), speed (back / still / fwd) | thrust | 9 | IF danger is high AND escape is fwd THEN thrust is FH (full forward) |
| **Fire** | predicted miss distance ÷ asteroid radius (good / bad), respawn risk (low / high) | fire yes/no | 2 | IF miss is good AND risk is low THEN fire |
| **Mine** | asteroids the blast would catch (few / many), danger | drop yes/no | 2 | IF blast is many AND danger is not high THEN drop |

It's a **tree** because the threat system's output (danger) is an input to the turn, thrust and mine systems, and the turn system's output decides where the bullet goes, which feeds the fire system.

**Speed trick:** when the controller starts, each system's whole output surface is computed once with a single vectorised scikit-fuzzy call, then interpolated every frame. The outputs are the same as calling scikit-fuzzy each frame, about 100× faster, which made GA training feasible. (On an older scikit-fuzzy without array inputs it computes the grid point by point instead: same result, slower start-up.)

## The genetic algorithm (EasyGA)

- **Chromosome:** 22 genes in [0, 1], decoded to real values (`GENE_SPEC`). 15 shape the membership functions and output sets, and 7 tune perception (look-ahead length, safety margin, how much bullet flight time matters when choosing a target, how strongly to prefer dodges that keep aiming, and so on).
- **Fitness:** play a fixed set of seeded two-ship games and average our hit margin (our hits − their hits) ÷ total asteroids, minus a small penalty per death.
- **Operators:** tournament selection, blend crossover, small Gaussian mutation (instead of EasyGA's default "replace with a random value"), elitism. Each generation's games run in parallel across CPU cores.
- **Stages:**
  1. Against `test_controller` plus a frozen copy of the hand-tuned agent (24 agents × 25 generations, ~50 min). Fitness went from 0.210 to 0.338.
  2. Fine-tuning against that champion: nothing better was found, so the champion was kept.
  3. Against a **practice league** of agents built independently by other AI models given only the assignment (see below), with one held out as an exam (24 × 25, ~1 hour).
  4. Against a bigger league including the strongest agent (Opus Two) on 10 map styles (24 × 25, ~35 min on a 20-core PC).
- **No overfitting:** candidates are only accepted after an exam on opponents, map styles and Thales' official example maps that the GA never trained on. In stage 4 the run's top training candidate did worse on that exam and was rejected for the second-best, which improved on every held-out test.

## The practice league

Since many teams will build their agents with AI, we had Claude Haiku, Sonnet and three separately prompted Opus models each build one from the assignment and starter files alone, without seeing our code. We also hand-built an aggressive mine-hunter. They exposed two weaknesses, both fixed with general mechanisms rather than opponent-specific tricks:

- **Short races:** we turned toward nearby targets instead of firing at slightly farther ones that needed less turning. Turning blocks the gun but a bullet in flight doesn't, so target choice now weights turning time over flight time (gene `w_flight`).
- **Dodging:** after dropping a mine, the ship turned away from its target to flee, losing about a second of shooting. Now, when a safe escape exists that keeps aiming, it takes that one (gene `keep_aim`).

Two other ideas were tested and **dropped because they made things worse:** aiming at the pieces of asteroids before they split, and aggressive chasing/mining of the other ship.

**Map styles:** 12 in total. 7 are our own designs; 5 are modelled on Thales' official example scenarios and other XFC teams' published test maps. Two styles (`walls2`, `storm`) are never used in training, and we also replayed Thales' official example layouts under the class rules.

## Results (48 games per opponent, all 12 map styles, maps never used in training)

| Opponent | Games won | Hits per game (us vs them) | 5-game matches won |
|---|---|---|---|
| test_controller | 48/48 | 260 vs 23 | 9/9 |
| Dr. Dick's agent | 45/48 | 258 vs 40 | 9/9 |
| Haiku-built agent | 47/48 | 247 vs 64 | 9/9 |
| Sonnet-built agent (held out of training) | 43/48 | 207 vs 117 | 9/9 |
| Opus-built agent | 36/48 | 179 vs 145 | 8/9 |
| Opus Three (held out of training) | 36/48 | 193 vs 127 | 9/9 |
| **Opus Two (strongest rival)** | 24/48 | **185 vs 167** | **6/9** |

Runs at about 0.4 ms per frame. It has been checked on default and "competition safe" game settings, 15 and 60 fps, 0 / 3 / unlimited mines, limited bullets, maps from 400×400 to 2200×1600, and three ships.

## Likely questions

- **"Is it really fuzzy?"** Yes. All four outputs come from the scikit-fuzzy rule bases above. The precomputed surfaces are just a faster way to evaluate the same systems.
- **"What does the GA tune?"** Membership-function breakpoints, output-set positions, and a few perception weights. The rules themselves are hand-written so they stay readable.
- **"Why plain math for perception?"** Geometry questions (where will this asteroid be, will this bullet hit) have exact answers. Fuzzy logic is used where judgement is needed: how dangerous is this, how hard to turn, is this shot worth taking.
- **Known limits:** against the strongest agent (Opus Two) it wins about half the single games and two-thirds of 5-game matches; Thales' full competition scenario list isn't public, so it was tested on 12 map styles plus Thales' published examples.
