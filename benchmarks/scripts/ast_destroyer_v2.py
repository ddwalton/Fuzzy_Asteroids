# ECE 449 Intelligent Systems Engineering, Fall 2026 - Group Project
# Group #14: Chi, Robert; Janzen, Sean William; Walton, Dion Daniel Gilbert
#
# Genetic fuzzy tree controller for the Kessler game (version 2.4.0).
#
# Using it:   from team_controller import AstDestroyer   ->   controllers=[AstDestroyer(), ...]
#             Needs only kesslergame, scikit-fuzzy and numpy.
# Retraining: python team_controller.py --train   (genetic algorithm, needs EasyGA; see the bottom)
#
# How the controller is organised
# -------------------------------
# Every frame (1/30 s) the game calls actions(ship_state, game_state).  The work is split in two:
#
#   1. Perception: plain geometry that measures the situation, no decisions
#        * which asteroids a bullet already in flight will hit (so we don't waste shots on them)
#        * for every asteroid, including its wrap-around copies: how far we must turn and how
#          long until a bullet would hit it, allowing for the turn-rate limit and gun reload
#        * a short look-ahead "dodge planner": 9 manoeuvres (thrust forward / none / back x
#          turn left / keep aiming / right), and how long each one has before a collision
#          with an asteroid, the other ship or a mine blast
#        * where the next bullet would actually go after this frame's turn
#        * how many asteroids (and opponents) a mine dropped here would catch, and whether we
#          could get clear of it
#
#   2. Decisions, made by five small Mamdani fuzzy systems (scikit-fuzzy) arranged as a tree:
#
#        threat FIS -> danger --+--> turn FIS   -> turn_rate --> (bullet path) --> fire FIS -> fire
#                               +--> thrust FIS -> thrust
#                               +--> mine FIS   -> drop_mine
#
#      The turn FIS blends "aim at the target" with "turn to escape" depending on danger.
#      The fire FIS judges the shot the ship will actually take after this frame's turn.
#
# The membership-function breakpoints and a few perception weights are the 21 genes that the
# genetic algorithm at the bottom of this file tunes (EasyGA).  BEST_GENES holds the result.
#
# Speed: each fuzzy system is declared with scikit-fuzzy exactly as written below.  When the
# controller is created, each system's output surface is computed once on a grid (one
# vectorised scikit-fuzzy call), and actions() interpolates that surface.  The outputs match
# calling scikit-fuzzy every frame, at ~100x the speed, which is what makes GA training practical.

import math

import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
from kesslergame import KesslerController


# ------------------------------------------------------------------------------------------
# Genes: (name, low, high).  The GA works on values in [0, 1]; decode() maps them to [low, high]
# ------------------------------------------------------------------------------------------
GENE_SPEC = [
    # threat FIS
    ("thr_ttc_s", 0.2, 1.5),     # time-to-collision (s) that is fully "short"
    ("thr_ttc_l", 0.3, 1.5),     # extra seconds until "long"
    ("thr_esc", 0.2, 1.5),       # best-escape time (s) below which we are "trapped"
    # turn FIS (aim error measured in frames of turning needed)
    ("turn_s", 0.3, 1.5),        # aim error of the "small" peak
    ("turn_m", 0.5, 4.0),        # extra width to the "large" shoulder
    ("turn_out_s", 0.3, 1.2),    # turn output at the "small" peak, x (error / frame turn)
    ("turn_esc", 0.3, 1.0),      # turn output when escaping (fraction of max turn rate)
    # thrust FIS (fractions of max thrust)
    ("thrust_hi", 0.5, 1.0),     # danger high
    ("thrust_md", 0.0, 0.8),     # danger medium
    ("thrust_brake", 0.0, 0.6),  # braking when safe and moving
    ("thrust_idle", -0.3, 0.3),  # thrust when safe and still
    # mine FIS
    ("mine_lo", 0.5, 5.0),       # asteroids in blast that is still "low"
    ("mine_hi", 0.5, 6.0),       # extra asteroids until "high"
    # fire FIS
    ("fire_miss", 0.4, 1.3),     # miss distance / asteroid radius up to which a shot is "good"
    ("fire_risk", 0.1, 0.9),     # respawn risk above which we hold fire
    # perception weights
    ("w_threat", 0.0, 1.5),      # targeting priority (s) for asteroids about to hit us
    ("plan_h", 1.0, 3.0),        # dodge-planner horizon (s)
    ("margin", 0.0, 40.0),       # extra clearance kept from asteroids (m)
    ("opp_mine_w", 0.0, 5.0),    # an opponent in a mine's blast counts like this many asteroids
    ("esc_temp", 0.05, 0.6),     # planner score gap (s) at which an escape is fully preferred
    ("w_flight", 0.0, 1.0),      # targeting: weight of bullet flight time vs turning time
    ("keep_aim", 0.0, 0.6),      # planner: preference for a safe escape that keeps aiming (s)
]
GENE_NAMES = [g[0] for g in GENE_SPEC]

# Hand-tuned starting point (values in [0, 1]); replaced by the GA's best.
BASELINE_GENES = [0.5, 0.5, 0.4, 0.55, 0.3, 0.75, 0.85, 1.0, 0.6, 0.4, 0.5,
                  0.4, 0.4, 0.55, 0.4, 0.4, 0.5, 0.3, 0.3, 0.3, 1.0, 0.0]
# Tuned by the GA below, in four stages:
#   1. vs test_controller and a frozen baseline copy (24 x 25 generations): fitness 0.210 -> 0.338
#   2. fine-tuning against that champion: no improvement, champion kept
#   3. vs a practice league of independently built agents (24 x 25), Sonnet-built agent held out
#   4. vs a bigger league incl. the strongest agent (Opus Two) on 10 map styles (24 x 25); chosen
#      from the top 5 by an exam on held-out agents (Opus Three, Sonnet), held-out map styles and
#      Thales' official example maps
BEST_GENES = [0.8249, 0.703, 0.0462, 0.4672, 0.2674, 1.0, 0.9949, 0.9613, 0.1826, 0.4198,
              0.9015, 0.9641, 0.8174, 0.8262, 0.3128, 0.1379, 0.0, 0.0748, 0.4232, 0.6891,
              0.0, 0.6052]


def decode(genes):
    """Map genes in [0, 1] to named parameter values."""
    p = {}
    for (name, lo, hi), g in zip(GENE_SPEC, genes):
        g = min(max(float(g), 0.0), 1.0)
        p[name] = lo + g * (hi - lo)
    return p


# ------------------------------------------------------------------------------------------
# Fuzzy systems (declared with scikit-fuzzy)
# ------------------------------------------------------------------------------------------
def _narrow(universe, peak, half_width):
    """A narrow triangle centred on `peak`, used for output sets."""
    return fuzz.trimf(universe, [peak - half_width, peak, peak + half_width])


def _danger_input():
    d = ctrl.Antecedent(np.linspace(0.0, 1.0, 101), "danger")
    d["low"] = fuzz.trimf(d.universe, [0.0, 0.0, 0.5])
    d["med"] = fuzz.trimf(d.universe, [0.0, 0.5, 1.0])
    d["high"] = fuzz.trimf(d.universe, [0.5, 1.0, 1.0])
    return d


def build_threat_fis(p):
    """danger = f(time to collision if we coast, time to collision with our best escape)."""
    ttc = ctrl.Antecedent(np.linspace(0.0, 3.0, 301), "ttc")
    esc = ctrl.Antecedent(np.linspace(0.0, 3.0, 301), "escape")
    danger = ctrl.Consequent(np.linspace(-0.1, 1.1, 241), "danger")
    s = p["thr_ttc_s"]
    l = min(s + p["thr_ttc_l"], 2.95)
    ttc["short"] = fuzz.trapmf(ttc.universe, [0.0, 0.0, s * 0.5, s])
    ttc["medium"] = fuzz.trimf(ttc.universe, [s * 0.5, s, l])
    ttc["long"] = fuzz.trapmf(ttc.universe, [s, l, 3.0, 3.0])
    e = p["thr_esc"]
    esc["trapped"] = fuzz.trapmf(esc.universe, [0.0, 0.0, e * 0.5, e])
    esc["free"] = fuzz.trapmf(esc.universe, [e * 0.5, e, 3.0, 3.0])
    danger["low"] = _narrow(danger.universe, 0.0, 0.08)
    danger["med"] = _narrow(danger.universe, 0.5, 0.08)
    danger["high"] = _narrow(danger.universe, 1.0, 0.08)
    rules = [
        ctrl.Rule(ttc["short"], danger["high"]),
        ctrl.Rule(ttc["medium"] & esc["trapped"], danger["high"]),
        ctrl.Rule(ttc["medium"] & esc["free"], danger["med"]),
        ctrl.Rule(ttc["long"], danger["low"]),
    ]
    return ctrl.ControlSystem(rules), [("ttc", 0.0, 3.0, 31), ("escape", 0.0, 3.0, 31)], "danger"


def build_turn_fis(p):
    """turn_rate = f(aim error, danger, escape turn preference).

    aim error is in "frames of turning": 1.0 means exactly one frame at the maximum turn rate.
    Output is in multiples of the maximum turn rate (clipped to +-1 afterwards).
    """
    aim = ctrl.Antecedent(np.linspace(-6.0, 6.0, 481), "aim")
    danger = _danger_input()
    esc = ctrl.Antecedent(np.linspace(-1.0, 1.0, 201), "esc_turn")
    turn = ctrl.Consequent(np.linspace(-1.3, 1.3, 521), "turn")
    s = p["turn_s"]
    m = min(s + p["turn_m"], 5.9)
    aim["NL"] = fuzz.trapmf(aim.universe, [-6.0, -6.0, -m, -s])
    aim["NS"] = fuzz.trimf(aim.universe, [-m, -s, 0.0])
    aim["Z"] = fuzz.trimf(aim.universe, [-s, 0.0, s])
    aim["PS"] = fuzz.trimf(aim.universe, [0.0, s, m])
    aim["PL"] = fuzz.trapmf(aim.universe, [s, m, 6.0, 6.0])
    esc["right"] = fuzz.trimf(esc.universe, [-1.0, -1.0, 0.0])
    esc["none"] = fuzz.trimf(esc.universe, [-1.0, 0.0, 1.0])
    esc["left"] = fuzz.trimf(esc.universe, [0.0, 1.0, 1.0])
    hw = 0.05
    o_s = min(p["turn_out_s"] * s, 1.0)
    turn["NL"] = _narrow(turn.universe, -1.15, hw)
    turn["NS"] = _narrow(turn.universe, -o_s, hw)
    turn["Z"] = _narrow(turn.universe, 0.0, hw)
    turn["PS"] = _narrow(turn.universe, o_s, hw)
    turn["PL"] = _narrow(turn.universe, 1.15, hw)
    turn["NE"] = _narrow(turn.universe, -p["turn_esc"], hw)
    turn["PE"] = _narrow(turn.universe, p["turn_esc"], hw)
    calm = danger["low"] | danger["med"]
    rules = []
    for name in ("NL", "NS", "Z", "PS", "PL"):
        rules.append(ctrl.Rule(aim[name] & calm, turn[name]))                         # aim at target
        rules.append(ctrl.Rule(aim[name] & danger["high"] & esc["none"], turn[name]))  # keep aiming
    rules.append(ctrl.Rule(danger["high"] & esc["left"], turn["PE"]))                  # turn to escape
    rules.append(ctrl.Rule(danger["high"] & esc["right"], turn["NE"]))
    return (ctrl.ControlSystem(rules),
            [("aim", -6.0, 6.0, 97), ("danger", 0.0, 1.0, 11), ("esc_turn", -1.0, 1.0, 11)], "turn")


def build_thrust_fis(p):
    """thrust = f(danger, escape thrust preference, current speed).  Output: fraction of max thrust."""
    danger = _danger_input()
    esc = ctrl.Antecedent(np.linspace(-1.0, 1.0, 201), "esc_thrust")
    speed = ctrl.Antecedent(np.linspace(-1.0, 1.0, 201), "speed")
    thrust = ctrl.Consequent(np.linspace(-1.2, 1.2, 481), "thrust")
    esc["back"] = fuzz.trimf(esc.universe, [-1.0, -1.0, 0.0])
    esc["none"] = fuzz.trimf(esc.universe, [-1.0, 0.0, 1.0])
    esc["fwd"] = fuzz.trimf(esc.universe, [0.0, 1.0, 1.0])
    speed["back"] = fuzz.trimf(speed.universe, [-1.0, -1.0, 0.0])
    speed["still"] = fuzz.trimf(speed.universe, [-0.3, 0.0, 0.3])
    speed["fwd"] = fuzz.trimf(speed.universe, [0.0, 1.0, 1.0])
    hw = 0.05
    for name, peak in (("BH", -p["thrust_hi"]), ("BM", -p["thrust_md"]), ("Z", 0.0),
                       ("FM", p["thrust_md"]), ("FH", p["thrust_hi"]),
                       ("BRAKE_F", -p["thrust_brake"]), ("BRAKE_B", p["thrust_brake"]),
                       ("IDLE", p["thrust_idle"])):
        thrust[name] = _narrow(thrust.universe, peak, hw)
    rules = [
        ctrl.Rule(danger["high"] & esc["fwd"], thrust["FH"]),
        ctrl.Rule(danger["high"] & esc["back"], thrust["BH"]),
        ctrl.Rule(danger["high"] & esc["none"], thrust["Z"]),
        ctrl.Rule(danger["med"] & esc["fwd"], thrust["FM"]),
        ctrl.Rule(danger["med"] & esc["back"], thrust["BM"]),
        ctrl.Rule(danger["med"] & esc["none"], thrust["Z"]),
        ctrl.Rule(danger["low"] & speed["fwd"], thrust["BRAKE_F"]),
        ctrl.Rule(danger["low"] & speed["back"], thrust["BRAKE_B"]),
        ctrl.Rule(danger["low"] & speed["still"], thrust["IDLE"]),
    ]
    return (ctrl.ControlSystem(rules),
            [("danger", 0.0, 1.0, 11), ("esc_thrust", -1.0, 1.0, 11), ("speed", -1.0, 1.0, 11)], "thrust")


def build_mine_fis(p):
    """drop a mine? = f(how many asteroids the blast would catch, danger).  Output > 0 means drop."""
    blast = ctrl.Antecedent(np.linspace(0.0, 12.0, 241), "blast")
    danger = _danger_input()
    mine = ctrl.Consequent(np.linspace(-1.2, 1.2, 241), "mine")
    lo = p["mine_lo"]
    hi = min(lo + p["mine_hi"], 11.9)
    blast["few"] = fuzz.trapmf(blast.universe, [0.0, 0.0, lo, hi])
    blast["many"] = fuzz.trapmf(blast.universe, [lo, hi, 12.0, 12.0])
    mine["no"] = _narrow(mine.universe, -1.0, 0.1)
    mine["yes"] = _narrow(mine.universe, 1.0, 0.1)
    rules = [
        ctrl.Rule(blast["many"] & (danger["low"] | danger["med"]), mine["yes"]),
        ctrl.Rule(blast["few"] | danger["high"], mine["no"]),
    ]
    return ctrl.ControlSystem(rules), [("blast", 0.0, 12.0, 49), ("danger", 0.0, 1.0, 11)], "mine"


def build_fire_fis(p):
    """fire? = f(predicted miss distance / asteroid radius, respawn risk).  Output > 0 means fire."""
    miss = ctrl.Antecedent(np.linspace(0.0, 2.0, 201), "miss")
    risk = ctrl.Antecedent(np.linspace(0.0, 1.0, 101), "risk")
    fire = ctrl.Consequent(np.linspace(-1.2, 1.2, 241), "fire")
    f = p["fire_miss"]
    miss["good"] = fuzz.trapmf(miss.universe, [0.0, 0.0, f - 0.15, f + 0.15])
    miss["bad"] = fuzz.trapmf(miss.universe, [f - 0.15, f + 0.15, 2.0, 2.0])
    r = p["fire_risk"]
    risk["low"] = fuzz.trapmf(risk.universe, [0.0, 0.0, max(r - 0.1, 0.0), min(r + 0.1, 1.0)])
    risk["high"] = fuzz.trapmf(risk.universe, [max(r - 0.1, 0.0), min(r + 0.1, 1.0), 1.0, 1.0])
    fire["no"] = _narrow(fire.universe, -1.0, 0.1)
    fire["yes"] = _narrow(fire.universe, 1.0, 0.1)
    rules = [
        ctrl.Rule(miss["good"] & risk["low"], fire["yes"]),
        ctrl.Rule(miss["bad"] | risk["high"], fire["no"]),
    ]
    return ctrl.ControlSystem(rules), [("miss", 0.0, 2.0, 41), ("risk", 0.0, 1.0, 11)], "fire"


class FuzzySurface:
    """Output surface of one scikit-fuzzy system, sampled on a grid and linearly interpolated."""

    def __init__(self, system, inputs, output):
        self.lo = [lo for _, lo, _, _ in inputs]
        self.hi = [hi for _, _, hi, _ in inputs]
        self.n = [n for _, _, _, n in inputs]
        self.step = [(hi - lo) / (n - 1) for _, lo, hi, n in inputs]
        grids = [np.linspace(lo, hi, n) for _, lo, hi, n in inputs]
        mesh = np.meshgrid(*grids, indexing="ij")
        names = [name for name, _, _, _ in inputs]
        try:
            # one vectorised scikit-fuzzy call for the whole grid
            sim = ctrl.ControlSystemSimulation(system)
            for name, m in zip(names, mesh):
                sim.input[name] = m.ravel()
            sim.compute()
            out = np.asarray(sim.output[output], dtype=float).reshape(mesh[0].shape)
        except Exception:
            # older scikit-fuzzy without array inputs: same result, one point at a time
            sim = ctrl.ControlSystemSimulation(system, cache=False)
            flat = [m.ravel() for m in mesh]
            vals = []
            for i in range(flat[0].size):
                for name, f in zip(names, flat):
                    sim.input[name] = float(f[i])
                try:
                    sim.compute()
                    vals.append(float(sim.output[output]))
                except Exception:
                    vals.append(0.0)
            out = np.array(vals).reshape(mesh[0].shape)
        self.table = np.nan_to_num(out).tolist()
        self.dims = len(inputs)

    def _locate(self, d, x):
        f = (x - self.lo[d]) / self.step[d]
        last = self.n[d] - 1
        if f <= 0.0:
            return 0, 0.0
        if f >= last:
            return last - 1, 1.0
        i = int(f)
        return i, f - i

    def __call__(self, *x):
        T = self.table
        if self.dims == 1:
            i, t = self._locate(0, x[0])
            return T[i] * (1 - t) + T[i + 1] * t
        i, a = self._locate(0, x[0])
        j, b = self._locate(1, x[1])
        if self.dims == 2:
            return ((T[i][j] * (1 - b) + T[i][j + 1] * b) * (1 - a)
                    + (T[i + 1][j] * (1 - b) + T[i + 1][j + 1] * b) * a)
        k, c = self._locate(2, x[2])

        def plane(P):
            return ((P[j][k] * (1 - c) + P[j][k + 1] * c) * (1 - b)
                    + (P[j + 1][k] * (1 - c) + P[j + 1][k + 1] * c) * b)
        return plane(T[i]) * (1 - a) + plane(T[i + 1]) * a


_SURFACE_CACHE = {}


def build_surfaces(genes):
    """Build (or fetch from cache) the five fuzzy surfaces for a gene vector."""
    key = tuple(round(float(g), 6) for g in genes)
    if key not in _SURFACE_CACHE:
        p = decode(genes)
        _SURFACE_CACHE[key] = {
            "threat": FuzzySurface(*build_threat_fis(p)),
            "turn": FuzzySurface(*build_turn_fis(p)),
            "thrust": FuzzySurface(*build_thrust_fis(p)),
            "mine": FuzzySurface(*build_mine_fis(p)),
            "fire": FuzzySurface(*build_fire_fis(p)),
        }
        if len(_SURFACE_CACHE) > 64:   # keep memory bounded during GA runs
            _SURFACE_CACHE.pop(next(iter(_SURFACE_CACHE)))
    return _SURFACE_CACHE[key]


# ------------------------------------------------------------------------------------------
# Game constants (Kessler 2.4.0 defaults that are not part of the game state)
# ------------------------------------------------------------------------------------------
BULLET_SPEED = 800.0
MINE_FUSE = 3.0
MINE_BLAST_RADIUS = 150.0
MINE_ESCAPE = 2.0                        # treat a mine as hitting us this many seconds before it goes off
MINE_CLEARANCE = 25.0                    # extra distance (m) we keep from a mine's blast edge
PLAN_STEP = 0.1                          # dodge-planner time step (s)
WRAP_OFFSETS = np.array([[i, j] for i in (-1, 0, 1) for j in (-1, 0, 1)], dtype=float)
# the 9 planner manoeuvres: (thrust sign, turn sign)
MANOEUVRES = np.array([(t, r) for t in (1.0, 0.0, -1.0) for r in (1.0, 0.0, -1.0)])
COAST = 4                                # index of (0, 0) in MANOEUVRES


def _wrap_angle(a):
    """Wrap radians to (-pi, pi]."""
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def _images(A, V, R, W, H, pad=250.0):
    """Wrap-around copies of every asteroid, keeping only copies near the map (others can't matter:
    bullets are removed when they leave the map).  Returns positions, velocities, radii, indices."""
    N = len(A)
    Ai = (A[None, :, :] + WRAP_OFFSETS[:, None, :] * np.array([W, H])).reshape(-1, 2)
    idx = np.tile(np.arange(N), 9)
    m = (Ai[:, 0] > -pad) & (Ai[:, 0] < W + pad) & (Ai[:, 1] > -pad) & (Ai[:, 1] < H + pad)
    idx = idx[m]
    return Ai[m], V[idx], R[idx], idx


def _periodic_segment_distance(start, delta, size):
    """Minimum distance to any periodic image along a straight segment.

    Check the nearest image at the start, then additional images only for
    segments crossing a nearest-image cell boundary. Handles multiple wraps.
    """
    half = size / 2.0
    r = (start + half) % size - half
    end = r + delta
    dd = np.sum(delta * delta, axis=-1)
    def distance2(a, b, denom):
        u = np.clip(-np.sum(a * b, axis=-1) / np.where(denom > 0, denom, 1.0), 0, 1)
        c = a + b * u[..., None]
        return np.sum(c * c, axis=-1)
    best = distance2(r, delta, dd)
    cells = np.floor((end + half) / size).astype(int)
    crossing = np.any(cells != 0, axis=-1)
    if crossing.any():
        a, b, den, k = r[crossing], delta[crossing], dd[crossing], cells[crossing]
        values = best[crossing]
        low = np.minimum(k, 0)
        high = np.maximum(k, 0)
        for i in range(int(low[:, 0].min()), int(high[:, 0].max()) + 1):
            for j in range(int(low[:, 1].min()), int(high[:, 1].max()) + 1):
                if i == 0 and j == 0:
                    continue
                mask = (low[:, 0] <= i) & (high[:, 0] >= i) & (low[:, 1] <= j) & (high[:, 1] >= j)
                if mask.any():
                    shifted = a[mask] - np.array([i, j]) * size
                    values[mask] = np.minimum(values[mask], distance2(shifted, b[mask], den[mask]))
        best[crossing] = values
    return np.sqrt(best)


class AstDestroyer(KesslerController):
    """Genetic fuzzy tree controller."""

    def __init__(self, genes=None):
        self.genes = list(BEST_GENES if genes is None else genes)
        self.p = decode(self.genes)
        self.fis = build_surfaces(self.genes)
        self.eval_frames = 0

    @property
    def name(self) -> str:
        return "Ast Destroyer"

    # ---------------------------------------------------------------- reading the state
    @staticmethod
    def _arrays(game_state):
        """Return raw lists for asteroids, bullets, mines and ships (fast path for Kessler 2.4)."""
        try:
            c = game_state.compact
            return c["asteroids"], c["bullets"], c["mines"], c["ships"]
        except AttributeError:
            ast = [[*a["position"], *a["velocity"], a["size"], a["mass"], a["radius"]]
                   for a in game_state["asteroids"]]
            bul = [[*b["position"], *b["velocity"]] for b in game_state["bullets"]]
            mines = [[*m["position"], m["mass"], m["fuse_time"], m["remaining_time"]]
                     for m in game_state["mines"]]
            ships = [[*s["position"], *s["velocity"], s["speed"], s["heading"], s["mass"], s["radius"],
                      s["id"], s["team"], s["is_respawning"], s["lives_remaining"], s["deaths"]]
                     for s in game_state["ships"]]
            return ast, bul, mines, ships

    # ---------------------------------------------------------------- main loop
    def actions(self, ship_state, game_state):
        self.eval_frames += 1
        ast_raw, bul_raw, mine_raw, ship_raw = self._arrays(game_state)
        if not ast_raw:
            return 0.0, 0.0, False, False

        W, H = float(game_state["map_size"][0]), float(game_state["map_size"][1])
        size = np.array([W, H])
        half = size / 2.0
        dt = float(game_state["delta_time"])

        sx, sy = ship_state["position"]
        s = np.array([sx, sy], dtype=float)
        vs = np.array(ship_state["velocity"], dtype=float)
        heading = float(ship_state["heading"])
        speed = float(ship_state["speed"])
        ship_r = float(ship_state["radius"])
        my_id = ship_state["id"]
        max_turn = float(ship_state["turn_rate_range"][1])
        max_thrust = float(ship_state["thrust_range"][1])
        max_speed = float(ship_state["max_speed"])
        drag = float(ship_state["drag"])
        respawn_left = float(ship_state["respawn_time_left"])

        ast = np.asarray(ast_raw, dtype=float)
        A, V, R = ast[:, 0:2], ast[:, 2:4], ast[:, 6]
        N = len(A)
        opps = [o for o in ship_raw if o[8] != my_id]

        # ---- perception: bullets already on their way to an asteroid ----------------------
        doom = self._doom_times(bul_raw, A, V, R, N, W, H)

        # ---- perception: targets (turn needed and time to hit, timed for the gun's reload) --
        cooldown = float(ship_state["fire_cooldown"])                    # time until the gun reloads
        ready = 1 + (math.ceil(cooldown / dt - 1e-9) if cooldown > 1e-9 else 0)
        cand = self._aim_candidates(s, vs, heading, A, V, doom, dt, max_turn, ship_r, W, H, ready)
        aim_nominal = min(max(self._pick_target(cand), -1.0), 1.0)

        # ---- perception: dodge planner (its "coast" option keeps turning to aim) ----------
        plan = self._plan(s, heading, speed, A, V, R, mine_raw, opps, respawn_left,
                          size, half, ship_r, max_thrust, max_turn, max_speed, drag, aim_nominal)

        # ---- decision 1: threat FIS -> danger ---------------------------------------------
        danger = min(max(self.fis["threat"](plan["ttc_coast"], plan["ttc_best"]), 0.0), 1.0)
        # firing or dropping a mine ends respawn invulnerability, so judge those by the
        # danger we would face without it
        if respawn_left > 0.0:
            danger_raw = min(max(self.fis["threat"](plan["ttc_coast_raw"], plan["ttc_best_raw"]), 0.0), 1.0)
        else:
            danger_raw = danger

        # ---- perception: final target choice (asteroids about to hit us get priority) ------
        aim_frames = self._pick_target(cand, plan["ttc_ast"])

        # ---- decision 2: turn FIS ---------------------------------------------------------
        turn_rate = self.fis["turn"](aim_frames, danger, plan["esc_turn"]) * max_turn
        turn_rate = min(max(turn_rate, -max_turn), max_turn)

        # ---- decision 3: thrust FIS -------------------------------------------------------
        thrust = self.fis["thrust"](danger, plan["esc_thrust"], speed / max_speed) * max_thrust
        thrust = min(max(thrust, -max_thrust), max_thrust)

        # ---- decision 4: fire FIS (judges where the bullet will really go) ----------------
        fire = False
        if ship_state["can_fire"]:
            miss = self._shot_quality(s, vs, heading + turn_rate * dt, A, V, R, doom, dt, ship_r, W, H)
            # firing ends invulnerability: risky if it would leave us in danger (unless it ends anyway)
            risk = danger_raw * min(respawn_left / 0.5, 1.0)
            fire = self.fis["fire"](miss, risk) > 0.0

        # ---- decision 5: mine FIS ---------------------------------------------------------
        drop_mine = False
        if ship_state["can_deploy_mine"]:
            blast = self._blast_value(s, vs, A, V, R, mine_raw, opps, dt, size, plan, ship_r)
            drop_mine = self.fis["mine"](blast, danger_raw) > 0.0

        return float(thrust), float(turn_rate), bool(fire), bool(drop_mine)

    # ---------------------------------------------------------------- perception helpers
    def _plan(self, s, heading, speed, A, V, R, mine_raw, opps, respawn_left,
              size, half, ship_r, max_thrust, max_turn, max_speed, drag, aim_turn):
        """Simulate 9 manoeuvres for plan_h seconds; return collision times and preferences.

        Manoeuvres: thrust {forward, none, back} x turn {left, keep aiming, right}.
        """
        p = self.p
        # while invulnerable, look past the end of the invulnerable window so we use it to escape
        horizon = max(p["plan_h"], respawn_left + 1.0)
        steps = max(int(round(horizon / PLAN_STEP)), 1)
        ts = np.arange(1, steps + 1) * PLAN_STEP                       # (S,)

        # ship speed profile for each thrust choice (forward / none / back): same physics as the game
        profiles = {}
        for t_sign in (1.0, 0.0, -1.0):
            thrust_t = t_sign * max_thrust
            v, prof = speed, []
            for _ in range(steps):
                direction = (1.0 if v > 0 else -1.0) if abs(v) > 1e-9 else (t_sign if t_sign else 0.0)
                v_new = min(max(v + (thrust_t - drag * direction) * PLAN_STEP, -max_speed), max_speed)
                if t_sign == 0.0 and v_new * v < 0.0:                    # drag alone can't reverse us
                    v_new = 0.0
                prof.append(v_new)
                v = v_new
            profiles[t_sign] = prof
        v_end = np.array([profiles[t] for t in MANOEUVRES[:, 0]])        # (9, S) speed after each step
        v_start = np.concatenate([np.full((9, 1), speed), v_end[:, :-1]], axis=1)
        turn_frac = np.where(MANOEUVRES[:, 1] == 0.0, aim_turn, MANOEUVRES[:, 1])
        omg = np.radians(turn_frac * max_turn)                           # (9,)
        th0 = math.radians(heading)
        th_mid = th0 + omg[:, None] * (ts - 0.5 * PLAN_STEP)[None, :]    # (9, S)
        v_mid = 0.5 * (v_start + v_end)
        disp = np.stack([np.cumsum(np.cos(th_mid) * v_mid, axis=1),
                         np.cumsum(np.sin(th_mid) * v_mid, axis=1)], axis=2) * PLAN_STEP   # (9, S, 2)
        traj = s + disp
        th = th0 + omg * horizon
        v = v_end[:, -1]

        # asteroid collisions, checked continuously between planner steps (closest approach in
        # each step, so fast small asteroids can't slip between samples).  Positions are taken
        # relative to the ship on the wrapped map once; asteroids that cannot reach us are skipped.
        rel_now = (A - s + half) % size - half                           # (N, 2)
        reach_all = R + ship_r + p["margin"]
        a_speed = np.sqrt((V ** 2).sum(axis=1))
        could_reach = np.sqrt((rel_now ** 2).sum(axis=1)) - reach_all < (a_speed + max_speed) * horizon + 10.0
        keep = np.nonzero(could_reach)[0]
        if len(keep) == 0:                                               # always check at least the nearest
            keep = np.array([int(np.argmin((rel_now ** 2).sum(axis=1)))])
        ts0 = np.concatenate([[0.0], ts])                                # (S+1,)
        rel_a = rel_now[keep][None, :, :] + V[keep][None, :, :] * ts0[:, None, None]   # (S+1, K, 2)
        disp0 = np.concatenate([np.zeros((9, 1, 2)), disp], axis=1)      # (9, S+1, 2)
        rel = rel_a[None, :, :, :] - disp0[:, :, None, :]
        d = rel[:, 1:] - rel[:, :-1]
        dist = _periodic_segment_distance(rel[:, :-1], d, size)
        clear = dist - reach_all[keep][None, None, :]
        coll = clear < 0.0
        active = ts >= respawn_left                                      # outside the invulnerable window
        big = horizon + PLAN_STEP

        def first_time(c):                                               # c: (9, S) bool
            return np.where(c.any(axis=1), ts[np.argmax(c, axis=1)], big)

        any_coll = coll.any(axis=2)
        first = first_time(any_coll & active[None, :])                   # respecting invulnerability
        first_raw = first_time(any_coll)                                 # as if we lost it (fire/mine end it)
        coast = coll[COAST] & active[:, None]                            # (S, K)
        ttc_ast = np.full(len(A), big)
        ttc_ast[keep] = np.where(coast.any(axis=0), ts[np.argmax(coast, axis=0)], big)

        # opponent ships (simple straight-line prediction)
        for o in opps:
            orel = (np.array([o[0], o[1]])[None, :] + np.array([o[2], o[3]])[None, :] * ts[:, None])
            orel = orel[None, :, :] - traj
            orel = (orel + half) % size - half
            ohit = np.sqrt((orel ** 2).sum(axis=2)) < (o[7] + ship_r + 10.0)
            first = np.minimum(first, first_time(ohit & active[None, :]))
            first_raw = np.minimum(first_raw, first_time(ohit))

        # mines: where will we be when each one goes off?  (beyond the horizon, extrapolate)
        end_vel = np.stack([np.cos(th) * v, np.sin(th) * v], axis=1)    # (9, 2)
        mine_short = np.zeros(9)
        for m in mine_raw:
            t_m = m[4]
            ship_at = self._position_at(traj, end_vel, t_m, horizon, steps) % size
            md = np.sqrt(((ship_at - np.array([m[0], m[1]])) ** 2).sum(axis=1))
            limit = MINE_BLAST_RADIUS + ship_r + MINE_CLEARANCE
            mhit = md < limit
            # count it as a collision MINE_ESCAPE seconds early, so we start leaving in time
            t_eff = max(t_m - MINE_ESCAPE, PLAN_STEP)
            first_raw = np.where(mhit, np.minimum(first_raw, t_eff), first_raw)
            if t_m >= respawn_left:
                first = np.where(mhit, np.minimum(first, t_eff), first)
                mine_short += np.clip(limit - md, 0.0, 200.0)

        min_clear = np.where(active[None, :, None], clear, 1e3).min(axis=(1, 2))
        # prefer: later collision, then more clearance, then getting further out of mine blasts;
        # small tie-breakers: keep moving the way we already move, and keep aiming
        keep_dir = np.sign(speed) if abs(speed) > 1.0 else 1.0
        score = (first + 0.002 * np.clip(min_clear, -100.0, 300.0) - 0.004 * mine_short
                 + 0.03 * (MANOEUVRES[:, 0] == keep_dir) + 0.01 * (MANOEUVRES[:, 1] == 0.0)
                 # dodge without giving up our aim whenever a collision-free way exists
                 + p["keep_aim"] * ((MANOEUVRES[:, 1] == 0.0) & (first >= big)))
        # commit to the single best manoeuvre (averaging could cancel "forward" against "back"),
        # with a confidence that grows with how much better it is than just coasting
        best = int(np.argmax(score))
        conf = float(np.clip((score[best] - score[COAST]) / p["esc_temp"], 0.0, 1.0))
        # while invulnerable, measure collision times from the end of the invulnerable window
        # (that is when they start to matter); "no collision" reads as the maximum, 3 s
        safe_t = np.where(first >= big, 3.0, np.clip(first - respawn_left, 0.0, 3.0))
        return {
            "ttc_coast": float(safe_t[COAST]),
            "ttc_best": float(safe_t.max()),
            "ttc_coast_raw": float(min(first_raw[COAST], 3.0)),
            "ttc_best_raw": float(min(first_raw.max(), 3.0)),
            "esc_thrust": float(MANOEUVRES[best, 0] * conf),
            "esc_turn": float(MANOEUVRES[best, 1] * conf),
            "ttc_ast": ttc_ast,
            # kept for the mine check: can some manoeuvre clear a mine dropped right here?
            "traj": traj, "end_vel": end_vel, "first_raw": first_raw, "horizon": horizon, "steps": steps,
        }

    @staticmethod
    def _position_at(traj, end_vel, t, horizon, steps):
        """Ship position for every manoeuvre at time t (straight-line extrapolation past the horizon)."""
        if t <= horizon:
            k = min(max(int(round(t / PLAN_STEP)) - 1, 0), steps - 1)
            return traj[:, k, :]
        return traj[:, -1, :] + end_vel * (t - horizon)

    @staticmethod
    def _doom_times(bul_raw, A, V, R, N, W, H):
        """For each asteroid, the time a bullet already in flight will hit it (inf if none)."""
        doom = np.full(N, np.inf)
        if not bul_raw:
            return doom
        b = np.asarray(bul_raw, dtype=float)
        bp, bv = b[:, 0:2], b[:, 2:4]
        with np.errstate(divide="ignore", invalid="ignore"):
            tx = np.where(bv[:, 0] > 0, (W - bp[:, 0]) / bv[:, 0], np.where(bv[:, 0] < 0, -bp[:, 0] / bv[:, 0], np.inf))
            ty = np.where(bv[:, 1] > 0, (H - bp[:, 1]) / bv[:, 1], np.where(bv[:, 1] < 0, -bp[:, 1] / bv[:, 1], np.inf))
        t_exit = np.minimum(tx, ty)
        Ai, Vi, Ri, img_idx = _images(A, V, R, W, H)
        d0 = Ai[None, :, :] - bp[:, None, :]                             # (B, 9N, 2)
        w = Vi[None, :, :] - bv[:, None, :]
        ww = (w ** 2).sum(axis=2)
        t = np.clip(-(d0 * w).sum(axis=2) / np.maximum(ww, 1e-9), 0.0, t_exit[:, None])
        close = d0 + w * t[:, :, None]
        miss2 = (close ** 2).sum(axis=2)
        pt = Ai[None, :, :] + Vi[None, :, :] * t[:, :, None]
        inside = (pt[:, :, 0] >= 0) & (pt[:, :, 0] <= W) & (pt[:, :, 1] >= 0) & (pt[:, :, 1] <= H)
        hits = (miss2 < (Ri[None, :] + 1.0) ** 2) & inside
        t_hit = np.where(hits, t, np.inf)
        first_img = np.argmin(t_hit, axis=1)                             # each bullet hits one asteroid
        first_t = t_hit[np.arange(len(bp)), first_img]
        for img, tt in zip(first_img, first_t):
            if np.isfinite(tt):
                a = img_idx[img]
                doom[a] = min(doom[a], tt)
        return doom

    @staticmethod
    def _aim_candidates(s, vs, heading, A, V, doom, dt, max_turn, ship_r, W, H, ready=1):
        """For every asteroid (and its wrap-around images): turn needed and time until a bullet hits.

        ready: the earliest frame (1 = this one) at which the gun can fire again.  A shot happens
        when both the turn and the reload are done, and the aim point is computed for that moment.
        """
        Ai, Vi, _, idx = _images(A, V, V[:, 0], W, H)
        h = math.radians(heading)
        turn_per_frame = math.radians(max_turn) * dt
        frames = np.full(len(Ai), float(ready))
        vv = (Vi ** 2).sum(axis=1)
        a_coef = vv - BULLET_SPEED ** 2                                  # < 0: bullets outrun asteroids
        for _ in range(3):
            tL = frames * dt
            sL = s[None, :] + vs[None, :] * tL[:, None]
            aL = Ai + Vi * tL[:, None]
            d = aL - sL
            dist = np.maximum(np.sqrt((d ** 2).sum(axis=1)), 1e-6)
            launch = sL + d / dist[:, None] * ship_r
            rel = aL - launch
            b_coef = 2.0 * (rel * Vi).sum(axis=1)
            c_coef = (rel ** 2).sum(axis=1)
            disc = np.maximum(b_coef ** 2 - 4.0 * a_coef * c_coef, 0.0)
            tb = (-b_coef - np.sqrt(disc)) / (2.0 * a_coef)
            hitp = aL + Vi * tb[:, None]
            aim = np.arctan2(hitp[:, 1] - launch[:, 1], hitp[:, 0] - launch[:, 0])
            delta = _wrap_angle(aim - h)
            frames = np.maximum(np.ceil(np.abs(delta) / turn_per_frame - 1e-9), float(ready))
        t_total = frames * dt + tb
        inside = (hitp[:, 0] >= 0) & (hitp[:, 0] <= W) & (hitp[:, 1] >= 0) & (hitp[:, 1] <= H)
        free = doom[idx] > t_total                                       # nobody else will hit it first
        return {"frames": delta / turn_per_frame, "t_total": t_total, "idx": idx,
                "t_gun": frames * dt, "t_flight": tb,
                "ok": inside & free & (tb > 0), "inside": inside}

    def _pick_target(self, cand, ttc_ast=None):
        """Choose the next shot.  Time spent turning blocks the gun; bullet flight time doesn't
        (we can fire again while it flies), so flight time only counts with a small weight.
        Asteroids about to hit us get priority."""
        cost = cand["t_gun"] + self.p["w_flight"] * cand["t_flight"]
        if ttc_ast is not None:
            horizon = self.p["plan_h"]
            urgency = np.clip((horizon - ttc_ast[cand["idx"]]) / horizon, 0.0, 1.0)
            cost = cost - self.p["w_threat"] * urgency
        cost = np.where(cand["ok"], cost, np.inf)
        best = int(np.argmin(cost))
        if not np.isfinite(cost[best]):
            # everything is spoken for or unreachable: just face the nearest asteroid image
            best = int(np.argmin(np.where(cand["inside"], cand["t_total"], np.inf)))
        return float(cand["frames"][best])

    @staticmethod
    def _shot_quality(s, vs, new_heading_deg, A, V, R, doom, dt, ship_r, W, H):
        """Miss distance / radius of the first asteroid a bullet fired this frame would meet."""
        h1 = math.radians(new_heading_deg)
        u = np.array([math.cos(h1), math.sin(h1)])
        s1 = s + vs * dt
        L = s1 + u * ship_r
        if not (0.0 <= L[0] <= W and 0.0 <= L[1] <= H):
            return 2.0
        bv = u * BULLET_SPEED
        tx = (W - L[0]) / bv[0] if bv[0] > 0 else (-L[0] / bv[0] if bv[0] < 0 else np.inf)
        ty = (H - L[1]) / bv[1] if bv[1] > 0 else (-L[1] / bv[1] if bv[1] < 0 else np.inf)
        t_exit = min(tx, ty)
        Ai, Vi, Ri, idx = _images(A, V, R, W, H)
        Ai = Ai + Vi * dt
        d0 = Ai - L[None, :]
        w = Vi - bv[None, :]
        t = np.clip(-(d0 * w).sum(axis=1) / np.maximum((w ** 2).sum(axis=1), 1e-9), 0.0, t_exit)
        close = d0 + w * t[:, None]
        miss = np.sqrt((close ** 2).sum(axis=1)) / Ri
        pt = Ai + Vi * t[:, None]
        inside = (pt[:, 0] >= 0) & (pt[:, 0] <= W) & (pt[:, 1] >= 0) & (pt[:, 1] <= H)
        available = inside & (doom[idx] > t + dt)
        hit = available & (miss < 1.0)
        if hit.any():
            first = np.argmin(np.where(hit, t, np.inf))
            return float(miss[first])
        if available.any():
            return float(min(miss[available].min(), 2.0))
        return 2.0

    def _blast_value(self, s, vs, A, V, R, mine_raw, opps, dt, size, plan, ship_r):
        """How many asteroids (plus weighted opponents) a mine dropped now would catch.

        Returns 0 if no manoeuvre gets us both clear of asteroids and out of the blast in time.
        """
        here = (s + vs * dt) % size
        t_det = MINE_FUSE + dt
        ship_at = self._position_at(plan["traj"], plan["end_vel"], t_det, plan["horizon"], plan["steps"]) % size
        clear_of_blast = np.sqrt(((ship_at - here) ** 2).sum(axis=1)) > MINE_BLAST_RADIUS + ship_r + MINE_CLEARANCE
        safe = plan["first_raw"] > plan["horizon"]
        if not (clear_of_blast & safe).any():
            return 0.0
        At = (A + V * t_det) % size
        d = np.sqrt(((At - here) ** 2).sum(axis=1))
        value = float((d < MINE_BLAST_RADIUS + R).sum())
        for o in opps:
            if o[10]:          # respawning ships are immune
                continue
            op = (np.array([o[0], o[1]]) + np.array([o[2], o[3]]) * t_det) % size
            if np.sqrt(((op - here) ** 2).sum()) < MINE_BLAST_RADIUS + o[7]:
                value += self.p["opp_mine_w"]
        for m in mine_raw:     # don't stack mines on the same spot
            if np.sqrt((m[0] - here[0]) ** 2 + (m[1] - here[1]) ** 2) < MINE_BLAST_RADIUS:
                value *= 0.25
        return value


# ==========================================================================================
# Training and evaluation (only used when this file is run directly; the game never calls it)
# ==========================================================================================
# Run `python team_controller.py --train` to retune the genes (about an hour on 8+ CPU cores).
# Needs EasyGA:  pip install --no-deps EasyGA tabulate
# Training opponents: test_controller.py (Kessler example, same folder) and a frozen copy of this
# agent.  Our final genes also came from training against a league of separately built practice
# agents; that league is not part of this file (make_controller can load such opponents from files).

# Map styles.  The first seven are our own designs; the last five are modelled on Thales' official
# example scenarios (sparse, long) and on other XFC teams' published test maps.
SCENARIO_KINDS = ("random", "big_map", "small_map", "wall", "ring", "rain", "cluster",
                  "sparse", "walls2", "big_ring", "storm", "long")
EXAM_KINDS = ("walls2", "storm")         # never used in GA training: kept as a final exam
TRAIN_KINDS = tuple(k for k in SCENARIO_KINDS if k not in EXAM_KINDS)


def make_scenario_spec(kind, seed, swap=False, mines=3, time_limit=60.0):
    """A small picklable description of a scenario (built into a Scenario inside the worker)."""
    return {"kind": kind, "seed": int(seed), "swap": bool(swap), "mines": int(mines),
            "time_limit": float(time_limit)}


def build_scenario(spec, two_ships=True):
    import random as _random
    from kesslergame import Scenario
    rng = _random.Random(spec["seed"] * 7919 + SCENARIO_KINDS.index(spec["kind"]))
    kind = spec["kind"]
    map_size = {"big_map": (1500, 1000), "small_map": (700, 600)}.get(kind, (1000, 800))
    W, H = map_size
    asteroid_states = None
    num_asteroids = 0
    time_limit = spec["time_limit"]
    if kind in ("random", "big_map", "small_map", "long"):
        num_asteroids = {"random": rng.randint(6, 20), "big_map": rng.randint(15, 30),
                         "small_map": rng.randint(5, 12), "long": rng.randint(15, 25)}[kind]
        if kind == "long":
            time_limit = max(time_limit, 120.0)          # Thales' wall test uses 120 s
    elif kind == "wall":
        n = rng.randint(6, 10)
        y = rng.choice([60, H - 60])
        ang = 90.0 if y < H / 2 else 270.0
        asteroid_states = [{"position": (W * (i + 0.5) / n, y), "angle": ang + rng.uniform(-5, 5),
                            "speed": rng.uniform(40, 90), "size": rng.choice([2, 3, 4])} for i in range(n)]
    elif kind == "ring":
        n = rng.randint(8, 14)
        cx, cy, rad = W / 2, H / 2, min(W, H) * 0.45
        asteroid_states = []
        for i in range(n):
            a = 2 * math.pi * i / n
            pos = (cx + rad * math.cos(a), cy + rad * math.sin(a))
            asteroid_states.append({"position": pos, "angle": math.degrees(a) + 180 + rng.uniform(-10, 10),
                                    "speed": rng.uniform(30, 70), "size": rng.choice([2, 3])})
    elif kind == "rain":
        n = rng.randint(15, 25)
        asteroid_states = [{"position": (rng.uniform(0, W), rng.uniform(H * 0.75, H)),
                            "angle": 270 + rng.uniform(-20, 20), "speed": rng.uniform(80, 160),
                            "size": rng.choice([1, 1, 2])} for _ in range(n)]
    elif kind == "cluster":
        n = rng.randint(10, 18)
        cx, cy = rng.uniform(0.2, 0.8) * W, rng.uniform(0.2, 0.8) * H
        asteroid_states = [{"position": (cx + rng.uniform(-90, 90), cy + rng.uniform(-90, 90)),
                            "angle": rng.uniform(0, 360), "speed": rng.uniform(5, 40),
                            "size": rng.choice([2, 3, 4])} for _ in range(n)]
    elif kind == "sparse":
        # Thales-style precision tests: very few asteroids, so every shot and every second counts
        pattern = rng.choice(["square_far", "square_near", "threat", "accuracy"])
        if pattern == "square_far":           # four still asteroids in the corners
            asteroid_states = [{"position": (x, y), "angle": 0.0, "speed": 0}
                               for x in (100, W - 100) for y in (100, H - 100)]
        elif pattern == "square_near":        # a tight square of four still asteroids
            cx, cy = rng.uniform(0.3, 0.7) * W, rng.uniform(0.3, 0.7) * H
            asteroid_states = [{"position": (cx + dx, cy + dy), "angle": 0.0, "speed": 0}
                               for dx in (-50, 50) for dy in (-50, 50)]
        elif pattern == "threat":             # one slow asteroid drifting across, one parked
            y = rng.uniform(0.25, 0.75) * H
            asteroid_states = [{"position": (0, y), "angle": 0.0, "speed": 40},
                               {"position": (W * 0.7, y), "angle": 0.0, "speed": 0}]
        else:                                 # 1-3 small, very fast asteroids
            asteroid_states = [{"position": (rng.choice([100, W - 100]), rng.choice([100, H - 100])),
                                "angle": rng.choice([90, -90, 0, 180]), "speed": 165, "size": 1}
                               for _ in range(rng.randint(1, 3))]
    elif kind == "walls2":
        # walls of asteroids closing in from the left and the right
        asteroid_states = []
        for y in sorted(rng.sample(range(30, H - 30, 20), rng.randint(12, 20))):
            asteroid_states.append({"position": (45, y), "angle": 0.0, "speed": rng.uniform(50, 70),
                                    "size": rng.choice([2, 2, 3, 4])})
        for y in sorted(rng.sample(range(50, H - 50, 60), rng.randint(5, 8))):
            asteroid_states.append({"position": (W - 45, y), "angle": 180.0, "speed": rng.uniform(50, 70),
                                    "size": 4})
    elif kind == "big_ring":
        # a large ring collapsing quickly toward the middle of the map
        n = rng.randint(16, 24)
        cx, cy, rad = W / 2, H / 2, min(W, H) * 0.42
        speed = rng.uniform(70, 95)
        asteroid_states = []
        for i in range(n):
            a = 2 * math.pi * i / n
            asteroid_states.append({"position": (cx + rad * math.cos(a), cy + rad * math.sin(a)),
                                    "angle": math.degrees(a) + 180.0, "speed": speed, "size": 2})
    elif kind == "storm":
        # fast mixed asteroids coming in from every edge, roughly toward the middle
        n = rng.randint(14, 18)
        asteroid_states = []
        for _ in range(n):
            edge = rng.choice("lrtb")
            x = {"l": 20, "r": W - 20}.get(edge, rng.uniform(0, W))
            y = {"b": 20, "t": H - 20}.get(edge, rng.uniform(0, H))
            to_mid = math.degrees(math.atan2(H / 2 - y, W / 2 - x))
            asteroid_states.append({"position": (x, y), "angle": to_mid + rng.uniform(-35, 35),
                                    "speed": rng.uniform(60, 160), "size": rng.choice([1, 2, 2, 3])})
    # ship start positions: pick a pair, mirrored left/right
    y1 = rng.uniform(0.3, 0.7) * H
    starts = [(W * 0.3, y1), (W * 0.7, H - y1)]
    if spec["swap"]:
        starts.reverse()

    # never spawn an asteroid on top of a ship (an unavoidable death at t = 0 teaches nothing)
    def clear_of_ships(pos):
        return all(math.hypot(pos[0] - x, pos[1] - y) > 150.0 for x, y in starts)

    if asteroid_states is None:
        asteroid_states = []
        while len(asteroid_states) < num_asteroids:
            pos = (rng.uniform(0, W), rng.uniform(0, H))
            if clear_of_ships(pos):
                asteroid_states.append({"position": pos})
    else:
        for a in asteroid_states:
            for _ in range(50):
                if clear_of_ships(a["position"]):
                    break
                a["position"] = (rng.uniform(0, W), rng.uniform(0, H))
    ships = [{"position": starts[0], "angle": 90, "lives": 3, "team": 1, "mines_remaining": spec["mines"]}]
    if two_ships:
        ships.append({"position": starts[1], "angle": 90, "lives": 3, "team": 2,
                      "mines_remaining": spec["mines"]})
    kwargs = dict(name=f"{kind}-{spec['seed']}", ship_states=ships, map_size=map_size,
                  time_limit=time_limit, ammo_limit_multiplier=0, stop_if_no_ammo=False,
                  seed=spec["seed"])
    kwargs["asteroid_states"] = asteroid_states
    return Scenario(**kwargs)


def make_controller(cspec):
    """Build a controller for a training/test game.
    cspec: ("team", genes) | ("test",) | ("dick",) | ("py", file_path, class_name) for an
    opponent defined in another file (path relative to this file)."""
    kind = cspec[0]
    if kind == "team":
        return AstDestroyer(cspec[1])
    if kind == "test":
        from test_controller import TestController
        return TestController()
    if kind == "dick":
        from scott_dick_controller import ScottDickController
        return ScottDickController()
    if kind == "py":
        import importlib.util
        import os
        import sys
        path = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), cspec[1]))
        mod_name = "opponent_" + os.path.splitext(os.path.basename(path))[0]
        mod = sys.modules.get(mod_name)
        if mod is None:
            folder = os.path.dirname(path)
            if folder not in sys.path:
                sys.path.append(folder)          # lets the agent import its own helper files
            spec = importlib.util.spec_from_file_location(mod_name, path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = mod
            spec.loader.exec_module(mod)
        return getattr(mod, cspec[2])()
    raise ValueError(cspec)


def play(job):
    """Run one game.  job = {"scenario": spec, "controllers": [cspec, cspec?]}.  Returns team stats."""
    import contextlib
    import io
    import warnings
    from kesslergame import TrainerEnvironment
    warnings.filterwarnings("ignore")
    two = len(job["controllers"]) == 2
    scenario = build_scenario(job["scenario"], two_ships=two)
    controllers = [make_controller(c) for c in job["controllers"]]
    game = TrainerEnvironment(settings={"frequency": 30, "competition_safe_mode": False,
                                        "time_limit": job["scenario"]["time_limit"]})
    with contextlib.redirect_stdout(io.StringIO()):      # silence controllers that print
        score, _ = game.run(scenario=scenario, controllers=controllers)
    teams = [{"hits": t.asteroids_hit, "deaths": t.deaths, "shots": t.shots_fired,
              "accuracy": t.accuracy, "mines": t.mines_remaining, "total": t.total_asteroids}
             for t in score.teams]
    return {"teams": teams, "time": score.sim_time, "stop": str(score.stop_reason)}


def make_pool(workers=None):
    import multiprocessing as mp
    import os
    workers = workers or max((os.cpu_count() or 2) - 1, 1)
    return mp.get_context("spawn").Pool(workers)


# ------------------------------------------------------------------------------------------
# Genetic algorithm (EasyGA)
# ------------------------------------------------------------------------------------------
def training_jobs(seed0=2000, opp_genes=None):
    """Fixed training set: races against a frozen copy of one of our agents (the baseline, or a
    previous champion) and against test_controller, over every scenario kind and both starts."""
    opp_genes = list(BASELINE_GENES if opp_genes is None else opp_genes)
    jobs = []
    for i, kind in enumerate(TRAIN_KINDS):
        for swap in (False, True):
            spec = make_scenario_spec(kind, seed0 + i, swap=swap)
            jobs.append({"scenario": spec, "opp": ("team", opp_genes)})
        spec = make_scenario_spec(kind, seed0 + 500 + i, swap=bool(i % 2))
        jobs.append({"scenario": spec, "opp": ("test",)})
    return jobs


def _fitness_chunk(task):
    """Worker: play a chunk of training games for one gene vector; return per-game scores."""
    genes, jobs = task
    out = []
    for job in jobs:
        r = play({"scenario": job["scenario"], "controllers": [("team", genes), job["opp"]]})
        me, op = r["teams"][0], r["teams"][1]
        total = max(me["total"], 1)
        out.append((me["hits"] - op["hits"]) / total - 0.01 * me["deaths"])
    return out


def population_fitness(gene_lists, jobs, pool, chunks=3):
    """Average race margin of each gene vector over the training games (run in parallel)."""
    size = math.ceil(len(jobs) / chunks)
    tasks, owner = [], []
    for gi, genes in enumerate(gene_lists):
        for c in range(0, len(jobs), size):
            tasks.append((list(genes), jobs[c:c + size]))
            owner.append(gi)
    results = pool.map(_fitness_chunk, tasks, chunksize=1)
    scores = [[] for _ in gene_lists]
    for gi, res in zip(owner, results):
        scores[gi].extend(res)
    return [sum(s) / len(s) for s in scores]


def run_ga(pop_size=24, generations=25, workers=None, out_dir="ga_runs", seed=449,
           start_genes=None, sigma=0.12, jobs=None, explorers=True, chunks=3):
    """Evolve the gene vector with EasyGA.

    start_genes: gene vectors to seed the population with (default: the hand-tuned baseline).
    sigma: size of mutation nudges.  jobs: the training games (default: training_jobs()).
    chunks: how many pieces each agent's games are split into for the worker processes.
    """
    import json
    import os
    import random
    import time
    import EasyGA
    from EasyGA.crossover import Crossover

    random.seed(seed)
    os.makedirs(out_dir, exist_ok=True)
    jobs = jobs if jobs is not None else training_jobs()
    pool = make_pool(workers)
    n_genes = len(GENE_SPEC)
    log = open(os.path.join(out_dir, "progress.txt"), "a")

    class ParallelGA(EasyGA.GA):
        """EasyGA with the population's fitness evaluated in parallel."""

        def set_all_fitness(self):
            todo = [c for c in self.population if c.fitness is None or self.update_fitness]
            if todo:
                fits = population_fitness([[g.value for g in c] for c in todo], jobs, pool, chunks)
                for c, f in zip(todo, fits):
                    c.fitness = f

    def gaussian_mutation(ga, chromosome):
        """Nudge some genes by a small random amount (keeps good solutions nearby)."""
        for i in range(len(chromosome)):
            if random.random() < ga.gene_mutation_rate:
                v = chromosome[i].value + random.gauss(0.0, sigma)
                chromosome[i] = ga.make_gene(min(max(v, 0.0), 1.0))
        chromosome.fitness = None

    ga = ParallelGA()
    ga.chromosome_length = n_genes
    ga.population_size = pop_size
    ga.generation_goal = generations
    ga.target_fitness_type = "max"
    ga.gene_impl = lambda: random.random()
    ga.crossover_individual_impl = Crossover.Individual.Arithmetic.random
    ga.mutation_individual_impl = gaussian_mutation
    ga.chromosome_mutation_rate = 0.5
    ga.gene_mutation_rate = 0.25
    ga.database_name = os.path.join(out_dir, "easyga.db")

    # initial population: the hand-tuned baseline, variations of it, and some random explorers
    seeds = [list(g) for g in (start_genes or [BASELINE_GENES])]
    start = [list(g) for g in seeds]
    while len(start) < (pop_size * 2 // 3 if explorers else pop_size):
        base = seeds[len(start) % len(seeds)]
        start.append([min(max(g + random.gauss(0.0, sigma * 1.25), 0.0), 1.0) for g in base])
    while len(start) < pop_size:
        start.append([random.random() for _ in range(n_genes)])
    ga.population = ga.make_population(start)

    t0 = time.time()
    while ga.active():
        ga.evolve(1)
        best = ga.population[0]
        genes = [round(g.value, 4) for g in best]
        msg = (f"gen {ga.current_generation:3d}  best {best.fitness:+.4f}  "
               f"median {ga.population[len(ga.population) // 2].fitness:+.4f}  "
               f"{(time.time() - t0) / 60:.1f} min")
        print(msg, flush=True)
        log.write(msg + "\n" + json.dumps(genes) + "\n")
        log.flush()
        with open(os.path.join(out_dir, "best_genes.json"), "w") as f:
            json.dump({"fitness": best.fitness, "genes": genes, "generation": ga.current_generation}, f)
    pool.close()
    return [g.value for g in ga.population[0]]


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Group #14 Kessler agent.  Import AstDestroyer to play; "
                                             "use --train to retune its genes with EasyGA.")
    ap.add_argument("--train", action="store_true", help="run the genetic algorithm (about an hour)")
    ap.add_argument("--pop", type=int, default=24, help="population size")
    ap.add_argument("--gens", type=int, default=25, help="number of generations")
    ap.add_argument("--workers", type=int, default=None, help="worker processes (default: all cores but one)")
    a = ap.parse_args()
    if not a.train:
        print("This file is the agent.  To play:  from team_controller import AstDestroyer")
        print("                                   controllers=[AstDestroyer(), TestController()]")
        print("To retrain its genes with the genetic algorithm:  python team_controller.py --train")
        print("(needs EasyGA: pip install --no-deps EasyGA tabulate; takes about an hour)")
    else:
        best = run_ga(a.pop, a.gens, a.workers)
        print("BEST_GENES =", [round(g, 4) for g in best])
