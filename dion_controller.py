from kesslergame import KesslerController
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import math
import numpy as np
from pathlib import Path
import sys

_ROOT_DIR = Path(__file__).resolve().parent.parent
_CTRL_DIR = Path(__file__).resolve().parent
for _p in (str(_ROOT_DIR), str(_CTRL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from .fis_rules import (
        build_threat_fis_rules,
        build_aim_fis_rules,
        build_evasion_fis_rules,
        build_mine_fis_rules,
        build_pvp_mine_fis_rules,
    )
except ImportError:
    from fis_rules import (
        build_aim_fis_rules,
        build_evasion_fis_rules,
        build_mine_fis_rules,
        build_threat_fis_rules,
        build_pvp_mine_fis_rules
    )

try:
    from fast_mamdani import (
        FastMamdaniFIS
    )
except ImportError:
    from .fast_mamdani import (
        FastMamdaniFIS
    )

def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def _trimf(universe: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    """Exact NumPy equivalent of skfuzzy.trimf."""
    y = np.zeros_like(universe, dtype=float)
    if a != b:
        idx = (a < universe) & (universe < b)
        y[idx] = (universe[idx] - a) / (b - a)
    if b != c:
        idx = (b < universe) & (universe < c)
        y[idx] = (c - universe[idx]) / (c - b)
    y[universe == b] = 1.0
    return y


def _trapmf(universe: np.ndarray, a: float, b: float, c: float, d: float) -> np.ndarray:
    """Exact NumPy equivalent of skfuzzy.trapmf."""
    y = np.zeros_like(universe, dtype=float)
    if a < b:
        idx = (a < universe) & (universe < b)
        y[idx] = (universe[idx] - a) / (b - a)
    if c < d:
        idx = (c < universe) & (universe < d)
        y[idx] = (d - universe[idx]) / (d - c)
    y[(b <= universe) & (universe <= c)] = 1.0
    return y


def _safe_trimf(universe: np.ndarray, abc: Sequence[float]) -> np.ndarray:
    a, b, c = sorted(float(v) for v in abc)
    return _trimf(universe, a, b, c)


def _make_input_spec(universe: np.ndarray, mfs: Sequence[np.ndarray]) -> Tuple[float, int, float, Tuple[Tuple[float, ...], ...]]:
    """Precomputes O(1) uniform-grid lookup metadata for an antecedent."""
    u0 = float(universe[0])
    n_last = len(universe) - 1
    inv_step = n_last / float(universe[-1] - universe[0])
    rows = tuple(tuple(float(v) for v in mf) for mf in mfs)
    return (u0, n_last, inv_step, rows)


def _make_output_spec(universe: np.ndarray, mfs: Sequence[np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[float, ...]]:
    """
    Precomputes exact piecewise-linear trapezoidal centroid weights on a uniform grid:
      sum_area        = dx * (w_a @ y)
      sum_moment_area = dx * (w_m @ y)
    Matching skfuzzy.defuzz(..., 'centroid') to machine precision.
    """
    n = len(universe)
    w_a = np.ones(n, dtype=float)
    if n > 1:
        w_a[0] = 0.5
        w_a[-1] = 0.5
        w_m = universe.astype(float, copy=True)
        w_m[0] = (2.0 * float(universe[0]) + float(universe[1])) / 6.0
        w_m[-1] = (float(universe[-2]) + 2.0 * float(universe[-1])) / 6.0
    else:
        w_m = universe.astype(float, copy=True)

    mf_arr = np.ascontiguousarray(np.vstack(mfs), dtype=float)
    term_centroids: List[float] = []
    for k in range(mf_arr.shape[0]):
        area = float(np.dot(mf_arr[k], w_a))
        term_centroids.append(float(np.dot(mf_arr[k], w_m)) / area if area > 1e-30 else 0.0)

    return (mf_arr, w_a, w_m, tuple(term_centroids))


def _compile_rule_templates(
    rule_builder: Callable[..., Any],
    in_specs: Sequence[Tuple[str, Sequence[str]]],
    out_specs: Sequence[Tuple[str, Sequence[str]]],
) -> Tuple[int, Tuple[int, ...], Tuple[Tuple[Tuple[int, ...], Tuple[Tuple[int, int, float], ...]], ...], Tuple[Tuple[Any, Tuple[Tuple[int, int, float], ...]], ...]]:
    """
    Extracts rule ASTs from fis_rules.py once per process into pure integer-indexed
    structures so skfuzzy is never needed during inference or controller instantiation.
    """
    from skfuzzy import control as ctrl

    dummy_u = np.array([0.0, 1.0], dtype=float)
    dummy_mf = np.array([0.0, 1.0], dtype=float)

    in_term_map: Dict[Tuple[str, str], int] = {}
    out_term_map: Dict[Tuple[str, str], Tuple[int, int]] = {}
    args: List[Any] = []

    flat_idx = 0
    for var_name, labels in in_specs:
        var = ctrl.Antecedent(dummy_u, var_name)
        for lbl in labels:
            var[lbl] = dummy_mf
            in_term_map[(var_name, lbl)] = flat_idx
            flat_idx += 1
        args.append(var)

    out_n_terms: List[int] = []
    for o_idx, (var_name, labels) in enumerate(out_specs):
        var = ctrl.Consequent(dummy_u, var_name)
        for t_idx, lbl in enumerate(labels):
            var[lbl] = dummy_mf
            out_term_map[(var_name, lbl)] = (o_idx, t_idx)
        out_n_terms.append(len(labels))
        args.append(var)

    rules = rule_builder(*args)

    def _compile_node(node: Any) -> Any:
        kind = getattr(node, "kind", None)
        if kind is not None:
            if kind == "and":
                return ("and", _compile_node(node.term1), _compile_node(node.term2))
            if kind == "or":
                return ("or", _compile_node(node.term1), _compile_node(node.term2))
            if kind == "not":
                return ("not", _compile_node(node.term1), None)
            raise ValueError(f"Unsupported rule aggregate kind: {kind!r}")

        var_name = node.parent.label
        lbl = node.label
        key = (var_name, lbl)
        if key in in_term_map:
            return ("term", in_term_map[key], None)
        if lbl.startswith("~") and (var_name, lbl[1:]) in in_term_map:
            return ("not", ("term", in_term_map[(var_name, lbl[1:])], None), None)
        raise KeyError(f"Unknown antecedent term {var_name}[{lbl}]")

    def _extract_conjunction(ast: Any) -> Optional[List[int]]:
        op = ast[0]
        if op == "term":
            return [ast[1]]
        if op == "and":
            left = _extract_conjunction(ast[1])
            if left is None:
                return None
            right = _extract_conjunction(ast[2])
            if right is None:
                return None
            return left + right
        return None

    conj_rules: List[Tuple[Tuple[int, ...], Tuple[Tuple[int, int, float], ...]]] = []
    general_rules: List[Tuple[Any, Tuple[Tuple[int, int, float], ...]]] = []

    for rule in rules:
        ast = _compile_node(rule.antecedent)
        raw_conseqs = rule.consequent if isinstance(rule.consequent, (list, tuple)) else (rule.consequent,)
        conseqs: List[Tuple[int, int, float]] = []
        for wt in raw_conseqs:
            term = getattr(wt, "term", wt)
            weight = float(getattr(wt, "weight", 1.0))
            o_idx, t_idx = out_term_map[(term.parent.label, term.label)]
            conseqs.append((o_idx, t_idx, weight))
        conseqs_t = tuple(conseqs)

        conj = _extract_conjunction(ast)
        if conj is not None:
            conj_rules.append((tuple(conj), conseqs_t))
        else:
            general_rules.append((ast, conseqs_t))

    return flat_idx, tuple(out_n_terms), tuple(conj_rules), tuple(general_rules)




class DionController(KesslerController):
    GA_PARAM_NAMES = (
        # Stage 1 (18 genes: 0..17)
        "max_lookahead",
        "cpa_dist_threshold",
        "cpa_time_threshold",
        "clearance_damping",
        "time_damping",
        "threat_target_weight",
        "aim_zero_width",
        "aim_small_peak",
        "aim_med_peak",
        "aim_large_peak",
        "evade_close_d_max",
        "evade_mid_d_peak",
        "evade_soon_t_max",
        "evade_later_t_peak",
        "evade_lat_deadband",
        "evade_lat_peak",
        "mine_safety_radius",
        "mine_trigger_radius",
        # Stage 2 FIS boundaries & arbitration (15 genes: 18..32)
        "btime_long_min",
        "btime_short_max",
        "aim_turn_z_half",
        "aim_turn_small_peak",
        "aim_turn_med_peak",
        "aim_turn_large_start",
        "evade_lon_deadband",
        "ev_turn_z_half",
        "thrust_z_half",
        "thrust_small_peak",
        "thrust_large_start",
        "evade_blend_floor",
        "turn_evade_floor",
        "lat_turn_floor",
        "braking_gain",
        # Stage 3 Enemy Awareness (5 genes: 33..37)
        "enemy_mine_lead_time",
        "enemy_mine_close_d",
        "enemy_mine_mid_d",
        "enemy_stalk_weight",
        "enemy_ship_buffer",
        # Avoidance & Escape Scaling (7 genes: 38..44 — appended for checkpoint compatibility)
        "safety_margin_ratio",
        "safety_margin_px",
        "headon_tangent_ratio",
        "evade_turn_scale",
        "evade_thrust_scale",
        "evade_thrust_exp",
        "evade_target_speed",
    )

    GA_PARAM_BOUNDS = (
        # Stage 1 (18)
        (2.2, 8.0),      # max_lookahead
        (10.0, 300.0),   # cpa_dist_threshold
        (0.8, 6.0),      # cpa_time_threshold
        (1.0, 50.0),     # clearance_damping
        (0.05, 2.0),     # time_damping
        (0.0, 25.0),     # threat_target_weight
        (0.015, 0.15),   # aim_zero_width   (~0.85° to 8.6°)
        (0.05, 0.30),    # aim_small_peak   (~2.9° to 17.2°)
        (0.12, 0.65),    # aim_med_peak     (~6.9° to 37.2°)
        (0.25, 1.35),    # aim_large_peak   (~14.3° to 77.3°)
        (15.0, 140.0),   # evade_close_d_max
        (30.0, 220.0),   # evade_mid_d_peak
        (0.3, 3.0),      # evade_soon_t_max
        (0.8, 5.0),      # evade_later_t_peak
        (0.02, 0.4),     # evade_lat_deadband
        (0.2, 1.0),      # evade_lat_peak
        (10.0, 150.0),   # mine_safety_radius
        (60.0, 300.0),   # mine_trigger_radius
        # Stage 2 (15)
        (0.05, 0.40),    # btime_long_min
        (0.10, 0.60),    # btime_short_max
        (3.0, 30.0),     # aim_turn_z_half
        (15.0, 75.0),    # aim_turn_small_peak
        (45.0, 130.0),   # aim_turn_med_peak
        (90.0, 170.0),   # aim_turn_large_start
        (0.05, 0.45),    # evade_lon_deadband
        (5.0, 60.0),     # ev_turn_z_half
        (10.0, 100.0),   # thrust_z_half
        (70.0, 240.0),   # thrust_small_peak
        (160.0, 380.0),  # thrust_large_start
        (0.05, 0.55),    # evade_blend_floor
        (0.05, 0.55),    # turn_evade_floor
        (0.10, 0.70),    # lat_turn_floor
        (0.40, 2.50),    # braking_gain
        # Stage 3 (5)
        (0.2, 2.5),      # enemy_mine_lead_time
        (40.0, 220.0),   # enemy_mine_close_d
        (150.0, 450.0),  # enemy_mine_mid_d
        (0.0, 2.0),      # enemy_stalk_weight
        (40.0, 200.0),   # enemy_ship_buffer
        # Avoidance & Escape Scaling (7)
        (0.10, 0.60),    # safety_margin_ratio
        (4.0, 35.0),     # safety_margin_px
        (0.10, 0.60),    # headon_tangent_ratio
        (0.50, 2.50),    # evade_turn_scale
        (0.25, 1.20),    # evade_thrust_scale
        (0.50, 2.50),    # evade_thrust_exp
        (60.0, 220.0),   # evade_target_speed
    )

    DEFAULT_CHROMOSOME = (
        # Stage 1 (18)
        6.0366, 129.6689, 4.1695, 4.0295, 0.8593, 0.6935,
        0.0450, 0.1050, 0.2500, 0.5500,
        27.5525, 156.7442, 0.7607, 4.8126, 0.2396, 0.5182, 85.7648, 60.3828,
        # Stage 2 (15)
        0.1000, 0.2000,
        10.0000, 40.0000, 95.0000, 140.0000,
        0.1500, 20.0000, 40.0000, 140.0000, 240.0000,
        0.2500, 0.2000, 0.3500, 1.2000,
        # Stage 3 (5)
        1.0, 120.0, 260.0, 0.8, 90.0,
        # Avoidance & Escape Scaling (7)
        0.25, 12.0, 0.25, 1.25, 0.75, 1.00, 135.0,
    )

    BEST_CHROMOSOME = (
        # Stage 1 (18)
        8.0,                  # max_lookahead
        156.7442,             # cpa_dist_threshold
        4.937892579196529,    # cpa_time_threshold
        4.0295,               # clearance_damping
        0.8071762669301202,   # time_damping
        2.453233494663791,    # threat_target_weight
        0.0989217930109898,   # aim_zero_width
        0.13236085658372432,  # aim_small_peak
        0.23366269964447367,  # aim_med_peak
        0.55,                 # aim_large_peak
        27.5525,              # evade_close_d_max
        129.6689,             # evade_mid_d_peak
        0.7607,               # evade_soon_t_max
        4.1695,               # evade_later_t_peak
        0.20810753365012746,  # evade_lat_deadband
        0.47088228289864914,  # evade_lat_peak
        85.7648,              # mine_safety_radius
        60.0,                 # mine_trigger_radius
        # Stage 2 (15)
        0.1,                  # btime_long_min
        0.2,                  # btime_short_max
        10.139099176401729,   # aim_turn_z_half
        40.0,                 # aim_turn_small_peak
        95.0,                 # aim_turn_med_peak
        143.1029882083992,    # aim_turn_large_start
        0.14164913539611282,  # evade_lon_deadband
        14.97840539106518,    # ev_turn_z_half
        10.688774138660484,   # thrust_z_half
        140.0,                # thrust_small_peak
        318.4755073190493,    # thrust_large_start
        0.25,                 # evade_blend_floor
        0.2,                  # turn_evade_floor
        0.35,                 # lat_turn_floor
        1.8721034033082895,   # braking_gain
        # Stage 3 (5)
        1.0338413599957352,   # enemy_mine_lead_time
        83.21699046972168,    # enemy_mine_close_d
        282.3111459580109,    # enemy_mine_mid_d
        0.2516685352007053,   # enemy_stalk_weight
        83.68041578463965,    # enemy_ship_buffer
        # Avoidance & Escape Scaling (7)
        0.1,                  # safety_margin_ratio
        12.0,                 # safety_margin_px
        0.3787934049726465,   # headon_tangent_ratio
        1.2568423286369117,   # evade_turn_scale
        0.75,                 # evade_thrust_scale
        0.5,                  # evade_thrust_exp
        169.9388881086872,    # evade_target_speed
    )

    # Process-wide cache of static FIS assets & compiled rule tables
    _STATIC_FIS_CACHE: Optional[Dict[str, Any]] = None

    @classmethod
    def _get_static_fis_cache(cls) -> Dict[str, Any]:
        if cls._STATIC_FIS_CACHE is not None:
            return cls._STATIC_FIS_CACHE

        threat_univ = np.linspace(0.0, 1.0, 41)
        btime_univ = np.linspace(0.0, 4.0, 41)
        turn_univ = np.linspace(-180.0, 180.0, 91)
        fire_univ = np.linspace(0.0, 1.0, 21)
        lon_univ = np.linspace(-1.0, 1.0, 101)
        lat_univ = np.linspace(-1.0, 1.0, 101)
        thrust_univ = np.linspace(-480.0, 480.0, 61)
        nearby_univ = np.linspace(0.0, 8.0, 41)
        mine_univ = np.linspace(0.0, 1.0, 21)
        enemy_trap_univ = np.linspace(0.0, 450.0, 91)

        threat_rules = _compile_rule_templates(
            build_threat_fis_rules,
            in_specs=(("min_d_cpa", ("N", "M", "F")), ("min_t_cpa", ("S", "M", "L"))),
            out_specs=(("threat_level", ("L", "M", "H")),),
        )
        aim_rules = _compile_rule_templates(
            build_aim_fis_rules,
            in_specs=(
                ("theta_delta", ("NL", "NM", "NS", "Z", "PS", "PM", "PL")),
                ("bullet_time", ("S", "L")),
            ),
            out_specs=(
                ("aim_turn_rate", ("NL", "NM", "NS", "Z", "PS", "PM", "PL")),
                ("fire", ("N", "Y")),
            ),
        )
        evasion_rules = _compile_rule_templates(
            build_evasion_fis_rules,
            in_specs=(
                ("threat_level", ("L", "M", "H")),
                ("longitudinal_escape", ("N", "Z", "P")),
                ("lateral_escape", ("N", "Z", "P")),
            ),
            out_specs=(
                ("evade_turn_rate", ("N", "Z", "P")),
                ("thrust", ("NL", "NS", "Z", "PS", "PL")),
            ),
        )
        mine_rules = _compile_rule_templates(
            build_mine_fis_rules,
            in_specs=(("threat_level", ("L", "M", "H")), ("nearby_asteroids", ("FEW", "SOME", "MANY"))),
            out_specs=(("drop_mine", ("N", "Y")),),
        )

        threat_out_spec = _make_output_spec(
            threat_univ,
            (
                _safe_trimf(threat_univ, [0.0, 0.0, 0.30]),
                _safe_trimf(threat_univ, [0.15, 0.45, 0.75]),
                _safe_trimf(threat_univ, [0.55, 0.90, 1.0]),
            ),
        )
        fire_out_spec = _make_output_spec(
            fire_univ,
            (
                _safe_trimf(fire_univ, [0.0, 0.0, 0.5]),
                _safe_trimf(fire_univ, [0.5, 1.0, 1.0]),
            ),
        )
        threat_in_spec = _make_input_spec(
            threat_univ,
            (
                _safe_trimf(threat_univ, [0.0, 0.0, 0.35]),
                _safe_trimf(threat_univ, [0.2, 0.5, 0.8]),
                _safe_trimf(threat_univ, [0.65, 1.0, 1.0]),
            ),
        )
        nearby_in_spec = _make_input_spec(
            nearby_univ,
            (
                _safe_trimf(nearby_univ, [0.0, 0.0, 2.0]),
                _safe_trimf(nearby_univ, [1.0, 2.5, 4.0]),
                _safe_trimf(nearby_univ, [3.0, 8.0, 8.0]),
            ),
        )
        mine_out_spec = _make_output_spec(
            mine_univ,
            (
                _safe_trimf(mine_univ, [0.0, 0.0, 0.5]),
                _safe_trimf(mine_univ, [0.5, 1.0, 1.0]),
            ),
        )

        # Mine FIS still has zero chromosome-dependent parameters
        mine_fis = FastMamdaniFIS(
            mine_rules,
            in_specs=(threat_in_spec, nearby_in_spec),
            out_specs=(mine_out_spec,),
        )

        pvp_mine_rules = _compile_rule_templates(
            build_pvp_mine_fis_rules,
            in_specs=(
                ("enemy_trap_dist", ("N", "M", "F")),
                ("threat_level", ("L", "M", "H")),
            ),
            out_specs=(("pvp_mine", ("N", "M", "Y")),),
        )

        pvp_mine_out_spec = _make_output_spec(
            mine_univ,
            (
                _safe_trimf(mine_univ, [0.0, 0.0, 0.5]),
                _safe_trimf(mine_univ, [0.25, 0.5, 0.75]),
                _safe_trimf(mine_univ, [0.5, 1.0, 1.0]),
            ),
        )

        cls._STATIC_FIS_CACHE = {
            "btime_univ": btime_univ,
            "turn_univ": turn_univ,
            "lon_univ": lon_univ,
            "lat_univ": lat_univ,
            "thrust_univ": thrust_univ,
            "enemy_trap_univ": enemy_trap_univ,
            "threat_rules": threat_rules,
            "aim_rules": aim_rules,
            "evasion_rules": evasion_rules,
            "pvp_mine_rules": pvp_mine_rules,
            "threat_out_spec": threat_out_spec,
            "fire_out_spec": fire_out_spec,
            "threat_in_spec": threat_in_spec,
            "pvp_mine_out_spec": pvp_mine_out_spec,
            "mine_fis": mine_fis,
        }
        return cls._STATIC_FIS_CACHE

    def __init__(self, chromosome: Optional[Sequence[float]] = None):
        self.ga_params = self._unpack_chromosome(chromosome)
        self.max_lookahead = max(self.ga_params["max_lookahead"], 0.5)
        self.cpa_dist_threshold = self.ga_params["cpa_dist_threshold"]
        self.cpa_time_threshold = self.ga_params["cpa_time_threshold"]
        self.clearance_damping = max(self.ga_params["clearance_damping"], 1e-3)
        self.time_damping = max(self.ga_params["time_damping"], 1e-3)
        self.threat_target_weight = self.ga_params["threat_target_weight"]
        self.aim_zero_width = self.ga_params["aim_zero_width"]
        self.aim_small_peak = self.ga_params["aim_small_peak"]
        self.aim_med_peak = self.ga_params["aim_med_peak"]
        self.aim_large_peak = self.ga_params["aim_large_peak"]
        self.evade_close_d_max = self.ga_params["evade_close_d_max"]
        self.evade_mid_d_peak = self.ga_params["evade_mid_d_peak"]
        self.evade_soon_t_max = self.ga_params["evade_soon_t_max"]
        self.evade_later_t_peak = self.ga_params["evade_later_t_peak"]
        self.evade_lat_deadband = self.ga_params["evade_lat_deadband"]
        self.evade_lat_peak = self.ga_params["evade_lat_peak"]
        self.mine_safety_radius = self.ga_params["mine_safety_radius"]
        self.mine_trigger_radius = self.ga_params["mine_trigger_radius"]

        # shared per-step ship and target state
        self.ship_pos = np.zeros(2)
        self.ship_vel = np.zeros(2)
        self.heading_rad = 0.0
        self.closest_asteroid = None
        self.target_r0 = np.zeros(2)

        # FIS inputs
        self.theta_delta = 0.0
        self.bullet_time = 0.0
        self.target_dist = 0.0
        self.min_d_cpa = 0.0
        self.min_t_cpa = 0.0
        self.longitudinal_escape = 0.0
        self.lateral_escape = 0.0
        self.nearby_asteroids = 0

        # FIS outputs & control commands
        self.threat_level = 0.0
        self.fire = False
        self.aim_turn_rate = 0.0
        self.evade_turn_rate = 0.0
        self.thrust = 0.0
        self.turn_rate = 0.0
        self.drop_mine = False

        # Stage 2 FIS boundaries & arbitration
        self.btime_long_min = self.ga_params["btime_long_min"]
        self.btime_short_max = self.ga_params["btime_short_max"]
        self.aim_turn_z_half = self.ga_params["aim_turn_z_half"]
        self.aim_turn_small_peak = self.ga_params["aim_turn_small_peak"]
        self.aim_turn_med_peak = self.ga_params["aim_turn_med_peak"]
        self.aim_turn_large_start = self.ga_params["aim_turn_large_start"]
        self.evade_lon_deadband = self.ga_params["evade_lon_deadband"]
        self.ev_turn_z_half = self.ga_params["ev_turn_z_half"]
        self.thrust_z_half = self.ga_params["thrust_z_half"]
        self.thrust_small_peak = self.ga_params["thrust_small_peak"]
        self.thrust_large_start = self.ga_params["thrust_large_start"]
        self.evade_blend_floor = self.ga_params["evade_blend_floor"]
        self.turn_evade_floor = self.ga_params["turn_evade_floor"]
        self.lat_turn_floor = self.ga_params["lat_turn_floor"]
        self.braking_gain = self.ga_params["braking_gain"]
        
        self._reset_pvp_trackers()

        self.enemy_mine_lead_time = float(self.ga_params["enemy_mine_lead_time"])
        self.enemy_mine_close_d = float(self.ga_params["enemy_mine_close_d"])
        self.enemy_mine_mid_d = max(
            float(self.ga_params["enemy_mine_mid_d"]),
            self.enemy_mine_close_d + 30.0,
        )
        self.enemy_stalk_weight = float(self.ga_params["enemy_stalk_weight"])
        self.enemy_ship_buffer = float(self.ga_params["enemy_ship_buffer"])

        n_genes = len(self.GA_PARAM_NAMES)
        if chromosome is None:
            vals = list(self.DEFAULT_CHROMOSOME)
        else:
            vals = [float(x) for x in chromosome]
            if len(vals) < n_genes:
                vals.extend(self.DEFAULT_CHROMOSOME[len(vals):])
            elif len(vals) > n_genes:
                raise ValueError(f"Expected at most {n_genes} genes, got {len(vals)}")

        for name, val, (lo, hi) in zip(self.GA_PARAM_NAMES, vals, self.GA_PARAM_BOUNDS):
            setattr(self, name, _clamp(val, lo, hi))

        # build 5-node NumPy Mamdani FIS tree
        self._init_fis_tree()

    def _unpack_chromosome(self, chromosome: Optional[Sequence[float]]) -> Dict[str, float]:
        genes = self.BEST_CHROMOSOME if chromosome is None else chromosome
        if len(genes) != len(self.GA_PARAM_NAMES):
            raise ValueError(
                f"Expected chromosome of length {len(self.GA_PARAM_NAMES)}, got {len(genes)}"
            )
        return {name: float(val) for name, val in zip(self.GA_PARAM_NAMES, genes)}

    def _mine_to_obstacle(self, mine):
        base_radius = getattr(mine, "radius", 12.0)
        return SimpleNamespace(
            position=mine.position,
            velocity=(0.0, 0.0),
            radius=base_radius + self.mine_safety_radius,
        )

    def _safe_trimf(self, universe: np.ndarray, abc: Sequence[float]) -> np.ndarray:
        return _safe_trimf(universe, abc)

    def _init_fis_tree(self):
        cache = self._get_static_fis_cache()

        # --- 1. Threat FIS (Upstream Root Node) ---
        close_max = max(self.evade_close_d_max, 5.0)
        mid_peak = max(self.evade_mid_d_peak, close_max + 5.0)
        far_peak = max(mid_peak * 1.6, mid_peak + 40.0)
        self._d_max = far_peak * 1.5
        self._d_min = -120.0

        soon_max = max(self.evade_soon_t_max, 0.2)
        later_peak = max(self.evade_later_t_peak, soon_max + 0.2)
        self._t_max = max(self.max_lookahead, later_peak * 1.5, later_peak + 0.5)

        d_univ = np.linspace(self._d_min, self._d_max, 121)
        t_univ = np.linspace(0.0, self._t_max, 61)

        d_in_spec = _make_input_spec(
            d_univ,
            (
                _trapmf(d_univ, self._d_min, self._d_min, 0.0, close_max),
                _safe_trimf(d_univ, [close_max * 0.3, mid_peak, self._d_max]),
                _safe_trimf(d_univ, [mid_peak, self._d_max, self._d_max]),
            ),
        )
        t_in_spec = _make_input_spec(
            t_univ,
            (
                _trapmf(t_univ, 0.0, 0.0, soon_max * 0.45, soon_max),
                _safe_trimf(t_univ, [soon_max * 0.5, later_peak, self._t_max]),
                _safe_trimf(t_univ, [later_peak, self._t_max, self._t_max]),
            ),
        )

        self._threat_fis = FastMamdaniFIS(
            cache["threat_rules"],
            in_specs=(d_in_spec, t_in_spec),
            out_specs=(cache["threat_out_spec"],),
        )

        # --- 2. Aim FIS (7-set partitioned MFs) ---
        z_half = max(self.aim_zero_width, 0.015)
        s_peak = max(self.aim_small_peak, z_half + 0.03)
        m_peak = max(self.aim_med_peak, s_peak + 0.04)
        l_peak = max(self.aim_large_peak, m_peak + 0.05)
        outer = max(l_peak + 0.2, math.pi)
        s_inner = z_half * 0.5  # prevents NS/PS from contesting fire_out["Y"] at theta ≈ 0

        theta_univ = np.linspace(-outer, outer, 361)
        theta_in_spec = _make_input_spec(
            theta_univ,
            (
                _trapmf(theta_univ, -outer, -outer, -l_peak, -m_peak),
                _safe_trimf(theta_univ, [-l_peak, -m_peak, -s_peak]),
                _safe_trimf(theta_univ, [-m_peak, -s_peak, -s_inner]),
                _safe_trimf(theta_univ, [-z_half, 0.0, z_half]),
                _safe_trimf(theta_univ, [s_inner, s_peak, m_peak]),
                _safe_trimf(theta_univ, [s_peak, m_peak, l_peak]),
                _trapmf(theta_univ, m_peak, l_peak, outer, outer),
            ),
        )

        btime_univ = cache["btime_univ"]
        btime_long_min = _clamp(self.btime_long_min, 0.05, 3.5)
        btime_short_max = _clamp(self.btime_short_max, btime_long_min + 0.1, 3.9)
        btime_in_spec = _make_input_spec(
            btime_univ,
            (
                _safe_trimf(btime_univ, [0.0, 0.0, btime_short_max]),
                _safe_trimf(btime_univ, [btime_long_min, 4.0, 4.0]),
            ),
        )

        turn_univ = cache["turn_univ"]
        at_z = _clamp(self.aim_turn_z_half, 3.0, 40.0)
        at_s = _clamp(self.aim_turn_small_peak, at_z + 5.0, 90.0)
        at_m = _clamp(self.aim_turn_med_peak, at_s + 10.0, 140.0)
        at_l = _clamp(self.aim_turn_large_start, at_m + 10.0, 170.0)
        # Centroid of PL = [at_m, 180, 180] is (at_m + 360) / 3; precompute scale to hit full 180 deg/s
        self._aim_turn_scale = 180.0 / max((at_m + 360.0) / 3.0, 60.0)

        aim_turn_out_spec = _make_output_spec(
            turn_univ,
            (
                _safe_trimf(turn_univ, [-180.0, -180.0, -at_m]),
                _safe_trimf(turn_univ, [-at_l, -at_m, -at_s]),
                _safe_trimf(turn_univ, [-at_m, -at_s, 0.0]),
                _safe_trimf(turn_univ, [-at_z, 0.0, at_z]),
                _safe_trimf(turn_univ, [0.0, at_s, at_m]),
                _safe_trimf(turn_univ, [at_s, at_m, at_l]),
                _safe_trimf(turn_univ, [at_m, 180.0, 180.0]),
            ),
        )

        self._aim_fis = FastMamdaniFIS(
            cache["aim_rules"],
            in_specs=(theta_in_spec, btime_in_spec),
            out_specs=(aim_turn_out_spec, cache["fire_out_spec"]),
        )

        # --- 3. Evasion Maneuver FIS (Child of Threat FIS) ---
        lon_univ = cache["lon_univ"]
        lon_deadband = _clamp(self.evade_lon_deadband, 0.02, 0.8)
        lon_in_spec = _make_input_spec(
            lon_univ,
            (
                _safe_trimf(lon_univ, [-1.0, -1.0, 0.0]),
                _safe_trimf(lon_univ, [-lon_deadband, 0.0, lon_deadband]),
                _safe_trimf(lon_univ, [0.0, 1.0, 1.0]),
            ),
        )

        deadband = _clamp(self.evade_lat_deadband, 0.02, 0.4)
        lat_peak = _clamp(self.evade_lat_peak, deadband + 0.15, 1.0)
        self._lat_outer = 1.0

        lat_univ = cache["lat_univ"]
        lat_in_spec = _make_input_spec(
            lat_univ,
            (
                _trapmf(lat_univ, -1.0, -1.0, -lat_peak, 0.0),
                _safe_trimf(lat_univ, [-deadband, 0.0, deadband]),
                _trapmf(lat_univ, 0.0, lat_peak, 1.0, 1.0),
            ),
        )

        ev_turn_z = _clamp(self.ev_turn_z_half, 5.0, 120.0)
        ev_turn_out_spec = _make_output_spec(
            turn_univ,
            (
                _safe_trimf(turn_univ, [-180.0, -180.0, 0.0]),
                _safe_trimf(turn_univ, [-ev_turn_z, 0.0, ev_turn_z]),
                _safe_trimf(turn_univ, [0.0, 180.0, 180.0]),
            ),
        )

        thrust_univ = cache["thrust_univ"]
        th_z = _clamp(self.thrust_z_half, 10.0, 150.0)
        th_s = _clamp(self.thrust_small_peak, th_z + 20.0, 360.0)
        th_l = _clamp(self.thrust_large_start, th_s + 20.0, 460.0)
        th_s_outer = min(480.0, max(2.0 * th_s, th_l + 20.0))
        thrust_out_spec = _make_output_spec(
            thrust_univ,
            (
                _safe_trimf(thrust_univ, [-480.0, -480.0, -th_l]),
                _safe_trimf(thrust_univ, [-th_s_outer, -th_s, 0.0]),
                _safe_trimf(thrust_univ, [-th_z, 0.0, th_z]),
                _safe_trimf(thrust_univ, [0.0, th_s, th_s_outer]),
                _safe_trimf(thrust_univ, [th_l, 480.0, 480.0]),
            ),
        )

        self._evasion_fis = FastMamdaniFIS(
            cache["evasion_rules"],
            in_specs=(cache["threat_in_spec"], lon_in_spec, lat_in_spec),
            out_specs=(ev_turn_out_spec, thrust_out_spec),
        )

        # --- 4. Mine Deployment FIS (Child of Threat FIS, shared immutable instance) ---
        self._mine_fis = cache["mine_fis"]

        # --- 5. Enemy Awareness
        enemy_trap_univ = cache["enemy_trap_univ"]
        close_d = _clamp(self.enemy_mine_close_d, 30.0, 350.0)
        mid_d = _clamp(self.enemy_mine_mid_d, close_d + 30.0, 440.0)

        enemy_trap_spec = _make_input_spec(
            enemy_trap_univ,
            (
                _trapmf(enemy_trap_univ, 0.0, 0.0, close_d * 0.6, close_d),
                _safe_trimf(enemy_trap_univ, [close_d * 0.6, close_d, mid_d]),
                _trapmf(enemy_trap_univ, close_d, mid_d, 450.0, 450.0),
            ),
        )

        self._pvp_mine_fis = FastMamdaniFIS(
            cache["pvp_mine_rules"],
            in_specs=(enemy_trap_spec, cache["threat_in_spec"]),
            out_specs=(cache["pvp_mine_out_spec"],),
        )

    def _reset_pvp_trackers(self) -> None:
        self._last_sim_time: float = -1.0
        self._prev_mines_remaining: Optional[int] = None
        self._pending_mine_drop: Optional[Tuple[float, float, float]] = None
        self._owned_mines: List[Dict[str, Any]] = []
        self._recent_detonations: List[Dict[str, float]] = []
        self._prev_enemy_state: Dict[Any, Tuple[int, bool, float, float, float]] = {}

        # Read by GA trainer after scenario finishes
        self.confirmed_mine_kills: int = 0
        self.mine_proximity_score: float = 0.0

        # Per-tick FIS & steering inputs
        self.has_live_enemy: bool = False
        self.enemy_trap_dist: float = 450.0
        self.enemy_stalk_vec = np.zeros(2, dtype=float)

    def compute_enemy_awareness(
        self, ship_state, game_state
    ) -> Tuple[float, np.ndarray, np.ndarray]:
        """
        Computes enemy trap geometry, standoff repulsion, and mine-kill attribution.
        Returns (enemy_trap_dist, enemy_stalk_vec, enemy_repel_vec).
        """
        sim_time = float(getattr(game_state, "time", 0.0))
        if sim_time < self._last_sim_time:
            self._reset_pvp_trackers()
        self._last_sim_time = sim_time

        W, H = game_state.map_size
        half_W, half_H = W * 0.5, H * 0.5
        ship_x, ship_y = float(self.ship_pos[0]), float(self.ship_pos[1])
        my_id = getattr(ship_state, "id", None)
        my_team = getattr(ship_state, "team", None)

        # 1. Confirm whether last tick's drop_mine command actually spawned a mine
        curr_mines_rem = int(getattr(ship_state, "mines_remaining", 0))
        if (
            self._pending_mine_drop is not None
            and self._prev_mines_remaining is not None
            and curr_mines_rem < self._prev_mines_remaining
        ):
            mx, my, drop_t = self._pending_mine_drop
            self._owned_mines.append(
                {"x": mx, "y": my, "drop_time": drop_t, "seen": False, "blast_radius": 150.0}
            )
        self._pending_mine_drop = None
        self._prev_mines_remaining = curr_mines_rem

        # 2. Detect detonations of our owned mines
        active_mines = getattr(game_state, "mines", ())
        still_active: List[Dict[str, Any]] = []
        just_detonated: List[Dict[str, float]] = []
        used_mine_indices = set()

        for om in self._owned_mines:
            match_r_sq = 36.0 if om["seen"] else 400.0  # 20 px tolerance on spawn tick
            best_idx = -1
            best_d_sq = match_r_sq

            for m_idx, m in enumerate(active_mines):
                if m_idx in used_mine_indices:
                    continue
                mdx = (m.position[0] - om["x"] + half_W) % W - half_W
                mdy = (m.position[1] - om["y"] + half_H) % H - half_H
                d_sq = mdx * mdx + mdy * mdy
                if d_sq <= best_d_sq:
                    best_d_sq = d_sq
                    best_idx = m_idx

            age = sim_time - om["drop_time"]
            if best_idx >= 0:
                used_mine_indices.add(best_idx)
                m = active_mines[best_idx]
                om["x"] = float(m.position[0])
                om["y"] = float(m.position[1])
                om["seen"] = True
                om["blast_radius"] = float(getattr(m, "blast_radius", om["blast_radius"]))
                still_active.append(om)
            elif om["seen"] or age >= 2.75:
                det = {"x": om["x"], "y": om["y"], "t": sim_time, "blast_radius": om["blast_radius"]}
                just_detonated.append(det)
                self._recent_detonations.append(det)
            elif age < 0.25:
                still_active.append(om)

        self._owned_mines = still_active
        self._recent_detonations = [
            d for d in self._recent_detonations if (sim_time - d["t"]) <= 0.15
        ]

        # 3. Collect enemy ships and evaluate trap geometry + kill attribution
        ships = getattr(game_state, "ships", ())
        tau = _clamp(float(self.enemy_mine_lead_time), 0.0, 3.0)
        buffer_r = max(float(self.enemy_ship_buffer), 20.0)
        has_mine_ready = (
            curr_mines_rem > 0 and float(getattr(ship_state, "mine_cooldown", 0.0)) <= 0.0
        )

        best_trap_dist = 450.0
        stalk_x, stalk_y = 0.0, 0.0
        repel_x, repel_y = 0.0, 0.0
        live_enemies: List[Tuple[float, float]] = []
        detonation_targets: List[Tuple[float, float]] = []
        curr_enemy_state: Dict[Any, Tuple[int, bool, float, float, float]] = {}

        for idx, other in enumerate(ships):
            other_id = getattr(other, "id", None)
            other_team = getattr(other, "team", None)
            if my_team is not None and other_team is not None:
                if other_team == my_team:
                    continue
            elif my_id is not None and other_id is not None:
                if other_id == my_id:
                    continue
            else:
                if (
                    abs(other.position[0] - ship_x) < 1e-3
                    and abs(other.position[1] - ship_y) < 1e-3
                ):
                    continue

            key = other_id if other_id is not None else (other_team if other_team is not None else idx)
            ox, oy = float(other.position[0]), float(other.position[1])
            ovx, ovy = float(other.velocity[0]), float(other.velocity[1])
            orad = float(getattr(other, "radius", 20.0))
            lives = int(getattr(other, "lives", 1))
            alive = bool(getattr(other, "alive", lives > 0))
            respawning = bool(getattr(other, "is_respawning", False))

            curr_enemy_state[key] = (lives if alive else 0, respawning, ox, oy, orad)

            # Check for life loss on an existing enemy ship
            prev = self._prev_enemy_state.get(key)
            if prev is not None:
                prev_lives, prev_respawn, prev_x, prev_y, prev_rad = prev
                lost_life = (
                    (lives < prev_lives)
                    or (not alive and prev_lives > 0)
                    or (respawning and not prev_respawn and prev_lives > 0)
                )
                if lost_life:
                    detonation_targets.append((prev_x, prev_y))
                    if self._was_killed_by_our_mine(prev_x, prev_y, prev_rad, W, H):
                        self.confirmed_mine_kills += 1

            if not alive or lives <= 0 or respawning:
                continue

            live_enemies.append((ox, oy))
            detonation_targets.append((ox, oy))

            # Predicted trap displacement at t = tau
            pred_x = (ox + ovx * tau) % W
            pred_y = (oy + ovy * tau) % H
            pdx = (pred_x - ship_x + half_W) % W - half_W
            pdy = (pred_y - ship_y + half_H) % H - half_H
            pred_dist = math.hypot(pdx, pdy)

            if pred_dist < best_trap_dist:
                best_trap_dist = pred_dist
                if pred_dist > 1e-3:
                    stalk_x = pdx / pred_dist
                    stalk_y = pdy / pred_dist

            # Mild standoff repulsion when we cannot mine (avoids getting mined ourselves)
            if not has_mine_ready:
                cdx = (ox - ship_x + half_W) % W - half_W
                cdy = (oy - ship_y + half_H) % H - half_H
                curr_dist = math.hypot(cdx, cdy)
                if 1e-3 < curr_dist < buffer_r:
                    push = (buffer_r - curr_dist) / buffer_r
                    repel_x -= (cdx / curr_dist) * push * 0.08
                    repel_y -= (cdy / curr_dist) * push * 0.08

        # Also catch final-life deaths if Kessler removes the dead ship from game_state.ships
        for key, prev in self._prev_enemy_state.items():
            if key not in curr_enemy_state:
                prev_lives, _, prev_x, prev_y, prev_rad = prev
                if prev_lives > 0:
                    detonation_targets.append((prev_x, prev_y))
                    if self._was_killed_by_our_mine(prev_x, prev_y, prev_rad, W, H):
                        self.confirmed_mine_kills += 1

        self._prev_enemy_state = curr_enemy_state

        # Dense shaping: reward detonations close to live or just-killed enemies
        for det in just_detonated:
            if not detonation_targets:
                continue
            min_det_d = min(
                math.hypot(
                    (ex - det["x"] + half_W) % W - half_W,
                    (ey - det["y"] + half_H) % H - half_H,
                )
                for ex, ey in detonation_targets
            )
            if min_det_d < 320.0:
                self.mine_proximity_score += max(0.0, 1.0 - min_det_d / 320.0)

        self.has_live_enemy = bool(live_enemies)
        self.enemy_trap_dist = best_trap_dist
        self.enemy_stalk_vec = np.array([stalk_x, stalk_y], dtype=float)
        return best_trap_dist, self.enemy_stalk_vec, np.array([repel_x, repel_y], dtype=float)

    def _was_killed_by_our_mine(
        self, ex: float, ey: float, enemy_radius: float, W: float, H: float
    ) -> bool:
        half_W, half_H = W * 0.5, H * 0.5
        for det in self._recent_detonations:
            dx = (ex - det["x"] + half_W) % W - half_W
            dy = (ey - det["y"] + half_H) % H - half_H
            # Blast radius + ship radius + 1-tick motion tolerance
            hit_r = det["blast_radius"] + enemy_radius + 35.0
            if dx * dx + dy * dy <= hit_r * hit_r:
                return True
        return False

    def evaluate_fis_tree(self) -> Tuple[float, bool, float, float, bool, float]:
        """
        Cascades the 5-node FIS tree:
          Threat FIS -> (Evasion FIS, Mine FIS, PvP Mine FIS), alongside Aim FIS.
        """
        (threat_raw,) = self._threat_fis.compute(
            (
                _clamp(self.min_d_cpa, self._d_min, self._d_max),
                _clamp(self.min_t_cpa, 0.0, self._t_max),
            )
        )
        threat_level = _clamp(threat_raw, 0.0, 1.0)

        aim_turn, fire_val = self._aim_fis.compute(
            (
                _clamp(self.theta_delta, -math.pi, math.pi),
                _clamp(self.bullet_time, 0.0, 4.0),
            )
        )
        fire_cmd = fire_val >= 0.5

        evade_turn, thrust_cmd = self._evasion_fis.compute(
            (
                threat_level,
                _clamp(self.longitudinal_escape, -1.0, 1.0),
                _clamp(self.lateral_escape, -1.0, 1.0),
            )
        )

        (mine_val,) = self._mine_fis.compute(
            (
                threat_level,
                _clamp(float(self.nearby_asteroids), 0.0, 8.0),
            )
        )
        self._ast_mine_cmd = mine_val >= 0.5

        if self.has_live_enemy:
            (pvp_mine_val,) = self._pvp_mine_fis.compute(
                (
                    _clamp(self.enemy_trap_dist, 0.0, 450.0),
                    threat_level,
                )
            )
            self._pvp_mine_cmd = pvp_mine_val >= 0.5
        else:
            self._pvp_mine_cmd = False

        mine_cmd = self._ast_mine_cmd or self._pvp_mine_cmd
        return aim_turn, fire_cmd, evade_turn, thrust_cmd, mine_cmd, threat_level

    def compute_aim_intercept(self, ship_state, game_state, bullet_speed: float = 800.0):
        asteroids = game_state.asteroids if hasattr(game_state, "asteroids") else game_state["asteroids"]
        if not asteroids:
            self.closest_asteroid = None
            return 4.0, 0.0

        # Read fresh ship state directly (supports both object attributes and dicts)
        ship_pos = ship_state.position if hasattr(ship_state, "position") else ship_state["position"]
        ship_vel = ship_state.velocity if hasattr(ship_state, "velocity") else ship_state["velocity"]
        heading_deg = ship_state.heading if hasattr(ship_state, "heading") else ship_state["heading"]

        ship_pos_x, ship_pos_y = float(ship_pos[0]), float(ship_pos[1])
        ship_vel_x, ship_vel_y = float(ship_vel[0]), float(ship_vel[1])
        heading_rad = math.radians(float(heading_deg))

        # Always recompute closest asteroid fresh with unwrapped Euclidean distance
        closest_asteroid = None
        min_dist = float("inf")
        best_dx = 0.0
        best_dy = 0.0

        for a in asteroids:
            pos = a.position if hasattr(a, "position") else a["position"]
            dx = float(pos[0]) - ship_pos_x
            dy = float(pos[1]) - ship_pos_y
            curr_dist = math.hypot(dx, dy)
            if curr_dist < min_dist:
                min_dist = curr_dist
                closest_asteroid = a
                best_dx = dx
                best_dy = dy

        # Keep cached fields updated for downstream helpers, without reading stale values
        self.closest_asteroid = closest_asteroid
        self.target_dist = min_dist
        self.target_r0 = np.array([best_dx, best_dy], dtype=float)

        vel = closest_asteroid.velocity if hasattr(closest_asteroid, "velocity") else closest_asteroid["velocity"]
        ast_vx, ast_vy = float(vel[0]), float(vel[1])

        dt = 1.0 / 30.0
        # Advance relative position by 1 tick to match next-frame bullet spawn
        r0_x = best_dx + (ast_vx - ship_vel_x) * dt
        r0_y = best_dy + (ast_vy - ship_vel_y) * dt

        r0_sq = r0_x * r0_x + r0_y * r0_y
        a_term = (ast_vx * ast_vx + ast_vy * ast_vy) - (bullet_speed * bullet_speed)
        b_term = 2.0 * (r0_x * ast_vx + r0_y * ast_vy)
        disc = b_term * b_term - 4.0 * a_term * r0_sq

        two_pi = 2.0 * math.pi
        if disc < 0.0 or abs(a_term) < 1e-6:
            my_theta1 = math.atan2(r0_y, r0_x)
            theta_delta = (my_theta1 - heading_rad + math.pi) % two_pi - math.pi
            bt = math.sqrt(r0_sq) / bullet_speed
            return min(bt, 4.0), theta_delta

        sqrt_disc = math.sqrt(disc)
        denom = 2.0 * a_term
        t1 = (-b_term + sqrt_disc) / denom
        t2 = (-b_term - sqrt_disc) / denom

        if t1 > t2:
            bullet_time = t2 if t2 >= 0.0 else t1
        else:
            bullet_time = t1 if t1 >= 0.0 else t2

        if bullet_time < 0.0:
            bullet_time = math.sqrt(r0_sq) / bullet_speed

        rel_intrcpt_x = r0_x + ast_vx * bullet_time
        rel_intrcpt_y = r0_y + ast_vy * bullet_time

        my_theta1 = math.atan2(rel_intrcpt_y, rel_intrcpt_x)
        theta_delta = (my_theta1 - heading_rad + math.pi) % two_pi - math.pi

        return min(bullet_time, 4.0), theta_delta

    def has_opportunistic_shot(
        self,
        game_state,
        forward_vec: np.ndarray,
        bullet_speed: float = 800.0,
        max_time: float = 1.2,
    ) -> bool:
        """True if firing along current heading will hit any asteroid within max_time inside map bounds."""
        asteroids = game_state.asteroids
        if not asteroids:
            return False

        W, H = game_state.map_size
        vb_x = float(forward_vec[0]) * bullet_speed
        vb_y = float(forward_vec[1]) * bullet_speed
        ship_x = float(self.ship_pos[0])
        ship_y = float(self.ship_pos[1])
        ship_vx = float(self.ship_vel[0])
        ship_vy = float(self.ship_vel[1])
        dt = 1.0 / 30.0
        spawn_x = ship_x + ship_vx * dt
        spawn_y = ship_y + ship_vy * dt

        for ast in asteroids:
            pos = ast.position
            vel = ast.velocity
            avx, avy = vel[0], vel[1]
            r0_x = (pos[0] - ship_x) + (avx - ship_vx) * dt
            r0_y = (pos[1] - ship_y) + (avy - ship_vy) * dt
            vr_x = avx - vb_x
            vr_y = avy - vb_y
            vr_sq = vr_x * vr_x + vr_y * vr_y
            if vr_sq < 1e-6:
                continue

            t_hit = -(r0_x * vr_x + r0_y * vr_y) / vr_sq
            if 0.0 <= t_hit <= max_time:
                bx = spawn_x + vb_x * t_hit
                by = spawn_y + vb_y * t_hit
                if not (0.0 <= bx <= W and 0.0 <= by <= H):
                    continue
                mx = r0_x + vr_x * t_hit
                my = r0_y + vr_y * t_hit
                thresh = ast.radius * 0.85
                if mx * mx + my * my <= thresh * thresh:
                    return True
        return False

    def compute_cpa(
        self, ship, asteroid, map_size, max_lookahead=None
    ) -> Tuple[float, float, np.ndarray, np.ndarray, np.ndarray, float]:
        """
        Computes radius-aware threat kinematics.
        Returns (t_threat, d_cpa, r0, closest_offset, v_rel, safety_radius).
        """
        if max_lookahead is None:
            max_lookahead = self.max_lookahead

        W, H = map_size
        half_W = W * 0.5
        half_H = H * 0.5
        dx = (asteroid.position[0] - float(self.ship_pos[0]) + half_W) % W - half_W
        dy = (asteroid.position[1] - float(self.ship_pos[1]) + half_H) % H - half_H
        r0 = np.array([dx, dy], dtype=float)
        r0_sq = dx * dx + dy * dy
        curr_dist = math.sqrt(r0_sq)

        vx = asteroid.velocity[0] - float(self.ship_vel[0])
        vy = asteroid.velocity[1] - float(self.ship_vel[1])
        v_rel = np.array([vx, vy], dtype=float)
        v_rel_sq = vx * vx + vy * vy
        r_dot_v = dx * vx + dy * vy

        ast_rad = float(asteroid.radius)
        safety_radius = (
            float(ship.radius)
            + ast_rad
            + self.safety_margin_ratio * ast_rad
            + self.safety_margin_px
        )

        if v_rel_sq < 1e-6:
            d_cpa = curr_dist - safety_radius
            t_threat = 0.0 if d_cpa <= 0.0 else float("inf")
            return t_threat, d_cpa, r0, r0, v_rel, safety_radius

        t_cpa_raw = -r_dot_v / v_rel_sq
        t_cpa = _clamp(t_cpa_raw, 0.0, max_lookahead)
        off_x = dx + vx * t_cpa
        off_y = dy + vy * t_cpa
        closest_offset = np.array([off_x, off_y], dtype=float)
        d_cpa = math.hypot(off_x, off_y) - safety_radius

        if curr_dist <= safety_radius:
            return 0.0, curr_dist - safety_radius, r0, closest_offset, v_rel, safety_radius

        if r_dot_v >= 0.0:
            return float("inf"), d_cpa, r0, closest_offset, v_rel, safety_radius

        c = r0_sq - safety_radius * safety_radius
        disc = r_dot_v * r_dot_v - v_rel_sq * c
        if disc >= 0.0:
            t_entry = (-r_dot_v - math.sqrt(disc)) / v_rel_sq
            if 0.0 <= t_entry <= max_lookahead:
                ray_x = dx + vx * t_cpa_raw
                ray_y = dy + vy * t_cpa_raw
                closest_ray = np.array([ray_x, ray_y], dtype=float)
                d_perp = math.hypot(ray_x, ray_y)
                return float(t_entry), d_perp - safety_radius, r0, closest_ray, v_rel, safety_radius

        return t_cpa, d_cpa, r0, closest_offset, v_rel, safety_radius

    def _compute_escape_push(
        self,
        r0: np.ndarray,
        closest_offset: np.ndarray,
        v_rel: np.ndarray,
        safety_radius: float,
        forward_vec: np.ndarray,
    ) -> np.ndarray:
        vx, vy = float(v_rel[0]), float(v_rel[1])
        ox, oy = float(closest_offset[0]), float(closest_offset[1])
        rx, ry = float(r0[0]), float(r0[1])
        v_norm = math.hypot(vx, vy)
        off_norm = math.hypot(ox, oy)
        r_dot_v = rx * vx + ry * vy

        if r_dot_v < 0.0 and v_norm > 1e-3 and off_norm < self.headon_tangent_ratio * safety_radius:
            px, py = -vy / v_norm, vx / v_norm
            if off_norm > 1e-3:
                ref_x, ref_y = -ox, -oy
            else:
                svx, svy = float(self.ship_vel[0]), float(self.ship_vel[1])
                if math.hypot(svx, svy) > 10.0:
                    ref_x, ref_y = svx, svy
                else:
                    ref_x, ref_y = float(forward_vec[0]), float(forward_vec[1])
            if px * ref_x + py * ref_y < 0.0:
                px, py = -px, -py
            return np.array([px, py], dtype=float)

        if off_norm > 1e-3:
            inv = -1.0 / off_norm
            return np.array([ox * inv, oy * inv], dtype=float)

        r_norm = math.hypot(rx, ry)
        if r_norm > 1e-3:
            inv = -1.0 / r_norm
            return np.array([rx * inv, ry * inv], dtype=float)

        svx, svy = float(self.ship_vel[0]), float(self.ship_vel[1])
        vel_norm = math.hypot(svx, svy)
        if vel_norm > 1e-3:
            inv = 1.0 / vel_norm
            return np.array([svx * inv, svy * inv], dtype=float)

        return forward_vec.copy()

    def compute_avoidance_inputs(
        self, ship_state: Dict, game_state: Dict
    ) -> Tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
        ship_x = float(ship_state.position[0])
        ship_y = float(ship_state.position[1])
        ship_vx = float(ship_state.velocity[0])
        ship_vy = float(ship_state.velocity[1])
        self.ship_pos = np.array([ship_x, ship_y], dtype=float)
        self.ship_vel = np.array([ship_vx, ship_vy], dtype=float)

        heading_rad = math.radians(ship_state.heading)
        self.heading_rad = heading_rad
        fwd_x = math.cos(heading_rad)
        fwd_y = math.sin(heading_rad)
        left_x = -fwd_y
        left_y = fwd_x

        W, H = game_state.map_size
        half_W = W * 0.5
        half_H = H * 0.5
        ship_radius = float(ship_state.radius)
        ship_speed = math.hypot(ship_vx, ship_vy)
        max_lookahead = self.max_lookahead
        clearance_damping = self.clearance_damping
        time_damping = self.time_damping
        threat_target_weight = self.threat_target_weight
        mine_trigger_radius = self.mine_trigger_radius
        mine_safety_radius = self.mine_safety_radius

        repel_x = 0.0
        repel_y = 0.0
        inf = float("inf")
        min_d_cpa = inf
        min_t_cpa = inf
        max_threat_urgency = -1.0

        repel_d_thresh = max(self.cpa_dist_threshold, self.evade_mid_d_peak)
        repel_t_thresh = max(self.cpa_time_threshold, self.evade_later_t_peak)

        best_target = None
        best_target_dist = inf
        best_r0_x = 0.0
        best_r0_y = 0.0
        best_target_score = -inf
        nearby_asteroids = 0

        for ast in game_state.asteroids:
            pos = ast.position
            vel = ast.velocity
            raw_dx = pos[0] - ship_x
            raw_dy = pos[1] - ship_y
            is_direct = abs(raw_dx) < half_W and abs(raw_dy) < half_H
            if is_direct:
                dx = raw_dx
                dy = raw_dy
            else:
                dx = (raw_dx + half_W) % W - half_W
                dy = (raw_dy + half_H) % H - half_H
            r0_sq = dx * dx + dy * dy
            curr_dist = math.sqrt(r0_sq)

            if curr_dist <= mine_trigger_radius:
                nearby_asteroids += 1

            vx = vel[0] - ship_vx
            vy = vel[1] - ship_vy
            v_rel_sq = vx * vx + vy * vy
            r_dot_v = dx * vx + dy * vy

            ast_rad = float(ast.radius)
            safety_radius = (
                ship_radius + ast_rad + self.safety_margin_ratio * ast_rad + self.safety_margin_px
            )

            if v_rel_sq < 1e-6:
                d_cpa = curr_dist - safety_radius
                t_threat = 0.0 if d_cpa <= 0.0 else inf
                off_x, off_y = dx, dy
            elif curr_dist <= safety_radius:
                # already inside safety buffer: push directly away from current center
                t_threat = 0.0
                d_cpa = curr_dist - safety_radius
                off_x, off_y = dx, dy
            else:
                t_cpa_raw = -r_dot_v / v_rel_sq
                t_cpa = (
                    0.0
                    if t_cpa_raw <= 0.0
                    else (max_lookahead if t_cpa_raw >= max_lookahead else t_cpa_raw)
                )
                off_x = dx + vx * t_cpa
                off_y = dy + vy * t_cpa
                d_cpa = math.hypot(off_x, off_y) - safety_radius

                if r_dot_v >= 0.0:
                    t_threat = inf
                else:
                    c = r0_sq - safety_radius * safety_radius
                    disc = r_dot_v * r_dot_v - v_rel_sq * c
                    if disc >= 0.0:
                        t_entry = (-r_dot_v - math.sqrt(disc)) / v_rel_sq
                        if 0.0 <= t_entry <= max_lookahead:
                            off_x = dx + vx * t_cpa_raw
                            off_y = dy + vy * t_cpa_raw
                            d_cpa = math.hypot(off_x, off_y) - safety_radius
                            t_threat = t_entry
                        else:
                            t_threat = t_cpa
                    else:
                        t_threat = t_cpa

            d_pos = d_cpa if d_cpa > 0.0 else 0.0
            obs_urgency = 1.0 / ((d_pos + 12.0) * (t_threat + 0.25))
            if d_cpa <= 0.0:
                obs_urgency *= 1.5
            if obs_urgency > max_threat_urgency:
                max_threat_urgency = obs_urgency
                min_d_cpa = d_cpa
                min_t_cpa = t_threat

            in_repel_window = d_cpa < repel_d_thresh and t_threat < repel_t_thresh

            # Non-toroidal target scoring & cached displacement for compute_aim_intercept
            raw_dist = curr_dist if is_direct else math.hypot(raw_dx, raw_dy)
            threat_bonus = 0.0
            if in_repel_window and is_direct:
                threat_bonus = threat_target_weight / (t_threat + time_damping)
                if d_cpa <= 0.0:
                    threat_bonus *= 1.5
            target_score = (1.0 / (raw_dist + 1.0)) + threat_bonus
            if target_score > best_target_score:
                best_target_score = target_score
                best_target = ast
                best_target_dist = raw_dist
                best_r0_x = raw_dx
                best_r0_y = raw_dy

            if in_repel_window or d_cpa <= 0.0:
                v_norm = math.sqrt(v_rel_sq)
                off_norm = math.hypot(off_x, off_y)
                if r_dot_v < 0.0 and v_norm > 1e-3 and off_norm < 0.25 * safety_radius:
                    px = -vy / v_norm
                    py = vx / v_norm
                    if off_norm > 1e-3:
                        ref_x, ref_y = -off_x, -off_y
                    elif ship_speed > 10.0:
                        ref_x, ref_y = ship_vx, ship_vy
                    else:
                        ref_x, ref_y = fwd_x, fwd_y
                    if px * ref_x + py * ref_y < 0.0:
                        px, py = -px, -py
                elif off_norm > 1e-3:
                    inv = -1.0 / off_norm
                    px, py = off_x * inv, off_y * inv
                elif curr_dist > 1e-3:
                    inv = -1.0 / curr_dist
                    px, py = dx * inv, dy * inv
                elif ship_speed > 1e-3:
                    inv = 1.0 / ship_speed
                    px, py = ship_vx * inv, ship_vy * inv
                else:
                    px, py = fwd_x, fwd_y

                repel_urgency = 1.0 / ((d_pos + clearance_damping) * (t_threat + time_damping))
                if d_cpa <= 0.0:
                    repel_urgency *= 2.0
                repel_x += px * repel_urgency
                repel_y += py * repel_urgency

        # Treat active deployed mines as high-priority exclusion zones
        mines = getattr(game_state, "mines", ())
        if mines:
            mine_repel_dist = repel_d_thresh if repel_d_thresh > 120.0 else 120.0
            vx = -ship_vx
            vy = -ship_vy
            v_rel_sq = ship_vx * ship_vx + ship_vy * ship_vy
            v_norm = ship_speed
            half_clr = clearance_damping * 0.5

            for mine in mines:
                pos = mine.position
                dx = (pos[0] - ship_x + half_W) % W - half_W
                dy = (pos[1] - ship_y + half_H) % H - half_H
                r0_sq = dx * dx + dy * dy
                curr_dist = math.sqrt(r0_sq)
                r_dot_v = dx * vx + dy * vy

                eff_rad = float(getattr(mine, "radius", 12.0)) + mine_safety_radius
                safety_radius = ship_radius + eff_rad + 0.15 * eff_rad + 4.0

                if v_rel_sq < 1e-6:
                    d_cpa = curr_dist - safety_radius
                    t_threat = 0.0 if d_cpa <= 0.0 else inf
                    off_x, off_y = dx, dy
                else:
                    t_cpa_raw = -r_dot_v / v_rel_sq
                    t_cpa = 0.0 if t_cpa_raw <= 0.0 else (max_lookahead if t_cpa_raw >= max_lookahead else t_cpa_raw)
                    off_x = dx + vx * t_cpa
                    off_y = dy + vy * t_cpa
                    d_cpa = math.hypot(off_x, off_y) - safety_radius

                    if curr_dist <= safety_radius:
                        t_threat = 0.0
                        d_cpa = curr_dist - safety_radius
                    elif r_dot_v >= 0.0:
                        t_threat = inf
                    else:
                        c = r0_sq - safety_radius * safety_radius
                        disc = r_dot_v * r_dot_v - v_rel_sq * c
                        if disc >= 0.0:
                            t_entry = (-r_dot_v - math.sqrt(disc)) / v_rel_sq
                            if 0.0 <= t_entry <= max_lookahead:
                                off_x = dx + vx * t_cpa_raw
                                off_y = dy + vy * t_cpa_raw
                                d_cpa = math.hypot(off_x, off_y) - safety_radius
                                t_threat = t_entry
                            else:
                                t_threat = t_cpa
                        else:
                            t_threat = t_cpa

                d_pos = d_cpa if d_cpa > 0.0 else 0.0
                mine_obs_urgency = 1.5 / ((d_pos + 12.0) * (t_threat + 0.25))
                if d_cpa <= 0.0:
                    mine_obs_urgency *= 2.0
                if mine_obs_urgency > max_threat_urgency:
                    max_threat_urgency = mine_obs_urgency
                    min_d_cpa = d_cpa
                    min_t_cpa = t_threat

                if (d_cpa < mine_repel_dist and t_threat < max_lookahead) or d_cpa <= 0.0:
                    off_norm = math.hypot(off_x, off_y)
                    if r_dot_v < 0.0 and v_norm > 1e-3 and off_norm < 0.25 * safety_radius:
                        px = -vy / v_norm
                        py = vx / v_norm
                        if off_norm > 1e-3:
                            ref_x, ref_y = -off_x, -off_y
                        elif ship_speed > 10.0:
                            ref_x, ref_y = ship_vx, ship_vy
                        else:
                            ref_x, ref_y = fwd_x, fwd_y
                        if px * ref_x + py * ref_y < 0.0:
                            px, py = -px, -py
                    elif off_norm > 1e-3:
                        inv = -1.0 / off_norm
                        px, py = off_x * inv, off_y * inv
                    elif curr_dist > 1e-3:
                        inv = -1.0 / curr_dist
                        px, py = dx * inv, dy * inv
                    elif ship_speed > 1e-3:
                        inv = 1.0 / ship_speed
                        px, py = ship_vx * inv, ship_vy * inv
                    else:
                        px, py = fwd_x, fwd_y

                    mine_urgency = 5.0 / ((d_pos + half_clr) * (t_threat + 0.25))
                    repel_x += px * mine_urgency
                    repel_y += py * mine_urgency

        self.closest_asteroid = best_target
        self.target_dist = best_target_dist if best_target is not None else 0.0
        self.target_r0 = np.array([best_r0_x, best_r0_y], dtype=float)
        self.nearby_asteroids = nearby_asteroids

        return (
            min_d_cpa,
            min_t_cpa,
            np.array([repel_x, repel_y], dtype=float),
            np.array([fwd_x, fwd_y], dtype=float),
            np.array([left_x, left_y], dtype=float),
        )

    def actions(self, ship_state: Dict, game_state: Dict) -> Tuple[float, float, bool, bool]:
        min_d_cpa, min_t_cpa, repel_vec, forward_vec, left_vec = self.compute_avoidance_inputs(
            ship_state, game_state
        )
        _, enemy_stalk_vec, enemy_repel_vec = self.compute_enemy_awareness(
            ship_state, game_state
        )
        repel_vec = repel_vec + enemy_repel_vec

        has_obstacles = bool(game_state.asteroids) or bool(getattr(game_state, "mines", ()))
        self.min_d_cpa = min_d_cpa if has_obstacles else self._d_max
        self.min_t_cpa = min_t_cpa if has_obstacles else self._t_max

        rx, ry = float(repel_vec[0]), float(repel_vec[1])
        repel_norm = math.hypot(rx, ry)
        ex, ey = (rx / repel_norm, ry / repel_norm) if repel_norm > 1e-6 else (0.0, 0.0)

        fx, fy = float(forward_vec[0]), float(forward_vec[1])
        lx, ly = float(left_vec[0]), float(left_vec[1])
        self.longitudinal_escape = ex * fx + ey * fy
        raw_lat = ex * lx + ey * ly

        self.bullet_time, self.theta_delta = self.compute_aim_intercept(ship_state, game_state)

        if self.longitudinal_escape > 0.05:
            self.lateral_escape = raw_lat
        elif self.longitudinal_escape < -0.05:
            self.lateral_escape = -raw_lat
        else:
            self.lateral_escape = abs(raw_lat) if self.theta_delta >= 0.0 else -abs(raw_lat)

        (
            self.aim_turn_rate,
            fire_cmd,
            self.evade_turn_rate,
            thrust_cmd,
            _,
            self.threat_level,
        ) = self.evaluate_fis_tree()

        blend_floor = _clamp(self.evade_blend_floor, 0.0, 0.70)
        evasion_blend = _clamp(
            (self.threat_level - blend_floor) / max(0.80 - blend_floor, 0.10),
            0.0,
            1.0,
        )

        lat_floor = _clamp(self.lat_turn_floor, 0.0, 0.70)
        lateral_turn_need = _clamp(
            (abs(raw_lat) - lat_floor) / max(0.80 - lat_floor, 0.10),
            0.0,
            1.0,
        )
        turn_floor = _clamp(self.turn_evade_floor, 0.0, 0.65)
        turn_evasion_weight = (
            _clamp(
                (evasion_blend - turn_floor) / max(0.75 - turn_floor, 0.10),
                0.0,
                1.0,
            )
            * lateral_turn_need
        )

        scaled_aim_turn = self.aim_turn_rate * self._aim_turn_scale
        scaled_evade_turn = self.evade_turn_rate * self.evade_turn_scale
        blended_turn_rate = (
            (1.0 - turn_evasion_weight) * scaled_aim_turn
            + turn_evasion_weight * scaled_evade_turn
        )
        turn_lo, turn_hi = ship_state.turn_rate_range
        self.turn_rate = _clamp(blended_turn_rate, turn_lo, turn_hi)

        # Proportional, velocity-aware escape thrust
        thrust_lo, thrust_hi = ship_state.thrust_range
        svx, svy = float(self.ship_vel[0]), float(self.ship_vel[1])
        forward_speed = svx * fx + svy * fy
        escape_speed = svx * ex + svy * ey

        if evasion_blend > 0.0 and repel_norm > 1e-6:
            target_spd = max(self.evade_target_speed, 20.0)
            speed_scale = _clamp((target_spd - escape_speed) / target_spd, 0.0, 1.5)
            evade_exp = max(self.evade_thrust_exp, 0.1)
            evade_gain = (evasion_blend ** evade_exp) * self.evade_thrust_scale
            active_thrust = thrust_cmd * evade_gain * speed_scale
        else:
            active_thrust = 0.0

        has_mine_ready = (
            ship_state.mines_remaining > 0 and ship_state.mine_cooldown <= 0.0
        )
        enemy_repel_norm = math.hypot(float(enemy_repel_vec[0]), float(enemy_repel_vec[1]))
        enemy_repel_thrust = 0.0
        if enemy_repel_norm > 1e-6:
            er_long = (
                float(enemy_repel_vec[0]) * fx + float(enemy_repel_vec[1]) * fy
            ) / enemy_repel_norm
            push_scale = _clamp(enemy_repel_norm / 0.08, 0.0, 1.0)
            enemy_repel_thrust = (1.0 - evasion_blend) * push_scale * er_long * thrust_hi

        stalk_thrust = 0.0
        if (
            self.has_live_enemy
            and has_mine_ready
            and enemy_repel_norm <= 1e-6
            and self.enemy_trap_dist > 0.7 * self.enemy_mine_close_d
        ):
            stalk_long = float(enemy_stalk_vec[0]) * fx + float(enemy_stalk_vec[1]) * fy
            stalk_thrust = (1.0 - evasion_blend) * self.enemy_stalk_weight * stalk_long * thrust_hi

        braking_gain = max(self.braking_gain, 0.0)
        braking_thrust = -braking_gain * forward_speed * (1.0 - evasion_blend)
        self.thrust = _clamp(
            active_thrust + enemy_repel_thrust + stalk_thrust + braking_thrust,
            thrust_lo,
            thrust_hi,
        )

        can_shoot = bool(game_state.asteroids) and ship_state.can_fire
        opportunistic = (
            self.has_opportunistic_shot(game_state, forward_vec)
            if (can_shoot and not fire_cmd)
            else False
        )
        self.fire = bool(can_shoot and (fire_cmd or opportunistic))

        ship_speed = math.hypot(svx, svy)
        self.drop_mine = bool(
            has_mine_ready
            and (
                (self._ast_mine_cmd and ship_speed >= 50.0)
                or self._pvp_mine_cmd
            )
        )
        if self.drop_mine:
            self._pending_mine_drop = (
                float(self.ship_pos[0]),
                float(self.ship_pos[1]),
                float(getattr(game_state, "time", 0.0)),
            )

        return self.thrust, self.turn_rate, self.fire, self.drop_mine

    @property
    def name(self) -> str:
        return "Dion Controller"