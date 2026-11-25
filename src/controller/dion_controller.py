# -*- coding: utf-8 -*-
# Copyright © 2022 Thales. All Rights Reserved.
# NOTICE: This file is subject to the license agreement defined in file 'LICENSE', which is part of
# this source code package.

from kesslergame import KesslerController
from types import SimpleNamespace
from typing import Dict, Optional, Sequence, Tuple

import math
import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
from pathlib import Path
import sys

_ROOT_DIR = Path(__file__).resolve().parent.parent
_CTRL_DIR = Path(__file__).resolve().parent
for _p in (str(_ROOT_DIR), str(_CTRL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from controller.fis_rules import (
        build_aim_fis_rules,
        build_evasion_fis_rules,
        build_mine_fis_rules,
        build_threat_fis_rules,
    )
except ImportError:
    from fis_rules import (
        build_aim_fis_rules,
        build_evasion_fis_rules,
        build_mine_fis_rules,
        build_threat_fis_rules,
    )


class DionController(KesslerController):
    GA_PARAM_NAMES = (
        "max_lookahead",
        "cpa_dist_threshold",
        "cpa_time_threshold",
        "clearance_damping",
        "time_damping",
        "threat_target_weight",
        "aim_zero_width",
        "aim_small_peak",
        "aim_large_peak",
        "evade_close_d_max",
        "evade_mid_d_peak",
        "evade_soon_t_max",
        "evade_later_t_peak",
        "evade_lat_deadband",
        "evade_lat_peak",
        "mine_safety_radius",
        "mine_trigger_radius",
    )

    DEFAULT_CHROMOSOME = (
        4.0,     # max_lookahead
        120.0,   # cpa_dist_threshold
        2.5,     # cpa_time_threshold
        10.0,    # clearance_damping
        0.5,     # time_damping
        12.0,    # threat_target_weight
        0.26,    # aim_zero_width
        0.55,    # aim_small_peak
        1.4,     # aim_large_peak
        55.0,    # evade_close_d_max
        110.0,   # evade_mid_d_peak
        1.2,     # evade_soon_t_max
        2.4,     # evade_later_t_peak
        0.12,    # evade_lat_deadband
        0.85,    # evade_lat_peak
        80.0,    # mine_safety_radius
        150.0,   # mine_trigger_radius
    )

    GA_PARAM_BOUNDS = (
        (2.2, 8.0),    # max_lookahead (keep >= 2.2s so Threat FIS sees incoming rocks in time)
        (10.0, 200.0), # cpa_dist_threshold
        (0.8, 6.0),    # cpa_time_threshold
        (1.0, 50.0),   # clearance_damping
        (0.05, 2.0),   # time_damping
        (0.0, 25.0),   # threat_target_weight
        (0.05, 0.8),   # aim_zero_width
        (0.15, 1.2),   # aim_small_peak
        (0.4, 2.5),    # aim_large_peak
        (15.0, 140.0), # evade_close_d_max
        (30.0, 220.0), # evade_mid_d_peak
        (0.3, 3.0),    # evade_soon_t_max
        (0.8, 5.0),    # evade_later_t_peak
        (0.02, 0.4),   # evade_lat_deadband
        (0.2, 1.0),    # evade_lat_peak (matches normalized [-1, 1] lateral_escape)
        (10.0, 150.0), # mine_safety_radius
        (60.0, 300.0), # mine_trigger_radius
    )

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

        # build 4-node Mamdani FIS tree
        self._init_fis_tree()

    def _unpack_chromosome(self, chromosome: Optional[Sequence[float]]) -> Dict[str, float]:
        genes = self.DEFAULT_CHROMOSOME if chromosome is None else chromosome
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

    def _safe_trimf(self, universe: np.ndarray, abc: Sequence[float]):
        a, b, c = sorted(float(v) for v in abc)
        return fuzz.trimf(universe, [a, b, c])

    def _init_fis_tree(self):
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
        threat_univ = np.linspace(0.0, 1.0, 41)

        d_var = ctrl.Antecedent(d_univ, "min_d_cpa")
        t_var = ctrl.Antecedent(t_univ, "min_t_cpa")
        threat_out = ctrl.Consequent(threat_univ, "threat_level")

        # Trapezoidal shoulder: all collision courses (d_cpa <= 0) get full 1.0 membership
        d_var["N"] = fuzz.trapmf(d_univ, [self._d_min, self._d_min, 0.0, close_max])
        d_var["M"] = self._safe_trimf(d_univ, [close_max * 0.3, mid_peak, self._d_max])
        d_var["F"] = self._safe_trimf(d_univ, [mid_peak, self._d_max, self._d_max])

        # Trapezoidal shoulder: imminent impacts (< 45% of soon_max) get full 1.0 urgency
        t_var["S"] = fuzz.trapmf(t_univ, [0.0, 0.0, soon_max * 0.45, soon_max])
        t_var["M"] = self._safe_trimf(t_univ, [soon_max * 0.5, later_peak, self._t_max])
        t_var["L"] = self._safe_trimf(t_univ, [later_peak, self._t_max, self._t_max])

        threat_out["L"] = self._safe_trimf(threat_univ, [0.0, 0.0, 0.30])
        threat_out["M"] = self._safe_trimf(threat_univ, [0.15, 0.45, 0.75])
        threat_out["H"] = self._safe_trimf(threat_univ, [0.55, 0.90, 1.0])

        self._threat_sim = ctrl.ControlSystemSimulation(
            ctrl.ControlSystem(build_threat_fis_rules(d_var, t_var, threat_out))
        )

        # --- 2. Aim FIS (Pruned to 5 MFs for angle, 2 for bullet_time) ---
        z_half = max(self.aim_zero_width, 0.05)
        s_peak = max(self.aim_small_peak, z_half + 0.05)
        outer = max(self.aim_large_peak + 0.4, math.pi)
        l_peak = min(max(self.aim_large_peak, s_peak + 0.1), outer - 0.05)

        theta_univ = np.linspace(-outer, outer, 121)
        btime_univ = np.linspace(0.0, 4.0, 41)
        turn_univ = np.linspace(-180.0, 180.0, 91)
        fire_univ = np.linspace(0.0, 1.0, 21)

        theta_var = ctrl.Antecedent(theta_univ, "theta_delta")
        btime_var = ctrl.Antecedent(btime_univ, "bullet_time")
        aim_turn_out = ctrl.Consequent(turn_univ, "aim_turn_rate")
        fire_out = ctrl.Consequent(fire_univ, "fire")

        theta_var["NL"] = fuzz.trapmf(theta_univ, [-outer, -outer, -l_peak, -s_peak])
        theta_var["NS"] = self._safe_trimf(theta_univ, [-l_peak, -s_peak, 0.0])
        theta_var["Z"] = self._safe_trimf(theta_univ, [-z_half, 0.0, z_half])
        theta_var["PS"] = self._safe_trimf(theta_univ, [0.0, s_peak, l_peak])
        theta_var["PL"] = fuzz.trapmf(theta_univ, [s_peak, l_peak, outer, outer])

        btime_var["S"] = self._safe_trimf(btime_univ, [0.0, 0.0, 1.5])
        btime_var["L"] = self._safe_trimf(btime_univ, [1.0, 4.0, 4.0])

        aim_turn_out["NL"] = self._safe_trimf(turn_univ, [-180.0, -180.0, -90.0])
        aim_turn_out["NS"] = self._safe_trimf(turn_univ, [-120.0, -45.0, 0.0])
        aim_turn_out["Z"] = self._safe_trimf(turn_univ, [-15.0, 0.0, 15.0])
        aim_turn_out["PS"] = self._safe_trimf(turn_univ, [0.0, 45.0, 120.0])
        aim_turn_out["PL"] = self._safe_trimf(turn_univ, [90.0, 180.0, 180.0])

        fire_out["N"] = self._safe_trimf(fire_univ, [0.0, 0.0, 0.5])
        fire_out["Y"] = self._safe_trimf(fire_univ, [0.5, 1.0, 1.0])

        self._aim_sim = ctrl.ControlSystemSimulation(
            ctrl.ControlSystem(build_aim_fis_rules(theta_var, btime_var, aim_turn_out, fire_out))
        )

        # --- 3. Evasion Maneuver FIS (Child of Threat FIS, 3 MFs each) ---
        deadband = float(np.clip(self.evade_lat_deadband, 0.02, 0.4))
        lat_peak = float(np.clip(self.evade_lat_peak, deadband + 0.15, 1.0))
        self._lat_outer = 1.0

        threat_in_ev = ctrl.Antecedent(threat_univ, "threat_level")
        lon_univ = np.linspace(-1.0, 1.0, 101)
        lat_univ = np.linspace(-1.0, 1.0, 101)
        thrust_univ = np.linspace(-480.0, 480.0, 61)

        lon_var = ctrl.Antecedent(lon_univ, "longitudinal_escape")
        lat_var = ctrl.Antecedent(lat_univ, "lateral_escape")
        ev_turn_out = ctrl.Consequent(turn_univ, "evade_turn_rate")
        thrust_out = ctrl.Consequent(thrust_univ, "thrust")

        for label, pts in [("L", [0.0, 0.0, 0.35]), ("M", [0.2, 0.5, 0.8]), ("H", [0.65, 1.0, 1.0])]:
            threat_in_ev[label] = self._safe_trimf(threat_univ, pts)

        lon_var["N"] = self._safe_trimf(lon_univ, [-1.0, -1.0, 0.0])
        lon_var["Z"] = self._safe_trimf(lon_univ, [-0.15, 0.0, 0.15])
        lon_var["P"] = self._safe_trimf(lon_univ, [0.0, 1.0, 1.0])

        # Trapezoidal shoulders prevent membership dropping to 0 at lateral_escape = +/-1.0
        lat_var["N"] = fuzz.trapmf(lat_univ, [-1.0, -1.0, -lat_peak, 0.0])
        lat_var["Z"] = self._safe_trimf(lat_univ, [-deadband, 0.0, deadband])
        lat_var["P"] = fuzz.trapmf(lat_univ, [0.0, lat_peak, 1.0, 1.0])

        ev_turn_out["N"] = self._safe_trimf(turn_univ, [-180.0, -180.0, 0.0])
        ev_turn_out["Z"] = self._safe_trimf(turn_univ, [-20.0, 0.0, 20.0])
        ev_turn_out["P"] = self._safe_trimf(turn_univ, [0.0, 180.0, 180.0])

        thrust_out["NL"] = self._safe_trimf(thrust_univ, [-480.0, -480.0, -240.0])
        thrust_out["NS"] = self._safe_trimf(thrust_univ, [-280.0, -140.0, 0.0])
        thrust_out["Z"]  = self._safe_trimf(thrust_univ, [-40.0, 0.0, 40.0])
        thrust_out["PS"] = self._safe_trimf(thrust_univ, [0.0, 140.0, 280.0])
        thrust_out["PL"] = self._safe_trimf(thrust_univ, [240.0, 480.0, 480.0])

        self._evasion_sim = ctrl.ControlSystemSimulation(
            ctrl.ControlSystem(build_evasion_fis_rules(threat_in_ev, lon_var, lat_var, ev_turn_out, thrust_out))
        )

        # --- 4. Mine Deployment FIS (Child of Threat FIS) ---
        threat_in_mine = ctrl.Antecedent(threat_univ, "threat_level")
        nearby_univ = np.linspace(0.0, 8.0, 41)
        mine_univ = np.linspace(0.0, 1.0, 21)

        nearby_var = ctrl.Antecedent(nearby_univ, "nearby_asteroids")
        mine_out = ctrl.Consequent(mine_univ, "drop_mine")

        for label, pts in [("L", [0.0, 0.0, 0.35]), ("M", [0.2, 0.5, 0.8]), ("H", [0.65, 1.0, 1.0])]:
            threat_in_mine[label] = self._safe_trimf(threat_univ, pts)

        nearby_var["FEW"] = self._safe_trimf(nearby_univ, [0.0, 0.0, 2.0])
        nearby_var["SOME"] = self._safe_trimf(nearby_univ, [1.0, 2.5, 4.0])
        nearby_var["MANY"] = self._safe_trimf(nearby_univ, [3.0, 8.0, 8.0])

        mine_out["N"] = self._safe_trimf(mine_univ, [0.0, 0.0, 0.5])
        mine_out["Y"] = self._safe_trimf(mine_univ, [0.5, 1.0, 1.0])

        self._mine_sim = ctrl.ControlSystemSimulation(
            ctrl.ControlSystem(build_mine_fis_rules(threat_in_mine, nearby_var, mine_out))
        )

    def evaluate_fis_tree(self) -> Tuple[float, bool, float, float, bool, float]:
        """
        Cascades the 4-node FIS tree:
          Threat FIS -> (Evasion FIS, Mine FIS), alongside Aim FIS.
        """
        # 1. Upstream Threat FIS
        self._threat_sim.input["min_d_cpa"] = float(
            np.clip(self.min_d_cpa, self._d_min, self._d_max)
        )
        self._threat_sim.input["min_t_cpa"] = float(
            np.clip(self.min_t_cpa, 0.0, self._t_max)
        )
        self._threat_sim.compute()
        threat_level = float(np.clip(self._threat_sim.output.get("threat_level", 0.0), 0.0, 1.0))

        # 2. Aim FIS
        self._aim_sim.input["theta_delta"] = float(np.clip(self.theta_delta, -math.pi, math.pi))
        self._aim_sim.input["bullet_time"] = float(np.clip(self.bullet_time, 0.0, 4.0))
        self._aim_sim.compute()
        aim_turn = float(self._aim_sim.output.get("aim_turn_rate", 0.0))
        fire_cmd = bool(self._aim_sim.output.get("fire", 0.0) >= 0.5)

        # 3. Downstream Evasion FIS
        self._evasion_sim.input["threat_level"] = threat_level
        self._evasion_sim.input["longitudinal_escape"] = float(np.clip(self.longitudinal_escape, -1.0, 1.0))
        self._evasion_sim.input["lateral_escape"] = float(np.clip(self.lateral_escape, -1.0, 1.0))
        self._evasion_sim.compute()
        evade_turn = float(self._evasion_sim.output.get("evade_turn_rate", 0.0))
        thrust_cmd = float(self._evasion_sim.output.get("thrust", 0.0))

        # 4. Downstream Mine FIS
        self._mine_sim.input["threat_level"] = threat_level
        self._mine_sim.input["nearby_asteroids"] = float(np.clip(self.nearby_asteroids, 0.0, 8.0))
        self._mine_sim.compute()
        mine_cmd = bool(self._mine_sim.output.get("drop_mine", 0.0) >= 0.5)

        return aim_turn, fire_cmd, evade_turn, thrust_cmd, mine_cmd, threat_level

    def compute_aim_intercept(self, ship_state, game_state, bullet_speed: float = 800.0):
        if not game_state.asteroids:
            return 4.0, 0.0

        W, H = game_state.map_size
        ship_pos_x, ship_pos_y = self.ship_pos
        closest_asteroid = self.closest_asteroid
        min_dist = self.target_dist

        if closest_asteroid is None:
            min_dist = float("inf")
            for a in game_state.asteroids:
                dx = a.position[0] - ship_pos_x #+ W / 2.0) % W - W / 2.0
                dy = a.position[1] - ship_pos_y #+ H / 2.0) % H - H / 2.0
                curr_dist = math.hypot(dx, dy)
                if curr_dist < min_dist:
                    min_dist = curr_dist
                    closest_asteroid = a
                    self.target_r0 = np.array([dx, dy], dtype=float)
            self.closest_asteroid = closest_asteroid
            self.target_dist = min_dist

        asteroid_ship_x, asteroid_ship_y = -self.target_r0
        asteroid_ship_theta = math.atan2(asteroid_ship_y, asteroid_ship_x)
        asteroid_direction = math.atan2(closest_asteroid.velocity[1], closest_asteroid.velocity[0])
        cos_my_theta2 = math.cos(asteroid_ship_theta - asteroid_direction)

        asteroid_vel = math.hypot(closest_asteroid.velocity[0], closest_asteroid.velocity[1])
        denom = 2.0 * (asteroid_vel ** 2 - bullet_speed ** 2)
        b_term = 2.0 * min_dist * asteroid_vel * cos_my_theta2
        targ_det = b_term ** 2 - (2.0 * denom * (min_dist ** 2))

        if targ_det < 0.0 or abs(denom) < 1e-6:
            # Fallback: aim directly at wrapped offset instead of returning (0, 0)
            my_theta1 = math.atan2(self.target_r0[1], self.target_r0[0])
            theta_delta = (my_theta1 - self.heading_rad + math.pi) % (2.0 * math.pi) - math.pi
            return min(min_dist / bullet_speed, 4.0), theta_delta

        sqrt_det = math.sqrt(targ_det)
        intrcpt1 = (b_term + sqrt_det) / denom
        intrcpt2 = (b_term - sqrt_det) / denom

        if intrcpt1 > intrcpt2:
            bullet_time = intrcpt2 if intrcpt2 >= 0.0 else intrcpt1
        else:
            bullet_time = intrcpt1 if intrcpt1 >= 0.0 else intrcpt2

        if bullet_time < 0.0:
            bullet_time = min_dist / bullet_speed

        # Use wrapped relative vector target_r0 and account for 1-frame ship/asteroid motion
        dt = 1.0 / 30.0
        rel_intrcpt_x = (
            self.target_r0[0]
            + closest_asteroid.velocity[0] * (bullet_time + dt)
            - self.ship_vel[0] * dt
        )
        rel_intrcpt_y = (
            self.target_r0[1]
            + closest_asteroid.velocity[1] * (bullet_time + dt)
            - self.ship_vel[1] * dt
        )

        my_theta1 = math.atan2(rel_intrcpt_y, rel_intrcpt_x)
        theta_delta = (my_theta1 - self.heading_rad + math.pi) % (2.0 * math.pi) - math.pi

        return bullet_time, theta_delta

    def has_opportunistic_shot(
        self,
        game_state,
        forward_vec: np.ndarray,
        bullet_speed: float = 800.0,
        max_time: float = 1.2,
    ) -> bool:
        """True if firing along current heading will hit any asteroid within max_time."""
        if not game_state.asteroids:
            return False

        W, H = game_state.map_size
        v_bullet = forward_vec * bullet_speed
        dt = 1.0 / 30.0

        for ast in game_state.asteroids:
            # can't shoot by wrapping-around
            dx = ast.position[0] - self.ship_pos[0] #+ W / 2.0) % W - W / 2.0
            dy = ast.position[1] - self.ship_pos[1] #+ H / 2.0) % H - H / 2.0
            v_ast = np.array(ast.velocity, dtype=float)
            # Account for 1-frame spawn delay
            r0 = np.array([dx, dy], dtype=float) + (v_ast - self.ship_vel) * dt
            v_rel = v_ast - v_bullet
            v_rel_sq = float(np.dot(v_rel, v_rel))
            if v_rel_sq < 1e-6:
                continue

            t_hit = -float(np.dot(r0, v_rel)) / v_rel_sq
            if 0.0 <= t_hit <= max_time:
                miss_dist = float(np.linalg.norm(r0 + v_rel * t_hit))
                if miss_dist <= ast.radius * 0.85:
                    return True
        return False

    def compute_cpa(
        self, ship, asteroid, map_size, max_lookahead=None
    ) -> Tuple[float, float, np.ndarray, np.ndarray, np.ndarray, float]:
        """
        Computes radius-aware threat kinematics.
        Returns (t_threat, d_cpa, r0, closest_offset, v_rel, safety_radius).
        When on a collision course, t_threat is exact Time-to-Impact with the
        safety envelope rather than center-to-center t_cpa.
        """
        if max_lookahead is None:
            max_lookahead = self.max_lookahead

        W, H = map_size
        dx = (asteroid.position[0] - self.ship_pos[0] + W / 2.0) % W - W / 2.0
        dy = (asteroid.position[1] - self.ship_pos[1] + H / 2.0) % H - H / 2.0
        r0 = np.array([dx, dy], dtype=float)
        r0_sq = float(np.dot(r0, r0))
        curr_dist = math.sqrt(r0_sq)

        v_rel = np.array(asteroid.velocity, dtype=float) - self.ship_vel
        v_rel_sq = float(np.dot(v_rel, v_rel))
        r_dot_v = float(np.dot(r0, v_rel))

        # Scale margin slightly with asteroid radius so large rocks trigger earlier
        safety_radius = float(ship.radius + asteroid.radius) + 0.15 * float(asteroid.radius) + 4.0

        if v_rel_sq < 1e-6:
            d_cpa = curr_dist - safety_radius
            t_threat = 0.0 if d_cpa <= 0.0 else float("inf")
            return t_threat, d_cpa, r0, r0, v_rel, safety_radius

        t_cpa_raw = -r_dot_v / v_rel_sq
        t_cpa = float(np.clip(t_cpa_raw, 0.0, max_lookahead))
        closest_offset = r0 + v_rel * t_cpa
        dist_cpa = float(np.linalg.norm(closest_offset))
        d_cpa = dist_cpa - safety_radius

        # Already inside safety envelope (includes newly deployed mines)
        if curr_dist <= safety_radius:
            return 0.0, curr_dist - safety_radius, r0, closest_offset, v_rel, safety_radius

        # Outside safety envelope and actively moving apart: not an imminent threat
        if r_dot_v >= 0.0:
            return float("inf"), d_cpa, r0, closest_offset, v_rel, safety_radius

        # Closing: exact ray-circle entry time into safety_radius
        c = r0_sq - safety_radius * safety_radius
        disc = r_dot_v * r_dot_v - v_rel_sq * c
        if disc >= 0.0:
            t_entry = (-r_dot_v - math.sqrt(disc)) / v_rel_sq
            if 0.0 <= t_entry <= max_lookahead:
                closest_ray = r0 + v_rel * t_cpa_raw
                d_perp = float(np.linalg.norm(closest_ray))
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
        """
        Computes a unit repulsion direction. Forces a perpendicular sidestep for
        closing near-head-on trajectories, while pushing radially outward when
        already moving away (e.g., clearing a newly dropped mine).
        """
        v_norm = float(np.linalg.norm(v_rel))
        off_norm = float(np.linalg.norm(closest_offset))
        r_dot_v = float(np.dot(r0, v_rel))

        # Only sidestep perpendicularly when actively closing near head-on
        if r_dot_v < 0.0 and v_norm > 1e-3 and off_norm < 0.25 * safety_radius:
            perp = np.array([-v_rel[1], v_rel[0]], dtype=float) / v_norm
            if off_norm > 1e-3:
                ref_vec = -closest_offset
            elif float(np.linalg.norm(self.ship_vel)) > 10.0:
                ref_vec = self.ship_vel
            else:
                ref_vec = forward_vec
            return perp if float(np.dot(perp, ref_vec)) >= 0.0 else -perp

        if off_norm > 1e-3:
            return -closest_offset / off_norm

        r_norm = float(np.linalg.norm(r0))
        if r_norm > 1e-3:
            return -r0 / r_norm

        vel_norm = float(np.linalg.norm(self.ship_vel))
        if vel_norm > 1e-3:
            return self.ship_vel / vel_norm

        return forward_vec.copy()

    def compute_avoidance_inputs(
        self, ship_state: Dict, game_state: Dict
    ) -> Tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
        self.ship_pos = np.array(ship_state.position, dtype=float)
        self.ship_vel = np.array(ship_state.velocity, dtype=float)
        self.heading_rad = math.radians(ship_state.heading)
        forward_vec = np.array([math.cos(self.heading_rad), math.sin(self.heading_rad)])
        left_vec = np.array([-math.sin(self.heading_rad), math.cos(self.heading_rad)])

        repel_vec = np.zeros(2)
        min_d_cpa = float("inf")
        min_t_cpa = float("inf")
        max_threat_urgency = -1.0

        # Ensure repel_vec covers the Threat FIS medium/high active region
        repel_d_thresh = max(self.cpa_dist_threshold, self.evade_mid_d_peak)
        repel_t_thresh = max(self.cpa_time_threshold, self.evade_later_t_peak)

        best_target = None
        best_target_dist = float("inf")
        best_target_r0 = np.zeros(2)
        best_target_score = -float("inf")
        nearby_asteroids = 0

        for ast in game_state.asteroids:
            t_threat, d_cpa, r0, closest_offset, v_rel, safety_radius = self.compute_cpa(
                ship_state, ast, game_state.map_size
            )

            curr_dist = float(np.linalg.norm(r0))
            if curr_dist <= self.mine_trigger_radius:
                nearby_asteroids += 1

            # Rank Threat FIS input by smooth combined urgency (clearance + TTI)
            obs_urgency = 1.0 / ((max(d_cpa, 0.0) + 12.0) * (t_threat + 0.25))
            if d_cpa <= 0.0:
                obs_urgency *= 1.5
            if obs_urgency > max_threat_urgency:
                max_threat_urgency = obs_urgency
                min_d_cpa = d_cpa
                min_t_cpa = t_threat

            # Target scoring: prioritize colliding/imminent incoming asteroids
            threat_bonus = 0.0
            if d_cpa < repel_d_thresh and t_threat < repel_t_thresh:
                threat_bonus = self.threat_target_weight / (t_threat + self.time_damping)
                if d_cpa <= 0.0:
                    threat_bonus *= 1.5
            target_score = (1.0 / (curr_dist + 1.0)) + threat_bonus
            if target_score > best_target_score:
                best_target_score = target_score
                best_target = ast
                best_target_dist = curr_dist
                best_target_r0 = r0

            if (d_cpa < repel_d_thresh and t_threat < repel_t_thresh) or d_cpa <= 0.0:
                push_dir = self._compute_escape_push(
                    r0, closest_offset, v_rel, safety_radius, forward_vec
                )
                repel_urgency = 1.0 / (
                    (max(d_cpa, 0.0) + self.clearance_damping) * (t_threat + self.time_damping)
                )
                if d_cpa <= 0.0:
                    repel_urgency *= 2.0
                repel_vec += push_dir * repel_urgency

        # Treat active deployed mines as high-priority exclusion zones
        mine_repel_dist = max(repel_d_thresh, 120.0)
        for mine in getattr(game_state, "mines", ()):
            mine_obs = self._mine_to_obstacle(mine)
            t_threat, d_cpa, r0, closest_offset, v_rel, safety_radius = self.compute_cpa(
                ship_state, mine_obs, game_state.map_size
            )
            mine_obs_urgency = 1.5 / ((max(d_cpa, 0.0) + 12.0) * (t_threat + 0.25))
            if d_cpa <= 0.0:
                mine_obs_urgency *= 2.0
            if mine_obs_urgency > max_threat_urgency:
                max_threat_urgency = mine_obs_urgency
                min_d_cpa = d_cpa
                min_t_cpa = t_threat

            if (d_cpa < mine_repel_dist and t_threat < self.max_lookahead) or d_cpa <= 0.0:
                push_dir = self._compute_escape_push(
                    r0, closest_offset, v_rel, safety_radius, forward_vec
                )
                mine_urgency = 5.0 / (
                    (max(d_cpa, 0.0) + self.clearance_damping * 0.5) * (t_threat + 0.25)
                )
                repel_vec += push_dir * mine_urgency

        self.closest_asteroid = best_target
        self.target_dist = best_target_dist if best_target is not None else 0.0
        self.target_r0 = best_target_r0
        self.nearby_asteroids = nearby_asteroids

        return min_d_cpa, min_t_cpa, repel_vec, forward_vec, left_vec

    def actions(self, ship_state: Dict, game_state: Dict) -> Tuple[float, float, bool, bool]:
        min_d_cpa, min_t_cpa, repel_vec, forward_vec, left_vec = self.compute_avoidance_inputs(
            ship_state, game_state
        )

        has_obstacles = bool(game_state.asteroids) or bool(getattr(game_state, "mines", ()))
        self.min_d_cpa = min_d_cpa if has_obstacles else self._d_max
        self.min_t_cpa = min_t_cpa if has_obstacles else self._t_max

        repel_norm = float(np.linalg.norm(repel_vec))
        escape_dir = (repel_vec / repel_norm) if repel_norm > 1e-6 else np.zeros(2)
        self.longitudinal_escape = float(np.dot(escape_dir, forward_vec))
        raw_lat = float(np.dot(escape_dir, left_vec))

        self.bullet_time, self.theta_delta = self.compute_aim_intercept(ship_state, game_state)

        # Nearest-axis lateral escape: align nose (forward thrust) OR tail (reverse thrust),
        # cutting max evasion rotation from 180 deg down to 90 deg.
        if self.longitudinal_escape > 0.05:
            self.lateral_escape = raw_lat
        elif self.longitudinal_escape < -0.05:
            self.lateral_escape = -raw_lat
        else:
            # Escape is ~90 deg off nose: rotate toward the side that also brings us closer to target
            self.lateral_escape = abs(raw_lat) if self.theta_delta >= 0.0 else -abs(raw_lat)

        (
            self.aim_turn_rate,
            fire_cmd,
            self.evade_turn_rate,
            thrust_cmd,
            mine_cmd,
            self.threat_level,
        ) = self.evaluate_fis_tree()

        # Deadzone the Low-threat centroid floor
        evasion_blend = float(np.clip((self.threat_level - 0.25) / 0.55, 0.0, 1.0))

        # Decoupled turn arbitration:
        # Keep aiming while thrusting forward/backward along escape_dir. Only hand turn
        # authority to evasion when threat is high AND escape is nearly perpendicular.
        lateral_turn_need = float(np.clip((abs(raw_lat) - 0.35) / 0.45, 0.0, 1.0))
        turn_evasion_weight = float(
            np.clip((evasion_blend - 0.20) / 0.55, 0.0, 1.0) * lateral_turn_need
        )

        # Compensate for Mamdani centroid ceiling (120 -> 180 deg/s, 400 -> 480 px/s^2)
        scaled_evade_turn = self.evade_turn_rate * 1.5
        blended_turn_rate = (
            (1.0 - turn_evasion_weight) * self.aim_turn_rate
            + turn_evasion_weight * scaled_evade_turn
        )
        self.turn_rate = float(np.clip(blended_turn_rate, *ship_state.turn_rate_range))

        # Apply evasion thrust immediately (even while aiming/shooting)
        active_thrust = (thrust_cmd * 1.2) if (evasion_blend > 0.0 and repel_norm > 1e-6) else 0.0
        forward_speed = float(np.dot(self.ship_vel, forward_vec))
        braking_thrust = -1.2 * forward_speed * (1.0 - evasion_blend)
        self.thrust = float(np.clip(active_thrust + braking_thrust, *ship_state.thrust_range))

        # Fire on primary target OR opportunistically on any rock crossing our sights mid-dodge
        opportunistic = (
            self.has_opportunistic_shot(game_state, forward_vec)
            if (not fire_cmd and turn_evasion_weight > 0.15)
            else False
        )
        self.fire = bool(
            game_state.asteroids and ship_state.can_fire and (fire_cmd or opportunistic)
        )

        ship_speed = float(np.linalg.norm(self.ship_vel))
        self.drop_mine = bool(
            mine_cmd
            and ship_speed >= 75.0
            and ship_state.mine_cooldown <= 0.0
            and ship_state.mines_remaining > 0
        )

        return self.thrust, self.turn_rate, self.fire, self.drop_mine

    @property
    def name(self) -> str:
        return "Dion Controller"