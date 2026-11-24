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
        self.max_lookahead = self.ga_params["max_lookahead"]
        self.cpa_dist_threshold = self.ga_params["cpa_dist_threshold"]
        self.cpa_time_threshold = self.ga_params["cpa_time_threshold"]
        self.clearance_damping = self.ga_params["clearance_damping"]
        self.time_damping = self.ga_params["time_damping"]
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

        soon_max = max(self.evade_soon_t_max, 0.1)
        later_peak = max(self.evade_later_t_peak, soon_max + 0.2)
        self._t_max = max(later_peak * 1.6, self.max_lookahead)

        d_univ = np.linspace(-close_max, self._d_max, 81)
        t_univ = np.linspace(0.0, self._t_max, 61)
        threat_univ = np.linspace(0.0, 1.0, 41)

        d_var = ctrl.Antecedent(d_univ, "min_d_cpa")
        t_var = ctrl.Antecedent(t_univ, "min_t_cpa")
        threat_out = ctrl.Consequent(threat_univ, "threat_level")

        d_var["N"] = self._safe_trimf(d_univ, [-close_max, -close_max, close_max])
        d_var["M"] = self._safe_trimf(d_univ, [close_max * 0.5, mid_peak, far_peak])
        d_var["F"] = self._safe_trimf(d_univ, [mid_peak, far_peak, self._d_max])

        t_var["S"] = self._safe_trimf(t_univ, [0.0, 0.0, soon_max])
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

        theta_univ = np.linspace(-outer, outer, 121)
        btime_univ = np.linspace(0.0, 4.0, 41)
        turn_univ = np.linspace(-180.0, 180.0, 91)
        fire_univ = np.linspace(0.0, 1.0, 21)

        theta_var = ctrl.Antecedent(theta_univ, "theta_delta")
        btime_var = ctrl.Antecedent(btime_univ, "bullet_time")
        aim_turn_out = ctrl.Consequent(turn_univ, "aim_turn_rate")
        fire_out = ctrl.Consequent(fire_univ, "fire")

        theta_var["NL"] = self._safe_trimf(theta_univ, [-outer, -outer, -s_peak])
        theta_var["NS"] = self._safe_trimf(theta_univ, [-outer, -s_peak, 0.0])
        theta_var["Z"] = self._safe_trimf(theta_univ, [-z_half, 0.0, z_half])
        theta_var["PS"] = self._safe_trimf(theta_univ, [0.0, s_peak, outer])
        theta_var["PL"] = self._safe_trimf(theta_univ, [s_peak, outer, outer])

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
        lon_univ = np.linspace(-1.0, 1.0, 41)
        lat_univ = np.linspace(-1.0, 1.0, 41)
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

        lat_var["N"] = self._safe_trimf(lat_univ, [-1.0, -lat_peak, 0.0])
        lat_var["Z"] = self._safe_trimf(lat_univ, [-deadband, 0.0, deadband])
        lat_var["P"] = self._safe_trimf(lat_univ, [0.0, lat_peak, 1.0])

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

    def evaluate_fis_tree(self) -> Tuple[float, bool, float, float, bool]:
        """
        Cascades the 4-node FIS tree:
          Threat FIS -> (Evasion FIS, Mine FIS), alongside Aim FIS.
        """
        # 1. Upstream Threat FIS
        self._threat_sim.input["min_d_cpa"] = float(
            np.clip(self.min_d_cpa, -self.evade_close_d_max, self._d_max)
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
            return 0.0, 0.0

        ship_pos_x, ship_pos_y = self.ship_pos
        closest_asteroid = self.closest_asteroid
        min_dist = self.target_dist

        if closest_asteroid is None:
            min_dist = float("inf")
            for a in game_state.asteroids:
                curr_dist = math.hypot(ship_pos_x - a.position[0], ship_pos_y - a.position[1])
                if curr_dist < min_dist:
                    min_dist = curr_dist
                    closest_asteroid = a
                    self.target_r0 = np.array([a.position[0] - ship_pos_x, a.position[1] - ship_pos_y])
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
            return 0.0, 0.0

        sqrt_det = math.sqrt(targ_det)
        intrcpt1 = (b_term + sqrt_det) / denom
        intrcpt2 = (b_term - sqrt_det) / denom

        if intrcpt1 > intrcpt2:
            bullet_time = intrcpt2 if intrcpt2 >= 0.0 else intrcpt1
        else:
            bullet_time = intrcpt1 if intrcpt1 >= 0.0 else intrcpt2

        intrcpt_x = closest_asteroid.position[0] + closest_asteroid.velocity[0] * (bullet_time + 1.0 / 30.0)
        intrcpt_y = closest_asteroid.position[1] + closest_asteroid.velocity[1] * (bullet_time + 1.0 / 30.0)

        my_theta1 = math.atan2(intrcpt_y - ship_pos_y, intrcpt_x - ship_pos_x)
        theta_delta = (my_theta1 - self.heading_rad + math.pi) % (2.0 * math.pi) - math.pi

        return bullet_time, theta_delta

    def compute_cpa(self, ship, asteroid, map_size, max_lookahead=None) -> Tuple[float, float, np.ndarray, np.ndarray]:
        if max_lookahead is None:
            max_lookahead = self.max_lookahead

        W, H = map_size
        dx = (asteroid.position[0] - self.ship_pos[0] + W / 2) % W - W / 2
        dy = (asteroid.position[1] - self.ship_pos[1] + H / 2) % H - H / 2
        r0 = np.array([dx, dy])

        v_rel = np.array(asteroid.velocity) - self.ship_vel
        v_rel_sq = np.dot(v_rel, v_rel)

        if v_rel_sq < 1e-6:
            t_cpa = 0.0
        else:
            t_cpa = np.clip(-np.dot(r0, v_rel) / v_rel_sq, 0.0, max_lookahead)

        closest_offset = r0 + v_rel * t_cpa
        d_cpa = np.linalg.norm(closest_offset) - (ship.radius + asteroid.radius)

        return t_cpa, d_cpa, r0, closest_offset

    def compute_avoidance_inputs(
        self, ship_state: Dict, game_state: Dict
    ) -> Tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
        self.ship_pos = np.array(ship_state.position)
        self.ship_vel = np.array(ship_state.velocity)
        self.heading_rad = math.radians(ship_state.heading)
        forward_vec = np.array([math.cos(self.heading_rad), math.sin(self.heading_rad)])
        left_vec = np.array([-math.sin(self.heading_rad), math.cos(self.heading_rad)])

        repel_vec = np.zeros(2)
        min_d_cpa = float("inf")
        min_t_cpa = self.max_lookahead

        best_target = None
        best_target_dist = float("inf")
        best_target_r0 = np.zeros(2)
        best_target_score = -float("inf")
        nearby_asteroids = 0

        for ast in game_state.asteroids:
            t_cpa, d_cpa, r0, closest_offset = self.compute_cpa(ship_state, ast, game_state.map_size)

            curr_dist = float(np.linalg.norm(r0))
            if curr_dist <= self.mine_trigger_radius:
                nearby_asteroids += 1

            if d_cpa < min_d_cpa:
                min_d_cpa = d_cpa
                min_t_cpa = t_cpa

            threat_bonus = (
                self.threat_target_weight / (t_cpa + self.time_damping)
                if d_cpa < self.cpa_dist_threshold and t_cpa < self.cpa_time_threshold
                else 0.0
            )
            target_score = (1.0 / (curr_dist + 1.0)) + threat_bonus
            if target_score > best_target_score:
                best_target_score = target_score
                best_target = ast
                best_target_dist = curr_dist
                best_target_r0 = r0

            if d_cpa < self.cpa_dist_threshold and t_cpa < self.cpa_time_threshold:
                push_dir = -closest_offset if np.linalg.norm(closest_offset) > 1e-3 else -r0
                push_dir /= (np.linalg.norm(push_dir) + 1e-6)
                threat_urgency = 1.0 / ((max(d_cpa, 0.0) + self.clearance_damping) * (t_cpa + self.time_damping))
                repel_vec += push_dir * threat_urgency

        # Treat active deployed mines as high-priority exclusion zones
        mine_repel_dist = max(self.cpa_dist_threshold, 120.0)
        for mine in getattr(game_state, "mines", ()):
            mine_obs = self._mine_to_obstacle(mine)
            t_cpa, d_cpa, r0, closest_offset = self.compute_cpa(ship_state, mine_obs, game_state.map_size)
            if d_cpa < min_d_cpa:
                min_d_cpa = d_cpa
                min_t_cpa = t_cpa

            if d_cpa < mine_repel_dist and t_cpa <= self.max_lookahead:
                if np.linalg.norm(closest_offset) > 1e-3:
                    push_dir = -closest_offset
                elif np.linalg.norm(r0) > 1e-3:
                    push_dir = -r0
                else:
                    # Directly on top of a newly spawned mine: flee straight ahead
                    push_dir = forward_vec.copy()
                push_dir /= (np.linalg.norm(push_dir) + 1e-6)
                mine_urgency = 5.0 / ((max(d_cpa, 0.0) + self.clearance_damping * 0.5) * (t_cpa + 0.25))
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
        self.min_d_cpa = min_d_cpa if has_obstacles else float("inf")
        self.min_t_cpa = min_t_cpa

        repel_norm = float(np.linalg.norm(repel_vec))
        escape_dir = (repel_vec / repel_norm) if repel_norm > 1e-6 else np.zeros(2)
        self.longitudinal_escape = float(np.dot(escape_dir, forward_vec))
        self.lateral_escape = float(np.dot(escape_dir, left_vec))

        self.bullet_time, self.theta_delta = self.compute_aim_intercept(ship_state, game_state)

        (
            self.aim_turn_rate,
            fire_cmd,
            self.evade_turn_rate,
            thrust_cmd,
            mine_cmd,
            self.threat_level,
        ) = self.evaluate_fis_tree()

        # Deadzone the Low-threat centroid floor (0.25) so low threat gives 100% aiming
        evasion_blend = float(np.clip((self.threat_level - 0.25) / 0.55, 0.0, 1.0))
        blended_turn_rate = (
            (1.0 - evasion_blend) * self.aim_turn_rate
            + evasion_blend * self.evade_turn_rate
        )
        self.turn_rate = float(np.clip(blended_turn_rate, *ship_state.turn_rate_range))

        # Apply FIS thrust directly once above the low-threat deadzone; damp drift otherwise
        active_thrust = thrust_cmd if evasion_blend > 0.0 else 0.0
        forward_speed = float(np.dot(self.ship_vel, forward_vec))
        braking_thrust = -1.2 * forward_speed * (1.0 - evasion_blend)
        self.thrust = float(np.clip(active_thrust + braking_thrust, *ship_state.thrust_range))

        self.fire = bool(fire_cmd and ship_state.can_fire)
        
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