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
    from controller.fis_rules import build_aim_fis_rules, build_avoidance_fis_rules
except ImportError:
    from fis_rules import build_aim_fis_rules, build_avoidance_fis_rules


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
    )

    DEFAULT_CHROMOSOME = (
        4.0,
        60.0,
        2.5,
        15.0,
        0.2,
        5.0,
        0.25,
        0.5,
        1.2,
        48.0,
        60.0,
        1.0,
        1.6,
        0.15,
        0.8,
        45.0,
    )

    GA_PARAM_BOUNDS = (
        (1.0, 8.0),
        (10.0, 200.0),
        (0.5, 6.0),
        (1.0, 50.0),
        (0.05, 2.0),
        (0.0, 25.0),
        (0.05, 0.8),
        (0.15, 1.2),
        (0.4, 2.5),
        (10.0, 140.0),
        (25.0, 220.0),
        (0.2, 3.0),
        (0.6, 5.0),
        (0.02, 0.6),
        (0.2, 2.5),
        (10.0, 150.0),
    )

    def __init__(self, chromosome: Optional[Sequence[float]] = None):
        """
        Any variables or initialization desired for the controller can be set up here
        """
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

        # shared per-step ship and target state
        self.ship_pos = np.zeros(2)
        self.ship_vel = np.zeros(2)
        self.heading_rad = 0.0
        self.closest_asteroid = None
        self.target_r0 = np.zeros(2)

        # ==== variables for aimbot FIS ====
        # inputs:
        self.theta_delta = 0.0
        self.bullet_time = 0.0
        self.target_dist = 0.0

        # outputs:
        self.fire = False
        self.aim_turn_rate = 0.0

        # ==== variables for object-avoidance FIS ====

        # inputs
        self.min_d_cpa = 0.0
        self.min_t_cpa = 0.0
        self.longitudinal_escape = 0.0
        self.lateral_escape = 0.0

        # outputs
        self.evade_turn_rate = 0.0
        self.evasion_weight = 0.0
        self.thrust = 100

        # derived values
        self.turn_rate = -90
        self.drop_mine = False

        # build Mamdani control simulations from GA-parameterized membership sets
        self._init_aim_fis()
        self._init_avoidance_fis()

    def _unpack_chromosome(self, chromosome: Optional[Sequence[float]]) -> Dict[str, float]:
        """
        Maps a flat GA chromosome sequence into named controller parameters,
        falling back to DEFAULT_CHROMOSOME when none is supplied.
        """
        genes = self.DEFAULT_CHROMOSOME if chromosome is None else chromosome
        if len(genes) != len(self.GA_PARAM_NAMES):
            raise ValueError(
                f"Expected chromosome of length {len(self.GA_PARAM_NAMES)}, got {len(genes)}"
            )
        return {
            name: float(val)
            for name, val in zip(self.GA_PARAM_NAMES, genes)
        }

    def _mine_to_obstacle(self, mine):
        """
        Wraps a deployed mine as a stationary obstacle with a safety margin for CPA evaluation.
        """
        base_radius = getattr(mine, "radius", 12.0)
        return SimpleNamespace(
            position=mine.position,
            velocity=(0.0, 0.0),
            radius=base_radius + self.mine_safety_radius,
        )
    
    def _safe_trimf(self, universe: np.ndarray, abc: Sequence[float]):
        """
        Builds a skfuzzy triangular membership function with monotonically
        non-decreasing vertices (a <= b <= c) to survive GA mutations.
        """
        a, b, c = sorted(float(v) for v in abc)
        return fuzz.trimf(universe, [a, b, c])
    
    def _init_aim_fis(self):
        """
        Initializes the aimbot Mamdani FIS universes, linguistic membership functions,
        rule tuple (aim_fis_rules), and simulation engine.
        """
        z_half = max(self.aim_zero_width, 0.05)
        s_peak = max(self.aim_small_peak, z_half + 0.05)
        l_peak = max(self.aim_large_peak, s_peak + 0.1)
        outer = max(l_peak + 0.4, math.pi)

        theta_univ = np.linspace(-outer, outer, 201)
        btime_univ = np.linspace(0.0, 4.0, 101)
        tdist_univ = np.linspace(0.0, 1000.0, 101)
        turn_univ = np.linspace(-180.0, 180.0, 181)
        fire_univ = np.linspace(0.0, 1.0, 21)

        theta_var = ctrl.Antecedent(theta_univ, "theta_delta")
        btime_var = ctrl.Antecedent(btime_univ, "bullet_time")
        tdist_var = ctrl.Antecedent(tdist_univ, "target_dist")
        turn_out = ctrl.Consequent(turn_univ, "aim_turn_rate")
        fire_out = ctrl.Consequent(fire_univ, "fire")

        # linguistic labels NL, NM, NS, NZ, PS, PM, PL on heading error
        theta_var["NL"] = self._safe_trimf(theta_univ, [-outer, -l_peak, -s_peak])
        theta_var["NM"] = self._safe_trimf(theta_univ, [-l_peak, -s_peak, -z_half * 0.5])
        theta_var["NS"] = self._safe_trimf(theta_univ, [-s_peak, -z_half * 0.5, 0.0])
        theta_var["NZ"] = self._safe_trimf(theta_univ, [-z_half, 0.0, z_half])
        theta_var["PS"] = self._safe_trimf(theta_univ, [0.0, z_half * 0.5, s_peak])
        theta_var["PM"] = self._safe_trimf(theta_univ, [z_half * 0.5, s_peak, l_peak])
        theta_var["PL"] = self._safe_trimf(theta_univ, [s_peak, l_peak, outer])

        btime_var["S"] = self._safe_trimf(btime_univ, [0.0, 0.0, 0.8])
        btime_var["M"] = self._safe_trimf(btime_univ, [0.4, 1.2, 2.2])
        btime_var["L"] = self._safe_trimf(btime_univ, [1.5, 4.0, 4.0])

        tdist_var["N"] = self._safe_trimf(tdist_univ, [0.0, 0.0, 350.0])
        tdist_var["M"] = self._safe_trimf(tdist_univ, [200.0, 500.0, 800.0])
        tdist_var["F"] = self._safe_trimf(tdist_univ, [650.0, 1000.0, 1000.0])

        turn_out["NL"] = self._safe_trimf(turn_univ, [-180.0, -180.0, -110.0])
        turn_out["NM"] = self._safe_trimf(turn_univ, [-150.0, -90.0, -35.0])
        turn_out["NS"] = self._safe_trimf(turn_univ, [-60.0, -25.0, 0.0])
        turn_out["NZ"] = self._safe_trimf(turn_univ, [-15.0, 0.0, 15.0])
        turn_out["PS"] = self._safe_trimf(turn_univ, [0.0, 25.0, 60.0])
        turn_out["PM"] = self._safe_trimf(turn_univ, [35.0, 90.0, 150.0])
        turn_out["PL"] = self._safe_trimf(turn_univ, [110.0, 180.0, 180.0])

        fire_out["N"] = self._safe_trimf(fire_univ, [0.0, 0.0, 0.5])
        fire_out["Y"] = self._safe_trimf(fire_univ, [0.5, 1.0, 1.0])

        self.aim_fis_rules = build_aim_fis_rules(
            theta_var, btime_var, tdist_var, turn_out, fire_out
        )
        self._aim_sim = ctrl.ControlSystemSimulation(ctrl.ControlSystem(self.aim_fis_rules))

    def _init_avoidance_fis(self):
        """
        Initializes the avoidance Mamdani FIS universes, linguistic membership functions,
        rule tuple (avoidance_fis_rules), and simulation engine.
        """
        close_max = max(self.evade_close_d_max, 5.0)
        mid_peak = max(self.evade_mid_d_peak, close_max + 5.0)
        far_peak = max(mid_peak * 1.6, mid_peak + 40.0)
        d_max = far_peak * 1.5

        soon_max = max(self.evade_soon_t_max, 0.1)
        later_peak = max(self.evade_later_t_peak, soon_max + 0.2)
        t_max = max(later_peak * 1.6, self.max_lookahead)

        deadband = max(self.evade_lat_deadband, 0.01)
        lat_peak = max(self.evade_lat_peak, deadband * 1.5 + 0.05)
        lat_outer = max(lat_peak * 2.0, lat_peak + 0.5)

        d_univ = np.linspace(-close_max, d_max, 121)
        t_univ = np.linspace(0.0, t_max, 101)
        lon_univ = np.linspace(-2.0, 2.0, 101)
        lat_univ = np.linspace(-lat_outer, lat_outer, 141)
        turn_univ = np.linspace(-180.0, 180.0, 181)
        weight_univ = np.linspace(0.0, 1.0, 51)
        thrust_univ = np.linspace(-480.0, 480.0, 121)

        d_var = ctrl.Antecedent(d_univ, "min_d_cpa")
        t_var = ctrl.Antecedent(t_univ, "min_t_cpa")
        lon_var = ctrl.Antecedent(lon_univ, "longitudinal_escape")
        lat_var = ctrl.Antecedent(lat_univ, "lateral_escape")

        evade_turn_out = ctrl.Consequent(turn_univ, "evade_turn_rate")
        weight_out = ctrl.Consequent(weight_univ, "evasion_weight")
        thrust_out = ctrl.Consequent(thrust_univ, "thrust")

        d_var["N"] = self._safe_trimf(d_univ, [-close_max, 0.0, close_max])
        d_var["M"] = self._safe_trimf(d_univ, [close_max * 0.5, mid_peak, far_peak])
        d_var["F"] = self._safe_trimf(d_univ, [mid_peak, far_peak, d_max])

        t_var["S"] = self._safe_trimf(t_univ, [0.0, soon_max * 0.25, soon_max])
        t_var["M"] = self._safe_trimf(t_univ, [soon_max * 0.6, later_peak, t_max])
        t_var["L"] = self._safe_trimf(t_univ, [later_peak, t_max, t_max])

        # linguistic labels NL, NM, NS, NZ, PS, PM, PL on longitudinal_escape and lateral_escape
        lon_var["NL"] = self._safe_trimf(lon_univ, [-2.0, -1.2, -0.5])
        lon_var["NM"] = self._safe_trimf(lon_univ, [-0.8, -0.35, -0.1])
        lon_var["NS"] = self._safe_trimf(lon_univ, [-0.25, -0.08, 0.0])
        lon_var["NZ"] = self._safe_trimf(lon_univ, [-0.05, 0.0, 0.05])
        lon_var["PS"] = self._safe_trimf(lon_univ, [0.0, 0.15, 0.4])
        lon_var["PM"] = self._safe_trimf(lon_univ, [0.25, 0.6, 1.1])
        lon_var["PL"] = self._safe_trimf(lon_univ, [0.8, 1.4, 2.0])

        lat_var["NL"] = self._safe_trimf(lat_univ, [-lat_outer, -lat_peak, -deadband * 1.5])
        lat_var["NM"] = self._safe_trimf(lat_univ, [-lat_peak, -deadband * 1.2, -deadband * 0.5])
        lat_var["NS"] = self._safe_trimf(lat_univ, [-deadband * 1.2, -deadband * 0.5, 0.0])
        lat_var["NZ"] = self._safe_trimf(lat_univ, [-deadband, 0.0, deadband])
        lat_var["PS"] = self._safe_trimf(lat_univ, [0.0, deadband * 0.5, deadband * 1.2])
        lat_var["PM"] = self._safe_trimf(lat_univ, [deadband * 0.5, deadband * 1.2, lat_peak])
        lat_var["PL"] = self._safe_trimf(lat_univ, [deadband * 1.5, lat_peak, lat_outer])

        evade_turn_out["NL"] = self._safe_trimf(turn_univ, [-180.0, -180.0, -110.0])
        evade_turn_out["NM"] = self._safe_trimf(turn_univ, [-150.0, -90.0, -35.0])
        evade_turn_out["NS"] = self._safe_trimf(turn_univ, [-60.0, -25.0, 0.0])
        evade_turn_out["NZ"] = self._safe_trimf(turn_univ, [-15.0, 0.0, 15.0])
        evade_turn_out["PS"] = self._safe_trimf(turn_univ, [0.0, 25.0, 60.0])
        evade_turn_out["PM"] = self._safe_trimf(turn_univ, [35.0, 90.0, 150.0])
        evade_turn_out["PL"] = self._safe_trimf(turn_univ, [110.0, 180.0, 180.0])

        weight_out["NZ"] = self._safe_trimf(weight_univ, [0.0, 0.0, 0.15])
        weight_out["PS"] = self._safe_trimf(weight_univ, [0.1, 0.3, 0.55])
        weight_out["PM"] = self._safe_trimf(weight_univ, [0.45, 0.7, 0.9])
        weight_out["PL"] = self._safe_trimf(weight_univ, [0.8, 1.0, 1.0])

        thrust_out["NL"] = self._safe_trimf(thrust_univ, [-480.0, -480.0, -240.0])
        thrust_out["NS"] = self._safe_trimf(thrust_univ, [-320.0, -120.0, 0.0])
        thrust_out["NZ"] = self._safe_trimf(thrust_univ, [-50.0, 0.0, 50.0])
        thrust_out["PS"] = self._safe_trimf(thrust_univ, [0.0, 120.0, 240.0])
        thrust_out["PM"] = self._safe_trimf(thrust_univ, [160.0, 280.0, 400.0])
        thrust_out["PL"] = self._safe_trimf(thrust_univ, [320.0, 480.0, 480.0])

        self.avoidance_fis_rules = build_avoidance_fis_rules(
            d_var, t_var, lon_var, lat_var, evade_turn_out, weight_out, thrust_out
        )
        self._avoidance_sim = ctrl.ControlSystemSimulation(
            ctrl.ControlSystem(self.avoidance_fis_rules)
        )

    def evaluate_aim_fis(self, theta_delta: float, bullet_time: float, target_dist: float) -> Tuple[float, bool]:
        """
        Evaluates the aimbot Mamdani FIS using skfuzzy ControlSystemSimulation.

        Arguments:
            theta_delta (float): wrapped heading error in radians within (-pi, pi)
            bullet_time (float): estimated bullet intercept time in seconds
            target_dist (float): distance to selected target asteroid in pixels

        Returns:
            tuple[float, bool]: commanded aim_turn_rate in deg/s and fire trigger flag
        """
        self._aim_sim.input["theta_delta"] = float(np.clip(theta_delta, -math.pi, math.pi))
        self._aim_sim.input["bullet_time"] = float(np.clip(bullet_time, 0.0, 4.0))
        self._aim_sim.input["target_dist"] = float(np.clip(target_dist, 0.0, 1000.0))
        self._aim_sim.compute()

        turn_val = float(self._aim_sim.output.get("aim_turn_rate", 0.0))
        fire_val = float(self._aim_sim.output.get("fire", 0.0))
        return turn_val, bool(fire_val >= 0.5)

    def evaluate_avoidance_fis(
        self,
        min_d_cpa: float,
        min_t_cpa: float,
        longitudinal_escape: float,
        lateral_escape: float,
    ) -> Tuple[float, float, float]:
        """
        Evaluates the avoidance Mamdani FIS using skfuzzy ControlSystemSimulation.

        Arguments:
            min_d_cpa (float): closest approach clearance margin in pixels
            min_t_cpa (float): time to closest approach in seconds
            longitudinal_escape (float): signed repulsion projected onto ship forward axis
            lateral_escape (float): signed repulsion projected onto ship left axis

        Returns:
            tuple[float, float, float]: evade_turn_rate (deg/s), evasion_weight in [0, 1], and thrust
        """
        close_max = max(self.evade_close_d_max, 5.0)
        mid_peak = max(self.evade_mid_d_peak, close_max + 5.0)
        far_peak = max(mid_peak * 1.6, mid_peak + 40.0)
        d_max = far_peak * 1.5

        soon_max = max(self.evade_soon_t_max, 0.1)
        later_peak = max(self.evade_later_t_peak, soon_max + 0.2)
        t_max = max(later_peak * 1.6, self.max_lookahead)

        deadband = max(self.evade_lat_deadband, 0.01)
        lat_peak = max(self.evade_lat_peak, deadband + 0.1)
        lat_outer = max(lat_peak * 2.0, lat_peak + 0.5)

        self._avoidance_sim.input["min_d_cpa"] = float(np.clip(min_d_cpa, -close_max, d_max))
        self._avoidance_sim.input["min_t_cpa"] = float(np.clip(min_t_cpa, 0.0, t_max))
        self._avoidance_sim.input["longitudinal_escape"] = float(np.clip(longitudinal_escape, -2.0, 2.0))
        self._avoidance_sim.input["lateral_escape"] = float(np.clip(lateral_escape, -lat_outer, lat_outer))
        self._avoidance_sim.compute()

        evade_turn = float(self._avoidance_sim.output.get("evade_turn_rate", 0.0))
        evade_weight = float(np.clip(self._avoidance_sim.output.get("evasion_weight", 0.0), 0.0, 1.0))
        thrust_val = float(self._avoidance_sim.output.get("thrust", 0.0))
        return evade_turn, evade_weight, thrust_val

    def compute_aim_intercept(self, ship_state, game_state, bullet_speed: float = 800.0):
        """
        Computes the bullet intercept time and wrapped heading error to the 
        nearest asteroid.

        Arguments:
            ship_state: current state object for the controlled ship
            game_state: current state object containing active asteroids and map data
            bullet_speed (float): projectile speed in pixels per second

        Returns:
            tuple[float, float]: bullet_time in seconds, and 
            theta_delta in radians within (-pi, pi)
        """
        if not game_state.asteroids:
            print("game_state.asteroids DNE")
            return 0.0, 0.0

        ship_pos_x, ship_pos_y = self.ship_pos

        # reuse selected target and distance from avoidance pass if available
        closest_asteroid = self.closest_asteroid
        min_dist = self.target_dist
        if closest_asteroid is None:
            # find nearest asteroid by euclidean distance
            min_dist = float("inf")
            for a in game_state.asteroids:
                curr_dist = math.hypot(ship_pos_x - a.position[0], ship_pos_y - a.position[1])
                if curr_dist < min_dist:
                    min_dist = curr_dist
                    closest_asteroid = a
            self.closest_asteroid = closest_asteroid
            self.target_dist = min_dist

        # solve law of cosines quadratic for bullet intercept time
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

        # select smallest non-negative intercept root
        if intrcpt1 > intrcpt2:
            bullet_time = intrcpt2 if intrcpt2 >= 0.0 else intrcpt1
        else:
            bullet_time = intrcpt1 if intrcpt1 >= 0.0 else intrcpt2

        # project intercept position with one frame (1/30 s) lead
        intrcpt_x = closest_asteroid.position[0] + closest_asteroid.velocity[0] * (bullet_time + 1.0 / 30.0)
        intrcpt_y = closest_asteroid.position[1] + closest_asteroid.velocity[1] * (bullet_time + 1.0 / 30.0)

        # compute wrapped heading error in radians within (-pi, pi)
        my_theta1 = math.atan2(intrcpt_y - ship_pos_y, intrcpt_x - ship_pos_x)
        theta_delta = my_theta1 - self.heading_rad
        theta_delta = (theta_delta + math.pi) % (2.0 * math.pi) - math.pi

        return bullet_time, theta_delta

    def compute_cpa(self, ship, asteroid, map_size, max_lookahead=None) -> Tuple[float, float, np.ndarray, np.ndarray]:
        """
        Computes the closest point of approach for max_lookahead [s] in the future. 
        """
        if max_lookahead is None:
            max_lookahead = self.max_lookahead

        W, H = map_size

        # shortest signed toroidal displacement from ship to asteroid
        dx = (asteroid.position[0] - self.ship_pos[0] + W / 2) % W - W / 2
        dy = (asteroid.position[1] - self.ship_pos[1] + H / 2) % H - H / 2
        r0 = np.array([dx, dy])

        v_rel = np.array(asteroid.velocity) - self.ship_vel
        v_rel_sq = np.dot(v_rel, v_rel)

        if v_rel_sq < 1e-6:
            t_cpa = 0.0
        else:
            # t_cpa = proj(r0, -v_rel) / |v_rel|
            # clamp to [0, max_lookahead] so past threats don't trigger evasion
            t_cpa = np.clip(-np.dot(r0, v_rel) / v_rel_sq, 0.0, max_lookahead)

        closest_offset = r0 + v_rel * t_cpa

        # negative d_cpa means guaranteed overlap
        # near-zero means a tight graze
        d_cpa = np.linalg.norm(closest_offset) - (ship.radius + asteroid.radius)

        return t_cpa, d_cpa, r0, closest_offset

    def compute_avoidance_inputs(
        self, ship_state: Dict, game_state: Dict
    ) -> Tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
        """
        Computes ship-frame basis vectors, minimum CPA metrics, and the aggregate
        threat repulsion vector across all active asteroids and deployed mines.
        """
        self.ship_pos = np.array(ship_state.position)
        self.ship_vel = np.array(ship_state.velocity)
        self.heading_rad = math.radians(ship_state.heading) # reletive to +x axis
        forward_vec = np.array([math.cos(self.heading_rad), math.sin(self.heading_rad)])
        left_vec = np.array([-math.sin(self.heading_rad), math.cos(self.heading_rad)])

        repel_vec = np.zeros(2)
        min_d_cpa = float("inf")
        min_t_cpa = self.max_lookahead

        best_target = None
        best_target_dist = float("inf")
        best_target_r0 = np.zeros(2)
        best_target_score = -float("inf")
        ship_pos_x, ship_pos_y = self.ship_pos

        for ast in game_state.asteroids:
            curr_dist = math.hypot(ship_pos_x - ast.position[0], ship_pos_y - ast.position[1])

            t_cpa, d_cpa, r0, closest_offset = self.compute_cpa(ship_state, ast, game_state.map_size)
            if d_cpa < min_d_cpa:
                min_d_cpa = d_cpa
                min_t_cpa = t_cpa

            # prioritize nearby asteroids while boosting incoming CPA threats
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
                # Push away from where the asteroid will be at CPA (or its current direction if dead-on)
                push_dir = -closest_offset if np.linalg.norm(closest_offset) > 1e-3 else -r0
                push_dir /= (np.linalg.norm(push_dir) + 1e-6)
                threat_urgency = 1.0 / ((max(d_cpa, 0.0) + self.clearance_damping) * (t_cpa + self.time_damping))
                repel_vec += push_dir * threat_urgency

        # treat active deployed mines as stationary obstacles in the CPA solver
        for mine in getattr(game_state, "mines", ()):
            mine_obs = self._mine_to_obstacle(mine)
            t_cpa, d_cpa, r0, closest_offset = self.compute_cpa(ship_state, mine_obs, game_state.map_size)
            if d_cpa < min_d_cpa:
                min_d_cpa = d_cpa
                min_t_cpa = t_cpa

            if d_cpa < self.cpa_dist_threshold and t_cpa < self.cpa_time_threshold:
                push_dir = -closest_offset if np.linalg.norm(closest_offset) > 1e-3 else -r0
                push_dir /= (np.linalg.norm(push_dir) + 1e-6)
                threat_urgency = 1.0 / ((max(d_cpa, 0.0) + self.clearance_damping) * (t_cpa + self.time_damping))
                repel_vec += push_dir * threat_urgency

        self.closest_asteroid = best_target
        self.target_dist = best_target_dist if best_target is not None else 0.0
        self.target_r0 = best_target_r0

        return min_d_cpa, min_t_cpa, repel_vec, forward_vec, left_vec

    def actions(self, ship_state: Dict, game_state: Dict) -> Tuple[float, float, bool, bool]:
        """
        Method processed each time step by this controller to determine what control actions to take

        Arguments:
            ship_state (dict): contains state information for your own ship
            game_state (dict): contains state information for all objects in the game

        Returns:
            float: thrust control value
            float: turn-rate control value
            bool: fire control value. Shoots if true
            bool: mine deployment control value. Lays mine if true
        """
        min_d_cpa, min_t_cpa, repel_vec, forward_vec, left_vec = self.compute_avoidance_inputs(
            ship_state, game_state
        )

        has_obstacles = bool(game_state.asteroids) or bool(getattr(game_state, "mines", ()))
        self.min_d_cpa = min_d_cpa if has_obstacles else float("inf")
        self.min_t_cpa = min_t_cpa
        self.longitudinal_escape = np.dot(repel_vec, forward_vec)  # + means thrust forward; - means reverse thrust
        self.lateral_escape = np.dot(repel_vec, left_vec)          # + means turn/strafe left; - means right

        self.bullet_time, self.theta_delta = self.compute_aim_intercept(ship_state, game_state)

        # evaluate aimbot and avoidance Mamdani rule bases
        self.aim_turn_rate, self.fire = self.evaluate_aim_fis(
            self.theta_delta, self.bullet_time, self.target_dist
        )
        self.evade_turn_rate, self.evasion_weight, self.thrust = self.evaluate_avoidance_fis(
            self.min_d_cpa, self.min_t_cpa, self.longitudinal_escape, self.lateral_escape
        )

        # clamp evasion blend weight to [0, 1] and fuse aim and evasion turn rates
        evasion_blend = float(np.clip(self.evasion_weight, 0.0, 1.0))
        blended_turn_rate = (
            (1.0 - evasion_blend) * self.aim_turn_rate
            + evasion_blend * self.evade_turn_rate
        )
        self.turn_rate = float(np.clip(blended_turn_rate, *ship_state.turn_rate_range))
        self.thrust = float(np.clip(self.thrust, *ship_state.thrust_range))
        self.fire = bool(self.fire and ship_state.can_fire)

        # deploy mine whenever cooldown is ready and mines remain
        self.drop_mine = bool(ship_state.mine_cooldown <= 0.0 and ship_state.mines_remaining > 0)

        return self.thrust, self.turn_rate, self.fire, self.drop_mine

    @property
    def name(self) -> str:
        """
        Simple property used for naming controllers such that it can be displayed in the graphics engine

        Returns:
            str: name of this controller
        """
        return "Dion Controller"

    # @property
    # def custom_sprite_path(self) -> str:
    #     return "Neo.png"