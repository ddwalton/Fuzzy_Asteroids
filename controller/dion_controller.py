# -*- coding: utf-8 -*-
# Copyright © 2022 Thales. All Rights Reserved.
# NOTICE: This file is subject to the license agreement defined in file 'LICENSE', which is part of
# this source code package.

from kesslergame import KesslerController
from typing import Dict, Optional, Sequence, Tuple

import math
import numpy as np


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

    def _tri_membership(self, x: float, left: float, center: float, right: float) -> float:
        """
        Evaluates a triangular fuzzy membership degree in [0.0, 1.0] for scalar input x.
        """
        if x <= left or x >= right:
            return 0.0
        if x == center:
            return 1.0
        if x < center:
            return (x - left) / max(center - left, 1e-9)
        return (right - x) / max(right - center, 1e-9)

    def _sugeno_output(self, rule_weights: Sequence[float], consequents: Sequence[float], fallback: float = 0.0) -> float:
        """
        Computes a weighted-average zero-order Sugeno crisp output from rule strengths.
        """
        total_weight = sum(rule_weights)
        if total_weight <= 1e-9:
            return fallback
        return sum(w * c for w, c in zip(rule_weights, consequents)) / total_weight

    def evaluate_aim_fis(self, theta_delta: float, bullet_time: float, target_dist: float) -> Tuple[float, bool]:
        """
        Evaluates fuzzy rules for target alignment and firing readiness using
        GA-parameterized angle membership boundaries.

        Arguments:
            theta_delta (float): wrapped heading error in radians within (-pi, pi)
            bullet_time (float): estimated bullet intercept time in seconds
            target_dist (float): distance to selected target asteroid in pixels

        Returns:
            tuple[float, bool]: commanded aim_turn_rate in deg/s and fire trigger flag
        """
        # enforce ordered boundary spacing from GA genes
        z_half = max(self.aim_zero_width, 0.05)
        s_peak = max(self.aim_small_peak, z_half + 0.05)
        l_peak = max(self.aim_large_peak, s_peak + 0.1)
        outer = max(l_peak + 0.4, math.pi)

        # triangular memberships for heading error theta_delta (rad)
        mu_neg_large = self._tri_membership(theta_delta, -outer, -l_peak, -s_peak)
        mu_neg_small = self._tri_membership(theta_delta, -l_peak, -s_peak, -z_half * 0.25)
        mu_zero = self._tri_membership(theta_delta, -z_half, 0.0, z_half)
        mu_pos_small = self._tri_membership(theta_delta, z_half * 0.25, s_peak, l_peak)
        mu_pos_large = self._tri_membership(theta_delta, s_peak, l_peak, outer)

        # sugeno rules map angular error to turn rate (deg/s)
        rule_weights = (
            mu_neg_large,
            mu_neg_small,
            mu_zero,
            mu_pos_small,
            mu_pos_large,
        )
        consequents = (-180.0, -65.0, 0.0, 65.0, 180.0)
        aim_turn_rate = self._sugeno_output(rule_weights, consequents, fallback=0.0)

        # fire when aligned inside zero-error band and valid intercept exists
        should_fire = bool(mu_zero > 0.35 and bullet_time >= 0.0 and target_dist > 0.0)
        return aim_turn_rate, should_fire

    def evaluate_avoidance_fis(
        self,
        min_d_cpa: float,
        min_t_cpa: float,
        longitudinal_escape: float,
        lateral_escape: float,
    ) -> Tuple[float, float, float]:
        """
        Evaluates fuzzy rules for collision avoidance turn rate and evasion blend weight
        using GA-parameterized clearance, time-to-CPA, and lateral escape boundaries.

        Arguments:
            min_d_cpa (float): closest approach clearance margin in pixels
            min_t_cpa (float): time to closest approach in seconds
            longitudinal_escape (float): signed repulsion projected onto ship forward axis
            lateral_escape (float): signed repulsion projected onto ship left axis

        Returns:
            tuple[float, float, float]: evade_turn_rate (deg/s), evasion_weight in [0, 1], and thrust
        """
        # enforce ordered clearance boundaries (px) from GA genes
        close_max = max(self.evade_close_d_max, 5.0)
        mid_peak = max(self.evade_mid_d_peak, close_max + 5.0)
        far_peak = max(mid_peak * 1.6, mid_peak + 40.0)

        close_d = self._tri_membership(min_d_cpa, -close_max, 0.0, close_max)
        mid_d = self._tri_membership(min_d_cpa, close_max * 0.5, mid_peak, far_peak)
        far_d = self._tri_membership(min_d_cpa, mid_peak, far_peak, far_peak * 1.5)

        # enforce ordered time-to-CPA boundaries (s) from GA genes
        soon_max = max(self.evade_soon_t_max, 0.1)
        later_peak = max(self.evade_later_t_peak, soon_max + 0.2)
        later_max = max(later_peak * 1.6, self.max_lookahead)

        soon_t = self._tri_membership(min_t_cpa, 0.0, soon_max * 0.25, soon_max)
        later_t = self._tri_membership(min_t_cpa, soon_max * 0.6, later_peak, later_max)

        # enforce ordered lateral escape boundaries (+ turns left, - turns right)
        deadband = max(self.evade_lat_deadband, 0.01)
        lat_peak = max(self.evade_lat_peak, deadband + 0.1)
        lat_outer = max(lat_peak * 2.0, lat_peak + 0.5)

        lat_right = self._tri_membership(lateral_escape, -lat_outer, -lat_peak, -deadband)
        lat_center = self._tri_membership(lateral_escape, -deadband * 2.0, 0.0, deadband * 2.0)
        lat_left = self._tri_membership(lateral_escape, deadband, lat_peak, lat_outer)

        # sugeno rules for evade_turn_rate
        w_turn_right = max(min(close_d, soon_t, lat_right), min(mid_d, soon_t, lat_right) * 0.7)
        w_turn_slight_right = min(mid_d, later_t, lat_right)
        w_turn_hold = max(min(far_d, later_t), lat_center * 0.5)
        w_turn_slight_left = min(mid_d, later_t, lat_left)
        w_turn_left = max(min(close_d, soon_t, lat_left), min(mid_d, soon_t, lat_left) * 0.7)

        evade_turn_rate = self._sugeno_output(
            (w_turn_right, w_turn_slight_right, w_turn_hold, w_turn_slight_left, w_turn_left),
            (-180.0, -60.0, 0.0, 60.0, 180.0),
            fallback=0.0,
        )

        # sugeno rules for evasion_weight in [0, 1]
        w_high_blend = min(close_d, soon_t)
        w_med_blend = max(min(close_d, later_t), min(mid_d, soon_t))
        w_low_blend = max(min(mid_d, later_t), far_d)

        evasion_weight = self._sugeno_output(
            (w_high_blend, w_med_blend, w_low_blend),
            (1.0, 0.55, 0.1),
            fallback=0.0,
        )
        evasion_weight = float(np.clip(evasion_weight, 0.0, 1.0))

        # use longitudinal repulsion to brake/reverse when obstacle is ahead, else thrust forward
        if longitudinal_escape < -1e-4:
            thrust = float(np.clip(longitudinal_escape * 480.0, -480.0, 480.0))
        else:
            thrust = 240.0

        return evade_turn_rate, evasion_weight, thrust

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
        threat repulsion vector across all active asteroids.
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

        self.min_d_cpa = min_d_cpa if game_state.asteroids else float("inf")
        self.min_t_cpa = min_t_cpa
        self.longitudinal_escape = np.dot(repel_vec, forward_vec)  # + means thrust forward; - means reverse thrust
        self.lateral_escape = np.dot(repel_vec, left_vec)          # + means turn/strafe left; - means right

        self.bullet_time, self.theta_delta = self.compute_aim_intercept(ship_state, game_state)

        # evaluate aimbot and avoidance fuzzy rule bases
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