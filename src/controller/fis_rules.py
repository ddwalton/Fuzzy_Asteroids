# -*- coding: utf-8 -*-
from skfuzzy import control as ctrl


def build_threat_fis_rules(d_var, t_var, threat_out):
    """
    Node 1 (Root): Evaluates overall collision threat in [0, 1] from minimum CPA
    clearance (N, M, F) and time to closest approach / entry (S, M, L).
    Reserves H strictly for near/colliding clearances (N).
    """
    return (
        ctrl.Rule(d_var["N"] & t_var["S"], threat_out["H"]),
        ctrl.Rule(d_var["N"] & t_var["M"], threat_out["H"]),
        ctrl.Rule(d_var["N"] & t_var["L"], threat_out["M"]),
        ctrl.Rule(d_var["M"] & t_var["S"], threat_out["M"]),
        ctrl.Rule(d_var["M"] & t_var["M"], threat_out["M"]),
        ctrl.Rule(d_var["M"] & t_var["L"], threat_out["L"]),
        ctrl.Rule(d_var["F"], threat_out["L"]),
    )


def build_aim_fis_rules(theta_var, btime_var, turn_out, fire_out):
    """
    Node 2: 7-set heading tracking (NL, NM, NS, Z, PS, PM, PL) and
    2-set bullet_time firing gate (S, L).
    """
    return (
        # Heading tracking (1-to-1 across all 7 angular error sets)
        ctrl.Rule(theta_var["NL"], turn_out["NL"]),
        ctrl.Rule(theta_var["NM"], turn_out["NM"]),
        ctrl.Rule(theta_var["NS"], turn_out["NS"]),
        ctrl.Rule(theta_var["Z"], turn_out["Z"]),
        ctrl.Rule(theta_var["PS"], turn_out["PS"]),
        ctrl.Rule(theta_var["PM"], turn_out["PM"]),
        ctrl.Rule(theta_var["PL"], turn_out["PL"]),

        # Long intercept time (L): fire only in the innermost cone (Z)
        ctrl.Rule(btime_var["L"] & theta_var["NL"], fire_out["N"]),
        ctrl.Rule(btime_var["L"] & theta_var["NM"], fire_out["N"]),
        ctrl.Rule(btime_var["L"] & theta_var["NS"], fire_out["N"]),
        ctrl.Rule(btime_var["L"] & theta_var["Z"], fire_out["Y"]),
        ctrl.Rule(btime_var["L"] & theta_var["PS"], fire_out["N"]),
        ctrl.Rule(btime_var["L"] & theta_var["PM"], fire_out["N"]),
        ctrl.Rule(btime_var["L"] & theta_var["PL"], fire_out["N"]),

        # Short / point-blank intercept time (S): fire across all heading errors
        ctrl.Rule(btime_var["S"] & theta_var["NL"], fire_out["Y"]),
        ctrl.Rule(btime_var["S"] & theta_var["NM"], fire_out["Y"]),
        ctrl.Rule(btime_var["S"] & theta_var["NS"], fire_out["Y"]),
        ctrl.Rule(btime_var["S"] & theta_var["Z"], fire_out["Y"]),
        ctrl.Rule(btime_var["S"] & theta_var["PS"], fire_out["Y"]),
        ctrl.Rule(btime_var["S"] & theta_var["PM"], fire_out["Y"]),
        ctrl.Rule(btime_var["S"] & theta_var["PL"], fire_out["Y"]),
    )

def build_evasion_fis_rules(threat_var, lon_var, lat_var, turn_out, thrust_out):
    """
    Node 3 (Child of Threat FIS): Steers laterally toward the nearest escape axis
    under M/H threat, applies moderate thrust under M threat, and full thrust
    under H threat while holding neutral thrust when perpendicular (lon == Z).
    """
    return (
        # Low threat: coast with zero evasive steering or thrust
        ctrl.Rule(threat_var["L"], (turn_out["Z"], thrust_out["Z"])),

        # Medium/High threat: steer along nearest-axis lateral escape
        ctrl.Rule((threat_var["M"] | threat_var["H"]) & lat_var["N"], turn_out["N"]),
        ctrl.Rule((threat_var["M"] | threat_var["H"]) & lat_var["Z"], turn_out["Z"]),
        ctrl.Rule((threat_var["M"] | threat_var["H"]) & lat_var["P"], turn_out["P"]),

        # Moderate threat: gentle longitudinal thrust to clear early
        ctrl.Rule(threat_var["M"] & lon_var["N"], thrust_out["NS"]),
        ctrl.Rule(threat_var["M"] & lon_var["Z"], thrust_out["Z"]),
        ctrl.Rule(threat_var["M"] & lon_var["P"], thrust_out["PS"]),

        # High threat: full longitudinal thrust once aligned; hold Z at ~90 deg
        ctrl.Rule(threat_var["H"] & lon_var["N"], thrust_out["NL"]),
        ctrl.Rule(threat_var["H"] & lon_var["Z"], thrust_out["Z"]),
        ctrl.Rule(threat_var["H"] & lon_var["P"], thrust_out["PL"]),
    )


def build_mine_fis_rules(threat_var, nearby_var, mine_out):
    """
    Node 4 (Child of Threat FIS): Deploys a mine when surrounded by many asteroids
    or under high collision threat with several asteroids in trigger radius.
    """
    return (
        ctrl.Rule(nearby_var["MANY"], mine_out["Y"]),
        ctrl.Rule(nearby_var["SOME"] & threat_var["H"], mine_out["Y"]),
        ctrl.Rule(nearby_var["SOME"] & (threat_var["M"] | threat_var["L"]), mine_out["N"]),
        ctrl.Rule(nearby_var["FEW"], mine_out["N"]),
    )


def build_pvp_mine_fis_rules(enemy_dist_var, threat_var, pvp_mine_out):
    """
    Node 5 (Child of Threat FIS): Deploys an offensive mine when a live enemy's
    predicted intercept point is Near (N) and local collision threat is L or M.
    Holds under H threat to avoid self-trapping (Node 4 still handles defensive
    asteroid mines), and uses a Mid (M) consequent at Medium distance / Low threat
    so the GA can smoothly tune the drop threshold via enemy_mine_close_d/mid_d.
    """
    return (
        ctrl.Rule(enemy_dist_var["N"] & (threat_var["L"] | threat_var["M"]), pvp_mine_out["Y"]),
        ctrl.Rule(enemy_dist_var["N"] & threat_var["H"], pvp_mine_out["N"]),
        ctrl.Rule(enemy_dist_var["M"] & threat_var["L"], pvp_mine_out["M"]),
        ctrl.Rule(enemy_dist_var["M"] & (threat_var["M"] | threat_var["H"]), pvp_mine_out["N"]),
        ctrl.Rule(enemy_dist_var["F"], pvp_mine_out["N"]),
    )