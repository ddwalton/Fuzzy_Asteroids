from skfuzzy import control as ctrl


def build_aim_fis_rules(theta_delta, bullet_time, target_dist, aim_turn_rate, fire):
    """
    Builds the rule iterable for the aimbot Mamdani FIS using linguistic labels
    (NL, NM, NS, NZ, PS, PM, PL) on heading error.
    """
    aim_fis_rules = (
        # large and medium negative heading error -> turn right hard/medium, do not fire
        ctrl.Rule(theta_delta["NL"] & (bullet_time["S"] | bullet_time["M"]), (aim_turn_rate["NL"], fire["N"])),
        ctrl.Rule(theta_delta["NM"] & (bullet_time["S"] | bullet_time["M"]), (aim_turn_rate["NM"], fire["N"])),
        ctrl.Rule(theta_delta["NL"] & bullet_time["L"], (aim_turn_rate["NM"], fire["N"])),
        ctrl.Rule(theta_delta["NM"] & bullet_time["L"], (aim_turn_rate["NS"], fire["N"])),

        # small negative / near-zero negative heading error -> fine left/right tracking and firing
        ctrl.Rule(theta_delta["NS"] & bullet_time["S"], (aim_turn_rate["NS"], fire["Y"])),
        ctrl.Rule(theta_delta["NS"] & (bullet_time["M"] | bullet_time["L"]), (aim_turn_rate["NS"], fire["N"])),
        ctrl.Rule(theta_delta["NZ"] & bullet_time["S"], (aim_turn_rate["NZ"], fire["Y"])),
        ctrl.Rule(theta_delta["NZ"] & (bullet_time["M"] | bullet_time["L"]), (aim_turn_rate["NZ"], fire["Y"])),

        # near-zero positive / small positive heading error
        ctrl.Rule(theta_delta["PS"] & bullet_time["S"], (aim_turn_rate["PS"], fire["Y"])),
        ctrl.Rule(theta_delta["PS"] & (bullet_time["M"] | bullet_time["L"]), (aim_turn_rate["PS"], fire["N"])),

        # medium and large positive heading error -> turn left medium/hard, do not fire
        ctrl.Rule(theta_delta["PM"] & (bullet_time["S"] | bullet_time["M"]), (aim_turn_rate["PM"], fire["N"])),
        ctrl.Rule(theta_delta["PL"] & (bullet_time["S"] | bullet_time["M"]), (aim_turn_rate["PL"], fire["N"])),
        ctrl.Rule(theta_delta["PM"] & bullet_time["L"], (aim_turn_rate["PS"], fire["N"])),
        ctrl.Rule(theta_delta["PL"] & bullet_time["L"], (aim_turn_rate["PM"], fire["N"])),

        # fallback when target is out of useful range
        ctrl.Rule(target_dist["F"], (aim_turn_rate["NZ"], fire["N"])),
    )
    return aim_fis_rules


def build_avoidance_fis_rules(
    min_d_cpa,
    min_t_cpa,
    longitudinal_escape,
    lateral_escape,
    evade_turn_rate,
    evasion_weight,
    thrust,
):
    """
    Builds the rule iterable for the object-avoidance Mamdani FIS using linguistic
    labels (NL, NM, NS, NZ, PS, PM, PL) on lateral_escape.
    """
    avoidance_fis_rules = (
        # urgent close + soon threats: turn toward lateral escape and raise evasion blend weight
        ctrl.Rule(min_d_cpa["N"] & min_t_cpa["S"] & lateral_escape["NL"], (evade_turn_rate["NL"], evasion_weight["PL"])),
        ctrl.Rule(min_d_cpa["N"] & min_t_cpa["S"] & lateral_escape["NM"], (evade_turn_rate["NM"], evasion_weight["PL"])),
        ctrl.Rule(min_d_cpa["N"] & min_t_cpa["S"] & lateral_escape["NS"], (evade_turn_rate["NS"], evasion_weight["PM"])),
        ctrl.Rule(min_d_cpa["N"] & min_t_cpa["S"] & lateral_escape["NZ"], (evade_turn_rate["NZ"], evasion_weight["PM"])),
        ctrl.Rule(min_d_cpa["N"] & min_t_cpa["S"] & lateral_escape["PS"], (evade_turn_rate["PS"], evasion_weight["PM"])),
        ctrl.Rule(min_d_cpa["N"] & min_t_cpa["S"] & lateral_escape["PM"], (evade_turn_rate["PM"], evasion_weight["PL"])),
        ctrl.Rule(min_d_cpa["N"] & min_t_cpa["S"] & lateral_escape["PL"], (evade_turn_rate["PL"], evasion_weight["PL"])),

        # moderate clearance or later CPA: lighter turn and moderate blend weight
        ctrl.Rule((min_d_cpa["M"] | min_t_cpa["M"]) & lateral_escape["NL"], (evade_turn_rate["NM"], evasion_weight["PM"])),
        ctrl.Rule((min_d_cpa["M"] | min_t_cpa["M"]) & lateral_escape["NM"], (evade_turn_rate["NS"], evasion_weight["PM"])),
        ctrl.Rule((min_d_cpa["M"] | min_t_cpa["M"]) & (lateral_escape["NS"] | lateral_escape["NZ"] | lateral_escape["PS"]), (evade_turn_rate["NZ"], evasion_weight["PS"])),
        ctrl.Rule((min_d_cpa["M"] | min_t_cpa["M"]) & lateral_escape["PM"], (evade_turn_rate["PS"], evasion_weight["PM"])),
        ctrl.Rule((min_d_cpa["M"] | min_t_cpa["M"]) & lateral_escape["PL"], (evade_turn_rate["PM"], evasion_weight["PM"])),

        # safe distance or distant CPA: low evasion weight so aimbot dominates
        ctrl.Rule(min_d_cpa["F"] & min_t_cpa["L"], (evade_turn_rate["NZ"], evasion_weight["NZ"])),

        # longitudinal thrust control: reverse/brake when threat is ahead, cruise otherwise
        ctrl.Rule(longitudinal_escape["NL"] | longitudinal_escape["NM"], thrust["NL"]),
        ctrl.Rule(longitudinal_escape["NS"], thrust["NS"]),
        ctrl.Rule(longitudinal_escape["NZ"] | longitudinal_escape["PS"], thrust["PS"]),
        ctrl.Rule(longitudinal_escape["PM"] | longitudinal_escape["PL"], thrust["PL"]),
    )
    return avoidance_fis_rules