#!/usr/bin/env python3
"""
OPTO-FRUIT Quantitative Feasibility Calculator & OPTO-FRUIT-12 Scorer
===================================================================
Zero-dependency Python 3 companion tool for:
"Optogenetic Control of Postharvest Fruit Quality Remains Unvalidated:
Synthetic Gene Circuits, Tissue Optics, and Translational Kill Gates"
(Submitted to Gene Reports, Elsevier)

Implements:
  1. PULSE relative spectral leakage & discrimination ratio (Ref. [5]).
  2. Diffused-boundary optical penetration & Hill activation model (Sec. 6.1, S4).
  3. Expression-clock (dM/dt, dP/dt) and positive-feedback persistence ODEs (Sec. 6.2, S4).
  4. Genotype-by-light causal contrast Delta (Sec. 8.1).
  5. OPTO-FRUIT-12 standardized reporting checklist & Go/No-Go readiness scorer.

License: CC BY 4.0 (Open Science Companion Asset)
"""

from __future__ import annotations
import argparse
import json
import math
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple


def pulse_leakage_metrics(
    ron_white_mean: float = 33.1,
    ron_red_mean: float = 100.0,
    pulse_white_mean: float = 0.40,
    pulse_red_mean: float = 100.0,
) -> Dict[str, float]:
    """Compute operational white-mix/red relative leakage (%) and fold reduction.

    Defaults reproduce the source-data summary reported from Ochoa-Fernandez et al.
    (2020, Nature Methods 17, 717-725, Fig. 3c; n = 6 Arabidopsis protoplast samples).
    """
    if ron_red_mean <= 0 or pulse_red_mean <= 0:
        raise ValueError("Red-light reference output must be positive.")
    l_ron = 100.0 * (ron_white_mean / ron_red_mean)
    l_pulse = 100.0 * (pulse_white_mean / pulse_red_mean)
    fold_reduction = l_ron / l_pulse if l_pulse > 0 else float("inf")
    return {
        "ron_relative_leakage_pct": round(l_ron, 4),
        "pulse_relative_leakage_pct": round(l_pulse, 4),
        "leakage_reduction_fold": round(fold_reduction, 2),
    }


def delivered_photon_dose(
    surface_flux_umol_m2_s: float,
    exposure_duration_s: float,
    transfer_factor: float,
    duty_cycle: float = 1.0,
) -> float:
    """Compute delivered photon dose D(z, lambda) = I0 * T * t * duty_cycle (umol photons m^-2)."""
    if not (0.0 <= transfer_factor <= 1.0):
        raise ValueError("transfer_factor T(z, lambda) must lie in [0, 1].")
    if not (0.0 <= duty_cycle <= 1.0):
        raise ValueError("duty_cycle must lie in [0, 1].")
    if surface_flux_umol_m2_s < 0 or exposure_duration_s < 0:
        raise ValueError("Flux and duration must be non-negative.")
    return surface_flux_umol_m2_s * transfer_factor * exposure_duration_s * duty_cycle


def optical_boundary_profile(
    x_over_sigma: float,
    z_over_ell: float,
    k_half: float = 0.30,
) -> Tuple[float, float]:
    """Dimensionless blurred-boundary optical intensity I and Hill activation A (S4).

    I(x, z) = 0.5 * erfc(x / (sqrt(2) * sigma)) * exp(-z / ell)
    A(x, z) = I^2 / (k_half^2 + I^2)
    """
    intensity = 0.5 * math.erfc(x_over_sigma / math.sqrt(2.0)) * math.exp(-z_over_ell)
    activation = (intensity ** 2) / (k_half ** 2 + intensity ** 2)
    return intensity, activation


def simulate_feedback_clock(
    kf: float = 0.0,
    ku: float = 0.6,
    kd: float = 1.0,
    k_half: float = 0.4,
    r0: float = 0.01,
    t_light_off: float = 2.0,
    t_end: float = 12.0,
    dt: float = 0.01,
) -> Dict[str, float]:
    """Integrate dimensionless regulatory clock via 4th-order Runge-Kutta (S4).

    dr/dt = ku * u(t) + kf * r^2 / (K^2 + r^2) - kd * r
    where u(t) = 1 for 0 <= t <= t_light_off, and 0 afterwards.
    """
    def deriv(t: float, r: float) -> float:
        u = 1.0 if t <= t_light_off else 0.0
        return ku * u + kf * (r * r) / (k_half * k_half + r * r) - kd * r

    t = 0.0
    r = r0
    r_at_off = r0
    r_peak = r0
    steps = int(round(t_end / dt))
    for i in range(steps):
        k1 = deriv(t, r)
        k2 = deriv(t + 0.5 * dt, r + 0.5 * dt * k1)
        k3 = deriv(t + 0.5 * dt, r + 0.5 * dt * k2)
        k4 = deriv(t + dt, r + dt * k3)
        r = max(0.0, r + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4))
        t = (i + 1) * dt
        if r > r_peak:
            r_peak = r
        if abs(t - t_light_off) < 0.5 * dt:
            r_at_off = r

    persistence_ratio = (r / r_at_off) if r_at_off > 0 else 0.0
    return {
        "kf": kf,
        "r_at_light_off": round(r_at_off, 4),
        "r_peak": round(r_peak, 4),
        "r_final": round(r, 4),
        "persistence_ratio_final_vs_off": round(persistence_ratio, 4),
    }


def simulate_expression_clock(
    alpha_f_on: float = 1.0,
    delta_m: float = 0.35,
    k_trans: float = 0.5,
    delta_p: float = 0.10,
    t_light_off: float = 4.0,
    t_end: float = 24.0,
    dt: float = 0.02,
) -> Dict[str, float]:
    """Integrate minimal expression clock dM/dt = alpha*f(D) - delta_m*M, dP/dt = k*M - delta_p*P."""
    m, p = 0.0, 0.0
    t = 0.0
    p_peak = 0.0
    t_peak = 0.0
    p_at_off = 0.0
    steps = int(round(t_end / dt))
    for i in range(steps):
        inp = alpha_f_on if t <= t_light_off else 0.0
        dm = inp - delta_m * m
        dp = k_trans * m - delta_p * p
        m = max(0.0, m + dt * dm)
        p = max(0.0, p + dt * dp)
        t = (i + 1) * dt
        if p > p_peak:
            p_peak = p
            t_peak = t
        if abs(t - t_light_off) < 0.5 * dt:
            p_at_off = p
    return {
        "protein_at_light_off": round(p_at_off, 4),
        "protein_peak": round(p_peak, 4),
        "time_of_protein_peak": round(t_peak, 2),
        "protein_final": round(p, 4),
        "protein_half_life_ln2_over_delta_p": round(math.log(2.0) / delta_p, 2),
    }


def genotype_by_light_contrast(
    y_eng_on: float,
    y_eng_off: float,
    y_ctrl_on: float,
    y_ctrl_off: float,
) -> float:
    """Compute causal genotype-by-light contrast Delta (Sec. 8.1)."""
    return (y_eng_on - y_eng_off) - (y_ctrl_on - y_ctrl_off)


@dataclass
class OptoFruit12Report:
    """OPTO-FRUIT-12 standardized reporting checklist & Go/No-Go gate."""
    # Domain A: Optical Dosimetry & Controls (4 items)
    calibrated_surface_spectrum_and_flux: bool
    depth_and_lateral_attenuation_measured: bool
    matched_wt_and_inactive_actuator_controls: bool
    imaging_light_included_in_dose_record: bool
    # Domain B: Molecular Target & Kinetics (4 items)
    endogenous_target_engaged_in_fruit: bool
    chromophore_or_cofactor_sufficiency_verified: bool
    light_off_persistence_or_reversibility_measured: bool
    hierarchical_biological_units_respected: bool
    # Domain C: Food Quality, Safety & Operations (4 items)
    eating_quality_panel_sugars_acids_volatiles: bool
    glycoalkaloid_or_chemical_safety_profiled: bool
    benchmarked_against_commercial_comparator: bool
    energy_throughput_and_rejection_accounted: bool

    def evaluate(self) -> Dict[str, object]:
        fields = asdict(self)
        domain_a = sum(
            fields[k] for k in [
                "calibrated_surface_spectrum_and_flux",
                "depth_and_lateral_attenuation_measured",
                "matched_wt_and_inactive_actuator_controls",
                "imaging_light_included_in_dose_record",
            ]
        )
        domain_b = sum(
            fields[k] for k in [
                "endogenous_target_engaged_in_fruit",
                "chromophore_or_cofactor_sufficiency_verified",
                "light_off_persistence_or_reversibility_measured",
                "hierarchical_biological_units_respected",
            ]
        )
        domain_c = sum(
            fields[k] for k in [
                "eating_quality_panel_sugars_acids_volatiles",
                "glycoalkaloid_or_chemical_safety_profiled",
                "benchmarked_against_commercial_comparator",
                "energy_throughput_and_rejection_accounted",
            ]
        )
        total = domain_a + domain_b + domain_c
        if domain_a == 4 and domain_b == 4 and domain_c == 4:
            decision = "GO (Translational Pilot Ready)"
        elif domain_a >= 3 and domain_b >= 3 and total >= 8:
            decision = "CONDITIONAL (Mechanism Validated; Hold Commercial Scale-Up)"
        else:
            decision = "NO-GO (Critical Control, Dosimetry, or Quality Gate Missing)"
        return {
            "domain_a_dosimetry_controls": f"{domain_a}/4",
            "domain_b_molecular_kinetics": f"{domain_b}/4",
            "domain_c_quality_safety_ops": f"{domain_c}/4",
            "total_score": f"{total}/12",
            "gate_decision": decision,
        }


def run_benchmark_demo() -> Dict[str, object]:
    """Run reproducible verification suite matching manuscript equations."""
    pulse = pulse_leakage_metrics()
    surface_i, surface_a = optical_boundary_profile(x_over_sigma=0.0, z_over_ell=0.0)
    depth2_i, depth2_a = optical_boundary_profile(x_over_sigma=0.0, z_over_ell=2.0)
    rev_clock = simulate_feedback_clock(kf=0.0)
    mem_clock = simulate_feedback_clock(kf=1.2)
    expr_clock = simulate_expression_clock()
    sample_checklist = OptoFruit12Report(
        calibrated_surface_spectrum_and_flux=True,
        depth_and_lateral_attenuation_measured=False,
        matched_wt_and_inactive_actuator_controls=True,
        imaging_light_included_in_dose_record=True,
        endogenous_target_engaged_in_fruit=False,
        chromophore_or_cofactor_sufficiency_verified=True,
        light_off_persistence_or_reversibility_measured=False,
        hierarchical_biological_units_respected=True,
        eating_quality_panel_sugars_acids_volatiles=False,
        glycoalkaloid_or_chemical_safety_profiled=False,
        benchmarked_against_commercial_comparator=False,
        energy_throughput_and_rejection_accounted=False,
    ).evaluate()
    return {
        "pulse_leakage_ref5": pulse,
        "optical_boundary_surface_vs_2ell": {
            "z0_intensity": round(surface_i, 4),
            "z0_activation": round(surface_a, 4),
            "z2_intensity": round(depth2_i, 4),
            "z2_activation": round(depth2_a, 4),
        },
        "regulatory_clock_reversible_kf0": rev_clock,
        "regulatory_clock_memory_kf1p2": mem_clock,
        "expression_clock_illustrative": expr_clock,
        "opto_fruit_12_current_field_baseline": sample_checklist,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="OPTO-FRUIT Quantitative Feasibility Calculator & OPTO-FRUIT-12 Scorer"
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print benchmark outputs as formatted JSON.",
    )
    args = parser.parse_args()
    results = run_benchmark_demo()
    if args.json:
        print(json.dumps(results, indent=2))
    else:
        print("=== OPTO-FRUIT Companion Calculator: Benchmark Verification ===")
        for section, payload in results.items():
            print(f"\n[{section}]")
            for k, v in payload.items():
                print(f"  {k}: {v}")


if __name__ == "__main__":
    main()