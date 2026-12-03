#!/usr/bin/env python3
"""Generate snapshot-RAIM reference values.

Equations follow Brown, "A Baseline GPS RAIM Scheme and a Note on the
Equivalence of Three RAIM Methods", Navigation 39(3), 1992: weighted residual
chi-square, Qvv = I-H(H' H)^-1H', w_i=v_i/sqrt(Qvv_ii), and protection-level
slopes times the detectable bias. Quantiles are from SciPy.
"""
import argparse
import hashlib
import json
import math
import multiprocessing
import tempfile
from pathlib import Path
import mpmath as mp
import numpy as np
import scipy
from scipy.optimize import brentq
from scipy.stats import ncx2, norm

from cephes_reference import XSF_REVISION, cephes_build, cephes_reference
from ppp_raim_reference import slope_case as mp_slope_case
from statistics_arithmetic import bits, portable_math_provenance

HERE = Path(__file__).resolve()
OUT = HERE.parent.parent / "tests/fixtures/ppp_raim_oracles.json"

SAT = [[20200000.,13000000.,21500000.],[-21300000.,14500000.,20700000.],
       [15200000.,-22000000.,19500000.],[-18200000.,-16000000.,21000000.],
       [22000000.,-12000000.,20200000.],[-12000000.,23000000.,18000000.]]
TRUTH=np.array([3512900.,780500.,5248700.])
# WGS84 geodetic latitude/longitude, iterated independently of sidereon.
lon=float(np.arctan2(TRUTH[1],TRUTH[0])); p=float(np.hypot(TRUTH[0],TRUTH[1])); lat=float(np.arctan2(TRUTH[2],p*(1-6.6943799901413165e-3)))
for _ in range(12):
    n=6378137./np.sqrt(1-6.6943799901413165e-3*np.sin(lat)**2)
    lat=float(np.arctan2(TRUTH[2]+6.6943799901413165e-3*n*np.sin(lat),p))

def los(satellite):
    delta = [float(coordinate - origin) for coordinate, origin in zip(satellite, TRUTH, strict=True)]
    distance = math.sqrt(math.fsum(value * value for value in delta))
    return [value / distance for value in delta]


def solver_observations():
    with mp.workdps(60):
        receiver = list(map(mp.mpf, TRUTH.tolist()))
        ranges = []
        for point in SAT:
            sat = list(map(mp.mpf, point))
            distance = mp.sqrt(mp.fsum((s - r)**2 for s, r in zip(sat, receiver, strict=True)))
            sagnac = mp.mpf("7.2921151467e-5") * (sat[0]*receiver[1] - sat[1]*receiver[0]) / 299792458
            ranges.append(distance + sagnac)
        return {
            "code_bits": [bits(value + mp.mpf("12.5")) for value in ranges],
            "phase_bits": [bits(value + mp.mpf("12.75") + i / mp.mpf(10))
                           for i, value in enumerate(ranges)],
        }


def solver_design_case(lines_of_sight, clocks, code_weights):
    phase_weights = [1.0] * len(clocks)
    truth = mp_slope_case(lines_of_sight, lat, lon, code_weights, phase_weights, clocks)
    return {
        "clock_indices": clocks,
        "code_weights_inverse_sigma": code_weights,
        "phase_weights_inverse_sigma": phase_weights,
        "dof": truth["dof"],
        "threshold": float(truth["threshold"]),
        "normal_condition_number_2": truth["normal_condition_number_2"],
        "hpl_m": float(truth["hpl_slope"]),
        "vpl_m": float(truth["vpl_slope"]),
    }


def mp_ncx2_cdf_radial(x, dof, bias, derivative=False, working_dps=150):
    """50-digit radial integral, stable when bias**2 is enormous."""
    x=mp.mpf(x); bias=mp.mpf(bias); radius=mp.sqrt(x)
    def erfc_tail(value):
        if value < 20:
            return mp.erfc(value)
        term=mp.mpf(1); total=term; previous=abs(term)
        for n in range(1,513):
            term *= -mp.mpf(2*n-1)/(2*value*value)
            if abs(term) >= previous:
                break
            total += term; previous=abs(term)
            if abs(term) <= mp.eps*abs(total):
                break
        return mp.exp(-value*value)*total/(value*mp.sqrt(mp.pi))
    def folded(remaining):
        # Guard digits are required when two far-tail erfc values are close;
        # the returned oracle is rounded back to the configured 50 digits.
        with mp.workdps(mp.mp.dps+80):
            lower=(bias-remaining)/mp.sqrt(2)
            upper=(bias+remaining)/mp.sqrt(2)
            return +(erfc_tail(lower)-erfc_tail(upper))/2
    folded_derivative=lambda remaining: (mp.exp(-(remaining+bias)**2/2)-mp.exp(-(remaining-bias)**2/2))/mp.sqrt(2*mp.pi)
    if dof == 1:
        return folded_derivative(radius) if derivative else folded(radius)
    perpendicular=mp.mpf(dof-1)
    scale=mp.power(2,1-perpendicular/2)/mp.gamma(perpendicular/2)
    # Integrate in angle rather than the perpendicular radius.  The direct
    # radius form has a square-root endpoint singularity at sqrt(x), which can
    # make adaptive quadrature miss relative mass in very small tails.
    def integrand(angle):
        value=radius*mp.sin(angle)
        remaining=radius*mp.cos(angle)
        probability=folded_derivative(remaining) if derivative else folded(remaining)
        jacobian=radius*mp.cos(angle)
        return scale*value**(perpendicular-1)*mp.exp(-value*value/2)*probability*jacobian
    # At a 1e-100 target, mpmath's adaptive error estimator needs guard digits
    # to distinguish the requested 50-digit tail from a prematurely accepted
    # quadrature result.  Round the guarded result back to the oracle precision.
    with mp.workdps(working_dps):
        result=mp.quad(integrand,[0,mp.pi/2])
    return +result

NCX2_DOFS=(1,2,3,4,8,20)
NCX2_THRESHOLDS=(1.0,10.83,100.0,400.0,1500.0,1e4,1e6,1e10)
NCX2_PMDS=(1e-1,1e-3,1e-7,1e-16,1e-25,1e-100)

def noncentral_bias_case(arguments):
    dof,threshold,p_md=arguments
    central_logcdf=float(ncx2.logcdf(threshold,dof,0.0))
    if central_logcdf < np.log(p_md):
        return {"dof":dof,"threshold":threshold,"p_md":p_md,"pbias":None}
    objective=lambda bias:float(ncx2.logcdf(threshold,dof,bias*bias)-np.log(p_md))
    hi=max(8.0,np.sqrt(threshold)+50.0)
    scipy_bias=brentq(objective,0.0,hi,xtol=5e-15,rtol=4*np.finfo(float).eps)
    target=mp.mpf(str(p_md))
    radial_seed=np.sqrt(threshold)-norm.ppf(p_md)
    scipy_residual=objective(scipy_bias)
    seed=scipy_bias if np.isfinite(scipy_residual) and abs(scipy_residual) < 1e-8 else radial_seed
    root=mp.mpf(str(seed))
    working_dps=50+max(20,int(np.ceil(-np.log10(p_md))))
    for _ in range(6):
        probability=mp_ncx2_cdf_radial(mp.mpf(str(threshold)),dof,root,working_dps=working_dps)
        probability_derivative=mp_ncx2_cdf_radial(mp.mpf(str(threshold)),dof,root,True,working_dps)
        derivative=probability_derivative/probability
        correction=(mp.log(probability)-mp.log(target))/derivative
        root-=correction
        if abs(correction) < mp.mpf("1e-45"):
            break
    return {"dof":dof,"threshold":threshold,"p_md":p_md,
            "pbias":mp.nstr(root,52),
            "d_pbias_d_logcdf":mp.nstr(1/derivative,52),
            "scipy_pbias":scipy_bias}

def noncentral_bias_grid():
    arguments=[(dof,threshold,p_md) for dof in NCX2_DOFS
               for threshold in NCX2_THRESHOLDS for p_md in NCX2_PMDS]
    with multiprocessing.get_context("fork").Pool(processes=8) as pool:
        return pool.map(noncentral_bias_case,arguments)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--snapshot-only", action="store_true")
    group.add_argument("--chi-square-only", action="store_true")
    parser.add_argument("--xsf-include", type=Path, required=True,
                        help=f"include directory from xsf {XSF_REVISION}")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as build:
        reference = cephes_reference(args.xsf_include, build)
        chi_square_isf = [bits(reference.chi2_isf(1e-3, k)) for k in range(1, 13)]
    if args.chi_square_only:
        payload = json.loads(OUT.read_text())
        payload["provenance"]["cephes"] = cephes_build()
        payload["provenance"]["generator_sha256"] = hashlib.sha256(HERE.read_bytes()).hexdigest()
        payload["provenance"].update(portable_math_provenance())
        payload["chi_square_isf_0p001_bits"] = chi_square_isf
        OUT.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
        return

    archived = json.loads(OUT.read_text()) if args.snapshot_only else {}
    mp.mp.dps = 50
    uniform = [0.1] * len(SAT)
    nonuniform = [0.1, 0.2, 0.15, 0.3, 0.12, 0.25]
    lines_of_sight = [los(satellite) for satellite in SAT]
    residuals = [[1.0, 0.25, 0.5, 2.0], [-2.0, 0.5, 1.5, 0.25], [0.75, -1.0, 2.0, 0.5]]
    weighted_sse = mp.fsum((mp.mpf(c)*cw/2)**2 + (mp.mpf(p)*pw/2)**2
                           for c, p, cw, pw in residuals)
    payload = {
        "provenance": {
            "cephes": cephes_build(),
            "references": {"implementation": ["SciPy chi2 quantiles"],
                           "specification": ["Brown, Navigation 39(3), 1992"]},
            "numpy": np.__version__, "scipy": scipy.__version__, "mpmath": mp.__version__,
            "generator_sha256": hashlib.sha256(HERE.read_bytes()).hexdigest(),
            "ppp_raim_reference_sha256": hashlib.sha256(
                HERE.with_name("ppp_raim_reference.py").read_bytes()).hexdigest(),
            "statistics_arithmetic_sha256": hashlib.sha256(
                HERE.with_name("statistics_arithmetic.py").read_bytes()).hexdigest(),
            "noncentral_bias_grid_mpmath": archived.get("provenance", {}).get(
                "noncentral_bias_grid_mpmath", archived.get("provenance", {}).get("mpmath", mp.__version__)),
            **portable_math_provenance(),
        },
        "inputs": {"false_alarm_probability": 1e-3, "missed_detection_probability": 1e-3,
                   "receiver_ecef_m": TRUTH.tolist(), "receiver_geodetic_rad": [lat, lon],
                   "satellite_ecef_m": SAT},
        "line_of_sight_ecef": lines_of_sight,
        "chi_square_isf_0p001_bits": chi_square_isf,
        "mpmath_slope_cases": [mp_slope_case(lines_of_sight, lat, lon, [1.0]*n) for n in (6, 5)],
        "noncentral_bias_grid": archived["noncentral_bias_grid"] if args.snapshot_only else noncentral_bias_grid(),
        "mpmath_weighted_protection": mp_slope_case(lines_of_sight, lat, lon, uniform),
        "weighted_solver_observations": solver_observations(),
        "mpmath_weighted_solver_protection":
            mp_slope_case(lines_of_sight, lat, lon, uniform, phase_weights=[1.0] * len(SAT)),
        "nonuniform_weights_inverse_sigma": nonuniform,
        "mpmath_nonuniform_weighted_protection": mp_slope_case(lines_of_sight, lat, lon, nonuniform),
        "solver_design_cases": [
            solver_design_case(lines_of_sight, [0, 0, 0, 1, 1, 1], [1.0] * 6),
            solver_design_case(lines_of_sight, [0] * 6, nonuniform),
        ],
        "global": {"residuals": residuals, "sigma": 2.0, "n_states": 5,
                   "weighted_sse": float(weighted_sse)},
    }
    OUT.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
