"""Compare pinned/ordinary reference chains against Sidereon bit for bit and write results.json.

Every binary64 comparison uses exact 64-bit IEEE-754 bit equality (zero
tolerance) and reports values compared, values bit-equal, largest ULP
difference, largest physical difference, and the worst case.
"""

from __future__ import annotations

import argparse
import ast
import io
import json
import math
import os
import platform
import re
import statistics
import subprocess
import sys
import tokenize
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from hexfloat import hex_to_f64, ulp_distance

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


STEP_TABLE = [
    {
        "chain": "station_and_passes",
        "step": "1.1",
        "description": "RINEX observations and navigation -> receiver ECEF position",
        "sidereon_call": "positioning::solve_rtklib (with ObservationFile::parse, BroadcastEphemeris::from_nav, spp_inputs_from_rinex_obs)",
        "sidereon_option": "named RTKLIB entry solve_rtklib with RtklibSppOptions::default(); general default positioning::solve also measured",
        "reference": "RTKLIB demo5 (75a2e56275485b21a67bd35bc94bbeb8936e1a74) readrnx, pntpos",
        "existing_to_bits_test": "crates/sidereon-core/tests/rtklib_wrapper_quality.rs::rtklib_pre_update_chi_square_and_variances_match",
    },
    {
        "chain": "station_and_passes",
        "step": "1.2",
        "description": "Earth-fixed position -> WGS84 geodetic latitude, longitude, height",
        "sidereon_call": "astro::frames::transforms::geodetic_from_ecef_proj",
        "sidereon_option": "named PROJ entry geodetic_from_ecef_proj; general default itrf_to_geodetic also measured",
        "reference": "PROJ 9.3.0 via pyproj 3.6.1 Transformer(EPSG:4978 -> EPSG:4979, always_xy=True)",
        "existing_to_bits_test": "crates/sidereon-core/tests/geodetic_proj.rs::geodetic_from_ecef_proj_matches_pyproj_bits",
    },
    {
        "chain": "station_and_passes",
        "step": "1.3",
        "description": "Terrain height at geodetic longitude and latitude on a DTED tile",
        "sidereon_call": "terrain::DtedTerrain::height_m (default DtedInterpolation::Bilinear)",
        "sidereon_option": "default (bilinear)",
        "reference": "GDAL 3.10.3 DTED driver, GDALInvGeoTransform, GDALRasterInterpolateAtPoint(GRIORA_Bilinear), DTED_APPLY_PIXEL_IS_POINT=FALSE",
        "existing_to_bits_test": "crates/sidereon-core/src/terrain.rs::tests::dted_lookup_matches_gdal_bilinear_bits",
    },
    {
        "chain": "station_and_passes",
        "step": "1.4a",
        "description": "Satellite passes over station from TLE (rise, culmination, set, peak elevation)",
        "sidereon_call": "astro::passes::find_passes_for_satellite (PassFinderOptions { elevation_mask_deg: 10.0, ..Default })",
        "sidereon_option": "default search algorithm (time_tolerance_seconds = 0.0, OpsMode::Improved)",
        "reference": "python-sgp4 2.22 under Skyfield 1.54 EarthSatellite.find_events",
        "existing_to_bits_test": "crates/sidereon-core/tests/skyfield_passes.rs::find_passes_match_skyfield",
    },
    {
        "chain": "station_and_passes",
        "step": "1.4b",
        "description": "Topocentric elevation, azimuth, and range at pass event times",
        "sidereon_call": "astro::passes::look_angle_arc",
        "sidereon_option": "default (OpsMode::Improved, embedded UT1)",
        "reference": "python-sgp4 2.22 under Skyfield 1.54 (sat - topos).at(t).altaz()",
        "existing_to_bits_test": "crates/sidereon-core/tests/skyfield_passes.rs::look_angles_match_skyfield_bits",
    },
    {
        "chain": "station_and_passes",
        "step": "1.5a",
        "description": "Tropospheric zenith delay and Niell mapping along pass directions",
        "sidereon_call": "atmosphere::{Met::standard, tropo_zenith(Saastamoinen), tropo_mapping(Niell), tropo_slant}",
        "sidereon_option": "default (Saastamoinen + Niell)",
        "reference": "RTKLIB demo5 (75a2e56275485b21a67bd35bc94bbeb8936e1a74) tropmodel (at zenith) and tropmapf (IERS_MODEL undefined)",
        "existing_to_bits_test": "crates/sidereon-core/src/tropo/tests.rs::{saastamoinen_zenith_matches_rtklib_tropmodel_at_the_zenith, niell_mapping_and_day_of_year_match_rtklib_tropmapf}",
    },
    {
        "chain": "station_and_passes",
        "step": "1.5b",
        "description": "Ionospheric slant delay on an IONEX product along pass directions",
        "sidereon_call": "atmosphere::{Ionex::parse_str, ionex_slant_delay}",
        "sidereon_option": "default (IonexSlantPolicy::default())",
        "reference": "RTKLIB demo5 (75a2e56275485b21a67bd35bc94bbeb8936e1a74) readtec, iontec(opt=0)",
        "existing_to_bits_test": "crates/sidereon-core/src/ionex/tests.rs::ionex_slant_delay_matches_rtklib_iontec",
    },
    {
        "chain": "close_approach",
        "step": "2.1",
        "description": "TLEs -> TEME position and velocity states",
        "sidereon_call": "astro::sgp4::{Satellite::from_tle, Satellite::propagate_jd}",
        "sidereon_option": "default (OpsMode::Improved, WGS72)",
        "reference": "python-sgp4 2.22 Satrec.twoline2rv(WGS72), satrec.sgp4",
        "existing_to_bits_test": "crates/sidereon-core/tests/sgp4_vallado_oracle.rs::split_julian_dates_match_vallado_cpp_bits",
    },
    {
        "chain": "close_approach",
        "step": "2.2",
        "description": "Time and distance of closest approach between TLE pairs",
        "sidereon_call": "astro::tca::find_tca_candidates_between_tles (TcaFinderOptions::default())",
        "sidereon_option": "default (Skyfield find_minima cadence and refinement)",
        "reference": "Skyfield 1.54 searchlib.find_minima on TEME distance (as generate_skyfield_tca.py runs it)",
        "existing_to_bits_test": "crates/sidereon-core/tests/skyfield_tca.rs::default_tca_matches_skyfield_minima",
    },
    {
        "chain": "close_approach",
        "step": "2.3",
        "description": "Two states at TCA + covariances + hard-body radius -> collision probability",
        "sidereon_call": "astro::conjunction::collision_probability(..., PcMethod::Alfano2005)",
        "sidereon_option": "PcMethod::Alfano2005 (also CatalogScreeningOptions::default()); tca_collision_probability wrapper also measured",
        "reference": "Orekit 13.1.10 / Hipparchus 4.0.3 ShortTermEncounter2DDefinition + Alfano2005",
        "existing_to_bits_test": "crates/sidereon-core/src/astro/conjunction/oracle_tests.rs::orekit_encounter_and_screening",
    },
]


CONVERSIONS = {
    "chain1": [
        {
            "boundary": "1.1 -> 1.2",
            "quantity": "receiver ECEF position",
            "reference_arithmetic": "none (RTKLIB sol.rr[3] metres -> pyproj EPSG:4978 metres)",
            "sidereon_arithmetic": "none (RtklibSppSolution.position_m metres -> geodetic_from_ecef_proj metres)",
        },
        {
            "boundary": "1.2 -> 1.3",
            "quantity": "geodetic (lon, lat)",
            "reference_arithmetic": "none (pyproj always_xy=True outputs lon_deg, lat_deg -> GDALApplyGeoTransform lon_deg, lat_deg)",
            "sidereon_arithmetic": "none (geodetic_from_ecef_proj returns [lon_deg, lat_deg, alt_m] -> DtedTerrain::height_m(lon_deg, lat_deg))",
        },
        {
            "boundary": "1.2 -> 1.4",
            "quantity": "station geodetic axis order",
            "reference_arithmetic": "reorder (lon_deg, lat_deg, alt_m) -> wgs84.latlon(lat_deg, lon_deg, elevation_m=alt_m)",
            "sidereon_arithmetic": "reorder [lon_deg, lat_deg, alt_m] -> GroundStation { latitude_deg, longitude_deg, altitude_m }",
        },
        {
            "boundary": "1.4a -> 1.4b",
            "quantity": "pass event epochs",
            "reference_arithmetic": "none (Skyfield find_events Time passed directly to (sat - topos).at(t).altaz())",
            "sidereon_arithmetic": "none at call site, but SatellitePass stores UtcInstant in integer microseconds (narrowed from TT event time)",
        },
        {
            "boundary": "1.2 & 1.4b -> 1.5",
            "quantity": "geodetic & look angles (deg -> rad) and event epoch",
            "reference_arithmetic": "angle_rad = angle_deg * D2R (D2R = PI / 180.0); epoch = RTKLIB epoch2time(t.utc)",
            "sidereon_arithmetic": "angle_rad = angle_deg * DEG_TO_RAD (PI / 180.0); Instant::from_nanos(TimeScale::Utc, (unix_us - 946_728_000 * 10^6) * 1000)",
        },
        {
            "boundary": "1.5a (tropmodel + tropmapf)",
            "quantity": "combining zenith wet delay with Niell wet mapping",
            "reference_arithmetic": "zhd = tropmodel(..., 0.0), ztd = tropmodel(..., 0.7), slant_dry = zhd * mh, slant_total = zhd * mh + (ztd - zhd) * mw",
            "sidereon_arithmetic": "Met::standard(alt_m, humi) -> tropo_zenith returns separate (dry_m, wet_m) -> tropo_slant computes dry_m * mh + wet_m * mw",
        },
    ],
    "chain2": [
        {
            "boundary": "2.1 -> 2.2",
            "quantity": "SGP4 TEME state",
            "reference_arithmetic": "none (Skyfield EarthSatellite._position_and_velocity_TEME_km calls python-sgp4 satrec.sgp4 directly in km, km/s)",
            "sidereon_arithmetic": "none (find_tca_candidates_between_tles calls Satellite::propagate_jd directly in km, km/s)",
        },
        {
            "boundary": "2.2 -> 2.3",
            "quantity": "units km -> m and km^2 -> m^2",
            "reference_arithmetic": "Vector3D(r).scalarMultiply(1000.0), Vector3D(v).scalarMultiply(1000.0), cov.scalarMultiply(1e6), radius_km * 1000.0; Orekit outputs divided by 1000.0 back to km",
            "sidereon_arithmetic": "none at caller (collision_probability accepts km, km/s, km^2, km directly and performs the matching metre scaling internally)",
        },
    ],
}


def compare_hex_series(
    pairs: list[tuple[str, str, str]],
    unit: str,
    *,
    wrap_deg_360: bool = False,
) -> dict:
    """Compare a list of (case_label, hex_ref, hex_other) strictly by IEEE-754 bits."""
    compared = len(pairs)
    bit_equal = 0
    max_ulp: int | None = 0
    max_abs_diff = 0.0
    worst_ulp: dict | None = None
    worst_abs: dict | None = None

    for label, ha, hb in pairs:
        if ha == hb:
            bit_equal += 1
            continue
        fa = hex_to_f64(ha)
        fb = hex_to_f64(hb)
        ulp = ulp_distance(ha, hb)
        diff = abs(fa - fb) if (math.isfinite(fa) and math.isfinite(fb)) else math.inf
        if wrap_deg_360 and math.isfinite(diff):
            diff = min(diff, 360.0 - diff)
        entry = {
            "case": label,
            "reference_hex": ha,
            "other_hex": hb,
            "reference_value": fa,
            "other_value": fb,
            "ulp": ulp,
            "abs_diff": diff,
        }

        if worst_ulp is None:
            max_ulp = ulp
            worst_ulp = entry
        elif ulp is None:
            if max_ulp is not None or diff > worst_ulp["abs_diff"]:
                max_ulp = None
                worst_ulp = entry
        elif max_ulp is not None and (
            ulp > max_ulp or (ulp == max_ulp and diff > worst_ulp["abs_diff"])
        ):
            max_ulp = ulp
            worst_ulp = entry

        if (
            worst_abs is None
            or diff > max_abs_diff
            or (
                diff == max_abs_diff
                and (
                    (ulp is None and worst_abs["ulp"] is not None)
                    or (
                        ulp is not None
                        and worst_abs["ulp"] is not None
                        and ulp > worst_abs["ulp"]
                    )
                )
            )
        ):
            max_abs_diff = diff
            worst_abs = entry

    return {
        "compared": compared,
        "bit_equal": bit_equal,
        "mismatches": compared - bit_equal,
        "max_ulp": max_ulp,
        "max_abs_diff": max_abs_diff,
        "unit": unit,
        "worst_case": worst_ulp,
        "worst_abs_diff_case": worst_abs,
    }


def compare_int_series(pairs: list[tuple[str, int, int]], unit: str) -> dict:
    compared = len(pairs)
    exact = 0
    max_diff = 0
    worst = None
    for label, a, b in pairs:
        if a == b:
            exact += 1
            continue
        diff = abs(a - b)
        if worst is None or diff > max_diff:
            max_diff = diff
            worst = {"case": label, "reference": a, "other": b, "abs_diff": diff}
    return {
        "compared": compared,
        "bit_equal": exact,
        "mismatches": compared - exact,
        "max_ulp": None,
        "max_abs_diff": max_diff,
        "unit": unit,
        "worst_case": worst,
    }


def compare_step1_spp(ref_doc: dict, other_doc: dict) -> dict:
    ref_by = {e["epoch_index"]: e for e in ref_doc["epochs"]}
    oth_by = {e["epoch_index"]: e for e in other_doc["epochs"]}
    common = sorted(set(ref_by) & set(oth_by))
    status_pairs = [(f"epoch {i}", int(ref_by[i]["status"]), int(oth_by[i]["status"])) for i in common]
    solved = [i for i in common if ref_by[i]["status"] == 1 and oth_by[i]["status"] == 1]

    out: dict = {
        "epochs_reference": len(ref_by),
        "epochs_other": len(oth_by),
        "epochs_common": len(common),
        "solved_both": len(solved),
        "fields": {
            "status": compare_int_series(status_pairs, "flag"),
            "position_x_m": compare_hex_series(
                [(f"epoch {i}", ref_by[i]["position_m_bits"][0], oth_by[i]["position_m_bits"][0]) for i in solved],
                "m",
            ),
            "position_y_m": compare_hex_series(
                [(f"epoch {i}", ref_by[i]["position_m_bits"][1], oth_by[i]["position_m_bits"][1]) for i in solved],
                "m",
            ),
            "position_z_m": compare_hex_series(
                [(f"epoch {i}", ref_by[i]["position_m_bits"][2], oth_by[i]["position_m_bits"][2]) for i in solved],
                "m",
            ),
            "gps_clock_s": compare_hex_series(
                [(f"epoch {i}", ref_by[i]["gps_clock_s_bits"], oth_by[i]["gps_clock_s_bits"]) for i in solved],
                "s",
            ),
        },
    }
    if solved and "chi_square_bits" in ref_by[solved[0]] and "chi_square_bits" in oth_by[solved[0]]:
        out["fields"]["chi_square"] = compare_hex_series(
            [(f"epoch {i}", ref_by[i]["chi_square_bits"], oth_by[i]["chi_square_bits"]) for i in solved],
            "dimensionless",
        )
    if solved and "iterations" in ref_by[solved[0]] and "iterations" in oth_by[solved[0]]:
        out["fields"]["iterations"] = compare_int_series(
            [(f"epoch {i}", int(ref_by[i]["iterations"]), int(oth_by[i]["iterations"])) for i in solved],
            "count",
        )
    if solved and "used_count" in ref_by[solved[0]] and "used_count" in oth_by[solved[0]]:
        out["fields"]["used_count"] = compare_int_series(
            [(f"epoch {i}", int(ref_by[i]["used_count"]), int(oth_by[i]["used_count"])) for i in solved],
            "count",
        )
    if (
        solved
        and "inter_system_clock_s_bits" in ref_by[solved[0]]
        and "inter_system_clock_s_bits" in oth_by[solved[0]]
    ):
        for idx, sys_name in enumerate(("glo", "gal", "bds", "irn", "qzs")):
            out["fields"][f"isb_{sys_name}_s"] = compare_hex_series(
                [
                    (
                        f"epoch {i}",
                        ref_by[i]["inter_system_clock_s_bits"][idx],
                        oth_by[i]["inter_system_clock_s_bits"][idx],
                    )
                    for i in solved
                ],
                "s",
            )
    return out


def compare_step2_geodetic(ref_doc: dict, other_doc: dict) -> dict:
    ref_by = {e["epoch_index"]: e for e in ref_doc["epochs"]}
    oth_by = {e["epoch_index"]: e for e in other_doc["epochs"]}
    common = sorted(set(ref_by) & set(oth_by))
    return {
        "rows_reference": len(ref_by),
        "rows_other": len(oth_by),
        "rows_common": len(common),
        "fields": {
            "longitude_deg": compare_hex_series(
                [(f"epoch {i}", ref_by[i]["lon_deg_bits"], oth_by[i]["lon_deg_bits"]) for i in common],
                "deg",
            ),
            "latitude_deg": compare_hex_series(
                [(f"epoch {i}", ref_by[i]["lat_deg_bits"], oth_by[i]["lat_deg_bits"]) for i in common],
                "deg",
            ),
            "altitude_m": compare_hex_series(
                [(f"epoch {i}", ref_by[i]["alt_m_bits"], oth_by[i]["alt_m_bits"]) for i in common],
                "m",
            ),
        },
    }


def compare_step3_terrain(ref_doc: dict, other_doc: dict) -> dict:
    ref_by = {e["epoch_index"]: e for e in ref_doc["epochs"]}
    oth_by = {e["epoch_index"]: e for e in other_doc["epochs"]}
    common = sorted(set(ref_by) & set(oth_by))
    return {
        "rows_reference": len(ref_by),
        "rows_other": len(oth_by),
        "rows_common": len(common),
        "fields": {
            "terrain_height_m": compare_hex_series(
                [
                    (f"epoch {i}", ref_by[i]["terrain_height_m_bits"], oth_by[i]["terrain_height_m_bits"])
                    for i in common
                ],
                "m",
            ),
        },
    }


def compare_step4_passes(ref_doc: dict, other_doc: dict) -> dict:
    ref_p = {(p["norad"], p["pass_index"]): p for p in ref_doc["passes"]}
    oth_p = {(p["norad"], p["pass_index"]): p for p in other_doc["passes"]}
    common_p = sorted(set(ref_p) & set(oth_p))

    ref_e = {(e["norad"], e["pass_index"], e["kind"]): e for e in ref_doc["events"]}
    oth_e = {(e["norad"], e["pass_index"], e["kind"]): e for e in other_doc["events"]}
    common_e = sorted(set(ref_e) & set(oth_e))

    def plabel(k):
        return f"NORAD {k[0]} pass {k[1]}"

    def elabel(k):
        return f"NORAD {k[0]} pass {k[1]} {k[2]}"

    return {
        "passes_reference": len(ref_p),
        "passes_other": len(oth_p),
        "passes_common": len(common_p),
        "events_reference": len(ref_e),
        "events_other": len(oth_e),
        "events_common": len(common_e),
        "pass_fields": {
            "aos_unix_us": compare_int_series(
                [(plabel(k), int(ref_p[k]["aos_unix_us"]), int(oth_p[k]["aos_unix_us"])) for k in common_p],
                "us",
            ),
            "culmination_unix_us": compare_int_series(
                [
                    (plabel(k), int(ref_p[k]["culmination_unix_us"]), int(oth_p[k]["culmination_unix_us"]))
                    for k in common_p
                ],
                "us",
            ),
            "los_unix_us": compare_int_series(
                [(plabel(k), int(ref_p[k]["los_unix_us"]), int(oth_p[k]["los_unix_us"])) for k in common_p],
                "us",
            ),
            "max_elevation_deg": compare_hex_series(
                [
                    (plabel(k), ref_p[k]["max_elevation_deg_bits"], oth_p[k]["max_elevation_deg_bits"])
                    for k in common_p
                ],
                "deg",
            ),
        },
        "look_angle_fields": {
            "elevation_deg": compare_hex_series(
                [
                    (elabel(k), ref_e[k]["elevation_deg_bits"], oth_e[k]["elevation_deg_bits"])
                    for k in common_e
                ],
                "deg",
            ),
            "azimuth_deg": compare_hex_series(
                [
                    (elabel(k), ref_e[k]["azimuth_deg_bits"], oth_e[k]["azimuth_deg_bits"])
                    for k in common_e
                ],
                "deg",
                wrap_deg_360=True,
            ),
            "range_km": compare_hex_series(
                [(elabel(k), ref_e[k]["range_km_bits"], oth_e[k]["range_km_bits"]) for k in common_e],
                "km",
            ),
        },
    }


def compare_step5_media(ref_doc: dict, other_doc: dict) -> dict:
    ref_e = {(e["norad"], e["pass_index"], e["kind"]): e for e in ref_doc["events"]}
    oth_e = {(e["norad"], e["pass_index"], e["kind"]): e for e in other_doc["events"]}
    common = sorted(set(ref_e) & set(oth_e))

    def elabel(k):
        return f"NORAD {k[0]} pass {k[1]} {k[2]}"

    field_specs = [
        ("tropo_zhd_m", "tropo_zhd_m_bits", "m"),
        ("tropo_ztd_m", "tropo_ztd_m_bits", "m"),
        ("tropo_map_dry", "tropo_map_dry_bits", "dimensionless"),
        ("tropo_map_wet", "tropo_map_wet_bits", "dimensionless"),
        ("tropo_slant_dry_m", "tropo_slant_dry_m_bits", "m"),
        ("tropo_slant_total_m", "tropo_slant_total_m_bits", "m"),
        ("iono_l1_m", "iono_l1_m_bits", "m"),
    ]
    return {
        "events_reference": len(ref_e),
        "events_other": len(oth_e),
        "events_common": len(common),
        "fields": {
            name: compare_hex_series(
                [(elabel(k), ref_e[k][key], oth_e[k][key]) for k in common], unit
            )
            for name, key, unit in field_specs
        },
    }


def compare_chain2_step1_sgp4(ref_doc: dict, other_doc: dict) -> dict:
    ref_s = {(s["norad"], s["grid_index"]): s for s in ref_doc["states"]}
    oth_s = {(s["norad"], s["grid_index"]): s for s in other_doc["states"]}
    common = sorted(set(ref_s) & set(oth_s))

    def slabel(k):
        return f"NORAD {k[0]} grid {k[1]}"

    fields = {}
    for axis, name in enumerate(("x", "y", "z")):
        fields[f"position_{name}_km"] = compare_hex_series(
            [
                (slabel(k), ref_s[k]["position_km_bits"][axis], oth_s[k]["position_km_bits"][axis])
                for k in common
            ],
            "km",
        )
    for axis, name in enumerate(("x", "y", "z")):
        fields[f"velocity_{name}_km_s"] = compare_hex_series(
            [
                (slabel(k), ref_s[k]["velocity_km_s_bits"][axis], oth_s[k]["velocity_km_s_bits"][axis])
                for k in common
            ],
            "km/s",
        )
    return {
        "states_reference": len(ref_s),
        "states_other": len(oth_s),
        "states_common": len(common),
        "fields": fields,
    }


def compare_chain2_step2_tca(ref_doc: dict, other_doc: dict) -> dict:
    ref_e = {(tuple(e["pair"]), e["event_index"]): e for e in ref_doc["encounters"]}
    oth_e = {(tuple(e["pair"]), e["event_index"]): e for e in other_doc["encounters"]}
    common = sorted(set(ref_e) & set(oth_e))

    def elabel(k):
        return f"{k[0][0]}-{k[0][1]} event {k[1]}"

    fields = {
        "jd_whole": compare_hex_series(
            [(elabel(k), ref_e[k]["jd_bits"][0], oth_e[k]["jd_bits"][0]) for k in common], "day"
        ),
        "jd_fraction": compare_hex_series(
            [(elabel(k), ref_e[k]["jd_bits"][1], oth_e[k]["jd_bits"][1]) for k in common], "day"
        ),
        "tca_seconds": compare_hex_series(
            [(elabel(k), ref_e[k]["seconds_bits"], oth_e[k]["seconds_bits"]) for k in common], "s"
        ),
        "miss_distance_km": compare_hex_series(
            [
                (elabel(k), ref_e[k]["miss_distance_km_bits"], oth_e[k]["miss_distance_km_bits"])
                for k in common
            ],
            "km",
        ),
    }
    for prefix, field_key, unit in (
        ("rel_pos", "rel_pos_km_bits", "km"),
        ("rel_vel", "rel_vel_km_s_bits", "km/s"),
        ("pos_a", "pos_a_km_bits", "km"),
        ("vel_a", "vel_a_km_s_bits", "km/s"),
        ("pos_b", "pos_b_km_bits", "km"),
        ("vel_b", "vel_b_km_s_bits", "km/s"),
    ):
        for axis, ax_name in enumerate(("x", "y", "z")):
            fields[f"{prefix}_{ax_name}_{unit.replace('/', '_')}"] = compare_hex_series(
                [(elabel(k), ref_e[k][field_key][axis], oth_e[k][field_key][axis]) for k in common],
                unit,
            )
    return {
        "pairs": ref_doc["pair_count"],
        "encounters_reference": len(ref_e),
        "encounters_other": len(oth_e),
        "encounters_common": len(common),
        "fields": fields,
    }


def compare_chain2_step3_pc(ref_doc: dict, other_doc: dict) -> dict:
    ref_e = {(tuple(e["pair"]), e["event_index"]): e for e in ref_doc["encounters"]}
    oth_e = {(tuple(e["pair"]), e["event_index"]): e for e in other_doc["encounters"]}
    common = sorted(set(ref_e) & set(oth_e))

    def elabel(k):
        return f"{k[0][0]}-{k[0][1]} event {k[1]}"

    nonzero_ref = sum(1 for k in common if hex_to_f64(ref_e[k]["pc_bits"]) > 0.0)
    nonzero_other = sum(1 for k in common if hex_to_f64(oth_e[k]["pc_bits"]) > 0.0)
    subnormal_ref = sum(
        1
        for k in common
        if 0.0 < hex_to_f64(ref_e[k]["pc_bits"]) < 2.2250738585072014e-308
    )

    specs = [
        ("miss_km", "miss_km_bits", "km"),
        ("relative_speed_km_s", "relative_speed_km_s_bits", "km/s"),
        ("sigma_x_km", "sigma_x_km_bits", "km"),
        ("sigma_z_km", "sigma_z_km_bits", "km"),
        ("pc", "pc_bits", "probability"),
    ]
    return {
        "encounters_reference": len(ref_e),
        "encounters_other": len(oth_e),
        "encounters_common": len(common),
        "nonzero_pc_reference": nonzero_ref,
        "nonzero_pc_other": nonzero_other,
        "subnormal_pc_reference": subnormal_ref,
        "fields": {
            name: compare_hex_series(
                [(elabel(k), ref_e[k][key], oth_e[k][key]) for k in common], unit
            )
            for name, key, unit in specs
        },
    }


def all_bit_equal(section: dict) -> bool:
    for key, ref_count in section.items():
        if key.endswith("_reference"):
            prefix = key[: -len("_reference")]
            other_key = f"{prefix}_other"
            common_key = f"{prefix}_common"
            if other_key in section and section[other_key] != ref_count:
                return False
            if common_key in section and section[common_key] != ref_count:
                return False
    for key in ("fields", "pass_fields", "look_angle_fields"):
        if key in section:
            for stats in section[key].values():
                if stats["mismatches"] != 0:
                    return False
    return True


def python_code_lines(path: Path) -> dict:
    """Code lines of a Python file (no blanks, comments, or docstrings), total and per definition."""
    source = path.read_text()
    tree = ast.parse(source)
    docstrings: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(getattr(first, "value", None), ast.Constant):
                docstrings.update(range(first.lineno, first.end_lineno + 1))
    code: set[int] = set()
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type in (
            tokenize.COMMENT,
            tokenize.NL,
            tokenize.NEWLINE,
            tokenize.INDENT,
            tokenize.DEDENT,
            tokenize.ENDMARKER,
        ):
            continue
        for lineno in range(tok.start[0], tok.end[0] + 1):
            if lineno not in docstrings:
                code.add(lineno)
    per = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            per[node.name] = sum(1 for line in code if node.lineno <= line <= node.end_lineno)
    return {"total": len(code), "by_definition": per}


def rust_code_lines(path: Path) -> dict:
    """Code lines of a Rust file before its test module, total and per definition."""
    lines = [line.strip() for line in path.read_text().split("#[cfg(test)]")[0].splitlines()]
    code = [line for line in lines if line and not line.startswith("//")]
    per: dict[str, int] = {}
    current = None
    for line in lines:
        if (
            line.startswith("fn ")
            or line.startswith("pub fn ")
            or line.startswith("struct ")
            or line.startswith("enum ")
        ):
            tokens = line.replace("pub ", "").split()
            current = tokens[1].split("(")[0].split("<")[0]
            per[current] = 0
        if current and line and not line.startswith("//"):
            per[current] += 1
    return {"total": len(code), "by_definition": per}


def c_java_code_lines(path: Path) -> dict:
    """Code lines of a C or Java file (no blanks or // or /* ... */ comments)."""
    text = re.sub(r"/\*.*?\*/", "", path.read_text(), flags=re.DOTALL)
    code = []
    for raw in text.splitlines():
        line = re.sub(r"//.*", "", raw).strip()
        if line:
            code.append(line)
    return {"total": len(code)}


def code_sizes() -> dict:
    """Count code lines, hand-written lines, libraries, file formats, and conversions."""
    rust_lib = rust_code_lines(HERE / "rust" / "src" / "lib.rs")
    rust_c1 = rust_code_lines(HERE / "rust" / "src" / "bin" / "sidereon_station_passes.rs")
    rust_c2 = rust_code_lines(HERE / "rust" / "src" / "bin" / "sidereon_close_approach.rs")
    py_c1_step1 = python_code_lines(HERE / "ref_step1_spp.py")
    py_c1_step2 = python_code_lines(HERE / "ref_step2_proj.py")
    py_c1_step3 = python_code_lines(HERE / "ref_step3_terrain.py")
    py_c1_step4 = python_code_lines(HERE / "ref_step4_skyfield_passes.py")
    py_c1_step5 = python_code_lines(HERE / "ref_step5_media.py")
    py_c2_s12 = python_code_lines(HERE / "ref_chain2_sgp4_tca.py")
    py_hex = python_code_lines(HERE / "hexfloat.py")
    py_sid = python_code_lines(HERE / "sidereon_python_chains.py")
    c_step1 = c_java_code_lines(HERE / "ref_step1_rtklib_spp.c")
    c_step3 = c_java_code_lines(HERE / "ref_step3_gdal_dted.c")
    c_step5 = c_java_code_lines(HERE / "ref_step5_rtklib_media.c")
    java_step3 = c_java_code_lines(HERE / "RefStep3OrekitPc.java")

    cli_rust_c1 = {
        "Args",
        "parse_args",
        "parse_chain1_config",
        "main",
        "run_isolated",
        "serialize_step4_passes",
        "serialize_step4_events",
        "serialize_step5_events",
        "serialize_chain1",
        "serialize_defaults",
    }
    glue_rust_c1 = {"utc_instant_to_j2000_instant", "civil_to_utc_instant", "julian_day_number", "utc_civil_sec_to_instant"}
    cli_rust_c2 = {
        "Args",
        "parse_args",
        "parse_chain2_config",
        "main",
        "run_isolated_step3",
        "parse_cov",
        "parse_vec3",
        "serialize_pc_rows",
        "serialize_chain2",
        "serialize_wrapper",
    }
    glue_rust_c2: set[str] = set()

    def split_rust(counted: dict, cli_set: set[str], glue_set: set[str]) -> dict:
        per = counted["by_definition"]
        cli = sum(v for k, v in per.items() if k in cli_set)
        glue = sum(v for k, v in per.items() if k in glue_set)
        return dict(counted, cli_and_output=cli, pipeline=counted["total"] - cli, written_by_hand=glue)

    # Hand-written algorithmic/glue helpers in the reference pipelines (excluding CLI/env verification):
    # - ref_step4_skyfield_passes.py: group_passes (Skyfield returns raw event arrays, not grouped passes), unix_us, utc_parts, parse_tle_catalog
    # - ref_step5_rtklib_media.c: zhd * mh + (ztd - zhd) * mw slant combination
    # - ref_chain2_sgp4_tca.py: distance wrapper & cadence calculation
    # - RefStep3OrekitPc.java: asymmetric/suppressed eigen fallback
    ref_c1_glue = (
        py_c1_step4["by_definition"].get("group_passes", 0)
        + py_c1_step4["by_definition"].get("unix_us", 0)
        + py_c1_step4["by_definition"].get("utc_parts", 0)
        + py_c1_step4["by_definition"].get("parse_tle_catalog", 0)
    )
    ref_c2_glue = py_c2_s12["by_definition"].get("teme", 0)

    return {
        "note": (
            "Same rules as composed-observables/compare.py: code lines exclude blanks, comments, "
            "docstrings, and test modules; pipeline excludes CLI parsing, isolated attribution hooks, "
            "output serialization, and environment verification; written_by_hand counts helper "
            "definitions bridging gaps between libraries."
        ),
        "chain1": {
            "sidereon_rust": {
                **split_rust(rust_c1, cli_rust_c1, glue_rust_c1),
                "shared_hex_tle_lines": rust_lib["total"],
                "libraries": ["sidereon-core"],
                "library_count": 1,
                "file_formats": ["RINEX 3 observation", "RINEX 3 navigation", "DTED Level 2", "TLE", "IONEX"],
                "file_format_count": 5,
                "conversions_between_steps": len(CONVERSIONS["chain1"]),
            },
            "sidereon_python": {
                "pipeline": py_sid["by_definition"].get("load_chain1_inputs", 0)
                + py_sid["by_definition"].get("run_chain1", 0),
                "written_by_hand": py_sid["by_definition"].get("standard_met", 0)
                + py_sid["by_definition"].get("civil_to_unix_us", 0)
                + py_sid["by_definition"].get("parse_tle_catalog", 0),
                "libraries": ["sidereon", "numpy"],
                "library_count": 2,
                "file_formats": ["RINEX 3 observation", "RINEX 3 navigation", "DTED Level 2", "TLE", "IONEX"],
                "file_format_count": 5,
            },
            "reference_chain": {
                "total": (
                    c_step1["total"]
                    + py_c1_step1["total"]
                    + py_c1_step2["total"]
                    + c_step3["total"]
                    + py_c1_step3["total"]
                    + py_c1_step4["total"]
                    + c_step5["total"]
                    + py_c1_step5["total"]
                ),
                "by_file": {
                    "ref_step1_rtklib_spp.c": c_step1["total"],
                    "ref_step1_spp.py": py_c1_step1["total"],
                    "ref_step2_proj.py": py_c1_step2["total"],
                    "ref_step3_gdal_dted.c": c_step3["total"],
                    "ref_step3_terrain.py": py_c1_step3["total"],
                    "ref_step4_skyfield_passes.py": py_c1_step4["total"],
                    "ref_step5_rtklib_media.c": c_step5["total"],
                    "ref_step5_media.py": py_c1_step5["total"],
                    "hexfloat.py": py_hex["total"],
                },
                "written_by_hand": ref_c1_glue,
                "libraries": ["RTKLIB demo5 (C)", "PROJ / pyproj", "GDAL (or rasterio)", "python-sgp4", "Skyfield", "NumPy"],
                "library_count": 6,
                "file_formats": [
                    "RINEX 3 observation",
                    "RINEX 3 navigation",
                    "DTED Level 2",
                    "TLE",
                    "IONEX",
                    "JSON hex inter-process handoffs",
                ],
                "file_format_count": 6,
                "conversions_between_steps": len(CONVERSIONS["chain1"]),
            },
        },
        "chain2": {
            "sidereon_rust": {
                **split_rust(rust_c2, cli_rust_c2, glue_rust_c2),
                "shared_hex_tle_lines": rust_lib["total"],
                "libraries": ["sidereon-core"],
                "library_count": 1,
                "file_formats": ["TLE", "JSON config"],
                "file_format_count": 2,
                "conversions_between_steps": len(CONVERSIONS["chain2"]),
            },
            "sidereon_python": {
                "pipeline": py_sid["by_definition"].get("load_chain2_inputs", 0)
                + py_sid["by_definition"].get("run_chain2", 0),
                "written_by_hand": py_sid["by_definition"].get("parse_tle_catalog", 0),
                "libraries": ["sidereon", "numpy"],
                "library_count": 2,
                "file_formats": ["TLE", "JSON config"],
                "file_format_count": 2,
            },
            "reference_chain": {
                "total": py_c2_s12["total"] + java_step3["total"] + python_code_lines(HERE / "ref_chain2_step3_orekit.py")["total"],
                "by_file": {
                    "ref_chain2_sgp4_tca.py": py_c2_s12["total"],
                    "RefStep3OrekitPc.java": java_step3["total"],
                    "ref_chain2_step3_orekit.py": python_code_lines(HERE / "ref_chain2_step3_orekit.py")["total"],
                    "hexfloat.py": py_hex["total"],
                },
                "written_by_hand": ref_c2_glue,
                "libraries": ["python-sgp4", "Skyfield", "NumPy", "Orekit", "Hipparchus"],
                "library_count": 5,
                "file_formats": ["TLE", "JSON config", "JSON/stdin hex inter-process handoffs"],
                "file_format_count": 3,
                "conversions_between_steps": len(CONVERSIONS["chain2"]),
            },
        },
    }


def timing_summary(samples: list[float]) -> dict:
    q1, median, q3 = statistics.quantiles(samples, n=4, method="inclusive")
    return {
        "median_s": median,
        "q1_s": q1,
        "q3_s": q3,
        "iqr_s": q3 - q1,
        "min_s": min(samples),
        "n": len(samples),
        "samples_s": samples,
    }


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def maybe_load_json(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.is_file() else None


def git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def host_environment() -> dict:
    cpu = None
    try:
        raw = subprocess.run(["lscpu"], capture_output=True, text=True, check=True).stdout
        cpu = {
            k.strip(): v.strip()
            for k, v in (line.split(":", 1) for line in raw.splitlines() if ":" in line)
            if k.strip() in ("Architecture", "Model name", "CPU(s)", "CPU max MHz")
        }
    except (OSError, subprocess.CalledProcessError):
        pass
    return {
        "python": platform.python_version(),
        "machine": platform.machine(),
        "system": platform.platform(),
        "cpu": cpu,
        "rustc": os.environ.get("RUSTC_VERSION"),
        "cc": os.environ.get("CC_VERSION"),
        "java": os.environ.get("JAVA_VERSION"),
    }


def evaluate_chain1_pair(ref_dir: Path, sid_doc: dict) -> dict:
    return {
        "step1_spp": compare_step1_spp(load_json(ref_dir / "step1_spp.json"), sid_doc["step1_spp"]),
        "step2_geodetic": compare_step2_geodetic(
            load_json(ref_dir / "step2_geodetic.json"), sid_doc["step2_geodetic"]
        ),
        "step3_terrain": compare_step3_terrain(
            load_json(ref_dir / "step3_terrain.json"), sid_doc["step3_terrain"]
        ),
        "step4_passes": compare_step4_passes(
            load_json(ref_dir / "step4_passes.json"), sid_doc["step4_passes"]
        ),
        "step5_media": compare_step5_media(
            load_json(ref_dir / "step5_media.json"), sid_doc["step5_media"]
        ),
    }


def evaluate_chain2_pair(ref_dir: Path, sid_doc: dict) -> dict:
    return {
        "step1_sgp4": compare_chain2_step1_sgp4(
            load_json(ref_dir / "chain2_step1_states.json"), sid_doc["step1_sgp4"]
        ),
        "step2_tca": compare_chain2_step2_tca(
            load_json(ref_dir / "chain2_step2_tca.json"), sid_doc["step2_tca"]
        ),
        "step3_pc": compare_chain2_step3_pc(
            load_json(ref_dir / "chain2_step3_pc.json"), sid_doc["step3_pc"]
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    work = args.work
    config = load_json(args.config)

    pin_ref_c1 = work / "pinned-ref-c1"
    pin_ref_c2 = work / "pinned-ref-c2"
    ord_ref_c1 = work / "ordinary-ref-c1"
    ord_ref_c2 = work / "ordinary-ref-c2"
    sid_c1 = load_json(work / "sid-c1.json")
    sid_c2 = load_json(work / "sid-c2.json")

    pinned_c1 = evaluate_chain1_pair(pin_ref_c1, sid_c1)
    pinned_c2 = evaluate_chain2_pair(pin_ref_c2, sid_c2)
    ordinary_c1 = evaluate_chain1_pair(ord_ref_c1, sid_c1)
    ordinary_c2 = evaluate_chain2_pair(ord_ref_c2, sid_c2)

    # Attribution of mismatches on pinned and ordinary runs using isolated step evaluations.
    attribution: dict = {"pinned": {}, "ordinary": {}}
    iso_dir = work / "attribution"
    if iso_dir.is_dir():
        # Chain 1 Step 1.4b attribution: compare Sidereon look_angle_arc against Skyfield altaz()
        # when Skyfield evaluates at the whole-microsecond UtcInstant event times.
        if (iso_dir / "ref_step4_whole_us.json").is_file():
            attribution["pinned"]["chain1_step4_whole_us_check"] = {
                "note": (
                    "Skyfield (sat - topos).at(t).altaz() evaluated at ts.from_datetime(t_ev.utc_datetime()) "
                    "(whole-microsecond UtcInstant) vs Sidereon look_angle_arc; isolates whether "
                    "Step 1.4b mismatches come strictly from SatellitePass narrowing event times to whole microseconds"
                ),
                "comparison": compare_step4_passes(
                    load_json(iso_dir / "ref_step4_whole_us.json"), sid_c1["step4_passes"]
                ),
            }
        # Chain 1 Step 1.5 attribution:
        # (a) Sidereon Step 1.5 fed pinned reference Step 1.4's exact (az, el) and nearest-ns UTC instant
        if (iso_dir / "sid_iso_step5_exact_utc.json").is_file():
            attribution["pinned"]["chain1_step5_on_ref_exact_inputs"] = {
                "note": (
                    "Sidereon Step 1.5 fed the pinned reference Step 1.4 exact azimuth/elevation bits "
                    "and nearest-nanosecond UTC Instant from Skyfield t_ev.utc, compared against pinned "
                    "RTKLIB Step 1.5"
                ),
                "comparison": compare_step5_media(
                    load_json(pin_ref_c1 / "step5_media.json"),
                    load_json(iso_dir / "sid_iso_step5_exact_utc.json"),
                ),
            }
        # (b) Both RTKLIB Step 1.5 and Sidereon Step 1.5 fed the exact same whole-microsecond
        # UtcInstant and exact same look-angle bits from ref_step4_whole_us.json
        if (iso_dir / "ref_step5_whole_us_gtime.json").is_file() and (
            iso_dir / "sid_iso_step5_whole_us.json"
        ).is_file():
            attribution["pinned"]["chain1_step5_on_common_us_inputs"] = {
                "note": (
                    "Pinned RTKLIB Step 1.5 (using gtime_t with (rem_us*1000)/1e9) vs Sidereon Step 1.5 "
                    "on identical whole-microsecond UtcInstant and look-angle bits; isolates Step 1.5 "
                    "from both Step 1.4 time narrowing and sub-nanosecond epoch differences"
                ),
                "comparison": compare_step5_media(
                    load_json(iso_dir / "ref_step5_whole_us_gtime.json"),
                    load_json(iso_dir / "sid_iso_step5_whole_us.json"),
                ),
            }
        # Ordinary-install isolated checks: feed Sidereon each ordinary step's exact input bits
        for step_id, ref_file, iso_file, fn in (
            ("chain1_step2_on_ordinary_step1", ord_ref_c1 / "step2_geodetic.json", iso_dir / "sid_iso_ord_step2.json", compare_step2_geodetic),
            ("chain1_step3_on_ordinary_step2", ord_ref_c1 / "step3_terrain.json", iso_dir / "sid_iso_ord_step3.json", compare_step3_terrain),
            ("chain1_step4_on_ordinary_step2", ord_ref_c1 / "step4_passes.json", iso_dir / "sid_iso_ord_step4.json", compare_step4_passes),
            ("chain1_step5_on_ordinary_step4", ord_ref_c1 / "step5_media.json", iso_dir / "sid_iso_ord_step5.json", compare_step5_media),
            ("chain2_step3_on_ordinary_step2", ord_ref_c2 / "chain2_step3_pc.json", iso_dir / "sid_iso_ord_c2_step3.json", compare_chain2_step3_pc),
        ):
            if ref_file.is_file() and iso_file.is_file():
                attribution["ordinary"][step_id] = fn(load_json(ref_file), load_json(iso_file))

    # Defaults / options comparison
    defaults_report: dict = {}
    sid_c1_defaults = maybe_load_json(work / "sid-c1-defaults.json")
    if sid_c1_defaults is not None:
        defaults_report["chain1_step1_default_solve_vs_rtklib"] = compare_step1_spp(
            load_json(pin_ref_c1 / "step1_spp.json"), sid_c1_defaults["step1_default_solve"]
        )
        defaults_report["chain1_step2_default_itrf_to_geodetic_vs_proj"] = compare_step2_geodetic(
            load_json(pin_ref_c1 / "step2_geodetic.json"), sid_c1_defaults["step2_default_geodetic"]
        )
    sid_c2_wrapper = maybe_load_json(work / "sid-c2-wrapper.json")
    if sid_c2_wrapper is not None:
        defaults_report["chain2_step3_tca_collision_probability_vs_orekit_two_state"] = compare_chain2_step3_pc(
            load_json(pin_ref_c2 / "chain2_step3_pc.json"), sid_c2_wrapper
        )

    # Repeatability: fresh-process run 1 vs run 2 for all four chains
    repeatability: dict = {}
    if (work / "sid-c1-repeat.json").is_file():
        rep = load_json(work / "sid-c1-repeat.json")
        c1_rep = {
            "step1_spp": compare_step1_spp(sid_c1["step1_spp"], rep["step1_spp"]),
            "step2_geodetic": compare_step2_geodetic(sid_c1["step2_geodetic"], rep["step2_geodetic"]),
            "step3_terrain": compare_step3_terrain(sid_c1["step3_terrain"], rep["step3_terrain"]),
            "step4_passes": compare_step4_passes(sid_c1["step4_passes"], rep["step4_passes"]),
            "step5_media": compare_step5_media(sid_c1["step5_media"], rep["step5_media"]),
        }
        repeatability["sidereon_chain1"] = {
            "all_bit_equal": all(all_bit_equal(v) for v in c1_rep.values()),
            "steps": c1_rep,
        }
    if (work / "pinned-ref-c1-repeat").is_dir():
        r2 = work / "pinned-ref-c1-repeat"
        r_rep = {
            "step1_spp": compare_step1_spp(load_json(pin_ref_c1 / "step1_spp.json"), load_json(r2 / "step1_spp.json")),
            "step2_geodetic": compare_step2_geodetic(load_json(pin_ref_c1 / "step2_geodetic.json"), load_json(r2 / "step2_geodetic.json")),
            "step3_terrain": compare_step3_terrain(load_json(pin_ref_c1 / "step3_terrain.json"), load_json(r2 / "step3_terrain.json")),
            "step4_passes": compare_step4_passes(load_json(pin_ref_c1 / "step4_passes.json"), load_json(r2 / "step4_passes.json")),
            "step5_media": compare_step5_media(load_json(pin_ref_c1 / "step5_media.json"), load_json(r2 / "step5_media.json")),
        }
        repeatability["pinned_reference_chain1"] = {
            "all_bit_equal": all(all_bit_equal(v) for v in r_rep.values()),
            "steps": r_rep,
        }
    if (work / "sid-c2-repeat.json").is_file():
        rep2 = load_json(work / "sid-c2-repeat.json")
        c2_rep = {
            "step1_sgp4": compare_chain2_step1_sgp4(sid_c2["step1_sgp4"], rep2["step1_sgp4"]),
            "step2_tca": compare_chain2_step2_tca(sid_c2["step2_tca"], rep2["step2_tca"]),
            "step3_pc": compare_chain2_step3_pc(sid_c2["step3_pc"], rep2["step3_pc"]),
        }
        repeatability["sidereon_chain2"] = {
            "all_bit_equal": all(all_bit_equal(v) for v in c2_rep.values()),
            "steps": c2_rep,
        }
    if (work / "pinned-ref-c2-repeat").is_dir():
        r2 = work / "pinned-ref-c2-repeat"
        r2_rep = {
            "step1_sgp4": compare_chain2_step1_sgp4(load_json(pin_ref_c2 / "chain2_step1_states.json"), load_json(r2 / "chain2_step1_states.json")),
            "step2_tca": compare_chain2_step2_tca(load_json(pin_ref_c2 / "chain2_step2_tca.json"), load_json(r2 / "chain2_step2_tca.json")),
            "step3_pc": compare_chain2_step3_pc(load_json(pin_ref_c2 / "chain2_step3_pc.json"), load_json(r2 / "chain2_step3_pc.json")),
        }
        repeatability["pinned_reference_chain2"] = {
            "all_bit_equal": all(all_bit_equal(v) for v in r2_rep.values()),
            "steps": r2_rep,
        }

    # Timings (empty unless run.sh --timings was executed)
    timings: dict = {}
    timings_refused: dict = {}
    for path in sorted(work.glob("timing-*.json")):
        entry = load_json(path)
        key = path.stem.removeprefix("timing-")
        if entry.get("refused"):
            timings_refused[key] = entry
            continue
        if isinstance(entry.get("samples_s"), list):
            entry["summary"] = timing_summary(entry["samples_s"])
        timings[key] = entry

    pinned_envs = {
        "chain1_step1_rtklib": load_json(pin_ref_c1 / "step1_spp.json").get("environment"),
        "chain1_step2_proj": load_json(pin_ref_c1 / "step2_geodetic.json").get("environment"),
        "chain1_step3_gdal": load_json(pin_ref_c1 / "step3_terrain.json").get("environment"),
        "chain1_step4_skyfield": load_json(pin_ref_c1 / "step4_passes.json").get("environment"),
        "chain1_step5_rtklib": load_json(pin_ref_c1 / "step5_media.json").get("environment"),
        "chain2_steps12_sgp4_skyfield": load_json(pin_ref_c2 / "chain2_step2_tca.json").get("environment"),
        "chain2_step3_orekit": load_json(pin_ref_c2 / "chain2_step3_pc.json").get("environment"),
    }
    ordinary_envs = {
        "chain1_step1_rtklib": load_json(ord_ref_c1 / "step1_spp.json").get("environment"),
        "chain1_step2_pyproj": load_json(ord_ref_c1 / "step2_geodetic.json").get("environment"),
        "chain1_step3_rasterio_gdal": load_json(ord_ref_c1 / "step3_terrain.json").get("environment"),
        "chain1_step4_skyfield": load_json(ord_ref_c1 / "step4_passes.json").get("environment"),
        "chain1_step5_rtklib": load_json(ord_ref_c1 / "step5_media.json").get("environment"),
        "chain2_steps12_sgp4_skyfield": load_json(ord_ref_c2 / "chain2_step2_tca.json").get("environment"),
        "chain2_step3_orekit": load_json(ord_ref_c2 / "chain2_step3_pc.json").get("environment"),
    }
    rtklib_build = maybe_load_json(work / "rtklib-build.json")

    results = {
        "row": "reference-composed",
        "sidereon": {
            "version": "4.6.0",
            "commit": os.environ.get("SIDEREON_COMMIT") or git_commit(),
            "python_package": "sidereon==4.6.0",
        },
        "inputs": config,
        "step_table": STEP_TABLE,
        "conversions": CONVERSIONS,
        "pinned_comparison": {
            "chain1_station_and_passes": pinned_c1,
            "chain2_close_approach": pinned_c2,
        },
        "ordinary_comparison": {
            "chain1_station_and_passes": ordinary_c1,
            "chain2_close_approach": ordinary_c2,
        },
        "attribution": attribution,
        "defaults_vs_reference": defaults_report,
        "repeatability": repeatability,
        "sensitivity_1ulp": maybe_load_json(work / "sensitivity-1ulp.json"),
        "code_size": code_sizes(),
        "reference_environments": {
            "pinned": pinned_envs,
            "ordinary": ordinary_envs,
            "rtklib_builds": rtklib_build,
        },
        "host": host_environment(),
        "timings": timings,
    }
    if timings_refused:
        results["timings_refused"] = timings_refused

    args.out.write_text(json.dumps(results, indent=2, default=str) + "\n")


if __name__ == "__main__":
    main()
