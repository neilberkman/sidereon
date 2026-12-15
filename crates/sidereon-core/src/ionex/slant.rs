//! Single-layer-model slant ionospheric delay from a vertical-TEC grid.
//!
//! Converts an IONEX vertical-TEC grid into a slant ionospheric group delay in
//! meters with the arithmetic of RTKLIB `iontec` (option 0, earth-fixed single
//! layer). The receiver geodetic latitude, longitude and height, the satellite
//! azimuth/elevation and the shell height define a single-layer pierce point as
//! `ionppp` forms it, including its far-side longitude for a line of sight that
//! crosses a pole. Each of the two maps bracketing the query is read at the
//! pierce point by `interptec`'s four-term bilinear interpolation and mapped to
//! an L1 slant delay with the obliquity factor, the two delays are blended
//! linearly in time, and the blend is scaled from L1 to the carrier frequency
//! by `(f_L1 / f)^2`, as RTKLIB `rescode` scales it. Below about 1.2e-145 Hz,
//! where RTKLIB's squared ratio leaves the binary64 range, the scaling keeps a
//! zero delay's sign and carries the binary exponents separately.
//!
//! A node the product gives as non-available has no value to interpolate. A
//! node or map is weighted when its bilinear or temporal weight is nonzero.
//! When a weighted node is non-available, the strict policy gives no value and
//! names the map, the cell and the missing nodes; the renormalizing policy
//! interpolates from the weighted nodes and maps that hold values, their weights
//! renormalized to sum to one, and reports the missing nodes with the value. A
//! node or map without weight contributes nothing, so a query on an available
//! node, or at the epoch of a map, uses no neighbour. RTKLIB `interptec` takes
//! its bilinear branch only when all four nodes of the cell lie on the grid and
//! hold a positive value, and otherwise returns the nearest node of the four
//! that does, or their mean; that rule has no counterpart here, so wherever it
//! applies this evaluator departs from RTKLIB.
//!
//! The delay returned is a group delay and is positive: it increases the
//! measured pseudorange (the carrier-phase advance is the negation of this
//! value).
//!
//! The grid is stored in the order the file writes each axis, which the sign of
//! its step gives, and the cell and its fractional offsets are formed from the
//! first node and the signed step as `interptec` forms them. There is no fused
//! multiply-add anywhere: every product and sum is a plain operator in
//! RTKLIB's order, so the result is bit-stable.

use super::carrier::carrier_delay_m;
use super::{
    exact_j2000_second, IonexCoverageError, IonexCoveragePolicy, IonexMissingNodePolicy,
    IonexMissingNodes, IonexNodeGap, IonexSlantPolicy, UtcQueryTime,
};
use crate::astro::time::model::Instant;
use crate::constants::{DEG_TO_RAD, F_L1_HZ, RAD_TO_DEG};
use core::f64::consts::PI;

/// Ionospheric frequency-scaling constant `40.3 * 1e16`.
///
/// The dispersive ionospheric delay is `40.3 / f^2` per electron column density;
/// the `1e16` factor lets the slant TEC be carried in TECU (`1e16`
/// electrons/m^2) rather than electrons/m^2.
pub(crate) const K_IONO: f64 = 40.3e16;

/// L1 group delay per TECU of slant TEC, meters: RTKLIB's
/// `40.30E16/FREQL1/FREQL1`, divided by the frequency twice.
const L1_DELAY_PER_TECU_M: f64 = K_IONO / F_L1_HZ / F_L1_HZ;

/// Latitude poleward of which RTKLIB `ionppp` tests for a pierce point on the
/// far side of the pole, radians.
const FAR_SIDE_LATITUDE_RAD: f64 = 70.0 * DEG_TO_RAD;

/// Single-layer pierce-point geometry.
///
/// `s = Re/(Re+H) * cos(E)` is the shell-scaled cosine, formed once and reused
/// by the earth-central angle and the obliquity factor; the IONEX pierce point
/// puts the receiver radius `Re + h/1000` in place of `Re`. The pierce-point
/// latitude and longitude are returned in degrees for the grid lookup.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct PiercePoint {
    /// Shell-scaled cosine `Re/(Re+H) * cos(E)` (dimensionless).
    pub s: f64,
    /// Earth-central angle from receiver to pierce point (radians).
    pub psi: f64,
    /// Pierce-point geodetic latitude (radians).
    pub phi_ipp_rad: f64,
    /// Pierce-point geodetic longitude (radians), before grid normalization.
    pub lambda_ipp_rad: f64,
    /// Pierce-point geodetic latitude (degrees).
    pub phi_ipp_deg: f64,
    /// Pierce-point geodetic longitude (degrees), before grid normalization.
    pub lambda_ipp_deg: f64,
}

/// Compute the single-layer pierce-point geometry.
///
/// Inputs are the receiver geodetic latitude/longitude and the satellite
/// azimuth/elevation in radians, plus the base radius and shell height in
/// kilometers. The earth-central angle uses the full spherical-trig `asin` form
/// (not a small-angle approximation).
pub(crate) fn pierce_point(
    lat_rad: f64,
    lon_rad: f64,
    az_rad: f64,
    el_rad: f64,
    re_km: f64,
    h_km: f64,
) -> PiercePoint {
    let s = re_km / (re_km + h_km) * libm::cos(el_rad);

    // Earth-central angle from receiver to pierce point.
    let psi = PI / 2.0 - el_rad - libm::asin(sine_argument(s));

    let phi_ipp = libm::asin(sine_argument(
        libm::sin(lat_rad) * libm::cos(psi)
            + libm::cos(lat_rad) * libm::sin(psi) * libm::cos(az_rad),
    ));
    // A pierce point at a pole lies on every meridian, and the quotient that
    // names its longitude divides by the cosine of its latitude, which is that
    // close to zero there. `cos` never returns zero for a finite argument -- at
    // `pi/2` it is about 6.1e-17 -- so the test is a tolerance, not equality:
    // dividing by that value instead sends the quotient past the domain, and
    // the clamp below would turn it into the receiver's meridian a quarter turn
    // off. The receiver's meridian is one of the meridians through the pole,
    // and the grid rows meet there, so the value read does not depend on which
    // is taken.
    let cos_phi_ipp = libm::cos(phi_ipp);
    let lambda_ipp = if cos_phi_ipp.abs() <= POLE_COS_TOLERANCE {
        lon_rad
    } else {
        lon_rad
            + libm::asin(sine_argument(
                libm::sin(psi) * libm::sin(az_rad) / cos_phi_ipp,
            ))
    };

    PiercePoint {
        s,
        psi,
        phi_ipp_rad: phi_ipp,
        lambda_ipp_rad: lambda_ipp,
        phi_ipp_deg: phi_ipp * RAD_TO_DEG,
        lambda_ipp_deg: lambda_ipp * RAD_TO_DEG,
    }
}

/// Single-layer pierce point as RTKLIB `ionppp` forms it.
///
/// The receiver lies on the sphere of radius `r = Re + h / 1000`, with `h` its
/// height in meters, and the shell-scaled cosine is `s = r / (Re + H) cos(E)`;
/// on the base sphere (`h = 0`) that is the cosine of [`pierce_point`]. The
/// earth-central angle and the latitude are formed from it as there. A receiver
/// poleward of 70 degrees whose line of sight carries the pierce point across
/// the pole, which `ionppp` tells by
/// `tan(psi) cos(A) > tan(pi/2 - |phi|)` (with the sign of `cos(A)` taken
/// toward the nearer pole), reaches it on the far meridian: its longitude is
/// `lambda + pi - asin(q)` rather than `lambda + asin(q)`, with
/// `q = sin(psi) sin(A) / cos(phi_ipp)`.
///
/// Where `q` lies outside `[-1, 1]` RTKLIB's `asin` gives NaN and its grid
/// lookup gives no delay. There the offset is the arcsine of `q` held at the
/// nearer bound, except at a pole, where every meridian meets and the pierce
/// point takes the receiver's: within `1e-12` of a pole `cos(phi_ipp)` is a
/// rounding of zero, and the quotient's size says nothing about the meridian.
///
/// From a receiver above the shell no line of sight crosses it, since the
/// radius along a line of sight at a nonnegative elevation never decreases.
/// There `ionppp`'s earth-central angle is negative and its pierce point lies
/// on the line of sight extended behind the receiver; past `s = 1`, at low
/// elevations, its `asin(s)` is NaN. From a receiver on the shell `s` is
/// `cos(E)`: it is 1 along the horizontal, which touches the shell at the
/// receiver, and it rounds to 1 for elevations up to about 1.05e-8 rad. RTKLIB's
/// slant factor `1/sqrt(1 - s^2)` is infinite wherever `s` is 1. This function
/// forms the pierce point as `ionppp` does there, with `asin` taking `s` held
/// at 1. Before it reads the grid, the slant delay refuses a receiver at a
/// radius that is not positive, a receiver above the shell and the horizontal
/// line of sight from one on it; where `s` is 1 above the horizontal, it takes
/// the receiver as the pierce point, with the obliquity factor `1/sin(E)`.
pub(crate) fn ionex_pierce_point(
    los: &PierceLineOfSight,
    re_km: f64,
    shell_km: f64,
) -> PiercePoint {
    let PierceLineOfSight {
        lat_rad,
        lon_rad,
        height_m,
        az_rad,
        el_rad,
    } = *los;
    // RTKLIB: `r=re+pos[2]/1000.0; rp=r/(re+hion)*cos(azel[1]);`.
    let s = ionex_receiver_radius_km(re_km, height_m) / (re_km + shell_km) * libm::cos(el_rad);
    let psi = PI / 2.0 - el_rad - libm::asin(sine_argument(s));
    let sin_psi = libm::sin(psi);
    let tan_psi = libm::tan(psi);
    let cos_az = libm::cos(az_rad);
    let phi_ipp = libm::asin(sine_argument(
        libm::sin(lat_rad) * libm::cos(psi) + libm::cos(lat_rad) * sin_psi * cos_az,
    ));

    let far_side = (lat_rad > FAR_SIDE_LATITUDE_RAD
        && tan_psi * cos_az > libm::tan(PI / 2.0 - lat_rad))
        || (lat_rad < -FAR_SIDE_LATITUDE_RAD && -tan_psi * cos_az > libm::tan(PI / 2.0 + lat_rad));
    let cos_phi_ipp = libm::cos(phi_ipp);
    let quotient = sin_psi * libm::sin(az_rad) / cos_phi_ipp;
    let offset = if (-1.0..=1.0).contains(&quotient) {
        Some(libm::asin(quotient))
    } else if cos_phi_ipp.abs() <= POLE_COS_TOLERANCE {
        None
    } else {
        Some(libm::asin(sine_argument(quotient)))
    };
    let lambda_ipp = match offset {
        Some(offset) if far_side => lon_rad + PI - offset,
        Some(offset) => lon_rad + offset,
        None => lon_rad,
    };

    PiercePoint {
        s,
        psi,
        phi_ipp_rad: phi_ipp,
        lambda_ipp_rad: lambda_ipp,
        phi_ipp_deg: phi_ipp * RAD_TO_DEG,
        lambda_ipp_deg: lambda_ipp * RAD_TO_DEG,
    }
}

/// Radius of the sphere a receiver `height_m` meters above the base sphere of
/// radius `re_km` lies on, kilometers: RTKLIB `ionppp`'s `re+pos[2]/1000.0`.
fn ionex_receiver_radius_km(re_km: f64, height_m: f64) -> f64 {
    re_km + height_m / 1000.0
}

/// Obliquity (slant) factor `m = 1/cos(z') = 1/sqrt(1 - s^2)` at the pierce
/// point, the value RTKLIB `ionppp` returns.
fn ionex_obliquity(s: f64) -> f64 {
    1.0 / (1.0 - s * s).sqrt()
}

/// Pierce point of a line of sight above the horizontal from a receiver on the
/// shell: the receiver itself, at an earth-central angle of zero. `s` is the
/// shell-scaled cosine as [`ionex_pierce_point`] forms it.
fn on_shell_pierce_point(los: &PierceLineOfSight, s: f64) -> PiercePoint {
    PiercePoint {
        s,
        psi: 0.0,
        phi_ipp_rad: los.lat_rad,
        lambda_ipp_rad: los.lon_rad,
        phi_ipp_deg: los.lat_rad * RAD_TO_DEG,
        lambda_ipp_deg: los.lon_rad * RAD_TO_DEG,
    }
}

/// How near the cosine of a pierce-point latitude comes to zero before the
/// pierce point counts as being at a pole.
///
/// `1e-12` is a latitude within about `1e-12` radians of `pi/2`, which is a few
/// micrometres of ground distance; every meridian meets at the pole, so no
/// longitude is more right than another there.
const POLE_COS_TOLERANCE: f64 = 1.0e-12;

/// An argument for `asin`, held inside `[-1, 1]`.
///
/// The spherical-trig quotients reach `1` at the limit and can round just past
/// it, or past `-1`, where `asin` gives NaN. Two explicit comparisons, not a
/// clamp call, so a value already inside the interval is returned unchanged and
/// the operation order of the reference recipe is kept.
#[allow(clippy::manual_clamp)]
fn sine_argument(value: f64) -> f64 {
    if value > 1.0 {
        1.0
    } else if value < -1.0 {
        -1.0
    } else {
        value
    }
}

/// Bring a longitude into the grid's usable longitude range.
///
/// Full 360-degree grids wrap by `+-360` steps. Regional grids cover only an
/// interval on the longitude circle, so out-of-coverage pierce points are held
/// at the nearest interval edge instead of extrapolating past the edge cell.
fn normalize_lon_deg_with_coverage(
    mut lon_deg: f64,
    lon1: f64,
    lon2: f64,
    dlon_abs: f64,
) -> (f64, Option<IonexCoverageError>) {
    if !lon_deg.is_finite() {
        return (lon_deg, None);
    }

    // A grid whose ends are a full turn apart names the seam twice, so every
    // longitude lies between them.
    if lon2 - lon1 >= 360.0 {
        while lon_deg < lon1 {
            lon_deg += 360.0;
        }
        while lon_deg > lon2 {
            lon_deg -= 360.0;
        }
        return (lon_deg, None);
    }

    // A grid that closes the circle without naming the seam twice, as the
    // 0 to 355 by 5 of IONEX 1's example 1 does, also covers every longitude:
    // the cell between its last node and its first carries the rest of the
    // turn.
    if lon2 - lon1 + dlon_abs >= 360.0 {
        while lon_deg < lon1 {
            lon_deg += 360.0;
        }
        while lon_deg >= lon1 + 360.0 {
            lon_deg -= 360.0;
        }
        return (lon_deg, None);
    }

    let base_turn = ((lon_deg - lon1) / 360.0).floor();
    let mut best_lon = lon_deg;
    let mut best_distance = f64::INFINITY;
    for turn in [base_turn - 1.0, base_turn, base_turn + 1.0] {
        let offset = turn * 360.0;
        let lo = lon1 + offset;
        let hi = lon2 + offset;
        let clamped = if lon_deg < lo {
            lo
        } else if lon_deg > hi {
            hi
        } else {
            lon_deg
        };
        let distance = (lon_deg - clamped).abs();
        if distance < best_distance {
            best_distance = distance;
            best_lon = clamped - offset;
        }
    }
    let coverage = if best_distance == 0.0 {
        None
    } else {
        Some(IonexCoverageError::LongitudeOutOfRange)
    };
    (best_lon, coverage)
}

/// The lowest and highest node of an axis, whichever end the file writes first.
///
/// IONEX 1 gives an axis as its two bounds and a signed step, so a file may run
/// its latitudes north to south or south to north, and its longitudes either
/// way.
fn axis_bounds(nodes: &[f64]) -> (f64, f64) {
    let first = nodes[0];
    let last = nodes[nodes.len() - 1];
    if first <= last {
        (first, last)
    } else {
        (last, first)
    }
}

/// Whether the longitude axis closes the circle without naming the seam twice,
/// so the cell between its last node and its first covers the rest of the turn.
fn closes_circle(lon_arr: &[f64], dlon: f64) -> bool {
    let (lon1, lon2) = axis_bounds(lon_arr);
    let span = lon2 - lon1;
    span < 360.0 && span + dlon.abs() >= 360.0
}

/// The node index `floor(x)` of a cell coordinate `x`, with `x` reduced to its
/// fraction, as RTKLIB `interptec` forms `i=(int)floor(a); a-=i;`.
///
/// A coordinate too large for an index, or not finite, gives `None`.
fn cell_floor(x: f64) -> Option<(i64, f64)> {
    let whole = libm::floor(x);
    if !whole.is_finite() || whole.abs() >= 9.0e15 {
        return None;
    }
    Some((whole as i64, x - whole))
}

/// A cell index and fraction held on an axis of `n` nodes whose last cell ends
/// at its last node: a cell past either end becomes the end cell, its fraction
/// the end node's.
///
/// Inside the grid this changes nothing. A query on the last node gives the
/// index `n - 1` and fraction 0, which is the last cell at fraction 1; RTKLIB
/// reads the node beyond as off the grid there (see the module notes). A
/// coordinate with no index gives a NaN fraction, so the value is NaN and the
/// evaluation refuses it.
fn held_cell(index: Option<(i64, f64)>, n: usize) -> (usize, f64) {
    let last_cell = n as i64 - 2;
    match index {
        Some((i, fraction)) if (0..=last_cell).contains(&i) => (i as usize, fraction),
        Some((i, _)) if i > last_cell => (n - 2, 1.0),
        Some(_) => (0, 0.0),
        None => (0, f64::NAN),
    }
}

/// One map's bilinear VTEC at a pierce point, with the interpolation weights.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct BilinearVtec {
    /// Interpolated vertical TEC at the pierce point (TECU), when every node
    /// with a nonzero weight holds a value.
    pub vtec: Option<f64>,
    /// Vertical TEC from the nodes with a nonzero weight that hold values,
    /// their weights renormalized to sum to one (TECU), when some such node
    /// holds no value and another does.
    pub renormalized: Option<f64>,
    /// Longitude-direction fractional offset within the cell.
    pub p: f64,
    /// Latitude-direction fractional offset within the cell (signed step).
    pub q: f64,
    /// Latitude index of the cell's first node row.
    pub lat_index: usize,
    /// Longitude index of the cell's first node column.
    pub lon_index: usize,
    /// Longitude index of the cell's other node column, which is `0` on the
    /// cell that closes the circle.
    pub lon_index_next: usize,
    /// Nodes with a nonzero weight that hold no value, in the order `E00`,
    /// `E01`, `E10`, `E11`.
    pub missing: [bool; 4],
}

/// Four-term bilinear VTEC at `(phi_deg, lam_deg)` on one map, as RTKLIB
/// `interptec` forms it.
///
/// `vtec_map` is indexed `[i_lat][i_lon]` matching `lat_arr` and `lon_arr`, each
/// in the order its signed step gives. The pierce-point latitude is clamped to
/// the grid's extent first, which changes nothing for a query the grid covers.
/// The cell coordinates are the offsets from the first node over the signed
/// steps, `a = (phi - lat_1) / dlat` and `b = (lam - lon_1) / dlon`, with the
/// longitude offset first reduced by whole turns into `[0, 360)` (or
/// `(-360, 0]` for a negative step); their floors name the cell and their
/// fractions weight it. On a longitude axis that closes the circle the cell
/// after the last column takes the first column as its other one; RTKLIB
/// reads that column as off the grid. The weighted sum is
/// `(1-a)(1-b)d0 + a(1-b)d1 + (1-a)b d2 + a b d3` in that order, with `d0` the
/// cell's first node, `d1` the node after it in latitude and `d2` in longitude.
pub(crate) fn bilinear_vtec(
    vtec_map: &[Vec<Option<f64>>],
    lat_arr: &[f64],
    lon_arr: &[f64],
    dlat: f64,
    dlon: f64,
    phi_deg: f64,
    lam_deg: f64,
) -> BilinearVtec {
    let nlat = lat_arr.len();
    let nlon = lon_arr.len();

    // Clamp the pierce-point latitude to the grid extent, whichever end the
    // file writes first.
    let (lat_lo, lat_hi) = axis_bounds(lat_arr);
    let mut phi = phi_deg;
    if phi > lat_hi {
        phi = lat_hi;
    }
    if phi < lat_lo {
        phi = lat_lo;
    }

    let offset_lat = phi - lat_arr[0];
    let mut offset_lon = lam_deg - lon_arr[0];
    if dlon > 0.0 {
        offset_lon -= libm::floor(offset_lon / 360.0) * 360.0;
    } else {
        offset_lon += libm::floor(-offset_lon / 360.0) * 360.0;
    }
    let (i, a) = held_cell(cell_floor(offset_lat / dlat), nlat);
    let (j, j1, b) = if closes_circle(lon_arr, dlon) {
        // The offset is within a turn, so the cell is within the axis or the
        // one that closes the circle; a turn's offset rounding onto 360 names
        // the first column.
        match cell_floor(offset_lon / dlon) {
            Some((j, fraction)) => {
                let j = j.rem_euclid(nlon as i64) as usize;
                (j, if j + 1 == nlon { 0 } else { j + 1 }, fraction)
            }
            None => (0, 1, f64::NAN),
        }
    } else {
        let (j, fraction) = held_cell(cell_floor(offset_lon / dlon), nlon);
        (j, j + 1, fraction)
    };

    // RTKLIB's node order: the cell's first node, the next in latitude, the
    // next in longitude, and the far corner.
    let nodes = [
        vtec_map[i][j],
        vtec_map[i + 1][j],
        vtec_map[i][j1],
        vtec_map[i + 1][j1],
    ];
    let weights = [(1.0 - a) * (1.0 - b), a * (1.0 - b), (1.0 - a) * b, a * b];
    let unavailable = [0, 1, 2, 3].map(|k| nodes[k].is_none() && weights[k] != 0.0);
    let (vtec, renormalized) = if unavailable.contains(&true) {
        let mut weight = 0.0;
        let mut sum = 0.0;
        for (node, node_weight) in nodes.into_iter().zip(weights) {
            if let (Some(value), true) = (node, node_weight != 0.0) {
                weight += node_weight;
                sum += node_weight * value;
            }
        }
        (None, (weight != 0.0).then(|| sum / weight))
    } else {
        // Only a node without weight can hold no value here, and its term is
        // zero whatever it holds.
        let [d0, d1, d2, d3] = nodes.map(|node| node.unwrap_or(0.0));
        let vtec = weights[0] * d0 + weights[1] * d1 + weights[2] * d2 + weights[3] * d3;
        (Some(vtec), None)
    };

    BilinearVtec {
        vtec,
        renormalized,
        p: b,
        q: a,
        lat_index: i,
        lon_index: j,
        lon_index_next: j1,
        // The status names the corners first along the row, then the next row.
        missing: [
            unavailable[0],
            unavailable[2],
            unavailable[1],
            unavailable[3],
        ],
    }
}

/// All intermediate quantities of one slant-delay evaluation.
///
/// Carrying every intermediate (not just the final delay) lets a test place
/// any divergence from RTKLIB at a single algorithm step rather than only
/// seeing the end result move.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct SlantComponents {
    /// Shell-scaled cosine `(Re + h/1000)/(Re+H) * cos(E)` (dimensionless).
    pub s: f64,
    /// Earth-central angle from receiver to pierce point (radians).
    pub psi: f64,
    /// Pierce-point geodetic latitude (degrees).
    pub phi_ipp_deg: f64,
    /// Pierce-point geodetic longitude before grid normalization (degrees).
    pub lambda_ipp_deg_raw: f64,
    /// Pierce-point geodetic longitude normalized into the grid range (degrees).
    pub lambda_ipp_deg: f64,
    /// Index of the lower bracketing map in the epoch axis.
    pub map_index: usize,
    /// Temporal blend weight in `[0, 1]` toward the upper bracketing map.
    pub w: f64,
    /// Bilinear VTEC on the lower bracketing map (TECU), where it has one.
    pub vtec0: Option<f64>,
    /// Bilinear VTEC on the upper bracketing map (TECU), where it has one.
    pub vtec1: Option<f64>,
    /// Longitude fractional offset on the lower map.
    pub p0: f64,
    /// Latitude fractional offset on the lower map.
    pub q0: f64,
    /// Latitude index of the lower map's cell.
    pub lat_index: usize,
    /// Longitude index of the lower map's cell.
    pub lon_index: usize,
    /// Obliquity (slant) factor mapping vertical to slant TEC (dimensionless).
    pub m: f64,
    /// L1 slant delay on the lower bracketing map (meters), where it has one.
    pub delay0_l1_m: Option<f64>,
    /// L1 slant delay on the upper bracketing map (meters), where it has one.
    pub delay1_l1_m: Option<f64>,
    /// Time-blended L1 slant delay (meters).
    pub delay_l1_m: f64,
    /// Slant ionospheric group delay on the requested carrier (meters).
    pub delay_m: f64,
}

/// Receiver-to-satellite line of sight for the single-layer pierce point: the
/// receiver geodetic latitude/longitude and the satellite azimuth/elevation, all
/// in radians, and the receiver's geodetic height in meters, which `ionppp`
/// adds to the base radius.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PierceLineOfSight {
    pub lat_rad: f64,
    pub lon_rad: f64,
    pub height_m: f64,
    pub az_rad: f64,
    pub el_rad: f64,
}

/// Borrowed view of the IONEX vertical-TEC grid: the per-epoch maps on their
/// instant time axis and the latitude/longitude node arrays with their
/// signed steps. Bundles the six grid quantities the bilinear/temporal
/// interpolation reads so the entry point takes one grid argument.
#[derive(Clone, Copy)]
pub(crate) struct VtecGridView<'a> {
    pub map_epochs: &'a [Instant],
    pub maps: &'a [Vec<Vec<Option<f64>>>],
    pub lat_arr: &'a [f64],
    pub lon_arr: &'a [f64],
    pub dlat: f64,
    pub dlon: f64,
}

/// Why a slant-delay evaluation gives no value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SlantMiss {
    /// The query is outside the product's coverage and the policy is strict.
    Coverage(IonexCoverageError),
    /// A node the interpolation weights holds no value.
    Nodes(IonexNodeGap),
    /// The receiver's radius `Re + h/1000` is zero or negative: it has no
    /// local vertical, and its line of sight no defined crossing of the shell.
    /// RTKLIB `ionppp` forms a pierce point there from a negative or zero
    /// `rp`.
    NoReceiverRadius,
    /// The receiver is above the shell, at a radius `Re + h/1000` greater than
    /// `Re + H`, so no line of sight at a nonnegative elevation crosses the
    /// shell. RTKLIB `ionppp` intersects the shell behind the receiver there,
    /// and its `asin(rp)` is NaN where `rp` passes 1.
    AboveShell,
    /// The line of sight touches the shell without crossing it: the receiver
    /// is on the shell and the line of sight is horizontal, so the shell-scaled
    /// cosine `s` is 1 and RTKLIB `ionppp`'s slant factor `1/sqrt(1-rp*rp)` is
    /// infinite. Above the horizontal, where `s` rounds to 1 for elevations up
    /// to about 1.05e-8 rad, the pierce point is the receiver and the
    /// evaluation gives a value.
    NoPiercePoint,
}

/// Full IONEX slant group delay in meters, with all intermediates.
///
/// `maps` is one VTEC grid per epoch in `map_epochs` (canonical instants), each a
/// 2-D array indexed `[i_lat][i_lon]`. The pierce-point VTEC is bilinearly
/// interpolated on the two maps bracketing `epoch_s`, each map's value is
/// mapped to an L1 slant delay `(40.3e16 / f_L1^2) m VTEC` with the obliquity
/// factor `m = 1/cos(z') = 1/sqrt(1 - s^2)`, and the two delays are blended
/// linearly in time, holding the endpoint map outside coverage. The blend is
/// scaled to the carrier by `(f_L1 / f)^2`, giving the positive group delay.
#[cfg(all(test, sidereon_repo_tests))]
pub(crate) fn slant_delay_components(
    los: PierceLineOfSight,
    frequency_hz: f64,
    re_km: f64,
    h_km: f64,
    epoch_s: i64,
    grid: VtecGridView,
) -> Result<SlantComponents, IonexNodeGap> {
    let geom = ionex_pierce_point(&los, re_km, h_km);
    slant_delay_components_with_coverage(
        geom,
        Obliquity::Factor(ionex_obliquity(geom.s)),
        frequency_hz,
        UtcQueryTime {
            seconds: epoch_s,
            fraction: 0.0,
        },
        grid,
        IonexMissingNodePolicy::Strict,
    )
    .0
    .map(|(components, _)| components)
}

/// One slant-delay evaluation under `policy`: its components, the coverage miss
/// a hold policy held it through, and the non-available nodes a renormalizing
/// policy interpolated around.
pub(crate) fn slant_delay_components_with_policy(
    los: PierceLineOfSight,
    frequency_hz: f64,
    re_km: f64,
    h_km: f64,
    epoch: UtcQueryTime,
    grid: VtecGridView,
    policy: IonexSlantPolicy,
) -> Result<
    (
        SlantComponents,
        Option<IonexCoverageError>,
        Option<IonexNodeGap>,
    ),
    SlantMiss,
> {
    // A receiver at a radius that is not positive has no local vertical, and
    // its line of sight no defined crossing of the shell. At every positive
    // radius below the shell `s` is below 1 at every elevation.
    let receiver_radius_km = ionex_receiver_radius_km(re_km, los.height_m);
    if receiver_radius_km <= 0.0 {
        return Err(SlantMiss::NoReceiverRadius);
    }
    // From above the shell no line of sight crosses it. The radii are compared
    // rather than the sign of the earth-central angle, which rounds about zero
    // for a receiver on the shell.
    let shell_radius_km = re_km + h_km;
    if receiver_radius_km > shell_radius_km {
        return Err(SlantMiss::AboveShell);
    }
    let geom = ionex_pierce_point(&los, re_km, h_km);
    let (geom, obliquity) = if geom.s < 1.0 {
        (geom, Obliquity::Factor(ionex_obliquity(geom.s)))
    } else if receiver_radius_km == shell_radius_km && los.el_rad > 0.0 {
        // On the shell `s` is `cos(E)`, which rounds to 1 for E up to about
        // 1.05e-8 rad, and RTKLIB's slant factor is infinite there. A line of
        // sight above the horizontal leaves the shell at the receiver, at the
        // zenith angle `pi/2 - E`: the pierce point is the receiver, and the
        // obliquity factor is `1/sin(E)`, since `1 - s^2 = sin^2(E)`.
        (
            on_shell_pierce_point(&los, geom.s),
            Obliquity::OverSine(libm::sin(los.el_rad)),
        )
    } else {
        // Below the shell `s` is less than 1. On it, the horizontal line of
        // sight gives `s = 1`: it touches the shell at the receiver without
        // crossing it.
        return Err(SlantMiss::NoPiercePoint);
    };
    let (evaluation, coverage) = slant_delay_components_with_coverage(
        geom,
        obliquity,
        frequency_hz,
        epoch,
        grid,
        policy.missing_nodes,
    );
    if let (IonexCoveragePolicy::Strict, Some(error)) = (policy.coverage, coverage) {
        return Err(SlantMiss::Coverage(error));
    }
    let (components, degraded) = evaluation.map_err(SlantMiss::Nodes)?;
    Ok((components, coverage, degraded))
}

/// The components with the non-available nodes interpolated around, or the
/// nodes that left the evaluation without a value.
type NodeEvaluation = Result<(SlantComponents, Option<IonexNodeGap>), IonexNodeGap>;

/// How an evaluation carries the vertical delay onto the line of sight.
#[derive(Clone, Copy)]
enum Obliquity {
    /// RTKLIB `iondelay`'s `fact*fs*vtec`: the obliquity factor `m` multiplies
    /// the L1 delay per TECU before each map's VTEC does.
    Factor(f64),
    /// From a receiver on the shell, `m = 1/sin(E)`: the blended vertical
    /// delay is carried to the carrier and only then divided by `sin(E)`, the
    /// value held here, so the delay on a carrier leaves the binary64 range
    /// only where that delay itself does.
    OverSine(f64),
}

/// One slant-delay evaluation at the pierce point `geom` under `obliquity`.
fn slant_delay_components_with_coverage(
    geom: PiercePoint,
    obliquity: Obliquity,
    frequency_hz: f64,
    epoch: UtcQueryTime,
    grid: VtecGridView,
    missing_nodes: IonexMissingNodePolicy,
) -> (NodeEvaluation, Option<IonexCoverageError>) {
    let VtecGridView {
        map_epochs,
        maps,
        lat_arr,
        lon_arr,
        dlat,
        dlon,
    } = grid;
    let s = geom.s;

    let (lon1, lon2) = axis_bounds(lon_arr);
    let (lam_deg, lon_coverage) =
        normalize_lon_deg_with_coverage(geom.lambda_ipp_deg, lon1, lon2, dlon.abs());
    // The cell is formed from the pierce point's own longitude, which the
    // interpolation reduces by whole turns, or from the edge a regional grid
    // holds a query outside it at.
    let lam_cell = if lon_coverage.is_some() {
        lam_deg
    } else {
        geom.lambda_ipp_deg
    };
    let phi_deg = geom.phi_ipp_deg;
    let (lat_lo, lat_hi) = axis_bounds(lat_arr);
    let lat_coverage = if phi_deg > lat_hi || phi_deg < lat_lo {
        Some(IonexCoverageError::LatitudeOutOfRange)
    } else {
        None
    };

    // Temporal bracket (hold the endpoint map outside coverage). A single-map
    // product has no interval to interpolate across, so it holds that one map
    // (weight 0); the second sample index is held at `ti` so it can never read
    // past the end. Multi-map products keep the original bracketing exactly.
    let nmaps = map_epochs.len();
    let first_epoch_s = map_epoch_j2000_s(map_epochs, 0);
    let last_epoch_s = map_epoch_j2000_s(map_epochs, nmaps - 1);
    // Map epochs are whole seconds, so the query's fraction decides only
    // against the last map, and only when it sits on that map's second.
    let UtcQueryTime {
        seconds: epoch_s,
        fraction: epoch_fraction,
    } = epoch;
    let time_coverage = if epoch_s < first_epoch_s {
        Some(IonexCoverageError::EpochBeforeFirstMap)
    } else if epoch_s > last_epoch_s || (epoch_s == last_epoch_s && epoch_fraction > 0.0) {
        Some(IonexCoverageError::EpochAfterLastMap)
    } else {
        None
    };
    let coverage = time_coverage.or(lat_coverage).or(lon_coverage);
    let (ti, ti1, w) = if nmaps <= 1 {
        (0usize, 0usize, 0.0)
    } else {
        let mut ti = 0usize;
        while ti < nmaps - 2 && epoch_s >= map_epoch_j2000_s(map_epochs, ti + 1) {
            ti += 1;
        }
        let t0 = map_epoch_j2000_s(map_epochs, ti);
        let t1 = map_epoch_j2000_s(map_epochs, ti + 1);
        // Both differences are formed in `i128` and projected once. The epoch
        // axis is a whole-second axis over the entire `i64` range, and a query
        // may sit at the far end of it, so a difference taken in `i64` can
        // overflow and a difference taken between two `f64` projections of the
        // endpoints can collapse: past the 53-bit integers, `t1 as f64 - t0 as
        // f64` is zero for adjacent map times and the numerator rounds onto an
        // endpoint for a query between them. In `i128` neither can happen -
        // `t1 > t0` holds exactly, so the span is at least one second - and for
        // any epoch and bracket inside the 53-bit integers both differences are
        // exact integers either way, so ordinary products give bit-identical
        // weights.
        let span_s = i128::from(t1) - i128::from(t0);
        let offset_s = i128::from(epoch_s) - i128::from(t0);
        // A query on a whole second divides the exact integers as before; a
        // fraction is added to the whole-second offset, which is exact for
        // any offset of the 53-bit integers, and rounded with it once.
        let mut w = if epoch_fraction == 0.0 {
            offset_s as f64 / span_s as f64
        } else {
            (offset_s as f64 + epoch_fraction) / span_s as f64
        };
        // Two explicit comparisons, not a clamp call: this reproduces the
        // reference recipe's operation order and NaN handling exactly so the
        // result is bit-stable.
        #[allow(clippy::manual_clamp)]
        if w < 0.0 {
            w = 0.0;
        }
        if w > 1.0 {
            w = 1.0;
        }
        (ti, ti + 1, w)
    };

    let b0 = bilinear_vtec(&maps[ti], lat_arr, lon_arr, dlat, dlon, phi_deg, lam_cell);
    let b1 = bilinear_vtec(&maps[ti1], lat_arr, lon_arr, dlat, dlon, phi_deg, lam_cell);

    let earlier_weighted = 1.0 - w != 0.0;
    let later_weighted = ti1 != ti && w != 0.0;
    // The epoch axis is indexed from 0; a map is named by its number, from 1.
    let missing_on = |b: &BilinearVtec, map_index: usize, weighted: bool| {
        (weighted && b.vtec.is_none()).then_some(IonexMissingNodes {
            map_number: map_index + 1,
            lat_index: b.lat_index,
            lon_index: b.lon_index,
            lon_index_next: b.lon_index_next,
            missing: b.missing,
        })
    };
    let earlier = missing_on(&b0, ti, earlier_weighted);
    let later = missing_on(&b1, ti1, later_weighted);
    let gap = (earlier.is_some() || later.is_some()).then_some(IonexNodeGap { earlier, later });

    // The L1 delay per TECU of vertical TEC that `iondelay` multiplies each
    // map's value by: slant with RTKLIB's factor, vertical on the shell.
    let (m, per_tecu_m) = match obliquity {
        Obliquity::Factor(m) => (m, L1_DELAY_PER_TECU_M * m),
        Obliquity::OverSine(sin_el) => (1.0 / sin_el, L1_DELAY_PER_TECU_M),
    };
    let delay0_l1_m = b0.vtec.map(|vtec| per_tecu_m * vtec);
    let delay1_l1_m = b1.vtec.map(|vtec| per_tecu_m * vtec);

    let delay_l1_m = match (gap, missing_nodes) {
        // A map without temporal weight contributes nothing, whatever it holds.
        (None, _) => delay0_l1_m.unwrap_or(0.0) * (1.0 - w) + delay1_l1_m.unwrap_or(0.0) * w,
        (Some(gap), IonexMissingNodePolicy::Strict) => return (Err(gap), coverage),
        (Some(gap), IonexMissingNodePolicy::Renormalize) => {
            let mut weight = 0.0;
            let mut sum = 0.0;
            for (b, map_weight, weighted) in
                [(&b0, 1.0 - w, earlier_weighted), (&b1, w, later_weighted)]
            {
                if let (true, Some(value)) = (weighted, b.vtec.or(b.renormalized)) {
                    weight += map_weight;
                    sum += map_weight * value;
                }
            }
            if weight == 0.0 {
                return (Err(gap), coverage);
            }
            per_tecu_m * (sum / weight)
        }
    };

    // RTKLIB `rescode` carries the L1 delay to the signal's carrier with
    // `dion*=SQR(FREQL1/freq)`.
    let on_carrier_m = carrier_delay_m(delay_l1_m, frequency_hz);
    let (delay0_l1_m, delay1_l1_m, delay_l1_m, delay_m) = match obliquity {
        Obliquity::Factor(_) => (delay0_l1_m, delay1_l1_m, delay_l1_m, on_carrier_m),
        // On the shell the vertical delay is on the carrier before it is
        // divided by `sin(E)`.
        Obliquity::OverSine(sin_el) => (
            delay0_l1_m.map(|delay| delay / sin_el),
            delay1_l1_m.map(|delay| delay / sin_el),
            delay_l1_m / sin_el,
            on_carrier_m / sin_el,
        ),
    };

    let components = SlantComponents {
        s,
        psi: geom.psi,
        phi_ipp_deg: phi_deg,
        lambda_ipp_deg_raw: geom.lambda_ipp_deg,
        lambda_ipp_deg: lam_deg,
        map_index: ti,
        w,
        vtec0: b0.vtec,
        vtec1: b1.vtec,
        p0: b0.p,
        q0: b0.q,
        lat_index: b0.lat_index,
        lon_index: b0.lon_index,
        m,
        delay0_l1_m,
        delay1_l1_m,
        delay_l1_m,
        delay_m,
    };
    (Ok((components, gap)), coverage)
}

// invariant: map epochs come from the validated IONEX product axis.
#[allow(clippy::expect_used)]
fn map_epoch_j2000_s(map_epochs: &[Instant], index: usize) -> i64 {
    exact_j2000_second(map_epochs[index]).expect("IONEX map epoch is convertible to J2000 seconds")
}
