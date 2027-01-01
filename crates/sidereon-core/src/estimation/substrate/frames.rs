//! Local-frame substrate: recipe-selected receiver frames.
//!
//! Two distinct receiver-frame constructions live here, each keyed by
//! [`FrameRecipe`] so a strategy selects the floating-point operation order it
//! needs by enum value instead of owning a private copy of the helper:
//!
//! - The SPP Skyfield GEODETIC frame ([`geodetic_from_ecef`] /
//!   [`az_el_from_ecef`]), selected by [`FrameRecipe::SppSkyfieldAuThreeIter`]:
//!   the ECEF->geodetic conversion replicating the core
//!   `itrs_to_geodetic_compute` AU-internal three-iteration latitude solve, and
//!   RTKLIB `satazel` evaluated at that latitude/longitude on the unit line of
//!   sight `geodist` forms. This is the SPP measurement model's frame, moved here
//!   from `spp/mod.rs` so the substrate owns it instead of panicking on the SPP
//!   recipe.
//! - The CANONICAL WGS84 GEODETIC frame ([`geodetic_from_ecef`] /
//!   [`az_el_from_ecef`]), selected by [`FrameRecipe::CanonicalWgs84`]: a
//!   geodetic ENU topocentric rotation of the receiver-satellite delta, with the
//!   ECEF->geodetic step
//!   computed directly in meters on the WGS84 ellipsoid via the core
//!   [`crate::astro::frames::transforms::geodetic_from_ecef_proj`] (a
//!   closed-form Bowring-style solve, bit-pinned to PROJ in the core), rather
//!   than the Skyfield AU-scaled three-iteration latitude loop. Canonical
//!   deliberately uses ONE consistent meters-native WGS84/ITRF basis under IERS
//!   conventions instead of a reference-specific AU-scaled path; the two share
//!   the WGS84 ellipsoid, so the geodetic latitude/longitude agree to well below
//!   a microarcsecond and the topocentric az/el to far below the elevation mask
//!   resolution.
//!
//! RTK and PPP take their elevations, azimuths and receiver local frames from
//! the SPP geodetic frame too, through [`satazel`] and [`geodetic_neu_basis`],
//! as RTKLIB takes them from `satazel` and `xyz2enu`. No receiver model uses the
//! geocentric vertical (`position / |position|`), which leans up to ~0.19 deg
//! from the ellipsoid normal; [`crate::frame::geocentric_up`] remains for the
//! caller-selected geocentric DOP convention.

use crate::astro::frames::transforms::geodetic_from_ecef_proj;

use crate::constants::{AU_KM, KM_TO_M, WGS84_A_KM, WGS84_A_M, WGS84_E2, WGS84_F};
use crate::estimation::recipe::FrameRecipe;
use crate::frame::Wgs84Geodetic;

const PI: f64 = std::f64::consts::PI;
const TAU: f64 = std::f64::consts::TAU;

/// Receiver geodetic position (geodetic latitude/longitude in radians, height in
/// meters) from an ECEF position in meters, selected by frame recipe.
///
/// [`FrameRecipe::SppSkyfieldAuThreeIter`] replicates the core
/// `itrs_to_geodetic_compute` operation tree (Skyfield's AU-internal
/// three-iteration latitude solve), taking meters in and radians+meters out so
/// no degree boundary appears inside the SPP loop. It is bit-exact (0 ULP)
/// against that core km/deg function at the boundary (the SPP geodetic
/// cross-check). The other frame recipes build their frames elsewhere and never
/// reach this Skyfield geodetic helper.
pub(crate) fn geodetic_from_ecef(frame: FrameRecipe, ecef_m: [f64; 3]) -> Wgs84Geodetic {
    match frame {
        FrameRecipe::SppSkyfieldAuThreeIter => skyfield_au_geodetic(ecef_m),
        FrameRecipe::CanonicalWgs84 => canonical_wgs84_geodetic(ecef_m),
        _ => unreachable!(
            "the geodetic receiver frame is selected only by the SPP Skyfield and canonical recipes"
        ),
    }
}

/// The SPP Skyfield AU-internal three-iteration ECEF->geodetic conversion.
fn skyfield_au_geodetic(ecef_m: [f64; 3]) -> Wgs84Geodetic {
    let x = ecef_m[0] / KM_TO_M;
    let y = ecef_m[1] / KM_TO_M;
    let z = ecef_m[2] / KM_TO_M;

    let x_au = x / AU_KM;
    let y_au = y / AU_KM;
    let z_au = z / AU_KM;

    let a_au = WGS84_A_KM / AU_KM;
    let r_xy = (x_au * x_au + y_au * y_au).sqrt();

    let lon_raw = libm::atan2(y_au, x_au);
    let mut lon_shifted = (lon_raw - PI) % TAU;
    if lon_shifted < 0.0 {
        lon_shifted += TAU;
    }
    let lon = lon_shifted - PI;

    let mut lat = libm::atan2(z_au, r_xy);
    let mut a_c = 0.0;
    let mut hyp = 0.0;
    for _ in 0..3 {
        let sin_lat = libm::sin(lat);
        let e2_sin_lat = WGS84_E2 * sin_lat;
        a_c = a_au / (1.0 - e2_sin_lat * sin_lat).sqrt();
        hyp = z_au + a_c * e2_sin_lat;
        lat = libm::atan2(hyp, r_xy);
    }

    let height_au = (hyp * hyp + r_xy * r_xy).sqrt() - a_c;
    let height_m = height_au * AU_KM * KM_TO_M;

    Wgs84Geodetic {
        lat_rad: lat,
        lon_rad: lon,
        height_m,
    }
}

/// The canonical meters-native WGS84 ECEF->geodetic conversion: the core
/// [`geodetic_from_ecef_proj`] closed-form solve (bit-pinned to PROJ in the
/// `sidereon-core` crate) on the WGS84 ellipsoid, taking meters in and
/// radians+meters out. Unlike [`skyfield_au_geodetic`] it never scales through
/// AU and never runs a fixed-count latitude loop; it is the single consistent
/// IERS-conventions geodetic basis the canonical strategy uses.
fn canonical_wgs84_geodetic(ecef_m: [f64; 3]) -> Wgs84Geodetic {
    // `geodetic_from_ecef_proj` returns `[lon_deg, lat_deg, alt_m]`.
    let [lon_deg, lat_deg, alt_m] =
        geodetic_from_ecef_proj(ecef_m[0], ecef_m[1], ecef_m[2]).expect("valid ECEF coordinates");
    Wgs84Geodetic {
        lat_rad: lat_deg.to_radians(),
        lon_rad: lon_deg.to_radians(),
        height_m: alt_m,
    }
}

/// Azimuth / elevation of a satellite from the receiver (ECEF meters in, radians
/// out) plus the receiver geodetic recomputed from the receiver ECEF position.
pub(crate) struct AzEl {
    pub geodetic: Wgs84Geodetic,
    pub az_rad: f64,
    pub el_rad: f64,
}

#[derive(Clone, Copy)]
struct ReceiverFrame {
    recipe: FrameRecipe,
    receiver_bits: [u64; 3],
    geodetic: Wgs84Geodetic,
    sin_lat: f64,
    cos_lat: f64,
    sin_lon: f64,
    cos_lon: f64,
}

impl ReceiverFrame {
    fn new(recipe: FrameRecipe, rx_ecef_m: [f64; 3], geodetic: Wgs84Geodetic) -> Self {
        let sin_lat = libm::sin(geodetic.lat_rad);
        let cos_lat = libm::cos(geodetic.lat_rad);
        let sin_lon = libm::sin(geodetic.lon_rad);
        let cos_lon = libm::cos(geodetic.lon_rad);
        Self {
            recipe,
            receiver_bits: rx_ecef_m.map(f64::to_bits),
            geodetic,
            sin_lat,
            cos_lat,
            sin_lon,
            cos_lon,
        }
    }

    fn matches(&self, recipe: FrameRecipe, rx_ecef_m: [f64; 3]) -> bool {
        self.recipe == recipe && self.receiver_bits == rx_ecef_m.map(f64::to_bits)
    }
}

pub(crate) struct ReceiverFrameMemo {
    frame: std::cell::OnceCell<ReceiverFrame>,
}

impl ReceiverFrameMemo {
    pub(crate) fn new() -> Self {
        Self {
            frame: std::cell::OnceCell::new(),
        }
    }

    pub(crate) fn az_el(
        &self,
        recipe: FrameRecipe,
        rx_ecef_m: [f64; 3],
        sat_ecef_m: [f64; 3],
    ) -> AzEl {
        if let Some(receiver_frame) = self.frame.get() {
            if receiver_frame.matches(recipe, rx_ecef_m) {
                let delta = receiver_delta(rx_ecef_m, sat_ecef_m);
                return geodetic_enu_az_el(receiver_frame, delta);
            }
        }

        let geodetic = geodetic_for_recipe(recipe, rx_ecef_m);
        let delta = receiver_delta(rx_ecef_m, sat_ecef_m);
        let uncached_frame = ReceiverFrame::new(recipe, rx_ecef_m, geodetic);
        let _ = self.frame.set(uncached_frame);
        geodetic_enu_az_el(&uncached_frame, delta)
    }
}

/// Topocentric azimuth/elevation of a satellite seen from the receiver, selected
/// by frame recipe.
///
/// [`FrameRecipe::SppSkyfieldAuThreeIter`] evaluates RTKLIB `satazel` at the
/// receiver's Skyfield AU geodetic position (of [`geodetic_from_ecef`]) on the
/// unit line of sight RTKLIB `geodist` forms; this is the SPP measurement model's
/// az/el. [`FrameRecipe::CanonicalWgs84`] rotates the receiver-satellite delta
/// into the geodetic ENU frame of the canonical WGS84 geodetic.
pub(crate) fn az_el_from_ecef(
    frame: FrameRecipe,
    rx_ecef_m: [f64; 3],
    sat_ecef_m: [f64; 3],
) -> AzEl {
    let geodetic = geodetic_for_recipe(frame, rx_ecef_m);
    let delta = receiver_delta(rx_ecef_m, sat_ecef_m);
    let receiver_frame = ReceiverFrame::new(frame, rx_ecef_m, geodetic);
    geodetic_enu_az_el(&receiver_frame, delta)
}

fn geodetic_for_recipe(frame: FrameRecipe, rx_ecef_m: [f64; 3]) -> Wgs84Geodetic {
    match frame {
        FrameRecipe::SppSkyfieldAuThreeIter => skyfield_au_geodetic(rx_ecef_m),
        FrameRecipe::CanonicalWgs84 => canonical_wgs84_geodetic(rx_ecef_m),
        _ => unreachable!(
            "the geodetic ENU azimuth/elevation is selected only by the SPP Skyfield and canonical recipes"
        ),
    }
}

fn receiver_delta(rx_ecef_m: [f64; 3], sat_ecef_m: [f64; 3]) -> [f64; 3] {
    [
        sat_ecef_m[0] - rx_ecef_m[0],
        sat_ecef_m[1] - rx_ecef_m[1],
        sat_ecef_m[2] - rx_ecef_m[2],
    ]
}

/// RTKLIB `satazel`: the azimuth and elevation (radians) of the line of sight
/// from `rx_ecef_m` to `sat_ecef_m` in the geodetic (ellipsoid-normal) ENU frame
/// of the receiver, through RTKLIB's iterative `ecef2pos` conversion.  RTK and
/// its mask/reference/variance paths use this recipe to reproduce `satazel`;
/// the SPP measurement model evaluates `satazel` at its Skyfield-compatible
/// three-iteration astronomical-unit geodetic position instead. A
/// receiver RTKLIB `ecef2pos` places at or below `-RE_WGS84` in height, which is
/// only the geocentre, sees every satellite at the zenith (azimuth 0, elevation
/// `pi / 2`), as `satazel` has it. The RTK elevation mask, reference choice,
/// measurement variances and receiver-antenna model all take elevation from
/// here, as RTKLIB takes it from `satazel` for `selsat`, `ddres`, `varerr` and
/// `antmodel`.
pub(crate) fn satazel(rx_ecef_m: [f64; 3], sat_ecef_m: [f64; 3]) -> (f64, f64) {
    if rtklib_sees_every_satellite_overhead(rx_ecef_m) {
        return (0.0, core::f64::consts::FRAC_PI_2);
    }
    let geo = rtklib_ecef2pos(rx_ecef_m);
    let dx = sat_ecef_m[0] - rx_ecef_m[0];
    let dy = sat_ecef_m[1] - rx_ecef_m[1];
    let dz = sat_ecef_m[2] - rx_ecef_m[2];
    let range = libm::sqrt(dx * dx + dy * dy + dz * dz);
    let dx = dx / range;
    let dy = dy / range;
    let dz = dz / range;

    let sin_lat = libm::sin(geo.lat_rad);
    let cos_lat = libm::cos(geo.lat_rad);
    let sin_lon = libm::sin(geo.lon_rad);
    let cos_lon = libm::cos(geo.lon_rad);
    let east = -sin_lon * dx + cos_lon * dy;
    let north = -sin_lat * cos_lon * dx - sin_lat * sin_lon * dy + cos_lat * dz;
    let up = cos_lat * cos_lon * dx + cos_lat * sin_lon * dy + sin_lat * dz;
    let horizontal_squared = east * east + north * north;
    let azimuth = if horizontal_squared < 1.0e-12 {
        0.0
    } else {
        let azimuth = libm::atan2(east, north);
        if azimuth < 0.0 {
            azimuth + TAU
        } else {
            azimuth
        }
    };
    (azimuth, libm::asin(up.clamp(-1.0, 1.0)))
}

pub(crate) fn rtklib_range_and_los(receiver: [f64; 3], satellite: [f64; 3]) -> (f64, [f64; 3]) {
    rtklib_range_geometry(receiver, satellite, true)
}

/// Range with optional Earth rotation and unit direction. The distance
/// divisor always excludes the Sagnac term and need not fit in binary64.
pub(crate) fn rtklib_range_geometry(
    receiver: [f64; 3],
    satellite: [f64; 3],
    apply_sagnac: bool,
) -> (f64, [f64; 3]) {
    use crate::astro::math::ad::ScaledF64;
    use crate::constants::{C_M_S, OMEGA_E_DOT_RAD_S};

    let [x, y, z] = core::array::from_fn(|i| satellite[i] - receiver[i]);
    let range = (z * z + y * y + x * x).sqrt();
    let corrected = if apply_sagnac {
        range
            + OMEGA_E_DOT_RAD_S * (satellite[0] * receiver[1] - satellite[1] * receiver[0]) / C_M_S
    } else {
        range
    };
    if range > 0.0 && corrected.is_finite() {
        return (corrected, [x / range, y / range, z / range]);
    }

    let rx = receiver.map(ScaledF64::from_f64);
    let sv = satellite.map(ScaledF64::from_f64);
    let delta: [ScaledF64; 3] = core::array::from_fn(|i| sv[i].sub(rx[i]));
    let range = delta
        .iter()
        .rev()
        .fold(ScaledF64::ZERO, |sum, &v| sum.add(v.mul(v)))
        .sqrt();
    let corrected = if apply_sagnac {
        // The low parts of the products can supply the entire determinant.
        let sagnac = ScaledF64::lincomb2(sv[0], rx[1], sv[1].negate(), rx[0])
            .mul(ScaledF64::from_f64(OMEGA_E_DOT_RAD_S))
            .div(ScaledF64::from_f64(C_M_S));
        let corrected = range.add(sagnac);
        if sagnac.m < 0.0 && (corrected.is_zero() || corrected.e < range.e - 2) {
            let restored = range_after_sagnac_cancellation(receiver, satellite, range);
            return (restored, delta.map(|v| v.div(range).to_f64()));
        }
        corrected
    } else {
        range
    };
    (corrected.to_f64(), delta.map(|v| v.div(range).to_f64()))
}

fn range_after_sagnac_cancellation(
    receiver: [f64; 3],
    satellite: [f64; 3],
    range: crate::astro::math::ad::ScaledF64,
) -> f64 {
    use crate::constants::{C_M_S, OMEGA_E_DOT_RAD_S};
    use num_rational::BigRational;
    use num_traits::ToPrimitive;

    let exact = |x| BigRational::from_float(x).expect("finite range input");
    let distance_squared: BigRational = satellite
        .iter()
        .zip(receiver)
        .map(|(&sv, rx)| (exact(sv) - exact(rx)).pow(2))
        .sum();
    let sagnac = exact(OMEGA_E_DOT_RAD_S)
        * (exact(satellite[0]) * exact(receiver[1]) - exact(satellite[1]) * exact(receiver[0]))
        / exact(C_M_S);
    let distance = exact(range.m) * exact(2.0).pow(range.e);
    // Rationalize d + s so the small numerator can be evaluated exactly.
    // One Newton step refines the scaled root used in the denominator.
    let refined_distance = (&distance + &distance_squared / &distance) / exact(2.0);
    ((distance_squared - sagnac.pow(2)) / (refined_distance - sagnac))
        .to_f64()
        .unwrap_or(f64::NAN)
}

pub(crate) fn rtklib_geodist(receiver: [f64; 3], satellite: [f64; 3]) -> Option<(f64, [f64; 3])> {
    let [x, y, z] = satellite;
    if (z * z + y * y + x * x).sqrt() < WGS84_A_M {
        return None;
    }
    let (range, los) = rtklib_range_and_los(receiver, satellite);
    if range <= 0.0 {
        return None;
    }
    Some((range, los))
}

/// Whether RTKLIB `satazel` forms local angles at an `ecef2pos` position: the
/// height is above `-RE_WGS84`. Otherwise it reports the zenith for every
/// satellite.
pub(crate) fn rtklib_local_frame_defined(geo: Wgs84Geodetic) -> bool {
    geo.height_m > -WGS84_A_M
}

pub(crate) fn rtklib_satazel(geo: Wgs84Geodetic, los: [f64; 3]) -> [f64; 2] {
    if !rtklib_local_frame_defined(geo) {
        return [0.0, core::f64::consts::FRAC_PI_2];
    }
    rtklib_satazel_in_frame(
        crate::dop::ecef_to_enu_rotation(geo.lat_rad, geo.lon_rad),
        los,
    )
}

/// [`rtklib_satazel`] at a position where the local frame is defined
/// ([`rtklib_local_frame_defined`]), with `enu_rotation` RTKLIB `xyz2enu` there
/// ([`crate::dop::ecef_to_enu_rotation`]): `ecef2enu` of `los`, then the
/// `satazel` azimuth and elevation, radians.
pub(crate) fn rtklib_satazel_in_frame(enu_rotation: [[f64; 3]; 3], los: [f64; 3]) -> [f64; 2] {
    let [east, north, up] = enu_rotation.map(|row| {
        row.into_iter()
            .zip(los)
            .fold(0.0, |sum, (a, b)| sum + a * b)
    });
    let mut azimuth = if east * east + north * north < 1.0e-12 {
        0.0
    } else {
        libm::atan2(east, north)
    };
    if azimuth < 0.0 {
        azimuth += TAU;
    }
    [azimuth, libm::asin(up.clamp(-1.0, 1.0))]
}

/// The geodetic (ellipsoid-normal) local North-East-Up basis at a receiver,
/// returned as `(north, east, up)` unit vectors in ECEF, from the latitude and
/// longitude of the geodetic conversion [`satazel`] uses: the rows of RTKLIB
/// `xyz2enu` at the `ecef2pos` position.
pub(crate) fn geodetic_neu_basis(rx_ecef_m: [f64; 3]) -> ([f64; 3], [f64; 3], [f64; 3]) {
    let geo = rtklib_ecef2pos(rx_ecef_m);
    let sin_lat = libm::sin(geo.lat_rad);
    let cos_lat = libm::cos(geo.lat_rad);
    let sin_lon = libm::sin(geo.lon_rad);
    let cos_lon = libm::cos(geo.lon_rad);
    (
        [-sin_lat * cos_lon, -sin_lat * sin_lon, cos_lat],
        [-sin_lon, cos_lon, 0.0],
        [cos_lat * cos_lon, cos_lat * sin_lon, sin_lat],
    )
}

/// RTKLIB `ecef2pos`, retaining its loop criterion and arithmetic order.
pub(crate) fn rtklib_ecef2pos(ecef_m: [f64; 3]) -> Wgs84Geodetic {
    let r2 = ecef_m[0] * ecef_m[0] + ecef_m[1] * ecef_m[1];
    if !(r2 + ecef_m[2] * ecef_m[2]).is_finite() && ecef_m.iter().all(|x| x.is_finite()) {
        // At these radii the ellipsoidal correction is below binary64 resolution.
        let (_, exponent) = libm::frexp(ecef_m.iter().map(|x| x.abs()).fold(0.0, f64::max));
        let [x, y, z] = ecef_m.map(|x| libm::scalbn(x, -exponent));
        let horizontal = libm::hypot(x, y);
        return Wgs84Geodetic {
            lat_rad: libm::atan2(z, horizontal),
            lon_rad: if r2 > 1.0e-12 {
                libm::atan2(ecef_m[1], ecef_m[0])
            } else {
                0.0
            },
            height_m: libm::scalbn(libm::hypot(horizontal, z), exponent),
        };
    }
    let e2 = WGS84_F * (2.0 - WGS84_F);
    let mut z = ecef_m[2];
    let mut previous = 0.0;
    let mut v = WGS84_A_M;
    while (z - previous).abs() >= 1.0e-4 {
        previous = z;
        let sin_lat = z / (r2 + z * z).sqrt();
        v = WGS84_A_M / (1.0 - e2 * sin_lat * sin_lat).sqrt();
        z = ecef_m[2] + v * e2 * sin_lat;
    }
    let latitude = if r2 > 1.0e-12 {
        libm::atan(z / r2.sqrt())
    } else if ecef_m[2] > 0.0 {
        core::f64::consts::FRAC_PI_2
    } else {
        -core::f64::consts::FRAC_PI_2
    };
    let longitude = if r2 > 1.0e-12 {
        libm::atan2(ecef_m[1], ecef_m[0])
    } else {
        0.0
    };
    Wgs84Geodetic {
        lat_rad: latitude,
        lon_rad: longitude,
        height_m: (r2 + z * z).sqrt() - v,
    }
}

/// RTKLIB `pos2ecef`, retaining its exact operation order.
pub(crate) fn rtklib_pos2ecef(lat_rad: f64, lon_rad: f64, height_m: f64) -> [f64; 3] {
    let sinp = libm::sin(lat_rad);
    let cosp = libm::cos(lat_rad);
    let sinl = libm::sin(lon_rad);
    let cosl = libm::cos(lon_rad);
    let e2 = WGS84_F * (2.0 - WGS84_F);
    let v = WGS84_A_M / (1.0 - e2 * sinp * sinp).sqrt();
    [
        (v + height_m) * cosp * cosl,
        (v + height_m) * cosp * sinl,
        (v * (1.0 - e2) + height_m) * sinp,
    ]
}

/// The azimuth/elevation of a satellite seen from a receiver, in the geodetic
/// ENU frame of the receiver's recipe-selected geodetic latitude/longitude.
///
/// The SPP Skyfield recipe takes RTKLIB `satazel`'s operations on the unit line
/// of sight `geodist` forms: the receiver-satellite delta divided by its norm
/// (summed `z² + y² + x²`, as RTKLIB `norm` sums), rotated by the `xyz2enu`
/// rows (each sum from `0.0`, as `matmul` forms it), the azimuth zero where the
/// horizontal part squared is below `1e-12`, and the elevation `asin` of the up
/// component. A receiver whose height is at or below `-RE_WGS84` sees every
/// satellite at the zenith, as `satazel` has it.
///
/// The canonical recipe rotates the unnormalised delta and takes the elevation
/// from the up component over the rotated vector's length.
fn geodetic_enu_az_el(receiver_frame: &ReceiverFrame, delta: [f64; 3]) -> AzEl {
    if receiver_frame.recipe == FrameRecipe::SppSkyfieldAuThreeIter {
        return rtklib_satazel_of_delta(receiver_frame, delta);
    }
    let sin_lat = receiver_frame.sin_lat;
    let cos_lat = receiver_frame.cos_lat;
    let sin_lon = receiver_frame.sin_lon;
    let cos_lon = receiver_frame.cos_lon;
    let dx = delta[0];
    let dy = delta[1];
    let dz = delta[2];

    let e = -sin_lon * dx + cos_lon * dy;
    let n = -sin_lat * cos_lon * dx - sin_lat * sin_lon * dy + cos_lat * dz;
    let u = cos_lat * cos_lon * dx + cos_lat * sin_lon * dy + sin_lat * dz;

    let rng = (e * e + n * n + u * u).sqrt();
    let el = libm::asin(u / rng);
    let mut az = libm::atan2(e, n);
    if az < 0.0 {
        az += TAU;
    }

    AzEl {
        geodetic: receiver_frame.geodetic,
        az_rad: az,
        el_rad: el,
    }
}

/// RTKLIB `satazel` of the receiver-to-satellite difference `delta`, normalized
/// with the `norm` sum order, in the rows of `xyz2enu` at the receiver frame's
/// `ecef2pos` position.
fn rtklib_satazel_of_delta(receiver_frame: &ReceiverFrame, delta: [f64; 3]) -> AzEl {
    let geodetic = receiver_frame.geodetic;
    if !rtklib_local_frame_defined(geodetic) {
        return AzEl {
            geodetic,
            az_rad: 0.0,
            el_rad: core::f64::consts::FRAC_PI_2,
        };
    }
    let [dx, dy, dz] = delta;
    let range = (dz * dz + dy * dy + dx * dx).sqrt();
    let los = [dx / range, dy / range, dz / range];
    let sin_lat = receiver_frame.sin_lat;
    let cos_lat = receiver_frame.cos_lat;
    let sin_lon = receiver_frame.sin_lon;
    let cos_lon = receiver_frame.cos_lon;
    let rows = [
        [-sin_lon, cos_lon, 0.0],
        [-sin_lat * cos_lon, -sin_lat * sin_lon, cos_lat],
        [cos_lat * cos_lon, cos_lat * sin_lon, sin_lat],
    ];
    let [az_rad, el_rad] = rtklib_satazel_in_frame(rows, los);
    AzEl {
        geodetic,
        az_rad,
        el_rad,
    }
}

/// Whether RTKLIB `satazel` puts every satellite at the zenith for a receiver at
/// `rx_ecef_m`: it does where the RTKLIB `ecef2pos` height is at or below
/// `-RE_WGS84`, taking azimuth `0` and elevation `pi / 2`, so a solve started from
/// the all-zero initial guess keeps every satellite through the elevation mask on
/// its first pass.
///
/// That height reaches `-RE_WGS84` only at the geocentre itself. Where
/// `|z| < 1e-4 m` the `ecef2pos` loop does not run, `v` stays `RE_WGS84` and the
/// height is `sqrt(x^2 + y^2 + z^2) - RE_WGS84`, which rounds to `-RE_WGS84` only
/// for a distance below half an ulp of `RE_WGS84`, about `4.7e-10 m`. Where
/// `|z| >= 1e-4 m` near the geocentre the loop runs to `sin(lat) = +-1`,
/// `v = RE_WGS84 / sqrt(1 - e2)` and `|z| = |z_0| + v e2`, a height of about
/// `|z_0| - b`, near `-6_356_752 m`. Any position more than 1 m from the geocentre
/// is therefore outside, and within 1 m the `ecef2pos` arithmetic is run as
/// written.
pub(crate) fn rtklib_sees_every_satellite_overhead(rx_ecef_m: [f64; 3]) -> bool {
    let r2 = rx_ecef_m[0] * rx_ecef_m[0] + rx_ecef_m[1] * rx_ecef_m[1];
    if r2 + rx_ecef_m[2] * rx_ecef_m[2] > 1.0 {
        return false;
    }
    // RTKLIB `ecef2pos`, height only, in its operation order.
    let e2 = WGS84_F * (2.0 - WGS84_F);
    let mut z = rx_ecef_m[2];
    let mut zk = 0.0_f64;
    let mut v = WGS84_A_M;
    while (z - zk).abs() >= 1.0e-4 {
        zk = z;
        let sinp = z / (r2 + z * z).sqrt();
        v = WGS84_A_M / (1.0 - e2 * sinp * sinp).sqrt();
        z = rx_ecef_m[2] + v * e2 * sinp;
    }
    let height_m = (r2 + z * z).sqrt() - v;
    // RTKLIB `satazel` computes the angles only where `pos[2] > -RE_WGS84`, which
    // a NaN height fails as well.
    height_m.is_nan() || height_m <= -WGS84_A_M
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::astro::math::vec3::dot3;
    use core::f64::consts::FRAC_PI_2;

    const POSITION: [f64; 3] = [4_027_894.0, 307_045.0, 4_919_474.0];

    #[test]
    fn satazel_and_the_neu_basis_share_the_geodetic_vertical() {
        let (north, east, up) = geodetic_neu_basis(POSITION);
        for (a, b) in [(north, east), (east, up), (up, north)] {
            assert!(dot3(a, b).abs() < 1e-15);
        }
        for v in [north, east, up] {
            assert!((dot3(v, v) - 1.0).abs() < 1e-15);
        }
        // A satellite straight up the basis's vertical is at the `satazel` zenith,
        // and one along its north is on the horizon at azimuth 0.
        let along = |v: [f64; 3]| std::array::from_fn(|i| POSITION[i] + 2.0e7 * v[i]);
        let (_az, el) = satazel(POSITION, along(up));
        assert!((el - FRAC_PI_2).abs() < 1e-7, "{el}");
        let (az, el) = satazel(POSITION, along(north));
        assert!(el.abs() < 1e-12, "{el}");
        assert!(az.abs() < 1e-12 || (az - TAU).abs() < 1e-12, "{az}");
        // The geodetic vertical leans from the geocentric one by about 0.19 deg at
        // this 50 deg latitude.
        let geocentric = crate::frame::geocentric_up(POSITION);
        let lean_deg = libm::acos(dot3(up, geocentric)) * 180.0 / PI;
        assert!(lean_deg > 0.18 && lean_deg < 0.2, "{lean_deg}");
    }

    #[test]
    fn satazel_puts_every_satellite_at_the_zenith_for_a_receiver_at_the_geocentre() {
        assert_eq!(satazel([0.0; 3], [2.0e7, 1.0e7, -5.0e6]), (0.0, FRAC_PI_2));
    }

    #[cfg(sidereon_repo_tests)]
    #[test]
    fn satazel_elevation_matches_rtklib_bits() {
        let doc: serde_json::Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/rtklib_integrity_geometry.json"
        )))
        .unwrap();
        let cases = doc["elevation_mask_cases"].as_array().unwrap();
        for (index, case) in cases.iter().enumerate() {
            let vector =
                |field: &str| std::array::from_fn(|axis| case[field][axis].as_f64().unwrap());
            let (_, actual) = satazel(vector("receiver_ecef_m"), vector("satellite_ecef_m"));
            let expected = case["portable_ecef_elevation_rad"].as_f64().unwrap();
            assert_eq!(actual.to_bits(), expected.to_bits(), "case {index}");
        }
    }

    #[test]
    fn satazel_matches_rtklib_local_angles_and_degenerate_azimuth() {
        let (azimuth, elevation) = satazel([10.0, 0.0, 0.0], [10.0, 10.0, 0.0]);
        assert!((azimuth - FRAC_PI_2).abs() < 1.0e-15, "{azimuth}");
        assert!(elevation.abs() < 1.0e-15, "{elevation}");

        let (azimuth, elevation) = satazel(
            POSITION,
            [
                POSITION[0] + 2.0e7 * geodetic_neu_basis(POSITION).2[0],
                POSITION[1] + 2.0e7 * geodetic_neu_basis(POSITION).2[1],
                POSITION[2] + 2.0e7 * geodetic_neu_basis(POSITION).2[2],
            ],
        );
        assert_eq!(azimuth, 0.0);
        assert!((elevation - FRAC_PI_2).abs() < 1.0e-7, "{elevation}");
    }

    #[test]
    fn spp_geodetic_recipe_matches_skyfield_au_solve_bits() {
        // The SPP frame recipe routes to the Skyfield AU three-iteration geodetic
        // solve; selecting it is bit-identical to the underlying construction.
        let g = geodetic_from_ecef(FrameRecipe::SppSkyfieldAuThreeIter, POSITION);
        let want = skyfield_au_geodetic(POSITION);
        assert_eq!(g.lat_rad.to_bits(), want.lat_rad.to_bits());
        assert_eq!(g.lon_rad.to_bits(), want.lon_rad.to_bits());
        assert_eq!(g.height_m.to_bits(), want.height_m.to_bits());
    }

    #[test]
    fn spp_az_el_recipe_matches_geodetic_enu_bits() {
        let sat = [15_600_000.0, -20_400_000.0, 9_800_000.0];
        let got = az_el_from_ecef(FrameRecipe::SppSkyfieldAuThreeIter, POSITION, sat);
        let geodetic = skyfield_au_geodetic(POSITION);
        let want = geodetic_enu_az_el(
            &ReceiverFrame::new(FrameRecipe::SppSkyfieldAuThreeIter, POSITION, geodetic),
            receiver_delta(POSITION, sat),
        );
        assert_eq!(got.az_rad.to_bits(), want.az_rad.to_bits());
        assert_eq!(got.el_rad.to_bits(), want.el_rad.to_bits());
        assert_eq!(
            got.geodetic.lat_rad.to_bits(),
            want.geodetic.lat_rad.to_bits()
        );
    }

    #[test]
    fn canonical_geodetic_recipe_matches_proj_solve_bits() {
        // The canonical frame recipe routes to the meters-native WGS84 proj
        // solve; selecting it is bit-identical to that underlying construction.
        let g = geodetic_from_ecef(FrameRecipe::CanonicalWgs84, POSITION);
        let want = canonical_wgs84_geodetic(POSITION);
        assert_eq!(g.lat_rad.to_bits(), want.lat_rad.to_bits());
        assert_eq!(g.lon_rad.to_bits(), want.lon_rad.to_bits());
        assert_eq!(g.height_m.to_bits(), want.height_m.to_bits());
    }

    #[test]
    fn canonical_az_el_recipe_matches_geodetic_enu_bits() {
        let sat = [15_600_000.0, -20_400_000.0, 9_800_000.0];
        let got = az_el_from_ecef(FrameRecipe::CanonicalWgs84, POSITION, sat);
        let geodetic = canonical_wgs84_geodetic(POSITION);
        let want = geodetic_enu_az_el(
            &ReceiverFrame::new(FrameRecipe::CanonicalWgs84, POSITION, geodetic),
            receiver_delta(POSITION, sat),
        );
        assert_eq!(got.az_rad.to_bits(), want.az_rad.to_bits());
        assert_eq!(got.el_rad.to_bits(), want.el_rad.to_bits());
        assert_eq!(
            got.geodetic.lat_rad.to_bits(),
            want.geodetic.lat_rad.to_bits()
        );
    }

    #[test]
    fn receiver_frame_memo_matches_wrapper_bits_for_both_recipes_and_edge_positions() {
        let positions = [
            POSITION,
            [WGS84_A_KM * KM_TO_M, 0.0, 0.0],
            [0.0, WGS84_A_KM * KM_TO_M, 0.0],
            [0.0, 0.0, 6_356_752.314_245],
            [-3_912_961.0, -3_656_402.0, -3_178_234.0],
        ];
        let recipes = [
            FrameRecipe::SppSkyfieldAuThreeIter,
            FrameRecipe::CanonicalWgs84,
        ];
        let satellites = [
            [15_600_000.0, -20_400_000.0, 9_800_000.0],
            [-20_100_000.0, 13_800_000.0, -7_300_000.0],
        ];

        for recipe in recipes {
            for receiver in positions {
                let memo = ReceiverFrameMemo::new();
                for satellite in satellites {
                    let expected = az_el_from_ecef(recipe, receiver, satellite);
                    let got = memo.az_el(recipe, receiver, satellite);
                    assert_eq!(got.az_rad.to_bits(), expected.az_rad.to_bits());
                    assert_eq!(got.el_rad.to_bits(), expected.el_rad.to_bits());
                    assert_eq!(
                        got.geodetic.lat_rad.to_bits(),
                        expected.geodetic.lat_rad.to_bits()
                    );
                    assert_eq!(
                        got.geodetic.lon_rad.to_bits(),
                        expected.geodetic.lon_rad.to_bits()
                    );
                    assert_eq!(
                        got.geodetic.height_m.to_bits(),
                        expected.geodetic.height_m.to_bits()
                    );
                }
            }
        }

        let memo = ReceiverFrameMemo::new();
        for (recipe, receiver) in [
            (FrameRecipe::SppSkyfieldAuThreeIter, POSITION),
            (FrameRecipe::CanonicalWgs84, POSITION),
            (
                FrameRecipe::SppSkyfieldAuThreeIter,
                [POSITION[0] + 0.25, POSITION[1], POSITION[2]],
            ),
        ] {
            let satellite = [15_600_000.0, -20_400_000.0, 9_800_000.0];
            let expected = az_el_from_ecef(recipe, receiver, satellite);
            let got = memo.az_el(recipe, receiver, satellite);
            assert_eq!(got.az_rad.to_bits(), expected.az_rad.to_bits());
            assert_eq!(got.el_rad.to_bits(), expected.el_rad.to_bits());
            assert_eq!(
                got.geodetic.lat_rad.to_bits(),
                expected.geodetic.lat_rad.to_bits()
            );
            assert_eq!(
                got.geodetic.lon_rad.to_bits(),
                expected.geodetic.lon_rad.to_bits()
            );
            assert_eq!(
                got.geodetic.height_m.to_bits(),
                expected.geodetic.height_m.to_bits()
            );
        }
    }

    #[test]
    fn canonical_and_skyfield_geodetic_agree_to_sub_milliarcsecond() {
        // Same WGS84 ellipsoid (identical a / e2 constants) via two op-orders:
        // the Skyfield AU-scaled three-iteration latitude loop and the canonical
        // meters-native PROJ closed-form solve. The geodetic basis clusters to
        // ~6.4e-11 rad in latitude (~13 microarcseconds, ~0.4 mm on the ground)
        // and negligibly in longitude/height, far below the elevation-mask
        // resolution. This sub-milliarcsecond geodetic agreement is what bounds
        // the canonical-vs-SPP measurement-model divergence: the frame feeds only
        // the atmospheric-correction az/el geometry.
        let skyfield = skyfield_au_geodetic(POSITION);
        let canonical = canonical_wgs84_geodetic(POSITION);
        // 1 milliarcsecond in radians (~4.85e-9 rad).
        let mas_rad = std::f64::consts::PI / 180.0 / 3_600.0 / 1.0e3;
        assert!((skyfield.lat_rad - canonical.lat_rad).abs() < mas_rad);
        assert!((skyfield.lon_rad - canonical.lon_rad).abs() < mas_rad);
        assert!((skyfield.height_m - canonical.height_m).abs() < 1.0e-6);
    }
}
