//! Dilution of precision (DOP) from a satellite geometry.
//!
//! Dilution of precision summarises how the receiver-to-satellite geometry maps
//! measurement noise into solution uncertainty. From a design (geometry) matrix
//! `H` whose rows are the unit line-of-sight vectors plus a clock column, and a
//! diagonal weight matrix `W`, the cofactor matrix is
//!
//! ```text
//! Q = (H^T W H)^-1
//! ```
//!
//! a 4x4 symmetric matrix ordered `[x, y, z, clock]` (the position block in
//! ECEF metres, the clock state in the same length unit as the ranges). The DOP
//! scalars are square roots of sums of diagonal cofactor entries. The
//! horizontal/vertical split is taken after rotating the 3x3 position block into
//! a local east-north-up (ENU) frame at the receiver's geodetic
//! latitude/longitude.
//!
//! # ENU convention
//!
//! HDOP, VDOP, and PDOP are convention-dependent: they split the position
//! cofactor along a local "up" axis, and two definitions of "up" appear in the
//! literature. The default everywhere ([`dop`], [`geometry_cofactor`], and the
//! covariance/ellipse helpers) is the **geodetic-ellipsoid-normal** ENU built
//! from the receiver's geodetic latitude/longitude (the GNSS standard, matching
//! RTKLIB's `xyz2enu`). The alternative is a **geocentric-radial** ENU whose up
//! is the spherical radial direction `position / |position|`. The two "up"
//! axes differ by up to ~0.19 degrees (the deflection of the ellipsoid normal
//! from the radial), which moves the horizontal/vertical split by on the order
//! of `1e-3` relative. [`EnuConvention`] and the `*_with_convention` entry
//! points let a caller select the geocentric-radial variant; the default
//! helpers keep the geodetic-normal convention. See
//! [`crate::frame::geocentric_up`] for the geocentric-vs-geodetic distinction.
//!
//! # Reproducibility
//!
//! The normal matrix `H^T W H` is accumulated satellite by satellite, each
//! entry adding `w * (h_i * h_j)`, and inverted as NumPy's `linalg.inv` does
//! with Reference LAPACK 3.12.1: `DGESV`, with the recursive `DGETRF2`
//! partially pivoted LU and the `DGETRS` triangular solves against the
//! identity. The single-clock DOP is the multi-system DOP with one clock
//! column, bit for bit. GDOP takes the diagonal sum in order. The ENU rotation
//! uses `sin`/`cos`, the product `(R Q) R^T` sums left to right, and the final
//! scalars use `sqrt`; there is no fused multiply-add. The inverse is formed at
//! unit weight scale first, and its DOP is formed from the trace,
//! `qE + qN + qU`, `qE + qN`, `qU` and every clock variance. Where the inverse,
//! one of those variances or a DOP scalar is past the binary64 range, weights
//! are divided by the power of four `4^k` with the largest weight in
//! `[4^k, 4^(k+1))`, and the result is rescaled. That division and the
//! rescaling are exact wherever no weight becomes subnormal, so the rescaled
//! inverse is the caller's inverse times `4^k`, formed without the overflow.
//! Where a finite inverse has one of those variances negative, NumPy has no
//! DOP for the caller's weights, and no second inverse is formed: the DOP
//! scalars come from a column-scaled QR solve of the weighted design, as they
//! do where the rescaled inverse fails too. That solve divides each weight's
//! square root by the root of the same power of four, or, where the smallest
//! root would then be subnormal, by a smaller power of two that keeps every
//! root normal. Where the largest magnitudes of the weighted rows span more
//! than 2, the Householder reduction pivots completely: each step exchanges
//! rows and columns to take the largest remaining magnitude as its pivot, so
//! a row much lighter than the others keeps its precision wherever it stands
//! among them. Otherwise it reduces the rows and columns in the caller's
//! order, as `DGEQR2` does. The inverse of the triangular factor is formed in
//! arithmetic with binary64 rounding and an unbounded exponent, and its rows
//! are divided by the column scales and by the power of two that divides the
//! roots before they are rounded to binary64. The DOP scalars are the norms
//! of the rows of that inverse factor `B`, and of its position rows rotated
//! into ENU. The DOP and cofactor helpers take all their outputs from the
//! same one of these evaluations. On the QR solve the cofactor is `B B^T`,
//! and the ENU position block is the product of the rotated position rows of
//! `B` with their transpose, so its diagonal holds the sums of squares whose
//! roots give HDOP and VDOP. A full-rank geometry with an ill-conditioned
//! normal matrix keeps the `DGESV` inverse that NumPy returns wherever its
//! DOP is defined, and rounding can move that inverse far from the exact
//! cofactor.
//!
//! # Failure mode
//!
//! A geometry whose design rows with a positive weight are rank-deficient has
//! no DOP and is reported as [`DopError::Singular`] rather than returning a
//! NaN-flagged or clamped result, even where rounding leaves nonzero pivots in
//! the normal matrix. The rank test is exact: every binary64 entry is an
//! integer multiple of `2^-1074`. A full-rank geometry is reported as
//! [`DopError::Singular`] only where none of the evaluations above gives finite
//! DOP scalars, or, for the cofactor helpers, where the cofactor from the
//! evaluation the DOP takes has an entry past the binary64 range. The QR solve
//! gives no finite DOP scalars where a DOP, or an entry of `B`, is past the
//! binary64 range, or where rounding in the Householder reduction leaves a
//! zero on the diagonal of the triangular factor, as it can for nearly
//! dependent rows. The pivoting keeps a light row from being absorbed into
//! heavier rows: lines of sight `(0.6, 0.8, 0)`, `(1, 0, 0)`, `(0, 1, 0)` and
//! `(0, 0, 1)` with weights `[2^-106, 1, 1, 1]` give the exact GDOP rounded
//! to binary64, in every order of the rows. Where the heavier rows are
//! linearly dependent among themselves, as four heavy rows of rank 3 are,
//! rounding in their reduction leaves residues of about `2^-53` times their
//! size where exact arithmetic leaves zeros. Once the lighter rows are below
//! those residues, the residues and not the lighter rows determine the DOP,
//! which is then far from the exact value.

use num_bigint::BigInt;

mod angular;

use crate::astro::math::dyadic::binary64_integer;
use crate::astro::math::linear::invert_symmetric_pd;
use crate::astro::math::mat3::{inline_rxr, inline_tr};
use crate::astro::math::netlib::{inverse, pairwise_sum, qr_inverse_factor};
use crate::astro::math::wide::{Real, Wide};

use crate::frame::Wgs84Geodetic;
use crate::id::GnssSystem;
use crate::integrity::{self, IntegrityError};
use crate::validate;

pub use crate::integrity::ErrorEllipse2;

const DEG_TO_RAD: f64 = std::f64::consts::PI / 180.0;
const LOS_UNIT_TOLERANCE: f64 = 1.0e-3;
/// Minimum ECEF radius (metres) for which the geocentric-radial "up" direction
/// is well defined. A receiver at or within this distance of the geocenter has
/// no meaningful radial axis, so [`EnuConvention::GeocentricRadial`] rejects it.
const GEOCENTRIC_MIN_RADIUS_M: f64 = 1.0;

/// A line-of-sight unit vector from the receiver toward a satellite, in ECEF.
///
/// The corresponding design-matrix row is `[-e_x, -e_y, -e_z, 1]`: the partial
/// derivative of the predicted range with respect to the receiver position is
/// `-e`, and the clock column is one (range increases one-for-one with the
/// receiver clock bias expressed as a length).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LineOfSight {
    /// ECEF X component of the unit line-of-sight vector.
    pub e_x: f64,
    /// ECEF Y component of the unit line-of-sight vector.
    pub e_y: f64,
    /// ECEF Z component of the unit line-of-sight vector.
    pub e_z: f64,
}

impl LineOfSight {
    /// Construct a line-of-sight unit vector from ECEF components.
    pub const fn new(e_x: f64, e_y: f64, e_z: f64) -> Self {
        Self { e_x, e_y, e_z }
    }
}

/// Construct an ECEF line-of-sight unit vector from topocentric azimuth and
/// elevation in degrees.
///
/// Azimuth is clockwise from geodetic north, elevation is positive above the
/// local horizon, and the receiver latitude/longitude define the local ENU
/// frame. The returned vector points from receiver to satellite in ECEF.
pub fn line_of_sight_from_az_el_deg(
    azimuth_deg: f64,
    elevation_deg: f64,
    receiver: Wgs84Geodetic,
) -> Result<LineOfSight, DopError> {
    validate_az_el_receiver(azimuth_deg, elevation_deg, receiver)?;
    let az = azimuth_deg * DEG_TO_RAD;
    let el = elevation_deg * DEG_TO_RAD;
    let cos_el = libm::cos(el);
    let east = cos_el * libm::sin(az);
    let north = cos_el * libm::cos(az);
    let up = libm::sin(el);

    let r = ecef_to_enu_rotation(receiver.lat_rad, receiver.lon_rad);
    let e_x = r[0][0] * east + r[1][0] * north + r[2][0] * up;
    let e_y = r[0][1] * east + r[1][1] * north + r[2][1] * up;
    let e_z = r[0][2] * east + r[1][2] * north + r[2][2] * up;
    let los = LineOfSight::new(e_x, e_y, e_z);
    validate_los(core::slice::from_ref(&los))?;
    Ok(los)
}

/// The dilution-of-precision scalars for a geometry.
///
/// For GNSS range rows each scalar is dimensionless: the standard deviation of
/// the solution component is the corresponding DOP times the range measurement
/// standard deviation. General design rows keep the same field meanings, but
/// the units follow the row scaling. A timing row with position columns in
/// seconds per metre yields position DOP in metres per second of timing noise.
/// The position split is in the local ENU frame at the receiver for GNSS rows,
/// or in the caller-supplied rotated frame for general rows.
///
/// Produced by [`dop`] for a single receiver-clock state and by the positioning
/// pipeline's multi-clock geometry path for a multi-system state; the field
/// meanings below cover both.
///
/// `==` compares every field, including the tags in
/// [`system_tdops`](Self::system_tdops). Two values with bit-identical GDOP,
/// PDOP, HDOP, VDOP and TDOP compare unequal when one tags its clock and the
/// other does not. For example, a single-system SPP solution's `dop` and
/// `rtklib_single_clock_dop` differ in this way.
#[derive(Debug, Clone, PartialEq)]
pub struct Dop {
    /// Geometric DOP: the square root of the trace of the cofactor matrix over
    /// every state - the three position coordinates and every clock (one for a
    /// single-system solve, one per constellation for a multi-system solve).
    pub gdop: f64,
    /// Position DOP: `sqrt(qE + qN + qU)` over the ENU position block.
    pub pdop: f64,
    /// Horizontal DOP: `sqrt(qE + qN)`.
    pub hdop: f64,
    /// Vertical DOP: `sqrt(qU)`.
    pub vdop: f64,
    /// Time (clock) DOP: the square root of the reference clock's cofactor
    /// variance (`Q[3][3]`). With several clocks this is the first (reference)
    /// system's clock; the others enter `gdop` through the trace.
    pub tdop: f64,
    /// Per-system time DOP: one entry per receiver-clock column, `(system,
    /// sqrt(Q[3+i][3+i]))` for the constellation that owns clock column `i`.
    /// Entry `0` is the reference clock and its value always equals
    /// [`tdop`](Self::tdop).
    ///
    /// The multi-GNSS geometry path (`dop_multi`) is given the system that owns
    /// each clock column and tags every entry, so this is exactly the tagged
    /// `Vec<(GnssSystem, f64)>` shape the positioning layer's `system_tdops`
    /// uses: a consumer can pair a `Dop` with an SPP solution without
    /// re-tagging. The system-agnostic single-clock [`dop`] has no
    /// constellation context, so it leaves this empty - read
    /// [`tdop`](Self::tdop) for its lone clock.
    ///
    /// A single-system SPP solve tags that lone clock with its system in
    /// `ReceiverSolution::dop` and `ReceiverSolution::system_tdops`, one entry
    /// whose value is `tdop`. `ReceiverSolution::rtklib_single_clock_dop` keeps
    /// the empty vector of [`dop`].
    pub system_tdops: Vec<(GnssSystem, f64)>,
}

/// Cofactor matrices from a single-clock GNSS design matrix.
///
/// `state` is `(H^T W H)^-1` for rows `[-e_x, -e_y, -e_z, 1]`, ordered
/// `[x, y, z, clock]`. The two position blocks are the top-left 3x3 block in ECEF
/// coordinates and the same block rotated into the local ENU frame at the
/// receiver.
#[derive(Debug, Clone, PartialEq)]
pub struct GeometryCofactor {
    /// Full 4x4 state cofactor matrix, ordered `[x, y, z, clock]`.
    pub state: [[f64; 4]; 4],
    /// Position cofactor block in ECEF coordinates.
    pub position_ecef: [[f64; 3]; 3],
    /// Position cofactor block in local ENU coordinates.
    pub position_enu: [[f64; 3]; 3],
}

/// Cofactor matrices from a caller-supplied design matrix.
///
/// `state` is `(H^T W H)^-1` for the supplied rows. `position` is the leading
/// position block embedded in a 3x3 matrix, and `position_rotated` is
/// `R position R^T` using the rotation matrix passed by the caller.
#[derive(Debug, Clone, PartialEq)]
pub struct DesignGeometryCofactor {
    /// Full state cofactor matrix in the caller's state-column order.
    pub state: Vec<Vec<f64>>,
    /// Leading position block embedded in three axes.
    pub position: [[f64; 3]; 3],
    /// Rotated position block, from the same evaluation as the HDOP and VDOP
    /// of [`dop_from_design_rows`].
    pub position_rotated: [[f64; 3]; 3],
}

/// Position covariance from a GNSS design matrix.
///
/// The matrices are in square metres when the supplied variance scale is in
/// square metres. Use a variance scale of `1.0` to get the raw cofactor block.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PositionCovariance {
    /// Position covariance in ECEF coordinates, square metres.
    pub ecef_m2: [[f64; 3]; 3],
    /// Position covariance in local ENU coordinates, square metres.
    pub enu_m2: [[f64; 3]; 3],
}

/// Horizontal confidence ellipse from an ENU position covariance.
///
/// `azimuth_rad` is the semi-major-axis direction measured counter-clockwise from
/// local east toward local north. `confidence` is the probability used for the
/// two-degree-of-freedom chi-square scale.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HorizontalErrorEllipse {
    /// Requested confidence probability in `(0, 1)`.
    pub confidence: f64,
    /// Two-dimensional chi-square scale applied to the covariance eigenvalues.
    pub chi_square_scale: f64,
    /// Semi-major axis length, metres.
    pub semi_major_m: f64,
    /// Semi-minor axis length, metres.
    pub semi_minor_m: f64,
    /// Semi-major-axis azimuth in radians, from east toward north.
    pub azimuth_rad: f64,
}

/// Why a geometry has no finite DOP.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DopError {
    /// A boundary input was malformed before DOP could be evaluated.
    InvalidInput {
        /// Name of the malformed field.
        field: &'static str,
        /// Stable validation reason.
        reason: &'static str,
    },
    /// Fewer line-of-sight directions than estimated parameters were supplied
    /// (four for a single clock, `3 + n_clocks` for several), so the normal
    /// matrix cannot be full rank.
    TooFewSatellites,
    /// The design rows with a positive weight are rank-deficient, no finite
    /// DOP can be formed, or a requested cofactor has an entry past the
    /// binary64 range.
    Singular,
}

impl core::fmt::Display for DopError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            DopError::InvalidInput { field, reason } => {
                write!(f, "invalid DOP input {field}: {reason}")
            }
            DopError::TooFewSatellites => {
                write!(
                    f,
                    "fewer satellites than parameters: geometry is rank-deficient"
                )
            }
            DopError::Singular => {
                write!(f, "singular or ill-conditioned geometry: no finite DOP")
            }
        }
    }
}

impl std::error::Error for DopError {}

/// Which local east-north-up frame the position cofactor is rotated into before
/// the horizontal/vertical DOP split.
///
/// The two conventions differ only in the definition of local "up" and so in
/// the HDOP/VDOP partition; GDOP, PDOP, and TDOP are unaffected by the choice
/// (PDOP is the trace of the position block, which is rotation-invariant). See
/// the module-level "ENU convention" section for the ~0.19 degree difference
/// between the axes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum EnuConvention {
    /// Geodetic-ellipsoid-normal ENU built from the receiver's geodetic
    /// latitude/longitude. The GNSS-standard default (RTKLIB `xyz2enu`).
    #[default]
    GeodeticNormal,
    /// Geocentric-radial ENU whose up is the spherical radial direction
    /// `position / |position|` (see [`crate::frame::geocentric_neu_basis`]).
    GeocentricRadial,
}

/// ECEF -> ENU rotation rows `[east; north; up]` for the requested convention.
///
/// `GeodeticNormal` returns exactly [`ecef_to_enu_rotation`] (so the default
/// DOP path is byte-for-byte unchanged); `GeocentricRadial` builds the rows from
/// [`crate::frame::geocentric_neu_basis`] at the receiver's ECEF position.
fn enu_rotation(
    receiver: Wgs84Geodetic,
    convention: EnuConvention,
) -> Result<[[f64; 3]; 3], DopError> {
    match convention {
        EnuConvention::GeodeticNormal => {
            Ok(ecef_to_enu_rotation(receiver.lat_rad, receiver.lon_rad))
        }
        EnuConvention::GeocentricRadial => {
            let ecef = crate::frame::geodetic_to_itrf(receiver)
                .map_err(|_| invalid_input("receiver", "geocentric basis unavailable"))?;
            let p = ecef.as_array();
            // Geocentric "up" is position / |position|, which is undefined at the
            // geocenter. `geocentric_neu_basis` would silently fall back to +Z
            // there and return an arbitrary frame; reject a zero/near-zero radius
            // instead of accepting that fabricated orientation.
            // `p` comes from a validated-finite ItrfPositionM, so `radius` is
            // finite and non-negative; a plain threshold comparison suffices.
            let radius = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
            if radius <= GEOCENTRIC_MIN_RADIUS_M {
                return Err(invalid_input(
                    "receiver",
                    "geocentric up undefined at zero radius",
                ));
            }
            let (north, east, up) = crate::frame::geocentric_neu_basis(p);
            Ok([east, north, up])
        }
    }
}

/// ECEF -> ENU rotation matrix at geodetic latitude/longitude (radians).
///
/// Rows are `[east; north; up]` and match RTKLIB's geodetic-normal ENU
/// convention used by the DOP and covariance helpers.
pub fn ecef_to_enu_rotation(lat_rad: f64, lon_rad: f64) -> [[f64; 3]; 3] {
    let sphi = libm::sin(lat_rad);
    let cphi = libm::cos(lat_rad);
    let slam = libm::sin(lon_rad);
    let clam = libm::cos(lon_rad);
    [
        [-slam, clam, 0.0],
        [-sphi * clam, -sphi * slam, cphi],
        [cphi * clam, cphi * slam, sphi],
    ]
}

/// Compute the DOP scalars from line-of-sight directions, diagonal weights, and
/// the receiver geodetic position.
///
/// `los` and `weights` must have the same length, which must be at least four;
/// `weights` are the non-negative diagonal of `W`. Returns
/// [`DopError::TooFewSatellites`] for fewer than four directions and
/// [`DopError::Singular`] for a rank-deficient geometry or where no
/// evaluation gives finite DOPs (see the module docs for the exact predicate).
pub fn dop(los: &[LineOfSight], weights: &[f64], receiver: Wgs84Geodetic) -> Result<Dop, DopError> {
    dop_with_convention(los, weights, receiver, EnuConvention::GeodeticNormal)
}

/// Single-clock, unit-weight DOP from RTKLIB's azimuth/elevation normal matrix.
///
/// Each pair is `[azimuth, elevation]` in radians, in observation order. The
/// calculation considers up to 204 pairs, the satellite capacity of the
/// supported RTKLIB configuration. The elevation mask is inclusive and the
/// horizon is excluded. Fewer than four
/// eligible observations or a zero LU pivot produce zero DOPs.
///
/// This calculation uses local ENU design rows directly. It also reports TDOP
/// from the clock variance of the same inverse.
///
/// A NaN elevation mask and a DOP beyond the binary64 range also produce zero
/// DOPs. RTKLIB clamps a negative variance to a zero DOP. Use
/// [`try_dop_rtklib`] to report each undefined DOP as an error.
pub fn dop_rtklib(azimuth_elevation_rad: &[[f64; 2]], elevation_mask_rad: f64) -> Dop {
    if elevation_mask_rad.is_nan() {
        return zero_dop();
    }
    let rows: Vec<[f64; 4]> = azimuth_elevation_rad
        .iter()
        .take(RTKLIB_MAX_SATELLITES)
        .filter_map(|&pair| rtklib_design_row(pair, elevation_mask_rad))
        .collect();
    rtklib_dop_from_rows(&rows).map_or_else(|_| zero_dop(), |(dop, _)| dop)
}

/// [`dop_rtklib`] that reports undefined DOPs as errors.
///
/// Values match [`dop_rtklib`] wherever it provides positive finite variances
/// for a full-rank geometry. Of the first 204
/// input pairs, those with positive elevation at or above the mask are eligible.
/// A NaN mask, a NaN elevation among those first 204 pairs, or a non-finite
/// design row from an eligible pair returns [`DopError::InvalidInput`]. Fewer
/// than four eligible pairs return [`DopError::TooFewSatellites`]. The rank
/// test uses the supplied angles, interpreting binary64 `TAU` as a full turn.
/// Coplanar directions return [`DopError::Singular`]. If the RTKLIB variances
/// fail, the DOPs are evaluated from the angular design with extra precision.
/// DOPs outside the finite range return [`DopError::Singular`].
///
/// This geometry has a column small enough to exercise scaled recovery.
/// The five output bit patterns are a regression lock for that recovery.
///
/// ```
/// use sidereon_core::dop::try_dop_rtklib;
/// use std::f64::consts::{FRAC_PI_2, PI};
///
/// # fn main() -> Result<(), sidereon_core::dop::DopError> {
/// let elevation = 2_f64.powi(-600);
/// let pairs = [
///     [0.0, elevation],
///     [FRAC_PI_2, 2.0 * elevation],
///     [PI, elevation],
///     [3.0 * FRAC_PI_2, 2.0 * elevation],
/// ];
/// let dop = try_dop_rtklib(&pairs, 0.0)?;
/// assert_eq!(
///     [dop.gdop, dop.pdop, dop.hdop, dop.vdop, dop.tdop].map(f64::to_bits),
///     [
///         0x6570_0000_0000_0003,
///         0x6570_0000_0000_0003,
///         0x3ff0_0000_0000_0000,
///         0x6570_0000_0000_0003,
///         0x3ff9_4c58_3ada_5b58,
///     ],
/// );
/// # Ok(())
/// # }
/// ```
pub fn try_dop_rtklib(
    azimuth_elevation_rad: &[[f64; 2]],
    elevation_mask_rad: f64,
) -> Result<Dop, DopError> {
    try_dop_rtklib_iter(
        azimuth_elevation_rad
            .iter()
            .copied()
            .take(RTKLIB_MAX_SATELLITES),
        elevation_mask_rad,
    )
}

pub(crate) fn try_dop_rtklib_iter(
    azimuth_elevation_rad: impl IntoIterator<Item = [f64; 2]>,
    elevation_mask_rad: f64,
) -> Result<Dop, DopError> {
    if elevation_mask_rad.is_nan() {
        return Err(invalid_input("elevation_mask_rad", "not a number"));
    }
    let mut rows = Vec::new();
    let mut angles = Vec::new();
    for pair in azimuth_elevation_rad {
        if pair[1].is_nan() {
            return Err(invalid_input("azimuth_elevation_rad", "not a number"));
        }
        if let Some(row) = rtklib_design_row(pair, elevation_mask_rad) {
            if !row.iter().all(|value| value.is_finite()) {
                return Err(invalid_input("azimuth_elevation_rad", "not finite"));
            }
            rows.push(row);
            angles.push(pair);
        }
    }
    if rows.len() < 4 {
        return Err(DopError::TooFewSatellites);
    }
    if !angular::full_rank(&angles, &rows) {
        return Err(DopError::Singular);
    }
    if let Ok((dop, variances)) = rtklib_dop_from_rows(&rows) {
        if variances.iter().all(|&variance| variance > 0.0)
            && [dop.gdop, dop.pdop, dop.hdop, dop.vdop, dop.tdop]
                .into_iter()
                .all(|value| value.is_finite() && value > 0.0)
        {
            return Ok(dop);
        }
    }
    angular::recover(&angles).ok_or(DopError::Singular)
}

/// Satellite capacity of the supported RTKLIB configuration.
const RTKLIB_MAX_SATELLITES: usize = 204;

fn zero_dop() -> Dop {
    Dop {
        gdop: 0.0,
        pdop: 0.0,
        hdop: 0.0,
        vdop: 0.0,
        tdop: 0.0,
        system_tdops: Vec::new(),
    }
}

/// RTKLIB `dops` design row, or `None` below the mask or at the horizon.
fn rtklib_design_row([azimuth, elevation]: [f64; 2], elevation_mask_rad: f64) -> Option<[f64; 4]> {
    if elevation < elevation_mask_rad || elevation <= 0.0 {
        return None;
    }
    let cos_el = libm::cos(elevation);
    Some([
        cos_el * libm::sin(azimuth),
        cos_el * libm::cos(azimuth),
        libm::sin(elevation),
        1.0,
    ])
}

/// RTKLIB DOP from design rows with the inverse diagonal, scaled by powers of
/// two in the recovery path. Errors mark RTKLIB's zero DOPs.
fn rtklib_dop_from_rows(rows: &[[f64; 4]]) -> Result<(Dop, [f64; 4]), DopError> {
    if rows.len() < 4 {
        return Err(DopError::TooFewSatellites);
    }
    use crate::astro::math::linear::{rtklib_inverse, RtklibInverseError};

    let inverse_diagonal = |exponents: [i32; 4]| {
        let mut normal = [[0.0; 4]; 4];
        for row in rows {
            let row: [f64; 4] = core::array::from_fn(|i| libm::scalbn(row[i], exponents[i]));
            for (i, &left) in row.iter().enumerate() {
                for (j, &right) in row.iter().enumerate() {
                    normal[i][j] += left * right;
                }
            }
        }
        let q = rtklib_inverse(normal)?;
        Ok(core::array::from_fn(|i| q[i][i]))
    };
    let sqrt = |value: f64| if value >= 0.0 { value.sqrt() } else { 0.0 };
    let unscaled = inverse_diagonal([0; 4]);
    if let Ok(diagonal @ [east, north, up, clock]) = unscaled {
        let total = east + north + up + clock;
        if total.is_finite() {
            let dop = Dop {
                gdop: sqrt(total),
                pdop: sqrt(east + north + up),
                hdop: sqrt(east + north),
                vdop: sqrt(up),
                tdop: sqrt(clock),
                system_tdops: Vec::new(),
            };
            return Ok((dop, diagonal));
        }
    }
    let exponents = core::array::from_fn(|col| {
        let largest = rows.iter().map(|row| row[col].abs()).fold(0.0, f64::max);
        -libm::frexp(largest).1
    });
    // A zero pivot is singular unless a nonzero design column was small
    // enough for its squared entries to lose precision or round to zero.
    if matches!(unscaled, Err(RtklibInverseError::Singular))
        && exponents.iter().all(|&exponent| exponent < 511)
    {
        return Err(DopError::Singular);
    }
    let diagonal = inverse_diagonal(exponents)
        .ok()
        .filter(|diagonal| diagonal.iter().all(|v| v.is_finite()))
        .ok_or(DopError::Singular)?;
    let [east, north, up, clock] =
        core::array::from_fn(|i| libm::scalbn(sqrt(diagonal[i]), exponents[i]));
    let horizontal = libm::hypot(east, north);
    let position = libm::hypot(horizontal, up);
    let gdop = libm::hypot(position, clock);
    if !gdop.is_finite() {
        return Err(DopError::Singular);
    }
    let dop = Dop {
        gdop,
        pdop: position,
        hdop: horizontal,
        vdop: up,
        tdop: clock,
        system_tdops: Vec::new(),
    };
    Ok((dop, diagonal))
}

/// [`dop`] with an explicit [`EnuConvention`] for the horizontal/vertical split.
///
/// [`EnuConvention::GeodeticNormal`] is the default [`dop`] path;
/// [`EnuConvention::GeocentricRadial`] rotates the position block into
/// the geocentric-radial ENU instead, changing only HDOP/VDOP (by ~`1e-3`
/// relative; see the module "ENU convention" section). GDOP/PDOP/TDOP are
/// identical between conventions.
pub fn dop_with_convention(
    los: &[LineOfSight],
    weights: &[f64],
    receiver: Wgs84Geodetic,
    convention: EnuConvention,
) -> Result<Dop, DopError> {
    validate_dop_inputs(los, weights, receiver)?;
    if los.len() < 4 {
        return Err(DopError::TooFewSatellites);
    }

    let r = enu_rotation(receiver, convention)?;
    let ClockDop {
        scalars: [gdop, pdop, hdop, vdop, tdop],
        ..
    } = clock_solution(los, &vec![0; los.len()], 1, weights, &r)
        .ok_or(DopError::Singular)?
        .dop;
    Ok(Dop {
        gdop,
        pdop,
        hdop,
        vdop,
        tdop,
        // A single shared clock has exactly one clock column, but this entry
        // point carries no constellation identity, so the per-system vector is
        // empty (read `tdop` for the lone clock). The multi-system `dop_multi`
        // path, which does know each column's system, returns it tagged.
        system_tdops: Vec::new(),
    })
}

/// Compute the single-clock geometry cofactor matrix from line-of-sight rows.
///
/// This exposes the cofactor matrix that [`dop`] takes its DOPs from:
/// `Q = (H^T W H)^-1`, with `H` rows `[-e_x, -e_y, -e_z, 1]`, from the same
/// evaluation as [`dop`] (see the module docs). Where [`dop`] uses the `DGESV`
/// inverse, as NumPy's `linalg.inv` forms it, `Q` is that inverse and
/// `position_enu` is its rotated position block, both divided by the power of
/// four the weights were divided by, if any. Where [`dop`] uses the
/// column-scaled QR solve, `Q` is `B B^T` for its inverse triangular factor
/// `B`, and `position_enu` is `(R B_pos) (R B_pos)^T` for the position rows
/// `B_pos` of `B`. A cofactor with an entry past the binary64 range is
/// [`DopError::Singular`], even where every DOP is finite.
pub fn geometry_cofactor(
    los: &[LineOfSight],
    weights: &[f64],
    receiver: Wgs84Geodetic,
) -> Result<GeometryCofactor, DopError> {
    geometry_cofactor_with_convention(los, weights, receiver, EnuConvention::GeodeticNormal)
}

/// [`geometry_cofactor`] with an explicit [`EnuConvention`] for the `position_enu`
/// block.
///
/// `position_ecef` and `state` are convention-independent; only `position_enu`
/// changes. [`EnuConvention::GeodeticNormal`] is the default
/// [`geometry_cofactor`] path.
pub fn geometry_cofactor_with_convention(
    los: &[LineOfSight],
    weights: &[f64],
    receiver: Wgs84Geodetic,
    convention: EnuConvention,
) -> Result<GeometryCofactor, DopError> {
    validate_dop_inputs(los, weights, receiver)?;
    if los.len() < 4 {
        return Err(DopError::TooFewSatellites);
    }

    let r = enu_rotation(receiver, convention)?;
    let solution =
        clock_solution(los, &vec![0; los.len()], 1, weights, &r).ok_or(DopError::Singular)?;
    let q: [[f64; 4]; 4] = std::array::from_fn(|i| std::array::from_fn(|j| solution.state[i][j]));
    validate_cofactor_finite(&solution.state)?;
    let enu = solution.rotated;
    validate_matrix3(&enu, "position_enu")?;
    Ok(GeometryCofactor {
        state: q,
        position_ecef: position_block(&q),
        position_enu: enu,
    })
}

/// Compute DOP scalars from a caller-supplied design matrix.
///
/// Each row must have `position_dimension + 1` columns. The leading
/// `position_dimension` columns are position partial derivatives. The final
/// column is the time or clock state used for TDOP. `position_rotation` is a
/// 3x3 row rotation applied before HDOP and VDOP are formed. Pass the identity
/// matrix for a local Cartesian frame, or an ECEF-to-ENU rotation for Earth
/// fixed rows.
///
/// With three position columns the scalars are formed as [`dop`] forms them,
/// including the column-scaled QR solve where the `DGESV` inverse has no
/// finite non-negative variances, so the rows `[-e_x, -e_y, -e_z, 1]` with an
/// ECEF-to-ENU rotation give [`dop`]'s values bit for bit.
pub fn dop_from_design_rows(
    rows: &[Vec<f64>],
    weights: &[f64],
    position_dimension: usize,
    position_rotation: [[f64; 3]; 3],
) -> Result<Dop, DopError> {
    if position_dimension == 3 {
        validate_design_rows(rows, weights, position_dimension, &position_rotation)?;
        if rows.len() < 4 {
            return Err(DopError::TooFewSatellites);
        }
        let ClockDop {
            scalars: [gdop, pdop, hdop, vdop, tdop],
            ..
        } = design_solution(rows, weights, &position_rotation, &|| {
            design_rows_have_full_rank(rows, weights)
        })
        .ok_or(DopError::Singular)?
        .dop;
        return Ok(Dop {
            gdop,
            pdop,
            hdop,
            vdop,
            tdop,
            system_tdops: Vec::new(),
        });
    }

    let cofactor =
        geometry_cofactor_from_design_rows(rows, weights, position_dimension, position_rotation)?;
    let time_col = position_dimension;
    let q = &cofactor.state;
    let rotated = cofactor.position_rotated;
    let qe = rotated[0][0];
    let qn = rotated[1][1];
    let qu = rotated[2][2];
    let qt = q[time_col][time_col];
    let trace: f64 = (0..q.len()).map(|i| q[i][i]).sum();

    let gdop_arg = trace;
    let pdop_arg = qe + qn + qu;
    let hdop_arg = qe + qn;
    let vdop_arg = qu;
    let tdop_arg = qt;
    for arg in [gdop_arg, pdop_arg, hdop_arg, vdop_arg, tdop_arg] {
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
        let negative_or_nan = !(arg >= 0.0);
        if negative_or_nan || !arg.is_finite() {
            return Err(DopError::Singular);
        }
    }

    Ok(Dop {
        gdop: gdop_arg.sqrt(),
        pdop: pdop_arg.sqrt(),
        hdop: hdop_arg.sqrt(),
        vdop: vdop_arg.sqrt(),
        tdop: tdop_arg.sqrt(),
        system_tdops: Vec::new(),
    })
}

/// Compute a cofactor matrix from caller-supplied design rows.
///
/// This is the general counterpart to [`geometry_cofactor`]. With three
/// position columns it takes `Q` and `position_rotated` from the evaluation
/// [`dop_from_design_rows`] takes its scalars from, as [`geometry_cofactor`]
/// does for [`dop`]. Rank-deficient layouts return [`DopError::Singular`].
pub fn geometry_cofactor_from_design_rows(
    rows: &[Vec<f64>],
    weights: &[f64],
    position_dimension: usize,
    position_rotation: [[f64; 3]; 3],
) -> Result<DesignGeometryCofactor, DopError> {
    validate_design_rows(rows, weights, position_dimension, &position_rotation)?;
    let p = position_dimension + 1;
    if rows.len() < p {
        return Err(DopError::TooFewSatellites);
    }

    if p == 4 {
        let solution = design_solution(rows, weights, &position_rotation, &|| {
            design_rows_have_full_rank(rows, weights)
        })
        .ok_or(DopError::Singular)?;
        validate_cofactor_finite(&solution.state)?;
        let position = std::array::from_fn(|i| std::array::from_fn(|j| solution.state[i][j]));
        validate_matrix3(&solution.rotated, "position_rotated")?;
        return Ok(DesignGeometryCofactor {
            state: solution.state,
            position,
            position_rotated: solution.rotated,
        });
    }

    // A positive Cholesky pivot can survive cancellation even for
    // dependent bearings. Test the original rows before squaring them.
    if !design_rows_have_full_rank(rows, weights) {
        return Err(DopError::Singular);
    }
    let mut normal = vec![vec![0.0_f64; p]; p];
    for (row, &weight) in rows.iter().zip(weights) {
        for i in 0..p {
            for j in 0..p {
                normal[i][j] += row[i] * weight * row[j];
            }
        }
    }
    let q = invert_symmetric_pd(&normal).ok_or(DopError::Singular)?;
    validate_general_cofactor_variances(&q)?;

    let mut position = [[0.0_f64; 3]; 3];
    for i in 0..position_dimension {
        for j in 0..position_dimension {
            position[i][j] = q[i][j];
        }
    }
    let position_rotated = rotate3(&position, &position_rotation);
    validate_matrix3(&position_rotated, "position_rotated")?;

    Ok(DesignGeometryCofactor {
        state: q,
        position,
        position_rotated,
    })
}

/// Position covariance from a single-clock GNSS design matrix.
///
/// `range_variance_scale_m2` multiplies the raw cofactor. For unit weights with a
/// common pseudorange standard deviation, pass `sigma_m * sigma_m`. If `weights`
/// already carry inverse variances, pass `1.0`.
pub fn position_covariance_from_geometry_m2(
    los: &[LineOfSight],
    weights: &[f64],
    receiver: Wgs84Geodetic,
    range_variance_scale_m2: f64,
) -> Result<PositionCovariance, DopError> {
    validate_variance_scale(range_variance_scale_m2)?;
    let cofactor = geometry_cofactor(los, weights, receiver)?;
    Ok(PositionCovariance {
        ecef_m2: scale_matrix3(cofactor.position_ecef, range_variance_scale_m2),
        enu_m2: scale_matrix3(cofactor.position_enu, range_variance_scale_m2),
    })
}

/// Rotate an ECEF position covariance into local ENU square metres.
///
/// The rotation is `R * covariance_ecef_m2 * R^T` using the same geodetic ENU
/// rows as [`dop`] and [`geometry_cofactor`].
pub fn rotate_covariance_ecef_to_enu_m2(
    covariance_ecef_m2: [[f64; 3]; 3],
    receiver: Wgs84Geodetic,
) -> Result<[[f64; 3]; 3], DopError> {
    validate_matrix3(&covariance_ecef_m2, "covariance_ecef_m2")?;
    validate_receiver(receiver)?;
    let r = ecef_to_enu_rotation(receiver.lat_rad, receiver.lon_rad);
    let mut enu = rotate3(&covariance_ecef_m2, &r);
    if enu.iter().flatten().any(|v| !v.is_finite()) {
        // Each output sums nine terms with coefficients at most one in
        // magnitude. Leave four bits of headroom for the partial sums.
        let scaled = covariance_ecef_m2.map(|row| row.map(|v| v / 16.0));
        enu = rotate3(&scaled, &r).map(|row| row.map(|v| v * 16.0));
        validate_matrix3(&enu, "covariance_enu_m2")?;
    }
    Ok(enu)
}

/// Horizontal confidence ellipse from a local ENU covariance matrix.
///
/// The 2D horizontal covariance is the east/north block of `covariance_enu_m2`.
/// The scale is the two-degree-of-freedom chi-square quantile
/// `-2 ln(1 - confidence)`, evaluated by [`crate::quality::chi2_inv`].
pub fn horizontal_error_ellipse(
    covariance_enu_m2: [[f64; 3]; 3],
    confidence: f64,
) -> Result<HorizontalErrorEllipse, DopError> {
    validate_matrix3(&covariance_enu_m2, "covariance_enu_m2")?;
    let en_block = [
        [covariance_enu_m2[0][0], covariance_enu_m2[0][1]],
        [covariance_enu_m2[1][0], covariance_enu_m2[1][1]],
    ];
    let ellipse = error_ellipse_2x2(en_block, confidence).map_err(|err| match err {
        // Re-label only the covariance field so the GNSS wrapper reports its own
        // argument name; a confidence error keeps its field.
        DopError::InvalidInput {
            field: "covariance",
            reason,
        } => invalid_input("covariance_enu_m2", reason),
        other => other,
    })?;
    Ok(HorizontalErrorEllipse {
        confidence: ellipse.confidence,
        chi_square_scale: ellipse.chi_square_scale,
        semi_major_m: ellipse.semi_major,
        semi_minor_m: ellipse.semi_minor,
        azimuth_rad: ellipse.orientation_rad,
    })
}

/// Confidence ellipse from an arbitrary 2x2 covariance block.
///
/// The semi-axes are the square roots of the symmetrized block's eigenvalues
/// scaled by the two-degree-of-freedom chi-square quantile. Confidence is in
/// `[0, 1)`. [`horizontal_error_ellipse`] evaluates the local east/north block.
pub fn error_ellipse_2x2(
    covariance: [[f64; 2]; 2],
    confidence: f64,
) -> Result<ErrorEllipse2, DopError> {
    integrity::error_ellipse_2x2(covariance, confidence).map_err(map_integrity_error)
}

/// One-sigma ellipse from an arbitrary 2x2 covariance block.
///
/// This is the same symmetric eigensolve as [`error_ellipse_2x2`], with a unit
/// covariance scale instead of a confidence contour scale.
pub fn error_ellipse_2x2_unit(covariance: [[f64; 2]; 2]) -> Result<ErrorEllipse2, DopError> {
    integrity::error_ellipse_2x2_unit(covariance).map_err(map_integrity_error)
}

/// Horizontal confidence ellipse directly from line-of-sight rows and weights.
pub fn error_ellipse_from_geometry(
    los: &[LineOfSight],
    weights: &[f64],
    receiver: Wgs84Geodetic,
    range_variance_scale_m2: f64,
    confidence: f64,
) -> Result<HorizontalErrorEllipse, DopError> {
    let covariance =
        position_covariance_from_geometry_m2(los, weights, receiver, range_variance_scale_m2)?;
    validate_matrix3(&covariance.enu_m2, "covariance_enu_m2")?;
    let scale = covariance
        .enu_m2
        .iter()
        .flatten()
        .fold(0.0_f64, |acc, value| acc.max(value.abs()));
    let en_block = [
        [covariance.enu_m2[0][0], covariance.enu_m2[0][1]],
        [covariance.enu_m2[1][0], covariance.enu_m2[1][1]],
    ];
    let ellipse = integrity::error_ellipse_2x2_from_psd(en_block, confidence, scale)
        .map_err(map_integrity_error)
        .map_err(|err| match err {
            DopError::InvalidInput {
                field: "covariance",
                reason,
            } => invalid_input("covariance_enu_m2", reason),
            other => other,
        })?;
    Ok(HorizontalErrorEllipse {
        confidence: ellipse.confidence,
        chi_square_scale: ellipse.chi_square_scale,
        semi_major_m: ellipse.semi_major,
        semi_minor_m: ellipse.semi_minor,
        azimuth_rad: ellipse.orientation_rad,
    })
}

fn validate_dop_inputs(
    los: &[LineOfSight],
    weights: &[f64],
    receiver: Wgs84Geodetic,
) -> Result<(), DopError> {
    if los.len() != weights.len() {
        return Err(invalid_input("weights", "length must match los"));
    }
    validate_los(los)?;
    validate_weights(weights)?;
    validate_receiver(receiver)
}

fn validate_los(los: &[LineOfSight]) -> Result<(), DopError> {
    for line in los {
        if !(line.e_x.is_finite() && line.e_y.is_finite() && line.e_z.is_finite()) {
            return Err(invalid_input("los", "not finite"));
        }
        let norm = (line.e_x * line.e_x + line.e_y * line.e_y + line.e_z * line.e_z).sqrt();
        if !norm.is_finite() {
            return Err(invalid_input("los", "not finite"));
        }
        if (norm - 1.0).abs() > LOS_UNIT_TOLERANCE {
            return Err(invalid_input("los", "not unit length"));
        }
    }
    Ok(())
}

/// [`DopError::Singular`] for a cofactor with an entry past the binary64 range.
fn validate_cofactor_finite(q: &[Vec<f64>]) -> Result<(), DopError> {
    if q.iter().flatten().all(|value| value.is_finite()) {
        Ok(())
    } else {
        Err(DopError::Singular)
    }
}

fn validate_variance_scale(value: f64) -> Result<(), DopError> {
    if !value.is_finite() {
        return Err(invalid_input("range_variance_scale_m2", "not finite"));
    }
    if value < 0.0 {
        return Err(invalid_input("range_variance_scale_m2", "negative"));
    }
    Ok(())
}

fn validate_matrix3(matrix: &[[f64; 3]; 3], field: &'static str) -> Result<(), DopError> {
    for row in matrix {
        validate::finite_slice(row, field).map_err(map_validation_error)?;
    }
    Ok(())
}

fn validate_design_rows(
    rows: &[Vec<f64>],
    weights: &[f64],
    position_dimension: usize,
    position_rotation: &[[f64; 3]; 3],
) -> Result<(), DopError> {
    if !(2..=3).contains(&position_dimension) {
        return Err(invalid_input("position_dimension", "must be 2 or 3"));
    }
    if rows.len() != weights.len() {
        return Err(invalid_input("weights", "length must match rows"));
    }
    let p = position_dimension + 1;
    for row in rows {
        if row.len() != p {
            return Err(invalid_input("rows", "length must match state dimension"));
        }
        validate::finite_slice(row, "rows").map_err(map_validation_error)?;
    }
    validate_weights(weights)?;
    validate_matrix3(position_rotation, "position_rotation")
}

fn validate_general_cofactor_variances(q: &[Vec<f64>]) -> Result<(), DopError> {
    for row in q {
        validate::finite_slice(row, "cofactor").map_err(map_validation_error)?;
    }
    for (idx, row) in q.iter().enumerate() {
        let variance = row[idx];
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
        let negative_or_nan = !(variance >= 0.0);
        if negative_or_nan || !variance.is_finite() {
            return Err(DopError::Singular);
        }
    }
    Ok(())
}

fn position_block(q: &[[f64; 4]; 4]) -> [[f64; 3]; 3] {
    [
        [q[0][0], q[0][1], q[0][2]],
        [q[1][0], q[1][1], q[1][2]],
        [q[2][0], q[2][1], q[2][2]],
    ]
}

fn scale_matrix3(matrix: [[f64; 3]; 3], scale: f64) -> [[f64; 3]; 3] {
    [
        [
            matrix[0][0] * scale,
            matrix[0][1] * scale,
            matrix[0][2] * scale,
        ],
        [
            matrix[1][0] * scale,
            matrix[1][1] * scale,
            matrix[1][2] * scale,
        ],
        [
            matrix[2][0] * scale,
            matrix[2][1] * scale,
            matrix[2][2] * scale,
        ],
    ]
}

fn validate_weights(weights: &[f64]) -> Result<(), DopError> {
    if weights.iter().any(|weight| !weight.is_finite()) {
        return Err(invalid_input("weights", "not finite"));
    }
    if weights.iter().any(|&weight| weight < 0.0) {
        return Err(invalid_input("weights", "negative"));
    }
    Ok(())
}

fn validate_receiver(receiver: Wgs84Geodetic) -> Result<(), DopError> {
    if !(receiver.lat_rad.is_finite()
        && receiver.lon_rad.is_finite()
        && receiver.height_m.is_finite())
    {
        return Err(invalid_input("receiver", "not finite"));
    }
    if !(-core::f64::consts::FRAC_PI_2..=core::f64::consts::FRAC_PI_2).contains(&receiver.lat_rad) {
        return Err(invalid_input("receiver.lat_rad", "out of range"));
    }
    if !(-core::f64::consts::PI..=core::f64::consts::PI).contains(&receiver.lon_rad) {
        return Err(invalid_input("receiver.lon_rad", "out of range"));
    }
    Ok(())
}

fn validate_az_el_receiver(
    azimuth_deg: f64,
    elevation_deg: f64,
    receiver: Wgs84Geodetic,
) -> Result<(), DopError> {
    if !azimuth_deg.is_finite() {
        return Err(invalid_input("azimuth_deg", "not finite"));
    }
    if !elevation_deg.is_finite() {
        return Err(invalid_input("elevation_deg", "not finite"));
    }
    if !(-90.0..=90.0).contains(&elevation_deg) {
        return Err(invalid_input("elevation_deg", "out of range"));
    }
    validate_receiver(receiver)
}

fn invalid_input(field: &'static str, reason: &'static str) -> DopError {
    DopError::InvalidInput { field, reason }
}

/// The binary64 `value` as an exact integer multiple of the subnormal
/// quantum `2^-1074`.
fn exact_integer(value: f64) -> BigInt {
    let (significand, shift) = binary64_integer(value).unwrap_or_default();
    BigInt::from(significand) << shift
}

/// Whether the design rows with a positive weight have full column rank in
/// exact arithmetic.
pub(crate) fn design_rows_have_full_rank(rows: &[Vec<f64>], weights: &[f64]) -> bool {
    // Full rank modulo a prime proves full rank: a minor that is not zero there
    // is not zero. Lower rank modulo the prime proves nothing.
    design_rows_have_full_rank_modulo_prime(rows, weights)
        || design_rows_have_full_rank_exact(rows, weights)
}

/// The Mersenne prime `2^61 - 1`.
const RANK_PRIME: u64 = (1 << 61) - 1;

/// `value` as an integer multiple of the subnormal quantum `2^-1074`, modulo
/// [`RANK_PRIME`].
fn rank_residue(value: f64) -> u64 {
    let (significand, shift) = binary64_integer(value).unwrap_or_default();
    // Modulo 2^61 - 1 a product with a power of two rotates the 61 bits.
    let magnitude = significand.unsigned_abs();
    let turn = shift % 61;
    let residue = ((magnitude << turn) | (magnitude >> (61 - turn))) & RANK_PRIME;
    if significand < 0 {
        RANK_PRIME - residue
    } else {
        residue
    }
}

/// `a * b - c * d` modulo [`RANK_PRIME`] for residues.
fn rank_cross(a: u64, b: u64, c: u64, d: u64) -> u64 {
    let prime = u128::from(RANK_PRIME);
    // Below 2^123: the square of the prime keeps the difference positive.
    let value = u128::from(a) * u128::from(b) + prime * prime - u128::from(c) * u128::from(d);
    let folded = (value & prime) + (value >> 61);
    let folded = ((folded & prime) + (folded >> 61)) as u64;
    if folded >= RANK_PRIME {
        folded - RANK_PRIME
    } else {
        folded
    }
}

/// Whether the design rows with a positive weight have full column rank modulo
/// [`RANK_PRIME`]. The elimination ends with the row that completes the rank.
fn design_rows_have_full_rank_modulo_prime(rows: &[Vec<f64>], weights: &[f64]) -> bool {
    let p = rows.first().map_or(0, Vec::len);
    if p == 0 {
        return true;
    }
    // Row k of the echelon form starts in column k, or has a zero there while
    // no row does.
    let mut echelon = vec![0_u64; p * p];
    let mut residues = vec![0_u64; p];
    let mut rank = 0;
    for (row, &weight) in rows.iter().zip(weights) {
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
        if !(weight > 0.0) {
            continue;
        }
        for (residue, &value) in residues.iter_mut().zip(row) {
            *residue = rank_residue(value);
        }
        for k in 0..p {
            let lead = residues[k];
            if lead == 0 {
                continue;
            }
            let pivot_row = &mut echelon[k * p..(k + 1) * p];
            let pivot = pivot_row[k];
            if pivot == 0 {
                pivot_row[k..].copy_from_slice(&residues[k..]);
                rank += 1;
                break;
            }
            for j in k + 1..p {
                residues[j] = rank_cross(pivot, residues[j], lead, pivot_row[j]);
            }
        }
        if rank == p {
            return true;
        }
    }
    false
}

/// [`design_rows_have_full_rank`] over the integers. Every binary64 entry is an
/// integer multiple of the subnormal quantum, and fraction-free (Bareiss)
/// elimination with row pivoting keeps every intermediate an exact integer
/// minor.
fn design_rows_have_full_rank_exact(rows: &[Vec<f64>], weights: &[f64]) -> bool {
    let p = rows.first().map_or(0, Vec::len);
    let mut a: Vec<Vec<BigInt>> = rows
        .iter()
        .zip(weights)
        .filter(|&(_, &weight)| weight > 0.0)
        .map(|(row, _)| row.iter().copied().map(exact_integer).collect())
        .collect();
    let mut previous = BigInt::from(1);
    for k in 0..p {
        let Some(pivot_row) = (k..a.len()).find(|&r| a[r][k] != BigInt::ZERO) else {
            return false;
        };
        a.swap(k, pivot_row);
        let pivot = a[k].clone();
        for row in &mut a[k + 1..] {
            for j in k + 1..p {
                row[j] = (&pivot[k] * &row[j] - &row[k] * &pivot[j]) / &previous;
            }
            row[k] = BigInt::ZERO;
        }
        previous = pivot[k].clone();
    }
    true
}

/// Design rows `[-e_x, -e_y, -e_z, <one-hot over the n_clocks clock columns>]`.
fn clock_design_rows(los: &[LineOfSight], clock_index: &[usize], n_clocks: usize) -> Vec<Vec<f64>> {
    los.iter()
        .zip(clock_index)
        .map(|(los, &clock)| {
            let mut row = vec![0.0_f64; 3 + n_clocks];
            row[..3].copy_from_slice(&[-los.e_x, -los.e_y, -los.e_z]);
            row[3 + clock] = 1.0;
            row
        })
        .collect()
}

/// Weighted normal matrix of `rows` with every weight divided by `scale`,
/// accumulated as NumPy's `a += w * np.outer(h, h)`: row by row, each entry
/// adding `w * (h_i * h_j)`.
fn weighted_normal(rows: &[Vec<f64>], weights: &[f64], scale: f64) -> Vec<Vec<f64>> {
    let p = rows.first().map_or(0, Vec::len);
    let mut normal = vec![vec![0.0_f64; p]; p];
    for (row, &weight) in rows.iter().zip(weights) {
        let weight = weight / scale;
        for i in 0..p {
            for j in 0..p {
                normal[i][j] += weight * (row[i] * row[j]);
            }
        }
    }
    normal
}

/// Inverse of the weighted normal matrix of `rows` with every weight divided
/// by `scale`, as NumPy's `linalg.inv` returns it for `a += w * np.outer(h, h)`
/// accumulated row by row: Reference LAPACK `DGESV` with an identity
/// right-hand side.
///
/// Returns `None` for a non-finite inverse. An almost singular normal matrix
/// can have nonzero pivots after rounding, so an inverse whose norm product
/// with the normal matrix reaches the rounding bound is also `None` where
/// `full_rank` reports rank-deficient design rows.
fn scaled_inverse(
    rows: &[Vec<f64>],
    weights: &[f64],
    scale: f64,
    full_rank: &dyn Fn() -> bool,
) -> Option<Vec<Vec<f64>>> {
    let normal = weighted_normal(rows, weights, scale);
    let p = normal.len();
    let normal_max = (0..p).map(|i| normal[i][i]).fold(0.0, f64::max);
    let q = inverse(normal)?;
    let inverse_max = q.iter().flatten().map(|x| x.abs()).fold(0.0, f64::max);
    let rounding = f64::EPSILON * 32.0 * rows.len() as f64 * p as f64;
    if normal_max * inverse_max * rounding >= 1.0 && !full_rank() {
        return None;
    }
    Some(q)
}

fn map_validation_error(error: validate::FieldError) -> DopError {
    invalid_input(error.field(), error.reason())
}

fn map_integrity_error(error: IntegrityError) -> DopError {
    match error {
        IntegrityError::NonFinite => invalid_input("covariance", "not finite"),
        IntegrityError::NotPositiveSemidefinite => {
            invalid_input("covariance", "not positive semidefinite")
        }
        IntegrityError::InvalidProbability { reason } => invalid_input("confidence", reason),
        IntegrityError::InvalidInput { field, reason } => invalid_input(field, reason),
        IntegrityError::Singular => DopError::Singular,
    }
}

// --- multi-system DOP (general (3 + n_systems) x (3 + n_systems)) -----------

/// `R Q R^T` for a 3x3 position cofactor block, formed as `(R Q) R^T`
/// with left-to-right inner sums.
fn rotate3(q: &[[f64; 3]; 3], r: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    inline_rxr(&inline_rxr(r, q), &inline_tr(r))
}

/// Multi-system dilution of precision: like [`dop`] but with one receiver-clock
/// column per GNSS rather than a single shared clock.
///
/// `clock_index[i]` is the clock column (`0..n_clocks`) for satellite `i` - its
/// system's index in the solve's clock ordering. `systems[c]` is the GNSS that
/// owns clock column `c`, so `systems.len() == n_clocks` and the column ordering
/// matches the caller's clock ordering. The design row is therefore
/// `[-e_x, -e_y, -e_z, <one-hot over the n_clocks clock columns>]` and the
/// cofactor matrix is `(3 + n_clocks) x (3 + n_clocks)`. `PDOP`/`HDOP`/`VDOP` are
/// the position block (ENU-rotated, unambiguous); `GDOP` is the square root of
/// the full trace (all clocks); `TDOP` is the reference-system clock
/// (`Q[3][3]`). The per-system TDOPs (`sqrt(Q[3+c][3+c])` for every clock,
/// tagged with `systems[c]`) are returned in [`Dop::system_tdops`], in
/// clock-column order. Returns [`DopError::Singular`] for a rank-deficient
/// geometry.
///
/// The weighted normal matrix is inverted by a pivoted LU solve, with a
/// column-scaled QR solve of the weighted design as a fallback.
///
/// Crate-internal: every `clock_index` must be in `0..n_clocks` (the solver
/// constructs them from the used satellites' system ordering, so this always
/// holds). It is not part of the public API because the index convention is
/// meaningless without the solver's clock ordering.
pub(crate) fn dop_multi(
    los: &[LineOfSight],
    clock_index: &[usize],
    systems: &[GnssSystem],
    n_clocks: usize,
    weights: &[f64],
    receiver: Wgs84Geodetic,
) -> Result<Dop, DopError> {
    validate_dop_multi_inputs(los, clock_index, systems, n_clocks, weights, receiver)?;
    if los.len() < 3 + n_clocks {
        return Err(DopError::TooFewSatellites);
    }
    let r = ecef_to_enu_rotation(receiver.lat_rad, receiver.lon_rad);
    let ClockDop {
        scalars: [gdop, pdop, hdop, vdop, tdop],
        clock_tdops,
    } = clock_solution(los, clock_index, n_clocks, weights, &r)
        .ok_or(DopError::Singular)?
        .dop;
    Ok(Dop {
        gdop,
        pdop,
        hdop,
        vdop,
        tdop,
        system_tdops: systems.iter().copied().zip(clock_tdops).collect(),
    })
}

/// GDOP, PDOP, HDOP, VDOP and reference-clock TDOP, with the TDOP of every
/// clock column in column order.
struct ClockDop {
    scalars: [f64; 5],
    clock_tdops: Vec<f64>,
}

/// One evaluation of design rows with three position columns followed by
/// clock or time columns: the cofactor, its rotated position block, and the
/// DOP scalars formed from the same solve. The DOP and cofactor entry points
/// all take their outputs from this evaluation, so they never use different
/// solves for the same rows.
struct DesignSolution {
    /// The cofactor `Q` in design-column order. An entry can overflow where
    /// every DOP scalar is finite.
    state: Vec<Vec<f64>>,
    /// The position block of `Q` rotated by the caller's rotation, `R Q R^T`.
    rotated: [[f64; 3]; 3],
    dop: ClockDop,
}

/// [`design_solution`] for the clock design rows, with the exact rank test of
/// the lines of sight.
fn clock_solution(
    los: &[LineOfSight],
    clock_index: &[usize],
    n_clocks: usize,
    weights: &[f64],
    rotation: &[[f64; 3]; 3],
) -> Option<DesignSolution> {
    design_solution(
        &clock_design_rows(los, clock_index, n_clocks),
        weights,
        rotation,
        &|| multi_position_has_full_rank(los, clock_index, weights, n_clocks),
    )
}

/// Outcome of one [`scaled_inverse`] evaluation in [`design_solution`].
enum InverseEvaluation {
    /// The inverse and its DOP scalars are finite, and every variance the
    /// DOP is formed from is non-negative.
    Solved(DesignSolution),
    /// The inverse, a variance or a DOP scalar is past the binary64 range.
    OutOfRange,
    /// The inverse and its variances are finite, but a variance is negative,
    /// so NumPy has no DOP for these weights.
    NoDop,
}

/// Solve design rows with three position columns followed by clock or time
/// columns.
///
/// The [`scaled_inverse`] at unit weight scale is taken where the variances
/// NumPy's DOP is formed from are finite and non-negative: the trace,
/// `qE + qN + qU`, `qE + qN` and `qU` of the rotated position block, and
/// every clock variance. Where the inverse, a variance or a scalar is past the
/// binary64 range, the inverse is formed again with weights divided by the
/// [`weight_scale`] power of four, under the same test. That matrix is the
/// caller's scaled exactly, so it has the sign the caller's inverse would have
/// without the overflow. Where a finite inverse has a negative variance, NumPy
/// has no DOP for the caller's weights, and the solution comes from the
/// column-scaled QR factor of the weighted design ([`scaled_design_factor`],
/// with each weight's root divided by the [`root_scale`]) without a second
/// inverse; so does a rescaled inverse that fails. The cofactor is the
/// accepted inverse divided by the weight scale. `None` where no evaluation
/// gives finite DOPs.
fn design_solution(
    rows: &[Vec<f64>],
    weights: &[f64],
    rotation: &[[f64; 3]; 3],
    full_rank: &dyn Fn() -> bool,
) -> Option<DesignSolution> {
    let p = rows.first().map_or(0, Vec::len);
    if weights.iter().filter(|&&weight| weight > 0.0).count() < p {
        return None;
    }
    let evaluate = |scale: f64| {
        let Some(q) = scaled_inverse(rows, weights, scale, full_rank) else {
            return InverseEvaluation::OutOfRange;
        };
        let qpos = std::array::from_fn(|i| std::array::from_fn(|j| q[i][j]));
        let enu = rotate3(&qpos, rotation);

        let qe = enu[0][0];
        let qn = enu[1][1];
        let qu = enu[2][2];
        let trace = pairwise_sum(p, &|i| q[i][i]);
        let variances = [trace, qe + qn + qu, qe + qn, qu, q[3][3]];
        let clock_variances = (3..p).map(|i| q[i][i]);
        let all_variances = || variances.iter().copied().chain(clock_variances.clone());
        if all_variances().any(|value| !value.is_finite()) {
            return InverseEvaluation::OutOfRange;
        }
        if all_variances().any(|value| value < 0.0) {
            return InverseEvaluation::NoDop;
        }

        let weight_scale = scale.sqrt();
        let root = |variance: f64| variance.sqrt() / weight_scale;
        let scalars = variances.map(root);
        let clock_tdops: Vec<_> = clock_variances.map(root).collect();
        if scalars
            .iter()
            .chain(&clock_tdops)
            .any(|value| !value.is_finite())
        {
            return InverseEvaluation::OutOfRange;
        }
        InverseEvaluation::Solved(DesignSolution {
            state: q
                .iter()
                .map(|row| row.iter().map(|value| value / scale).collect())
                .collect(),
            rotated: enu.map(|row| row.map(|value| value / scale)),
            dop: ClockDop {
                scalars,
                clock_tdops,
            },
        })
    };
    let scale = weight_scale(weights);
    let factor = || {
        factor_solution(
            &scaled_design_factor(rows, weights, scale, full_rank)?,
            rotation,
        )
    };
    match evaluate(1.0) {
        InverseEvaluation::Solved(solution) => Some(solution),
        InverseEvaluation::NoDop => factor(),
        InverseEvaluation::OutOfRange if scale != 1.0 => match evaluate(scale) {
            InverseEvaluation::Solved(solution) => Some(solution),
            InverseEvaluation::OutOfRange | InverseEvaluation::NoDop => factor(),
        },
        InverseEvaluation::OutOfRange => factor(),
    }
}

/// The power of four `4^k` with the largest weight in `[4^k, 4^(k+1))`.
///
/// Dividing every weight by it scales the weighted normal matrix by `4^-k`
/// exactly wherever no weight or product becomes subnormal. Every operation
/// of `DGESV` on the scaled matrix is then the caller's operation scaled by a
/// power of two, and its inverse is the caller's inverse times `4^k`.
/// Dividing that inverse by `4^k`, and its square roots by `2^k`, is exact.
/// Wherever nothing is subnormal or overflows, the solution at weights
/// `4^j w` is therefore the solution at `w` with the cofactor scaled by
/// `4^-j` and the DOPs by `2^-j`, bit for bit, on the inverse and on the QR
/// solve alike.
fn weight_scale(weights: &[f64]) -> f64 {
    let largest = weights.iter().copied().fold(0.0, f64::max);
    let (_, exponent) = libm::frexp(largest);
    libm::scalbn(1.0, (exponent - 1).div_euclid(2) * 2)
}

/// The power of two `2^r` that [`scaled_design_factor`] divides the square
/// root of each weight by.
///
/// Wherever the smallest positive root divided by it stays normal, it is the
/// square root `2^k` of the [`weight_scale`] power of four, which puts the
/// largest root in `[1, 2)`; `sqrt(w) / 2^k` equals `sqrt(w / 4^k)` wherever
/// `w / 4^k` is normal. Where the smallest root divided by `2^k` would be
/// subnormal, `r` is lowered so that the smallest root is in
/// `[2^-969, 2^-968)`, and every division by `2^r` is exact. `2^-969` is
/// `DLAMCH('S') / DLAMCH('E')`, below which `DLARFG` rescales a reflector.
/// The weights then span more than `2^2044`, and the largest root is below
/// `2^80`. Multiplying every weight by `4^j` multiplies either choice by
/// `2^j`, so the scaled design does not change.
fn root_scale(weights: &[f64], weight_scale: f64) -> f64 {
    let largest = weight_scale.sqrt();
    let smallest = weights
        .iter()
        .copied()
        .filter(|&weight| weight > 0.0)
        .fold(f64::INFINITY, f64::min)
        .sqrt();
    // smallest = f 2^e with f in [0.5, 1), and largest = 0.5 * 2^(k + 1), so
    // smallest / largest is in [2^(e - k - 1), 2^(e - k)).
    let (_, e) = libm::frexp(smallest);
    let (_, k_plus_one) = libm::frexp(largest);
    if e - k_plus_one >= -1022 {
        largest
    } else {
        libm::scalbn(1.0, e + 968)
    }
}

/// The inverse triangular factor `B` of the weighted design, with
/// `B B^T = (H^T W H)^-1`. The design `2^-r W^(1/2) H`, with `2^r` the
/// [`root_scale`], has each column divided by its largest magnitude over the
/// rows with a positive weight, and is factored by Householder QR (`DGEQR2`),
/// with complete pivoting where [`factor_pivots`] holds. Exchanging rows
/// leaves `R^T R` unchanged, and exchanging columns permutes the rows of
/// `R^-1`, which are put back in the order of the design columns, so `B B^T`
/// and every DOP are unchanged in exact arithmetic.
///
/// The rows of `R^-1`, formed in [`Wide`] arithmetic by
/// [`qr_inverse_factor`], are divided by the column scales and then by `2^r`
/// before they are rounded to binary64, so `B` is formed wherever its entries
/// are in the binary64 range, whether or not `R^-1` and `2^-r R^-1` are.
/// Wherever every intermediate of the binary64 operations is zero or normal,
/// that gives the bits of solving the triangular system against `2^-r` times
/// the identity in binary64 and dividing its rows by the column scales. Each
/// row's root is `w^(1/2) / 2^r`, a normal number for every positive weight.
/// `None` where `full_rank` reports rank-deficient rows or an entry of `B` is
/// not finite.
fn scaled_design_factor(
    rows: &[Vec<f64>],
    weights: &[f64],
    weight_scale: f64,
    full_rank: &dyn Fn() -> bool,
) -> Option<Vec<Vec<f64>>> {
    if !full_rank() {
        return None;
    }
    let m = rows.len();
    let p = rows.first().map_or(0, Vec::len);
    let mut scales = vec![0.0_f64; p];
    for (row, _) in rows.iter().zip(weights).filter(|&(_, &w)| w > 0.0) {
        for (scale, value) in scales.iter_mut().zip(row) {
            *scale = scale.max(value.abs());
        }
    }
    let root_scale = root_scale(weights, weight_scale);
    let mut design = vec![0.0; m * p];
    for (i, (row, &weight)) in rows.iter().zip(weights).enumerate() {
        if weight > 0.0 {
            let root = weight.sqrt() / root_scale;
            for (j, (value, scale)) in row.iter().zip(&scales).enumerate() {
                design[j * m + i] = (value / scale) * root;
            }
        }
    }
    let pivot = factor_pivots(m, &design);
    let (order, inverse) = qr_inverse_factor(m, p, &mut design, pivot);
    let root_scale = Wide::from(root_scale);
    let mut factor = vec![Vec::new(); p];
    for (row, column) in inverse.into_iter().zip(order) {
        let scale = Wide::from(scales[column]);
        factor[column] = row
            .into_iter()
            .map(|value| (value / scale / root_scale).to_f64())
            .collect();
        if factor[column].iter().any(|value| !value.is_finite()) {
            return None;
        }
    }
    Some(factor)
}

/// Span of the weighted rows' largest magnitudes above which
/// [`scaled_design_factor`] factors with complete pivoting: 2.
const PIVOT_SPAN: f64 = 2.0;

/// Whether [`scaled_design_factor`] factors its weighted, column-scaled,
/// column-major design of `m` rows with complete pivoting: where the largest
/// magnitudes of its nonzero rows span more than [`PIVOT_SPAN`].
///
/// Without pivoting, the row in the pivot position of a reflector can be much
/// larger than the rows it reduces while its entry in the pivot column is
/// small or zero. The reflector then mixes it into those rows with
/// coefficients near 1, and their entries come out as differences of values
/// `t` times larger, correct only to about `t 2^-53` relative, and lost once
/// `t` passes about `2^53`. Where the rows span at most 2, that costs those
/// entries at most about one bit, and the rows and columns are reduced in the
/// caller's order, as `DGEQR2` reduces them. For rows of unit lines of sight
/// and clock columns, a row's largest magnitude is its scaled root
/// `w^(1/2) / 2^r`. The magnitudes do not change when every weight is
/// multiplied by `4^j`, and neither does the pivoting.
fn factor_pivots(m: usize, design: &[f64]) -> bool {
    let magnitudes: Vec<f64> = (0..m)
        .map(|i| {
            design
                .iter()
                .skip(i)
                .step_by(m)
                .fold(0.0_f64, |largest, value| largest.max(value.abs()))
        })
        .collect();
    let largest = magnitudes.iter().copied().fold(0.0, f64::max);
    let smallest = magnitudes
        .iter()
        .copied()
        .filter(|&magnitude| magnitude > 0.0)
        .fold(f64::INFINITY, f64::min);
    // Every magnitude is below 2^80, so the product is exact.
    largest > smallest * PIVOT_SPAN
}

/// Solution from the inverse triangular factor `B` of [`scaled_design_factor`]
/// for three position columns followed by clock or time columns. The
/// cofactor is `B B^T`. The DOPs are norms of the rows of `B` and of its
/// position rows rotated by `rotation`, and the rotated position block is the
/// product of those rotated rows with their transpose, so its diagonal holds
/// sums of squares of the values the DOPs are norms of.
fn factor_solution(factor: &[Vec<f64>], rotation: &[[f64; 3]; 3]) -> Option<DesignSolution> {
    let p = factor.len();
    // Nested `hypot` over any length, where `vec3::norm3` is a root of squares.
    let norm = |row: &[f64]| row.iter().copied().fold(0.0, libm::hypot);
    let row_norms: Vec<_> = factor.iter().map(|row| norm(row)).collect();
    let gdop = norm(&row_norms);
    if !gdop.is_finite() {
        return None;
    }
    let rotated_factor: [Vec<f64>; 3] = rotation.map(|direction| {
        (0..p)
            .map(|j| {
                let values = [factor[0][j], factor[1][j], factor[2][j]];
                let scale = values.iter().fold(0.0_f64, |s, value| s.max(value.abs()));
                if scale == 0.0 {
                    return 0.0;
                }
                let [x, y, z] = values.map(|value| value / scale);
                (direction[0] * x + direction[1] * y + direction[2] * z) * scale
            })
            .collect()
    });
    let [east, north, vdop] = rotated_factor.each_ref().map(|row| norm(row));
    let hdop = libm::hypot(east, north);
    if !hdop.is_finite() || !vdop.is_finite() {
        return None;
    }
    let product = |a: &[f64], b: &[f64]| a.iter().zip(b).fold(0.0, |sum, (x, y)| sum + x * y);
    Some(DesignSolution {
        state: factor
            .iter()
            .map(|a| factor.iter().map(|b| product(a, b)).collect())
            .collect(),
        rotated: std::array::from_fn(|a| {
            std::array::from_fn(|b| product(&rotated_factor[a], &rotated_factor[b]))
        }),
        dop: ClockDop {
            scalars: [gdop, norm(&row_norms[..3]), hdop, vdop, row_norms[3]],
            clock_tdops: row_norms[3..].to_vec(),
        },
    })
}

fn multi_position_has_full_rank(
    los: &[LineOfSight],
    clock_index: &[usize],
    weights: &[f64],
    n_clocks: usize,
) -> bool {
    let active = || {
        los.iter()
            .zip(clock_index)
            .zip(weights)
            .filter_map(|((&los, &clock), &weight)| (weight > 0.0).then_some((los, clock)))
    };
    let mut anchors = vec![None; n_clocks];
    for (los, clock) in active() {
        anchors[clock].get_or_insert(los);
    }
    if anchors.iter().any(Option::is_none) {
        return false;
    }

    // Differences within each clock group eliminate the clock columns.
    // Integer multiples of the subnormal quantum preserve exact dependence.
    let mut direction: Option<[BigInt; 3]> = None;
    let mut normal: Option<[BigInt; 3]> = None;
    for (los, clock) in active() {
        let Some(anchor) = anchors[clock] else {
            return false;
        };
        let a = [los.e_x, los.e_y, los.e_z];
        let b = [anchor.e_x, anchor.e_y, anchor.e_z];
        let delta: [BigInt; 3] = std::array::from_fn(|i| exact_integer(a[i]) - exact_integer(b[i]));
        if let Some(n) = &normal {
            if (&n[0] * &delta[0] + &n[1] * &delta[1] + &n[2] * &delta[2]) != BigInt::ZERO {
                return true;
            }
        } else if let Some(d) = &direction {
            let cross = std::array::from_fn(|i| {
                &d[(i + 1) % 3] * &delta[(i + 2) % 3] - &d[(i + 2) % 3] * &delta[(i + 1) % 3]
            });
            if cross.iter().any(|v| *v != BigInt::ZERO) {
                normal = Some(cross);
            }
        } else if delta.iter().any(|v| *v != BigInt::ZERO) {
            direction = Some(delta);
        }
    }
    false
}

fn validate_dop_multi_inputs(
    los: &[LineOfSight],
    clock_index: &[usize],
    systems: &[GnssSystem],
    n_clocks: usize,
    weights: &[f64],
    receiver: Wgs84Geodetic,
) -> Result<(), DopError> {
    if los.len() != weights.len() {
        return Err(invalid_input("weights", "length must match los"));
    }
    if los.len() != clock_index.len() {
        return Err(invalid_input("clock_index", "length must match los"));
    }
    if n_clocks == 0 {
        return Err(invalid_input("n_clocks", "not positive"));
    }
    if systems.len() != n_clocks {
        return Err(invalid_input("systems", "length must match n_clocks"));
    }
    if clock_index.iter().any(|&idx| idx >= n_clocks) {
        return Err(invalid_input("clock_index", "out of range"));
    }
    validate_los(los)?;
    validate_weights(weights)?;
    validate_receiver(receiver)
}

#[cfg(all(test, sidereon_repo_tests))]
pub(crate) mod test_support {
    //! Internal accessor for exact comparisons of the normal matrix.
    use super::*;

    /// The single-clock weighted normal matrix that [`dop`] inverts at unit
    /// weight scale.
    pub(crate) fn normal_matrix_for(los: &[LineOfSight], weights: &[f64]) -> [[f64; 4]; 4] {
        let rows = clock_design_rows(los, &vec![0; los.len()], 1);
        let normal = weighted_normal(&rows, weights, 1.0);
        std::array::from_fn(|i| std::array::from_fn(|j| normal[i][j]))
    }
}

#[cfg(test)]
mod public_api_tests {
    use super::*;

    fn receiver() -> Wgs84Geodetic {
        Wgs84Geodetic::new(45.0_f64.to_radians(), -75.0_f64.to_radians(), 100.0)
            .expect("valid receiver")
    }

    fn sample_geometry() -> (Vec<LineOfSight>, Vec<f64>, Wgs84Geodetic) {
        let rx = receiver();
        let az_el = [
            (5.0, 25.0),
            (80.0, 35.0),
            (155.0, 55.0),
            (235.0, 40.0),
            (310.0, 65.0),
        ];
        let los = az_el
            .into_iter()
            .map(|(az, el)| line_of_sight_from_az_el_deg(az, el, rx).expect("valid LOS"))
            .collect::<Vec<_>>();
        let weights = vec![1.0, 0.8, 1.4, 0.9, 1.1];
        (los, weights, rx)
    }

    #[test]
    fn geometry_cofactor_exposes_the_dop_position_block() {
        let (los, weights, rx) = sample_geometry();
        let d = dop(&los, &weights, rx).expect("DOP");
        let q = geometry_cofactor(&los, &weights, rx).expect("cofactor");

        let qe = q.position_enu[0][0];
        let qn = q.position_enu[1][1];
        let qu = q.position_enu[2][2];
        assert_eq!(d.pdop.to_bits(), (qe + qn + qu).sqrt().to_bits());
        assert_eq!(d.hdop.to_bits(), (qe + qn).sqrt().to_bits());
        assert_eq!(d.vdop.to_bits(), qu.sqrt().to_bits());
        assert_eq!(d.tdop.to_bits(), q.state[3][3].sqrt().to_bits());
    }

    #[test]
    fn position_covariance_scales_the_raw_cofactor() {
        let (los, weights, rx) = sample_geometry();
        let q = geometry_cofactor(&los, &weights, rx).expect("cofactor");
        let cov =
            position_covariance_from_geometry_m2(&los, &weights, rx, 4.0).expect("covariance");
        for i in 0..3 {
            for j in 0..3 {
                assert_eq!(
                    cov.ecef_m2[i][j].to_bits(),
                    (q.position_ecef[i][j] * 4.0).to_bits()
                );
                assert_eq!(
                    cov.enu_m2[i][j].to_bits(),
                    (q.position_enu[i][j] * 4.0).to_bits()
                );
            }
        }
    }

    #[test]
    fn horizontal_error_ellipse_uses_chi_square_two_dof_scale() {
        let covariance = [[9.0, 2.0, 0.0], [2.0, 4.0, 0.0], [0.0, 0.0, 16.0]];
        let ellipse = horizontal_error_ellipse(covariance, 0.95).expect("ellipse");
        let expected_scale = crate::quality::chi2_inv(0.95, 2).unwrap();
        assert_eq!(ellipse.chi_square_scale.to_bits(), expected_scale.to_bits());
        assert!(ellipse.semi_major_m >= ellipse.semi_minor_m);
        assert!(ellipse.semi_minor_m > 0.0);
        assert!(ellipse.azimuth_rad.is_finite());
    }

    #[test]
    #[cfg(sidereon_repo_tests)]
    fn error_ellipse_2x2_matches_numpy_eigh_bits() {
        let doc: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/fixtures/dop_multi_golden.json"))
                .unwrap();
        let bits =
            |value: &serde_json::Value| u64::from_str_radix(value.as_str().unwrap(), 16).unwrap();

        // Where the reference takes the square root of a negative rounded
        // eigenvalue or of an overflowed product, the fixture holds the axes
        // of the exact eigenvalues. Scaling the entries and inverting the
        // DSYEVD factor contribute three roundings and DLAEV2 contributes
        // seven to the larger eigenvalue. The recovered axis adds at most
        // three roundings inside the square root and three outside, so
        // sixteen roundings bound it. An exact zero axis is returned exactly.
        let u = f64::EPSILON / 2.0;
        let bound = 16.0 * u / (1.0 - 16.0 * u);
        let mut recovered = 0;
        for case in doc["ellipses"].as_array().unwrap() {
            let covariance = &case["covariance"];
            let [a, b, c] = std::array::from_fn(|i| f64::from_bits(bits(&covariance[i])));
            let confidence = f64::from_bits(bits(&case["confidence"]));
            let ellipse = error_ellipse_2x2([[a, b], [b, c]], confidence).unwrap();
            let unit = error_ellipse_2x2_unit([[a, b], [b, c]]).unwrap();
            for (field, actual) in [
                ("chi_square_scale", ellipse.chi_square_scale),
                ("semi_major", ellipse.semi_major),
                ("semi_minor", ellipse.semi_minor),
                ("unit_semi_major", unit.semi_major),
                ("unit_semi_minor", unit.semi_minor),
                ("orientation_rad", ellipse.orientation_rad),
            ] {
                if case[field].is_null() {
                    recovered += 1;
                    let exact = f64::from_bits(bits(&case["exact"][field]));
                    if exact == 0.0 {
                        assert_eq!(actual.to_bits(), 0, "[{a}, {b}, {c}] {field}");
                    } else {
                        assert!(
                            (actual - exact).abs() <= bound * exact,
                            "[{a}, {b}, {c}] {field}: {actual} vs {exact}"
                        );
                    }
                } else {
                    assert_eq!(
                        actual.to_bits(),
                        bits(&case[field]),
                        "[{a}, {b}, {c}] {field}: {actual}"
                    );
                }
            }
            assert_eq!(
                unit.orientation_rad.to_bits(),
                bits(&case["orientation_rad"])
            );
        }
        assert!(recovered > 0);
    }

    #[test]
    fn error_ellipse_rejects_indefinite_covariance() {
        assert!(error_ellipse_2x2([[1.0, 0.0], [0.0, -f64::EPSILON]], 0.95).is_err());
        // a c - b^2 = -2^-104.
        let a = 1.0 + f64::EPSILON;
        let c = 1.0 - f64::EPSILON;
        assert!(matches!(
            error_ellipse_2x2_unit([[a, 1.0], [1.0, c]]),
            Err(DopError::InvalidInput {
                field: "covariance",
                ..
            })
        ));
        assert!(error_ellipse_2x2_unit([[1.0, 1.0], [1.0, 1.0]]).is_ok());
    }

    #[test]
    fn horizontal_error_ellipse_delegates_to_2x2_primitive() {
        // The GNSS wrapper must be byte-identical to the 2x2 primitive on the
        // east/north block.
        let cov3 = [[9.0, 2.0, 1.0], [2.0, 4.0, -3.0], [1.0, -3.0, 16.0]];
        let wrapper = horizontal_error_ellipse(cov3, 0.95).expect("wrapper");
        let primitive =
            error_ellipse_2x2([[cov3[0][0], cov3[0][1]], [cov3[1][0], cov3[1][1]]], 0.95)
                .expect("primitive");
        assert_eq!(
            wrapper.semi_major_m.to_bits(),
            primitive.semi_major.to_bits()
        );
        assert_eq!(
            wrapper.semi_minor_m.to_bits(),
            primitive.semi_minor.to_bits()
        );
        assert_eq!(
            wrapper.azimuth_rad.to_bits(),
            primitive.orientation_rad.to_bits()
        );
    }

    #[test]
    fn error_ellipse_from_geometry_survives_rotation_rounding() {
        let (sample_los, sample_weights, sample_rx) = sample_geometry();
        let sample_cov =
            position_covariance_from_geometry_m2(&sample_los, &sample_weights, sample_rx, 4.0)
                .expect("sample covariance");
        let direct =
            error_ellipse_from_geometry(&sample_los, &sample_weights, sample_rx, 4.0, 0.95)
                .expect("direct geometry ellipse");
        let via_enu = horizontal_error_ellipse(sample_cov.enu_m2, 0.95).expect("enu ellipse");
        assert_eq!(direct.confidence.to_bits(), via_enu.confidence.to_bits());
        assert_eq!(
            direct.chi_square_scale.to_bits(),
            via_enu.chi_square_scale.to_bits()
        );
        assert_eq!(
            direct.semi_major_m.to_bits(),
            via_enu.semi_major_m.to_bits()
        );
        assert_eq!(
            direct.semi_minor_m.to_bits(),
            via_enu.semi_minor_m.to_bits()
        );
        assert_eq!(direct.azimuth_rad.to_bits(), via_enu.azimuth_rad.to_bits());

        let receiver =
            Wgs84Geodetic::new(45.0_f64.to_radians(), 45.0_f64.to_radians(), 0.0).unwrap();
        let weights = [1.0_f64; 5];
        let expected_scale = crate::quality::chi2_inv(0.95, 2).unwrap();
        let mut ok_count = 0usize;
        let mut negative_det_count = 0usize;
        for k in 0..30 {
            let az0_deg = 10.0 + 11.3 * k as f64;
            for delta_deg in [1.0e-4, 1.0e-5, 1.0e-6, 1.0e-7, 1.0e-8] {
                let los = [
                    (az0_deg, 20.0),
                    (az0_deg, 50.0),
                    (az0_deg, 80.0),
                    (az0_deg + delta_deg, 50.0),
                    (az0_deg + 180.0, 30.0),
                ]
                .map(|(az, el)| line_of_sight_from_az_el_deg(az, el, receiver).unwrap());
                let Ok(cov) = position_covariance_from_geometry_m2(&los, &weights, receiver, 1.0)
                else {
                    continue;
                };
                ok_count += 1;
                let direct_enu_rejected = horizontal_error_ellipse(cov.enu_m2, 0.95).is_err();
                if direct_enu_rejected {
                    negative_det_count += 1;
                }
                let ellipse =
                    error_ellipse_from_geometry(&los, &weights, receiver, 1.0, 0.95).unwrap();
                assert_eq!(ellipse.chi_square_scale.to_bits(), expected_scale.to_bits());
                let a = cov.enu_m2[0][0];
                let b = 0.5 * (cov.enu_m2[0][1] + cov.enu_m2[1][0]);
                let c = cov.enu_m2[1][1];
                let expected_major =
                    (expected_scale * (0.5 * (a + c) + libm::hypot(0.5 * (a - c), b))).sqrt();
                assert!(
                    (ellipse.semi_major_m - expected_major).abs()
                        <= 32.0 * f64::EPSILON * expected_major,
                    "semi_major_m={} expected={expected_major}",
                    ellipse.semi_major_m
                );
                assert!(ellipse.azimuth_rad.is_finite());
                if direct_enu_rejected {
                    // The block's exact determinant is negative, so its
                    // smaller eigenvalue is negative. DLAEV2 forms the
                    // computed one as `(acmx / rt1) acmn - (b / rt1) b`, two
                    // terms of at most the larger eigenvalue, about `a + c`,
                    // each within nine roundings, and the DSYEVD scaling adds
                    // three: within `22u (a + c)` of the exact value. The
                    // minor axis is zero where it is negative and otherwise
                    // at most the axis of `64u (a + c)`.
                    let u = f64::EPSILON / 2.0;
                    let limit = (expected_scale * (64.0 * u * (a + c))).sqrt();
                    assert!(
                        ellipse.semi_minor_m <= limit,
                        "semi_minor_m={} limit={limit}",
                        ellipse.semi_minor_m
                    );
                }
            }
        }
        assert!(ok_count > 0);
        assert!(
            negative_det_count > 0,
            "geometry cases must exercise negative rotated determinants"
        );
    }

    #[test]
    fn geocentric_convention_changes_only_horizontal_vertical_split() {
        let (los, weights, rx) = sample_geometry();
        let geodetic = dop(&los, &weights, rx).expect("geodetic DOP");
        let geocentric = dop_with_convention(&los, &weights, rx, EnuConvention::GeocentricRadial)
            .expect("geocentric DOP");

        // GDOP and TDOP read the unrotated state cofactor, so they are
        // bit-identical across conventions.
        assert_eq!(geodetic.gdop.to_bits(), geocentric.gdop.to_bits());
        assert_eq!(geodetic.tdop.to_bits(), geocentric.tdop.to_bits());

        // PDOP is the rotation-invariant position trace: equal to roundoff.
        assert!((geodetic.pdop - geocentric.pdop).abs() < 1e-9 * geodetic.pdop);

        // The H/V split moves with the ~0.19 deg up-axis deflection: different,
        // but on the order of 1e-3 relative.
        let hdop_rel = (geodetic.hdop - geocentric.hdop).abs() / geodetic.hdop;
        assert!(hdop_rel > 0.0, "convention must change HDOP");
        assert!(
            hdop_rel < 1e-2,
            "HDOP shift {hdop_rel} larger than expected"
        );
        assert_ne!(geodetic.vdop.to_bits(), geocentric.vdop.to_bits());
    }

    #[test]
    fn geocentric_convention_rejects_zero_radius_receiver() {
        // A receiver one equatorial radius below the equator/prime-meridian sits
        // at the geocenter (ECEF ~ origin), where geocentric "up" is undefined.
        // The geocentric-radial convention must reject it rather than silently
        // fall back to a +Z frame.
        let geocenter = Wgs84Geodetic::new(0.0, 0.0, -crate::astro::constants::earth::WGS84_A_M)
            .expect("valid geodetic receiver");
        let (los, weights, _) = sample_geometry();
        let err = dop_with_convention(&los, &weights, geocenter, EnuConvention::GeocentricRadial)
            .expect_err("zero-radius geocentric up must be rejected");
        assert!(matches!(
            err,
            DopError::InvalidInput {
                field: "receiver",
                ..
            }
        ));

        // The geodetic-normal convention does not use the radial axis, so the
        // same receiver is accepted there.
        assert!(
            dop_with_convention(&los, &weights, geocenter, EnuConvention::GeodeticNormal).is_ok()
        );
    }

    #[test]
    fn default_dop_equals_explicit_geodetic_convention_bit_for_bit() {
        let (los, weights, rx) = sample_geometry();
        let default = dop(&los, &weights, rx).expect("default");
        let explicit =
            dop_with_convention(&los, &weights, rx, EnuConvention::GeodeticNormal).expect("geo");
        assert_eq!(default.hdop.to_bits(), explicit.hdop.to_bits());
        assert_eq!(default.vdop.to_bits(), explicit.vdop.to_bits());
        assert_eq!(default.pdop.to_bits(), explicit.pdop.to_bits());
    }

    #[test]
    fn try_dop_rtklib_rejects_overflowed_dops() {
        use core::f64::consts::{FRAC_PI_2, PI};

        // Column-scaled recovery stays finite for moderate subnormal elevations
        // and matches `dop_rtklib` bit for bit.
        let finite_el = libm::scalbn(1.0, -600);
        let finite_pairs = [
            [0.0, finite_el],
            [FRAC_PI_2, 2.0 * finite_el],
            [PI, finite_el],
            [3.0 * FRAC_PI_2, 2.0 * finite_el],
        ];
        let expected = dop_rtklib(&finite_pairs, 0.0);
        let actual = try_dop_rtklib(&finite_pairs, 0.0).expect("finite recovered DOP");
        assert_eq!(
            [
                actual.gdop,
                actual.pdop,
                actual.hdop,
                actual.vdop,
                actual.tdop,
            ]
            .map(f64::to_bits),
            [
                expected.gdop,
                expected.pdop,
                expected.hdop,
                expected.vdop,
                expected.tdop,
            ]
            .map(f64::to_bits)
        );

        // When unscaling the recovered cofactor overflows binary64 to +inf,
        // `try_dop_rtklib` rejects the geometry as singular.
        let overflow_el = f64::from_bits(0x0000_0000_0001_0000);
        let overflow_pairs = [
            [0.0, overflow_el],
            [FRAC_PI_2, 2.0 * overflow_el],
            [PI, overflow_el],
            [3.0 * FRAC_PI_2, 2.0 * overflow_el],
        ];
        assert_eq!(
            try_dop_rtklib(&overflow_pairs, 0.0),
            Err(DopError::Singular)
        );
    }
}

#[cfg(all(test, sidereon_repo_tests))]
mod tests;
