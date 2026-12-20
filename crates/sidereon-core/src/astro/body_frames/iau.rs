//! IAU WGCCRE 2015 rotational models for the Sun, planets, Moon, and satellites.
//!
//! The constants and evaluation order follow the IAU Working Group on
//! Cartographic Coordinates and Rotational Elements 2015 report
//! (Archinal et al. 2018, *Celestial Mechanics and Dynamical Astronomy* 130:22)
//! and its 2019 correction (*CMDA* 131:61), as tabulated in NAIF's generic text
//! kernel `pck00011.tpc` (2022-12-27).
//!
//! ## Reference notes and caveats
//!
//! - **Bit identity with CSPICE:** [`iau_orientation`] and
//!   [`iau_orientation_angles`] reproduce CSPICE N0067 `tisbod_c`, `tipbod_c`,
//!   and `xf2rav_c` on `pck00011.tpc` bit for bit when CSPICE is compiled with
//!   `-ffp-contract=off` and linked against `libm 0.2.16`. Nine numeric tokens
//!   in `pck00011.tpc` round 1 ULP differently in CSPICE's `NPARSD` decimal
//!   parser than in IEEE 754 nearest rounding; the embedded table retains the
//!   exact `NPARSD` bits so outputs match CSPICE to 0 ULP. CSPICE builds that
//!   enable floating-point contraction (`fmadd`) or link a platform math
//!   library instead of `libm 0.2.16` shift large accumulated prime-meridian
//!   angles (e.g. Saturn far from J2000) by up to ~`2e-11` rad after `d_mod`.
//! - **Earth (`IauBody::Earth`):** Archinal et al. (2018) omitted Earth
//!   rotational formulas in favor of IERS conventions; `pck00011.tpc` retains
//!   the IAU 2009 simplified formula (`IAU_EARTH`), whose prime meridian
//!   departs from ITRF by ~150 arcseconds. Use [`crate::astro::frames`] for
//!   high-accuracy Earth orientation.
//! - **Moon (`IauBody::Moon`):** `pck00011.tpc` retains the truncated IAU 2009
//!   series (`IAU_MOON`), which differs from JPL DE440 lunar librations by up
//!   to ~0.0051 deg (~155 m on the surface). Use binary PCK kernels and the
//!   lunar PA/ME frames when higher accuracy is needed.
//! - **Phobos phase angle `M5`:** NAIF's `pck/aareadme.txt` notes that line
//!   1294 of `pck00011.tpc` writes `12.711923222` where the published paper has
//!   `12.71192322` (a round-off-level difference). The table preserves
//!   `pck00011.tpc` verbatim for bit identity with CSPICE.

use crate::astro::body_frames::iau_data::{IauBodyModel, IAU_BODY_MODELS};
use crate::astro::body_frames::spice_math::{
    cspice_halfpi, cspice_rpd, cspice_twopi, d_mod, eul2xf, pow_di,
};
use crate::astro::body_frames::{BodyFixedFrame, BodyFrameError, BodyOrientation};
use crate::astro::constants::time::{DAYS_PER_JULIAN_CENTURY, SECONDS_PER_DAY};

/// Seconds per Julian century (`36525.0 * 86400.0`), matching CSPICE `TISBOD`.
const SECONDS_PER_JULIAN_CENTURY: f64 = SECONDS_PER_DAY * DAYS_PER_JULIAN_CENTURY;

/// Natural body with an IAU WGCCRE 2015 rotational model from `pck00011.tpc`.
///
/// Covers the Sun, the eight planets and Pluto, the Moon, and all 50 planetary
/// satellites whose pole and prime-meridian elements are tabulated in NAIF's
/// `pck00011.tpc`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum IauBody {
    /// Sun (NAIF 10).
    Sun,
    /// Mercury (NAIF 199).
    Mercury,
    /// Venus (NAIF 299).
    Venus,
    /// Moon (NAIF 301).
    Moon,
    /// Earth (NAIF 399; low-accuracy IAU 2009 model — prefer [`crate::astro::frames`]).
    Earth,
    /// Phobos (NAIF 401).
    Phobos,
    /// Deimos (NAIF 402).
    Deimos,
    /// Mars (NAIF 499).
    Mars,
    /// Io (NAIF 501).
    Io,
    /// Europa (NAIF 502).
    Europa,
    /// Ganymede (NAIF 503).
    Ganymede,
    /// Callisto (NAIF 504).
    Callisto,
    /// Amalthea (NAIF 505).
    Amalthea,
    /// Thebe (NAIF 514).
    Thebe,
    /// Adrastea (NAIF 515).
    Adrastea,
    /// Metis (NAIF 516).
    Metis,
    /// Jupiter (NAIF 599).
    Jupiter,
    /// Mimas (NAIF 601).
    Mimas,
    /// Enceladus (NAIF 602).
    Enceladus,
    /// Tethys (NAIF 603).
    Tethys,
    /// Dione (NAIF 604).
    Dione,
    /// Rhea (NAIF 605).
    Rhea,
    /// Titan (NAIF 606).
    Titan,
    /// Iapetus (NAIF 608).
    Iapetus,
    /// Phoebe (NAIF 609).
    Phoebe,
    /// Janus (NAIF 610).
    Janus,
    /// Epimetheus (NAIF 611).
    Epimetheus,
    /// Helene (NAIF 612).
    Helene,
    /// Telesto (NAIF 613).
    Telesto,
    /// Calypso (NAIF 614).
    Calypso,
    /// Atlas (NAIF 615).
    Atlas,
    /// Prometheus (NAIF 616).
    Prometheus,
    /// Pandora (NAIF 617).
    Pandora,
    /// Pan (NAIF 618).
    Pan,
    /// Saturn (NAIF 699).
    Saturn,
    /// Ariel (NAIF 701).
    Ariel,
    /// Umbriel (NAIF 702).
    Umbriel,
    /// Titania (NAIF 703).
    Titania,
    /// Oberon (NAIF 704).
    Oberon,
    /// Miranda (NAIF 705).
    Miranda,
    /// Cordelia (NAIF 706).
    Cordelia,
    /// Ophelia (NAIF 707).
    Ophelia,
    /// Bianca (NAIF 708).
    Bianca,
    /// Cressida (NAIF 709).
    Cressida,
    /// Desdemona (NAIF 710).
    Desdemona,
    /// Juliet (NAIF 711).
    Juliet,
    /// Portia (NAIF 712).
    Portia,
    /// Rosalind (NAIF 713).
    Rosalind,
    /// Belinda (NAIF 714).
    Belinda,
    /// Puck (NAIF 715).
    Puck,
    /// Uranus (NAIF 799).
    Uranus,
    /// Triton (NAIF 801).
    Triton,
    /// Naiad (NAIF 803).
    Naiad,
    /// Thalassa (NAIF 804).
    Thalassa,
    /// Despina (NAIF 805).
    Despina,
    /// Galatea (NAIF 806).
    Galatea,
    /// Larissa (NAIF 807).
    Larissa,
    /// Proteus (NAIF 808).
    Proteus,
    /// Neptune (NAIF 899).
    Neptune,
    /// Charon (NAIF 901).
    Charon,
    /// Pluto (NAIF 999).
    Pluto,
}

impl IauBody {
    /// All 61 bodies included in the embedded `pck00011.tpc` table, in
    /// ascending NAIF ID order.
    pub const ALL: &'static [IauBody] = &[
        IauBody::Sun,
        IauBody::Mercury,
        IauBody::Venus,
        IauBody::Moon,
        IauBody::Earth,
        IauBody::Phobos,
        IauBody::Deimos,
        IauBody::Mars,
        IauBody::Io,
        IauBody::Europa,
        IauBody::Ganymede,
        IauBody::Callisto,
        IauBody::Amalthea,
        IauBody::Thebe,
        IauBody::Adrastea,
        IauBody::Metis,
        IauBody::Jupiter,
        IauBody::Mimas,
        IauBody::Enceladus,
        IauBody::Tethys,
        IauBody::Dione,
        IauBody::Rhea,
        IauBody::Titan,
        IauBody::Iapetus,
        IauBody::Phoebe,
        IauBody::Janus,
        IauBody::Epimetheus,
        IauBody::Helene,
        IauBody::Telesto,
        IauBody::Calypso,
        IauBody::Atlas,
        IauBody::Prometheus,
        IauBody::Pandora,
        IauBody::Pan,
        IauBody::Saturn,
        IauBody::Ariel,
        IauBody::Umbriel,
        IauBody::Titania,
        IauBody::Oberon,
        IauBody::Miranda,
        IauBody::Cordelia,
        IauBody::Ophelia,
        IauBody::Bianca,
        IauBody::Cressida,
        IauBody::Desdemona,
        IauBody::Juliet,
        IauBody::Portia,
        IauBody::Rosalind,
        IauBody::Belinda,
        IauBody::Puck,
        IauBody::Uranus,
        IauBody::Triton,
        IauBody::Naiad,
        IauBody::Thalassa,
        IauBody::Despina,
        IauBody::Galatea,
        IauBody::Larissa,
        IauBody::Proteus,
        IauBody::Neptune,
        IauBody::Charon,
        IauBody::Pluto,
    ];

    /// Index into [`IAU_BODY_MODELS`].
    #[inline]
    const fn table_index(self) -> usize {
        self as usize
    }

    #[inline]
    pub(crate) fn model(self) -> &'static IauBodyModel {
        &IAU_BODY_MODELS[self.table_index()]
    }

    /// NAIF integer body identifier (e.g. `301` for Moon, `499` for Mars).
    #[inline]
    pub fn naif_id(self) -> i32 {
        self.model().naif_id
    }

    /// Look up an [`IauBody`] by its NAIF integer body identifier.
    pub fn from_naif_id(naif_id: i32) -> Option<Self> {
        IAU_BODY_MODELS
            .binary_search_by_key(&naif_id, |model| model.naif_id)
            .ok()
            .map(|idx| Self::ALL[idx])
    }

    /// Human-readable body name (e.g. `"Mars"`, `"Moon"`).
    #[inline]
    pub fn name(self) -> &'static str {
        self.model().name
    }

    /// Standard SPICE body-fixed frame name (e.g. `"IAU_MARS"`, `"IAU_MOON"`).
    #[inline]
    pub fn iau_frame_name(self) -> &'static str {
        self.model().iau_frame_name
    }

    /// Reference triaxial semi-axes `[a, b, c]` in kilometres from `pck00011.tpc`.
    ///
    /// `a` lies along the body-fixed `+X` (prime meridian) axis, `b` along `+Y`,
    /// and `c` along `+Z` (north pole of rotation).
    #[inline]
    pub fn radii_km(self) -> [f64; 3] {
        self.model().radii_km
    }

    /// Whether the body rotates in a retrograde sense (`dW/dt < 0`).
    ///
    /// Retrograde bodies (Venus, Uranus, Uranian satellites, Triton) use
    /// positive-east planetographic longitude under IAU conventions.
    #[inline]
    pub fn is_retrograde(self) -> bool {
        self.model().pm[1] < 0.0
    }

    /// The [`BodyFixedFrame`] corresponding to this body's `IAU_<BODY>` frame.
    #[inline]
    pub const fn frame(self) -> BodyFixedFrame {
        BodyFixedFrame::Iau(self)
    }
}

/// Pole right ascension, pole declination, prime-meridian angle, and their
/// time derivatives for an [`IauBody`] at a TDB epoch.
///
/// Angles are in radians and rates in radians per second, evaluated in the
/// exact arithmetic order of CSPICE `TISBOD`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct IauOrientationAngles {
    /// Body whose IAU rotational model was evaluated.
    pub body: IauBody,
    /// Evaluation epoch, TDB seconds past J2000.
    pub et_tdb_s: f64,
    /// Right ascension of the north pole of rotation (`alpha0`), radians.
    pub pole_ra_rad: f64,
    /// Declination of the north pole of rotation (`delta0`), radians.
    pub pole_dec_rad: f64,
    /// Prime meridian angle (`W`), radians, reduced modulo `2*pi` with `d_mod`
    /// onto `(-2*pi, 2*pi)` as in CSPICE `TISBOD`.
    pub prime_meridian_rad: f64,
    /// Time derivative of `alpha0`, radians per second.
    pub pole_ra_rate_rad_s: f64,
    /// Time derivative of `delta0`, radians per second.
    pub pole_dec_rate_rad_s: f64,
    /// Time derivative of `W`, radians per second.
    pub prime_meridian_rate_rad_s: f64,
}

impl IauOrientationAngles {
    /// Prime-meridian angle wrapped onto `[0, 2*pi)` radians.
    #[inline]
    pub fn prime_meridian_0_2pi_rad(&self) -> f64 {
        let twopi = cspice_twopi();
        let mut w = libm::fmod(self.prime_meridian_rad, twopi);
        if w < 0.0 {
            w += twopi;
        }
        if w >= twopi || w == 0.0 {
            w = 0.0;
        }
        w
    }

    /// Pole right ascension wrapped onto `[0, 2*pi)` radians.
    #[inline]
    pub fn pole_ra_0_2pi_rad(&self) -> f64 {
        let twopi = cspice_twopi();
        let mut ra = libm::fmod(self.pole_ra_rad, twopi);
        if ra < 0.0 {
            ra += twopi;
        }
        if ra >= twopi || ra == 0.0 {
            ra = 0.0;
        }
        ra
    }

    /// Build the [`BodyOrientation`] rotation matrix and rate from these angles
    /// using the IAU 3-1-3 Euler sequence `Rz(W) * Rx(pi/2 - delta0) * Rz(pi/2 + alpha0)`.
    pub fn to_orientation(&self) -> BodyOrientation {
        let halfpi = cspice_halfpi();
        let phi = self.pole_ra_rad + halfpi;
        let delta = halfpi - self.pole_dec_rad;
        let dphi = self.pole_ra_rate_rad_s;
        let ddelta = -self.pole_dec_rate_rad_s;
        let eulsta = [
            self.prime_meridian_rad,
            delta,
            phi,
            self.prime_meridian_rate_rad_s,
            ddelta,
            dphi,
        ];
        let (rotation_icrf_to_fixed, rotation_rate_icrf_to_fixed) = eul2xf(eulsta, 3, 1, 3);
        BodyOrientation {
            frame: BodyFixedFrame::Iau(self.body),
            et_tdb_s: self.et_tdb_s,
            rotation_icrf_to_fixed,
            rotation_rate_icrf_to_fixed,
        }
    }
}

/// Evaluate IAU WGCCRE 2015 pole angles, prime meridian, and rates for `body`
/// at `et_tdb_s` (TDB seconds past J2000).
///
/// The arithmetic follows CSPICE `TISBOD` on `pck00011.tpc` bit for bit.
///
/// # Example
///
/// ```
/// use sidereon_core::astro::body_frames::{iau_orientation_angles, IauBody};
///
/// let mars = iau_orientation_angles(IauBody::Mars, 0.0)?;
/// assert!((mars.pole_ra_rad.to_degrees() - 317.68143).abs() < 1.0e-3);
/// assert!((mars.pole_dec_rad.to_degrees() - 52.88650).abs() < 1.0e-3);
/// assert!(mars.prime_meridian_rate_rad_s > 0.0);
/// # Ok::<(), sidereon_core::astro::body_frames::BodyFrameError>(())
/// ```
pub fn iau_orientation_angles(
    body: IauBody,
    et_tdb_s: f64,
) -> Result<IauOrientationAngles, BodyFrameError> {
    if !et_tdb_s.is_finite() {
        return Err(BodyFrameError::InvalidInput {
            field: "et_tdb_s",
            reason: "must be finite",
        });
    }

    let model = body.model();
    let d = SECONDS_PER_DAY;
    let t = SECONDS_PER_JULIAN_CENTURY;
    let td = et_tdb_s / d;
    let tc = et_tdb_s / t;

    let mut ra = model.pole_ra[0] + tc * (model.pole_ra[1] + tc * model.pole_ra[2]);
    let mut dec = model.pole_dec[0] + tc * (model.pole_dec[1] + tc * model.pole_dec[2]);
    let mut w = model.pm[0] + td * (model.pm[1] + td * model.pm[2]);

    let mut dra = (model.pole_ra[1] + tc * 2.0 * model.pole_ra[2]) / t;
    let mut ddec = (model.pole_dec[1] + tc * 2.0 * model.pole_dec[2]) / t;
    let mut dw = (model.pm[1] + td * 2.0 * model.pm[2]) / d;

    let rpd = cspice_rpd();

    if let Some(table) = model.phase_table {
        let nphsco = table.max_degree + 1;
        let nphase = table.coeffs.len() / nphsco;
        let mut sinth = [0.0; 64];
        let mut costh = [0.0; 64];
        let mut dsinth = [0.0; 64];
        let mut dcosth = [0.0; 64];

        for i in 0..nphase {
            let (theta, dtheta) = if nphsco == 2 {
                let k = i * 2;
                let theta = (table.coeffs[k] + tc * table.coeffs[k + 1]) * rpd;
                let dtheta = table.coeffs[k + 1] / t * rpd;
                (theta, dtheta)
            } else {
                let base = i * nphsco;
                let mut theta = 0.0;
                for j in 0..nphsco {
                    theta += pow_di(tc, j as i32) * table.coeffs[base + j];
                }
                theta *= rpd;
                let mut dtheta = table.coeffs[base + 1] / t;
                for j in 2..nphsco {
                    let l = j as i32;
                    dtheta +=
                        (l as f64) * pow_di(tc, l - 1) * table.coeffs[base + j] / pow_di(t, l - 1);
                }
                dtheta *= rpd;
                (theta, dtheta)
            };

            let sintmp = libm::sin(theta);
            let costmp = libm::cos(theta);
            sinth[i] = sintmp;
            costh[i] = costmp;
            dsinth[i] = costmp * dtheta;
            dcosth[i] = -sintmp * dtheta;
        }

        ra += dot_slice(model.nut_prec_ra, &sinth);
        dec += dot_slice(model.nut_prec_dec, &costh);
        w += dot_slice(model.nut_prec_pm, &sinth);

        dra += dot_slice(model.nut_prec_ra, &dsinth);
        ddec += dot_slice(model.nut_prec_dec, &dcosth);
        dw += dot_slice(model.nut_prec_pm, &dsinth);
    }

    ra *= rpd;
    dec *= rpd;
    w *= rpd;
    dra *= rpd;
    ddec *= rpd;
    dw *= rpd;

    w = d_mod(w, cspice_twopi());

    if !ra.is_finite()
        || !dec.is_finite()
        || !w.is_finite()
        || !dra.is_finite()
        || !ddec.is_finite()
        || !dw.is_finite()
    {
        return Err(BodyFrameError::NonFinite);
    }

    Ok(IauOrientationAngles {
        body,
        et_tdb_s,
        pole_ra_rad: ra,
        pole_dec_rad: dec,
        prime_meridian_rad: w,
        pole_ra_rate_rad_s: dra,
        pole_dec_rate_rad_s: ddec,
        prime_meridian_rate_rad_s: dw,
    })
}

/// Evaluate the ICRF-to-body-fixed [`BodyOrientation`] (rotation matrix and
/// time derivative) for `body` at `et_tdb_s` (TDB seconds past J2000).
///
/// The resulting 3x3 rotation and 3x3 rate match CSPICE `tipbod_c`, `tisbod_c`,
/// `pxform_c("J2000", "IAU_<BODY>", et)`, and `sxform_c("J2000", "IAU_<BODY>", et)`
/// on `pck00011.tpc` bit for bit.
///
/// # Example
///
/// ```
/// use sidereon_core::astro::body_frames::{
///     iau_orientation, BodyInertialPositionKm, IauBody,
/// };
///
/// let orient = iau_orientation(IauBody::Mars, 0.0)?;
/// let icrf = BodyInertialPositionKm::new(IauBody::Mars.naif_id(), [3396.19, 0.0, 0.0])?;
/// let fixed = orient.icrf_to_body_fixed_position(icrf)?;
/// let round_trip = orient.body_fixed_to_icrf_position(fixed)?;
/// assert!((round_trip.position_km[0] - icrf.position_km[0]).abs() < 1.0e-12);
/// # Ok::<(), sidereon_core::astro::body_frames::BodyFrameError>(())
/// ```
pub fn iau_orientation(body: IauBody, et_tdb_s: f64) -> Result<BodyOrientation, BodyFrameError> {
    let angles = iau_orientation_angles(body, et_tdb_s)?;
    let orient = angles.to_orientation();
    for row in orient
        .rotation_icrf_to_fixed
        .iter()
        .chain(orient.rotation_rate_icrf_to_fixed.iter())
    {
        if !row.iter().all(|v| v.is_finite()) {
            return Err(BodyFrameError::NonFinite);
        }
    }
    Ok(orient)
}

/// Look up `naif_body_id` in [`IauBody`] and evaluate [`iau_orientation`].
pub fn iau_orientation_by_naif_id(
    naif_body_id: i32,
    et_tdb_s: f64,
) -> Result<BodyOrientation, BodyFrameError> {
    let body = IauBody::from_naif_id(naif_body_id).ok_or(BodyFrameError::UnknownBody {
        naif_id: naif_body_id,
    })?;
    iau_orientation(body, et_tdb_s)
}

#[inline]
fn dot_slice(coeffs: &[f64], basis: &[f64]) -> f64 {
    let mut sum = 0.0;
    for i in 0..coeffs.len() {
        sum += coeffs[i] * basis[i];
    }
    sum
}
