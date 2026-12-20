//! Tectonic plate motion models for dynamic-epoch terrestrial coordinates.
//!
//! Implements the published rigid-plate Euler rotation models:
//!
//! - **ITRF2014-PMM**: Z. Altamimi, L. Métivier, P. Rebischung, H. Rouby, and
//!   X. Collilieux (2017), *"ITRF2014 plate motion model"*, Geophysical Journal
//!   International, 209(3), 1906–1912, doi:10.1093/gji/ggx136, **Table 1**
//!   (11 plates, 297 sites, no origin-rate bias).
//! - **ITRF2020-PMM**: Z. Altamimi, L. Métivier, P. Rebischung, X. Collilieux,
//!   K. Chanard, and J. Barnéoud (2023), *"ITRF2020 plate motion model"*,
//!   Geophysical Research Letters, 50(24), e2023GL106373,
//!   doi:10.1029/2023GL106373, **Table 1** (13 plates, 518 sites) and **Table 2**
//!   (3D origin-rate bias `[0.37, 0.35, 0.74]` mm/yr).
//!
//! # Validity limits
//!
//! - **Not valid in deforming zones**: rigid-plate rotation models apply only
//!   to stable plate interiors and are not valid in plate-boundary or
//!   intraplate deforming zones, active fault zones, post-seismic relaxation
//!   regions, or Glacial Isostatic Adjustment (GIA) regions.
//! - **Not valid for vertical motion**: plate motion models represent
//!   horizontal rigid-plate rotation only and do not model vertical crustal
//!   motion. In `ITRF2020-PMM`, adding the Table 2 origin-rate bias induces an
//!   artifactual local vertical velocity component (up to ~0.9 mm/yr) that
//!   Altamimi et al. (2023), Section 5 recommend discarding.
//! - **Explicit plate selection**: callers always name the [`TectonicPlate`]
//!   explicitly; this module never guesses a plate from coordinates.

use core::fmt;
use core::str::FromStr;

use crate::astro::frames::transforms::itrs_to_geodetic_compute;
use crate::astro::math::dyadic::add_span_sum_products;
use crate::dop;

use super::{
    invalid_input, transform, validate_epoch, FrameCatalogError, HelmertRates, TerrestrialFrame,
    TerrestrialPositionM, TerrestrialState, TerrestrialVelocityMPerYear,
};

const PROJ_DEG_TO_RAD: f64 = core::f64::consts::PI / 180.0;
const PROJ_ARCSEC_TO_RAD: f64 = PROJ_DEG_TO_RAD / 3600.0;

const ITRF2014_PROVENANCE: &str =
    "Altamimi et al. (2017), Geophys. J. Int. 209(3), 1906-1912, doi:10.1093/gji/ggx136, Table 1";
const ITRF2020_TABLE1_PROVENANCE: &str =
    "Altamimi et al. (2023), Geophys. Res. Lett. 50(24), e2023GL106373, doi:10.1029/2023GL106373, Table 1";
const ITRF2020_TABLE2_PROVENANCE: &str =
    "Altamimi et al. (2023), Geophys. Res. Lett. 50(24), e2023GL106373, doi:10.1029/2023GL106373, Table 2";
const ITRF2020_COMBINED_PROVENANCE: &str =
    "Altamimi et al. (2023), Geophys. Res. Lett. 50(24), e2023GL106373, doi:10.1029/2023GL106373, Tables 1 and 2";

/// Named tectonic plate covered by the published ITRF plate motion models.
///
/// Plate selection is always explicit by name or four-letter ITRF code (such as
/// `"EURA"` or `"NOAM"`); coordinates are never used to guess a plate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum TectonicPlate {
    /// Amuria (`AMUR`, defined in ITRF2020-PMM only).
    Amuria,
    /// Antarctica (`ANTA`).
    Antarctica,
    /// Arabia (`ARAB`).
    Arabia,
    /// Australia (`AUST`).
    Australia,
    /// Caribbean (`CARB`, defined in ITRF2020-PMM only).
    Caribbean,
    /// Eurasia (`EURA`).
    Eurasia,
    /// India (`INDI`).
    India,
    /// Nazca (`NAZC`).
    Nazca,
    /// North America (`NOAM`).
    NorthAmerica,
    /// Nubia (`NUBI`).
    Nubia,
    /// Pacific (`PCFC`).
    Pacific,
    /// South America (`SOAM`).
    SouthAmerica,
    /// Somalia (`SOMA`).
    Somalia,
}

impl TectonicPlate {
    /// Four-letter ITRF / PROJ plate code (for example `"EURA"` or `"NOAM"`).
    pub const fn code(self) -> &'static str {
        match self {
            Self::Amuria => "AMUR",
            Self::Antarctica => "ANTA",
            Self::Arabia => "ARAB",
            Self::Australia => "AUST",
            Self::Caribbean => "CARB",
            Self::Eurasia => "EURA",
            Self::India => "INDI",
            Self::Nazca => "NAZC",
            Self::NorthAmerica => "NOAM",
            Self::Nubia => "NUBI",
            Self::Pacific => "PCFC",
            Self::SouthAmerica => "SOAM",
            Self::Somalia => "SOMA",
        }
    }

    /// English name of the tectonic plate.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Amuria => "Amuria",
            Self::Antarctica => "Antarctica",
            Self::Arabia => "Arabia",
            Self::Australia => "Australia",
            Self::Caribbean => "Caribbean",
            Self::Eurasia => "Eurasia",
            Self::India => "India",
            Self::Nazca => "Nazca",
            Self::NorthAmerica => "North America",
            Self::Nubia => "Nubia",
            Self::Pacific => "Pacific",
            Self::SouthAmerica => "South America",
            Self::Somalia => "Somalia",
        }
    }

    /// Look up a tectonic plate by its four-letter ITRF code or English name
    /// (ASCII case-insensitive; ignores leading/trailing whitespace and spaces,
    /// hyphens, or underscores between words).
    pub fn from_name(name: &str) -> Option<Self> {
        let mut normalized = [0u8; 32];
        let mut len = 0usize;
        for b in name.trim().bytes() {
            if b == b' ' || b == b'_' || b == b'-' {
                continue;
            }
            if len >= normalized.len() {
                return None;
            }
            normalized[len] = b.to_ascii_lowercase();
            len += 1;
        }
        match &normalized[..len] {
            b"amur" | b"amuria" | b"amurian" => Some(Self::Amuria),
            b"anta" | b"antarctica" | b"antarctic" => Some(Self::Antarctica),
            b"arab" | b"arabia" | b"arabian" => Some(Self::Arabia),
            b"aust" | b"australia" | b"australian" => Some(Self::Australia),
            b"carb" | b"caribbean" => Some(Self::Caribbean),
            b"eura" | b"eurasia" | b"eurasian" => Some(Self::Eurasia),
            b"indi" | b"india" | b"indian" => Some(Self::India),
            b"nazc" | b"nazca" => Some(Self::Nazca),
            b"noam" | b"northamerica" | b"northamerican" => Some(Self::NorthAmerica),
            b"nubi" | b"nubia" | b"nubian" => Some(Self::Nubia),
            b"pcfc" | b"pacific" => Some(Self::Pacific),
            b"soam" | b"southamerica" | b"southamerican" => Some(Self::SouthAmerica),
            b"soma" | b"somalia" | b"somalian" => Some(Self::Somalia),
            _ => None,
        }
    }
}

impl fmt::Display for TectonicPlate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.code())
    }
}

impl FromStr for TectonicPlate {
    type Err = FrameCatalogError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::from_name(s).ok_or(invalid_input(
            "plate",
            "unknown tectonic plate name or code",
        ))
    }
}

/// Published tectonic plate motion model.
///
/// Rigid-plate models are valid only on stable plate interiors for horizontal
/// motion; they are not valid in deforming zones or for vertical motion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum PlateMotionModel {
    /// ITRF2014-PMM (Altamimi et al., 2017, Table 1): 11 plates, no origin-rate bias.
    ///
    /// Matches PROJ's `ITRF2014:<PLATE>` Helmert rate definitions bit for bit.
    Itrf2014Pmm,
    /// ITRF2020-PMM (Altamimi et al., 2023, Tables 1 and 2): 13 plates plus the
    /// 3D origin-rate bias `[0.37, 0.35, 0.74]` mm/yr.
    ///
    /// Matches PROJ's `ITRF2020:<PLATE>_T` Helmert rate definitions bit for bit.
    /// Per Altamimi et al. (2023), Section 5, including the origin-rate bias
    /// ensures consistency with ITRF2020 horizontal velocities, while its
    /// artifactual local vertical component should be discarded.
    Itrf2020Pmm,
    /// ITRF2020-PMM rotation poles only (Altamimi et al., 2023, Table 1):
    /// 13 plates without the Table 2 origin-rate bias.
    ///
    /// Matches PROJ's `ITRF2020:<PLATE>` Helmert rate definitions bit for bit.
    Itrf2020PmmRotationOnly,
}

impl PlateMotionModel {
    /// Terrestrial reference frame realization in which this plate model is defined.
    pub const fn reference_frame(self) -> TerrestrialFrame {
        match self {
            Self::Itrf2014Pmm => TerrestrialFrame::Itrf2014,
            Self::Itrf2020Pmm | Self::Itrf2020PmmRotationOnly => TerrestrialFrame::Itrf2020,
        }
    }

    /// Return all published plate rotation poles belonging to this model.
    pub const fn poles(self) -> &'static [PlateRotationPole] {
        plate_motion_poles(self)
    }

    /// Look up the published rotation pole for `plate` in this model.
    pub fn pole(self, plate: TectonicPlate) -> Option<&'static PlateRotationPole> {
        plate_rotation_pole(plate, self)
    }

    /// Return the published origin-rate bias accompanying this model, if any.
    pub const fn origin_rate_bias(self) -> Option<OriginRateBias> {
        plate_motion_origin_rate_bias(self)
    }

    /// Published paper citation and table number(s) for this model.
    pub const fn provenance(self) -> &'static str {
        match self {
            Self::Itrf2014Pmm => ITRF2014_PROVENANCE,
            Self::Itrf2020Pmm => ITRF2020_COMBINED_PROVENANCE,
            Self::Itrf2020PmmRotationOnly => ITRF2020_TABLE1_PROVENANCE,
        }
    }
}

impl fmt::Display for PlateMotionModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Itrf2014Pmm => f.write_str("ITRF2014-PMM"),
            Self::Itrf2020Pmm => f.write_str("ITRF2020-PMM"),
            Self::Itrf2020PmmRotationOnly => f.write_str("ITRF2020-PMM (rotation only)"),
        }
    }
}

/// Published 3D origin-rate bias (translation rate) accompanying a plate motion model.
///
/// Quoted from Altamimi et al. (2023), Table 2 for `ITRF2020-PMM`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct OriginRateBias {
    /// Translation rate `[Tx_dot, Ty_dot, Tz_dot]` in millimetres per year.
    pub translation_mm_per_year: [f64; 3],
    /// Formal 1-sigma uncertainties `[sigma_Tx, sigma_Ty, sigma_Tz]` in
    /// millimetres per year.
    pub translation_sigma_mm_per_year: [f64; 3],
    /// Published paper and table number supplying this entry.
    pub provenance: &'static str,
    translation_m_per_year: [f64; 3],
}

impl OriginRateBias {
    /// Translation rate `[Tx_dot, Ty_dot, Tz_dot]` in metres per year, using
    /// the exact decimal metre-per-year values carried by PROJ.
    pub const fn translation_m_per_year(&self) -> [f64; 3] {
        self.translation_m_per_year
    }
}

/// Published Euler rotation pole for one tectonic plate.
///
/// Angular velocity components `[wx, wy, wz]`, 1-sigma uncertainties, angular
/// rate magnitude `omega`, site count `N_S`, and post-fit horizontal WRMS
/// residuals are quoted directly from Table 1 of Altamimi et al. (2017) or
/// Table 1 of Altamimi et al. (2023).
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct PlateRotationPole {
    /// Tectonic plate identifier.
    pub plate: TectonicPlate,
    /// Plate motion model that defines this entry.
    pub model: PlateMotionModel,
    /// Number of geodetic sites (`N_S`) used in the published adjustment.
    pub site_count: usize,
    /// Cartesian angular velocity `[wx, wy, wz]` in milliarcseconds per year.
    pub omega_mas_per_year: [f64; 3],
    /// Formal 1-sigma uncertainties `[sigma_wx, sigma_wy, sigma_wz]` in
    /// milliarcseconds per year.
    pub omega_sigma_mas_per_year: [f64; 3],
    /// Published angular rate magnitude `omega` in degrees per million years.
    pub angular_rate_deg_per_myr: f64,
    /// Formal 1-sigma uncertainty of `angular_rate_deg_per_myr` in degrees per
    /// million years.
    pub angular_rate_sigma_deg_per_myr: f64,
    /// Post-fit horizontal residual WRMS `[east, north]` in millimetres per year.
    pub residual_wrms_en_mm_per_year: [f64; 2],
    /// Published paper and table number supplying this entry.
    pub provenance: &'static str,
    omega_arcsec_per_year: [f64; 3],
}

impl PlateRotationPole {
    /// Cartesian angular velocity `[wx, wy, wz]` in radians per year, using
    /// PROJ's `arcsec/yr * ((pi / 180) / 3600)` conversion.
    pub const fn omega_rad_per_year(&self) -> [f64; 3] {
        [
            self.omega_arcsec_per_year[0] * PROJ_ARCSEC_TO_RAD,
            self.omega_arcsec_per_year[1] * PROJ_ARCSEC_TO_RAD,
            self.omega_arcsec_per_year[2] * PROJ_ARCSEC_TO_RAD,
        ]
    }

    /// Express this plate model entry as [`HelmertRates`] (position-vector
    /// convention: zero scale rate, rotation rates equal to `omega_mas_per_year`,
    /// and translation rates equal to the model's origin-rate bias when present).
    pub const fn helmert_rates(&self) -> HelmertRates {
        let translation_mm_per_year = match self.model.origin_rate_bias() {
            Some(orb) => orb.translation_mm_per_year,
            None => [0.0, 0.0, 0.0],
        };
        HelmertRates {
            translation_mm_per_year,
            scale_ppb_per_year: 0.0,
            rotation_mas_per_year: self.omega_mas_per_year,
        }
    }
}

/// Cartesian displacement between two epochs in a terrestrial frame, in metres.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct TerrestrialDisplacementM {
    /// Geocentric X displacement in metres.
    pub dx_m: f64,
    /// Geocentric Y displacement in metres.
    pub dy_m: f64,
    /// Geocentric Z displacement in metres.
    pub dz_m: f64,
}

impl TerrestrialDisplacementM {
    /// Construct a finite Cartesian displacement in metres.
    pub const fn new(dx_m: f64, dy_m: f64, dz_m: f64) -> Result<Self, FrameCatalogError> {
        if !dx_m.is_finite() {
            return Err(invalid_input("dx_m", "must be finite"));
        }
        if !dy_m.is_finite() {
            return Err(invalid_input("dy_m", "must be finite"));
        }
        if !dz_m.is_finite() {
            return Err(invalid_input("dz_m", "must be finite"));
        }
        Ok(Self { dx_m, dy_m, dz_m })
    }

    /// Return the Cartesian displacement components as `[dx, dy, dz]` metres.
    pub const fn as_array(self) -> [f64; 3] {
        [self.dx_m, self.dy_m, self.dz_m]
    }
}

/// Local WGS84 geodetic East-North-Up velocity predicted by a plate motion model,
/// in metres per year.
///
/// Plate motion models represent horizontal rigid-plate motion only and are not
/// valid for vertical motion. For [`PlateMotionModel::Itrf2020Pmm`],
/// [`up_m_per_year`](Self::up_m_per_year) is the artifactual vertical projection
/// of the Table 2 origin-rate bias (up to ~0.9 mm/yr) and should be discarded
/// per Altamimi et al. (2023), Section 5.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct PlateVelocityEnu {
    /// Local east velocity in metres per year.
    pub east_m_per_year: f64,
    /// Local north velocity in metres per year.
    pub north_m_per_year: f64,
    /// Local up velocity in metres per year (artifactual for ITRF2020-PMM ORB;
    /// plate models do not model vertical crustal motion).
    pub up_m_per_year: f64,
}

impl PlateVelocityEnu {
    /// Return the local velocity components as `[east, north, up]` metres per year.
    pub const fn as_array(self) -> [f64; 3] {
        [
            self.east_m_per_year,
            self.north_m_per_year,
            self.up_m_per_year,
        ]
    }
}

/// Published Origin Rate Bias for `ITRF2020-PMM` (Altamimi et al., 2023, Table 2).
pub const ITRF2020_PMM_ORIGIN_RATE_BIAS: OriginRateBias = OriginRateBias {
    translation_mm_per_year: [0.37, 0.35, 0.74],
    translation_sigma_mm_per_year: [0.08, 0.10, 0.09],
    provenance: ITRF2020_TABLE2_PROVENANCE,
    translation_m_per_year: [0.000_37, 0.000_35, 0.000_74],
};

/// Published `ITRF2014-PMM` absolute plate rotation poles (Altamimi et al., 2017, Table 1).
pub const ITRF2014_PMM_POLES: &[PlateRotationPole] = &[
    PlateRotationPole {
        plate: TectonicPlate::Antarctica,
        model: PlateMotionModel::Itrf2014Pmm,
        site_count: 7,
        omega_mas_per_year: [-0.248, -0.324, 0.675],
        omega_sigma_mas_per_year: [0.004, 0.004, 0.008],
        angular_rate_deg_per_myr: 0.219,
        angular_rate_sigma_deg_per_myr: 0.002,
        residual_wrms_en_mm_per_year: [0.20, 0.16],
        provenance: ITRF2014_PROVENANCE,
        omega_arcsec_per_year: [-0.000_248, -0.000_324, 0.000_675],
    },
    PlateRotationPole {
        plate: TectonicPlate::Arabia,
        model: PlateMotionModel::Itrf2014Pmm,
        site_count: 5,
        omega_mas_per_year: [1.154, -0.136, 1.444],
        omega_sigma_mas_per_year: [0.020, 0.022, 0.014],
        angular_rate_deg_per_myr: 0.515,
        angular_rate_sigma_deg_per_myr: 0.006,
        residual_wrms_en_mm_per_year: [0.36, 0.43],
        provenance: ITRF2014_PROVENANCE,
        omega_arcsec_per_year: [0.001_154, -0.000_136, 0.001_444],
    },
    PlateRotationPole {
        plate: TectonicPlate::Australia,
        model: PlateMotionModel::Itrf2014Pmm,
        site_count: 36,
        omega_mas_per_year: [1.510, 1.182, 1.215],
        omega_sigma_mas_per_year: [0.004, 0.004, 0.004],
        angular_rate_deg_per_myr: 0.631,
        angular_rate_sigma_deg_per_myr: 0.001,
        residual_wrms_en_mm_per_year: [0.24, 0.20],
        provenance: ITRF2014_PROVENANCE,
        omega_arcsec_per_year: [0.001_510, 0.001_182, 0.001_215],
    },
    PlateRotationPole {
        plate: TectonicPlate::Eurasia,
        model: PlateMotionModel::Itrf2014Pmm,
        site_count: 97,
        omega_mas_per_year: [-0.085, -0.531, 0.770],
        omega_sigma_mas_per_year: [0.004, 0.002, 0.005],
        angular_rate_deg_per_myr: 0.261,
        angular_rate_sigma_deg_per_myr: 0.001,
        residual_wrms_en_mm_per_year: [0.23, 0.19],
        provenance: ITRF2014_PROVENANCE,
        omega_arcsec_per_year: [-0.000_085, -0.000_531, 0.000_770],
    },
    PlateRotationPole {
        plate: TectonicPlate::India,
        model: PlateMotionModel::Itrf2014Pmm,
        site_count: 3,
        omega_mas_per_year: [1.154, -0.005, 1.454],
        omega_sigma_mas_per_year: [0.027, 0.117, 0.035],
        angular_rate_deg_per_myr: 0.516,
        angular_rate_sigma_deg_per_myr: 0.012,
        residual_wrms_en_mm_per_year: [0.21, 0.21],
        provenance: ITRF2014_PROVENANCE,
        omega_arcsec_per_year: [0.001_154, -0.000_005, 0.001_454],
    },
    PlateRotationPole {
        plate: TectonicPlate::Nazca,
        model: PlateMotionModel::Itrf2014Pmm,
        site_count: 2,
        omega_mas_per_year: [-0.333, -1.544, 1.623],
        omega_sigma_mas_per_year: [0.006, 0.015, 0.007],
        angular_rate_deg_per_myr: 0.629,
        angular_rate_sigma_deg_per_myr: 0.002,
        residual_wrms_en_mm_per_year: [0.13, 0.19],
        provenance: ITRF2014_PROVENANCE,
        omega_arcsec_per_year: [-0.000_333, -0.001_544, 0.001_623],
    },
    PlateRotationPole {
        plate: TectonicPlate::NorthAmerica,
        model: PlateMotionModel::Itrf2014Pmm,
        site_count: 72,
        omega_mas_per_year: [0.024, -0.694, -0.063],
        omega_sigma_mas_per_year: [0.002, 0.005, 0.004],
        angular_rate_deg_per_myr: 0.194,
        angular_rate_sigma_deg_per_myr: 0.001,
        residual_wrms_en_mm_per_year: [0.23, 0.28],
        provenance: ITRF2014_PROVENANCE,
        omega_arcsec_per_year: [0.000_024, -0.000_694, -0.000_063],
    },
    PlateRotationPole {
        plate: TectonicPlate::Nubia,
        model: PlateMotionModel::Itrf2014Pmm,
        site_count: 24,
        omega_mas_per_year: [0.099, -0.614, 0.733],
        omega_sigma_mas_per_year: [0.004, 0.003, 0.003],
        angular_rate_deg_per_myr: 0.267,
        angular_rate_sigma_deg_per_myr: 0.001,
        residual_wrms_en_mm_per_year: [0.28, 0.36],
        provenance: ITRF2014_PROVENANCE,
        omega_arcsec_per_year: [0.000_099, -0.000_614, 0.000_733],
    },
    PlateRotationPole {
        plate: TectonicPlate::Pacific,
        model: PlateMotionModel::Itrf2014Pmm,
        site_count: 18,
        omega_mas_per_year: [-0.409, 1.047, -2.169],
        omega_sigma_mas_per_year: [0.003, 0.004, 0.004],
        angular_rate_deg_per_myr: 0.679,
        angular_rate_sigma_deg_per_myr: 0.001,
        residual_wrms_en_mm_per_year: [0.36, 0.31],
        provenance: ITRF2014_PROVENANCE,
        omega_arcsec_per_year: [-0.000_409, 0.001_047, -0.002_169],
    },
    PlateRotationPole {
        plate: TectonicPlate::SouthAmerica,
        model: PlateMotionModel::Itrf2014Pmm,
        site_count: 30,
        omega_mas_per_year: [-0.270, -0.301, -0.140],
        omega_sigma_mas_per_year: [0.006, 0.006, 0.003],
        angular_rate_deg_per_myr: 0.119,
        angular_rate_sigma_deg_per_myr: 0.001,
        residual_wrms_en_mm_per_year: [0.34, 0.35],
        provenance: ITRF2014_PROVENANCE,
        omega_arcsec_per_year: [-0.000_270, -0.000_301, -0.000_140],
    },
    PlateRotationPole {
        plate: TectonicPlate::Somalia,
        model: PlateMotionModel::Itrf2014Pmm,
        site_count: 3,
        omega_mas_per_year: [-0.121, -0.794, 0.884],
        omega_sigma_mas_per_year: [0.035, 0.034, 0.008],
        angular_rate_deg_per_myr: 0.332,
        angular_rate_sigma_deg_per_myr: 0.008,
        residual_wrms_en_mm_per_year: [0.32, 0.30],
        provenance: ITRF2014_PROVENANCE,
        omega_arcsec_per_year: [-0.000_121, -0.000_794, 0.000_884],
    },
];

macro_rules! itrf2020_poles_table {
    ($model:expr) => {
        &[
            PlateRotationPole {
                plate: TectonicPlate::Amuria,
                model: $model,
                site_count: 3,
                omega_mas_per_year: [-0.131, -0.551, 0.837],
                omega_sigma_mas_per_year: [0.009, 0.014, 0.015],
                angular_rate_deg_per_myr: 0.281,
                angular_rate_sigma_deg_per_myr: 0.002,
                residual_wrms_en_mm_per_year: [0.17, 0.18],
                provenance: ITRF2020_TABLE1_PROVENANCE,
                omega_arcsec_per_year: [-0.000_131, -0.000_551, 0.000_837],
            },
            PlateRotationPole {
                plate: TectonicPlate::Antarctica,
                model: $model,
                site_count: 15,
                omega_mas_per_year: [-0.269, -0.312, 0.678],
                omega_sigma_mas_per_year: [0.003, 0.003, 0.004],
                angular_rate_deg_per_myr: 0.220,
                angular_rate_sigma_deg_per_myr: 0.001,
                residual_wrms_en_mm_per_year: [0.16, 0.24],
                provenance: ITRF2020_TABLE1_PROVENANCE,
                omega_arcsec_per_year: [-0.000_269, -0.000_312, 0.000_678],
            },
            PlateRotationPole {
                plate: TectonicPlate::Arabia,
                model: $model,
                site_count: 3,
                omega_mas_per_year: [1.129, -0.146, 1.438],
                omega_sigma_mas_per_year: [0.025, 0.027, 0.016],
                angular_rate_deg_per_myr: 0.509,
                angular_rate_sigma_deg_per_myr: 0.007,
                residual_wrms_en_mm_per_year: [0.15, 0.11],
                provenance: ITRF2020_TABLE1_PROVENANCE,
                omega_arcsec_per_year: [0.001_129, -0.000_146, 0.001_438],
            },
            PlateRotationPole {
                plate: TectonicPlate::Australia,
                model: $model,
                site_count: 118,
                omega_mas_per_year: [1.487, 1.175, 1.223],
                omega_sigma_mas_per_year: [0.003, 0.003, 0.003],
                angular_rate_deg_per_myr: 0.627,
                angular_rate_sigma_deg_per_myr: 0.001,
                residual_wrms_en_mm_per_year: [0.19, 0.17],
                provenance: ITRF2020_TABLE1_PROVENANCE,
                omega_arcsec_per_year: [0.001_487, 0.001_175, 0.001_223],
            },
            PlateRotationPole {
                plate: TectonicPlate::Caribbean,
                model: $model,
                site_count: 5,
                omega_mas_per_year: [0.207, -1.422, 0.726],
                omega_sigma_mas_per_year: [0.076, 0.174, 0.061],
                angular_rate_deg_per_myr: 0.447,
                angular_rate_sigma_deg_per_myr: 0.053,
                residual_wrms_en_mm_per_year: [0.18, 0.56],
                provenance: ITRF2020_TABLE1_PROVENANCE,
                omega_arcsec_per_year: [0.000_207, -0.001_422, 0.000_726],
            },
            PlateRotationPole {
                plate: TectonicPlate::Eurasia,
                model: $model,
                site_count: 143,
                omega_mas_per_year: [-0.085, -0.519, 0.753],
                omega_sigma_mas_per_year: [0.003, 0.003, 0.003],
                angular_rate_deg_per_myr: 0.255,
                angular_rate_sigma_deg_per_myr: 0.001,
                residual_wrms_en_mm_per_year: [0.19, 0.21],
                provenance: ITRF2020_TABLE1_PROVENANCE,
                omega_arcsec_per_year: [-0.000_085, -0.000_519, 0.000_753],
            },
            PlateRotationPole {
                plate: TectonicPlate::India,
                model: $model,
                site_count: 4,
                omega_mas_per_year: [1.137, 0.013, 1.444],
                omega_sigma_mas_per_year: [0.008, 0.040, 0.016],
                angular_rate_deg_per_myr: 0.511,
                angular_rate_sigma_deg_per_myr: 0.005,
                residual_wrms_en_mm_per_year: [0.41, 0.33],
                provenance: ITRF2020_TABLE1_PROVENANCE,
                omega_arcsec_per_year: [0.001_137, 0.000_013, 0.001_444],
            },
            PlateRotationPole {
                plate: TectonicPlate::Nazca,
                model: $model,
                site_count: 3,
                omega_mas_per_year: [-0.327, -1.561, 1.605],
                omega_sigma_mas_per_year: [0.006, 0.018, 0.008],
                angular_rate_deg_per_myr: 0.629,
                angular_rate_sigma_deg_per_myr: 0.003,
                residual_wrms_en_mm_per_year: [0.05, 0.10],
                provenance: ITRF2020_TABLE1_PROVENANCE,
                omega_arcsec_per_year: [-0.000_327, -0.001_561, 0.001_605],
            },
            PlateRotationPole {
                plate: TectonicPlate::NorthAmerica,
                model: $model,
                site_count: 108,
                omega_mas_per_year: [0.045, -0.666, -0.098],
                omega_sigma_mas_per_year: [0.003, 0.003, 0.003],
                angular_rate_deg_per_myr: 0.187,
                angular_rate_sigma_deg_per_myr: 0.001,
                residual_wrms_en_mm_per_year: [0.23, 0.31],
                provenance: ITRF2020_TABLE1_PROVENANCE,
                omega_arcsec_per_year: [0.000_045, -0.000_666, -0.000_098],
            },
            PlateRotationPole {
                plate: TectonicPlate::Nubia,
                model: $model,
                site_count: 31,
                omega_mas_per_year: [0.090, -0.585, 0.717],
                omega_sigma_mas_per_year: [0.003, 0.003, 0.004],
                angular_rate_deg_per_myr: 0.258,
                angular_rate_sigma_deg_per_myr: 0.001,
                residual_wrms_en_mm_per_year: [0.18, 0.21],
                provenance: ITRF2020_TABLE1_PROVENANCE,
                omega_arcsec_per_year: [0.000_090, -0.000_585, 0.000_717],
            },
            PlateRotationPole {
                plate: TectonicPlate::Pacific,
                model: $model,
                site_count: 20,
                omega_mas_per_year: [-0.404, 1.021, -2.154],
                omega_sigma_mas_per_year: [0.003, 0.003, 0.004],
                angular_rate_deg_per_myr: 0.672,
                angular_rate_sigma_deg_per_myr: 0.001,
                residual_wrms_en_mm_per_year: [0.32, 0.30],
                provenance: ITRF2020_TABLE1_PROVENANCE,
                omega_arcsec_per_year: [-0.000_404, 0.001_021, -0.002_154],
            },
            PlateRotationPole {
                plate: TectonicPlate::SouthAmerica,
                model: $model,
                site_count: 59,
                omega_mas_per_year: [-0.261, -0.282, -0.157],
                omega_sigma_mas_per_year: [0.004, 0.004, 0.003],
                angular_rate_deg_per_myr: 0.115,
                angular_rate_sigma_deg_per_myr: 0.001,
                residual_wrms_en_mm_per_year: [0.30, 0.29],
                provenance: ITRF2020_TABLE1_PROVENANCE,
                omega_arcsec_per_year: [-0.000_261, -0.000_282, -0.000_157],
            },
            PlateRotationPole {
                plate: TectonicPlate::Somalia,
                model: $model,
                site_count: 6,
                omega_mas_per_year: [-0.081, -0.719, 0.864],
                omega_sigma_mas_per_year: [0.014, 0.015, 0.005],
                angular_rate_deg_per_myr: 0.313,
                angular_rate_sigma_deg_per_myr: 0.004,
                residual_wrms_en_mm_per_year: [0.41, 0.21],
                provenance: ITRF2020_TABLE1_PROVENANCE,
                omega_arcsec_per_year: [-0.000_081, -0.000_719, 0.000_864],
            },
        ]
    };
}

/// Published `ITRF2020-PMM` absolute plate rotation poles (Altamimi et al., 2023, Table 1).
pub const ITRF2020_PMM_POLES: &[PlateRotationPole] =
    itrf2020_poles_table!(PlateMotionModel::Itrf2020Pmm);

const ITRF2020_PMM_ROTATION_ONLY_POLES: &[PlateRotationPole] =
    itrf2020_poles_table!(PlateMotionModel::Itrf2020PmmRotationOnly);

/// Return all published plate rotation poles for `model`.
pub const fn plate_motion_poles(model: PlateMotionModel) -> &'static [PlateRotationPole] {
    match model {
        PlateMotionModel::Itrf2014Pmm => ITRF2014_PMM_POLES,
        PlateMotionModel::Itrf2020Pmm => ITRF2020_PMM_POLES,
        PlateMotionModel::Itrf2020PmmRotationOnly => ITRF2020_PMM_ROTATION_ONLY_POLES,
    }
}

/// Look up the published rotation pole for `plate` in `model`.
pub fn plate_rotation_pole(
    plate: TectonicPlate,
    model: PlateMotionModel,
) -> Option<&'static PlateRotationPole> {
    plate_motion_poles(model)
        .iter()
        .find(|entry| entry.plate == plate)
}

/// Return the published origin-rate bias for `model`, or `None` when the model
/// has no origin-rate bias.
pub const fn plate_motion_origin_rate_bias(model: PlateMotionModel) -> Option<OriginRateBias> {
    match model {
        PlateMotionModel::Itrf2014Pmm | PlateMotionModel::Itrf2020PmmRotationOnly => None,
        PlateMotionModel::Itrf2020Pmm => Some(ITRF2020_PMM_ORIGIN_RATE_BIAS),
    }
}

fn require_pole(
    plate: TectonicPlate,
    model: PlateMotionModel,
) -> Result<&'static PlateRotationPole, FrameCatalogError> {
    plate_rotation_pole(plate, model).ok_or(invalid_input(
        "plate",
        "plate is not defined in the selected plate motion model",
    ))
}

fn model_translation_rate_m_per_year(model: PlateMotionModel) -> [f64; 3] {
    match plate_motion_origin_rate_bias(model) {
        Some(orb) => orb.translation_m_per_year(),
        None => [0.0, 0.0, 0.0],
    }
}

/// Compute the 3D Cartesian plate velocity `v = omega x r + T_dot` at `position`,
/// in metres per year.
///
/// The plate is chosen explicitly by name via `plate`. Rigid-plate models are
/// not valid in deforming zones or for vertical motion; for
/// [`PlateMotionModel::Itrf2020Pmm`], the Table 2 origin-rate bias `T_dot` is
/// included as recommended by Altamimi et al. (2023), Section 5.
///
/// # Examples
///
/// ```
/// use sidereon_core::frame_catalog::{
///     plate_velocity, PlateMotionModel, TectonicPlate, TerrestrialPositionM,
/// };
///
/// // Wettzell (WTZR), stable Eurasia interior.
/// let wtzr = TerrestrialPositionM::new(4_075_580.685, 931_853.662, 4_801_568.046)?;
/// let vel = plate_velocity(wtzr, TectonicPlate::Eurasia, PlateMotionModel::Itrf2020Pmm)?;
/// assert!((vel.vx_m_per_year + 0.015_7).abs() < 1.0e-3);
/// assert!((vel.vy_m_per_year - 0.017_0).abs() < 1.0e-3);
/// # Ok::<(), sidereon_core::frame_catalog::FrameCatalogError>(())
/// ```
pub fn plate_velocity(
    position: TerrestrialPositionM,
    plate: TectonicPlate,
    model: PlateMotionModel,
) -> Result<TerrestrialVelocityMPerYear, FrameCatalogError> {
    let position = TerrestrialPositionM::from_array(position.as_array())?;
    let pole = require_pole(plate, model)?;
    let [wx, wy, wz] = pole.omega_rad_per_year();
    let [tx, ty, tz] = model_translation_rate_m_per_year(model);
    let [x, y, z] = position.as_array();
    let vx = ((-wz) * y + wy * z) + tx;
    let vy = (wz * x + (-wx) * z) + ty;
    let vz = ((-wy) * x + wx * y) + tz;
    TerrestrialVelocityMPerYear::new(vx, vy, vz)
}

/// Compute the local WGS84 geodetic East-North-Up velocity predicted by a plate
/// motion model at `position`, in metres per year.
///
/// Plate motion models are valid only for horizontal motion on stable plate
/// interiors and are not valid in deforming zones or for vertical motion. For
/// [`PlateMotionModel::Itrf2020Pmm`], `up_m_per_year` reflects the artifactual
/// vertical projection of the Table 2 origin-rate bias and should be discarded
/// per Altamimi et al. (2023), Section 5.
///
/// Rejects the geocenter and polar axis (`x == 0 && y == 0`), where local East
/// and North directions are undefined.
///
/// # Examples
///
/// ```
/// use sidereon_core::frame_catalog::{
///     plate_velocity_enu, PlateMotionModel, TectonicPlate, TerrestrialPositionM,
/// };
///
/// // Alice Springs (ALIC), stable Australia interior (~32 mm/yr E, ~59 mm/yr N).
/// let alic = TerrestrialPositionM::new(-4_052_052.735, 4_212_835.980, -2_545_104.589)?;
/// let enu = plate_velocity_enu(alic, TectonicPlate::Australia, PlateMotionModel::Itrf2020Pmm)?;
/// assert!((enu.east_m_per_year - 0.031_9).abs() < 1.0e-3);
/// assert!((enu.north_m_per_year - 0.059_0).abs() < 1.0e-3);
/// # Ok::<(), sidereon_core::frame_catalog::FrameCatalogError>(())
/// ```
pub fn plate_velocity_enu(
    position: TerrestrialPositionM,
    plate: TectonicPlate,
    model: PlateMotionModel,
) -> Result<PlateVelocityEnu, FrameCatalogError> {
    let position = TerrestrialPositionM::from_array(position.as_array())?;
    if position.x_m == 0.0 && position.y_m == 0.0 {
        return Err(invalid_input(
            "position",
            if position.z_m == 0.0 {
                "local ENU basis is undefined at the geocenter"
            } else {
                "local ENU basis is undefined on the polar axis"
            },
        ));
    }
    let velocity = plate_velocity(position, plate, model)?;
    let (lat_rad, lon_rad) = geodetic_lat_lon_rad(position.x_m, position.y_m, position.z_m)?;
    let rot = dop::ecef_to_enu_rotation(lat_rad, lon_rad);
    let [vx, vy, vz] = velocity.as_array();
    let east_m_per_year = rot[0][0] * vx + rot[0][1] * vy + rot[0][2] * vz;
    let north_m_per_year = rot[1][0] * vx + rot[1][1] * vy + rot[1][2] * vz;
    let up_m_per_year = rot[2][0] * vx + rot[2][1] * vy + rot[2][2] * vz;
    if !(east_m_per_year.is_finite() && north_m_per_year.is_finite() && up_m_per_year.is_finite()) {
        return Err(invalid_input(
            "position",
            "projected ENU velocity is not finite",
        ));
    }
    Ok(PlateVelocityEnu {
        east_m_per_year,
        north_m_per_year,
        up_m_per_year,
    })
}

fn geodetic_lat_lon_rad(x_m: f64, y_m: f64, z_m: f64) -> Result<(f64, f64), FrameCatalogError> {
    let lon_rad = libm::atan2(y_m, x_m);
    if z_m == 0.0 {
        return Ok((0.0, lon_rad));
    }
    let scale = x_m.abs().max(y_m.abs()).max(z_m.abs());
    if scale >= 1.0e30 {
        // Above 1e30 m, the WGS84 normal-to-geocentric latitude offset
        // (<= a*e^2 / r < 5e-26 rad) is far below binary64 precision.
        let lat_rad = libm::atan2(z_m / scale, libm::hypot(x_m / scale, y_m / scale));
        return Ok((lat_rad, lon_rad));
    }
    if scale < 1.0e-100 {
        // Deep inside the WGS84 evolute with z != 0, the normal passes through
        // the nearest pole to within < 1e-104 rad.
        let lat_rad = core::f64::consts::FRAC_PI_2.copysign(z_m);
        return Ok((lat_rad, lon_rad));
    }
    let (lat_deg, _lon_deg, _alt_km) =
        itrs_to_geodetic_compute(x_m / 1000.0, y_m / 1000.0, z_m / 1000.0)
            .map_err(|_| invalid_input("position", "geodetic coordinates are undefined"))?;
    Ok((lat_deg.to_radians(), lon_rad))
}

/// Compute the 3D Cartesian tectonic displacement from `from_epoch_year` to
/// `to_epoch_year` at `position`, in metres.
///
/// Evaluates `(omega * dt) x r + T_dot * dt` directly without subtracting large
/// Earth-radius coordinates. Plate motion models are not valid in deforming
/// zones or for vertical motion.
///
/// # Examples
///
/// ```
/// use sidereon_core::frame_catalog::{
///     plate_displacement, PlateMotionModel, TectonicPlate, TerrestrialPositionM,
/// };
///
/// let wtzr = TerrestrialPositionM::new(4_075_580.685, 931_853.662, 4_801_568.046)?;
/// let disp = plate_displacement(
///     wtzr,
///     TectonicPlate::Eurasia,
///     PlateMotionModel::Itrf2014Pmm,
///     2010.0,
///     2020.0,
/// )?;
/// assert!((disp.dx_m + 0.158).abs() < 1.0e-3);
/// assert!((disp.dy_m - 0.172).abs() < 1.0e-3);
/// # Ok::<(), sidereon_core::frame_catalog::FrameCatalogError>(())
/// ```
pub fn plate_displacement(
    position: TerrestrialPositionM,
    plate: TectonicPlate,
    model: PlateMotionModel,
    from_epoch_year: f64,
    to_epoch_year: f64,
) -> Result<TerrestrialDisplacementM, FrameCatalogError> {
    validate_epoch(from_epoch_year)?;
    validate_epoch(to_epoch_year)?;
    let position = TerrestrialPositionM::from_array(position.as_array())?;
    let pole = require_pole(plate, model)?;
    let [wx, wy, wz] = pole.omega_rad_per_year();
    let [tx_dot, ty_dot, tz_dot] = model_translation_rate_m_per_year(model);
    let [x, y, z] = position.as_array();
    let dt = to_epoch_year - from_epoch_year;
    let (dx_m, dy_m, dz_m) = if dt.is_finite() {
        let rx = wx * dt;
        let ry = wy * dt;
        let rz = wz * dt;
        let tx = tx_dot * dt;
        let ty = ty_dot * dt;
        let tz = tz_dot * dt;
        let dx = ((-rz) * y + ry * z) + tx;
        let dy = (rz * x + (-rx) * z) + ty;
        let dz = ((-ry) * x + rx * y) + tz;
        (
            if dx.is_finite() {
                dx
            } else {
                exact_plate_component(0.0, from_epoch_year, to_epoch_year, -wz, y, wy, z, tx_dot)
            },
            if dy.is_finite() {
                dy
            } else {
                exact_plate_component(0.0, from_epoch_year, to_epoch_year, wz, x, -wx, z, ty_dot)
            },
            if dz.is_finite() {
                dz
            } else {
                exact_plate_component(0.0, from_epoch_year, to_epoch_year, -wy, x, wx, y, tz_dot)
            },
        )
    } else {
        (
            exact_plate_component(0.0, from_epoch_year, to_epoch_year, -wz, y, wy, z, tx_dot),
            exact_plate_component(0.0, from_epoch_year, to_epoch_year, wz, x, -wx, z, ty_dot),
            exact_plate_component(0.0, from_epoch_year, to_epoch_year, -wy, x, wx, y, tz_dot),
        )
    };
    TerrestrialDisplacementM::new(dx_m, dy_m, dz_m)
}

/// Move Earth-fixed Cartesian coordinates from `from_epoch_year` to
/// `to_epoch_year` within the model's reference frame using a published plate
/// motion model.
///
/// Uses PROJ's position-vector small-angle Helmert evaluation order, matching
/// PROJ's `ITRF2014:<PLATE>`, `ITRF2020:<PLATE>`, and `ITRF2020:<PLATE>_T`
/// transformations bit for bit.
///
/// Rigid-plate models are valid only on stable plate interiors for horizontal
/// motion; they are not valid in deforming zones or for vertical motion.
///
/// # Examples
///
/// ```
/// use sidereon_core::frame_catalog::{
///     propagate_position_on_plate, PlateMotionModel, TectonicPlate, TerrestrialPositionM,
/// };
///
/// let pos_2015 = TerrestrialPositionM::new(4_075_580.685, 931_853.662, 4_801_568.046)?;
/// let pos_2025 = propagate_position_on_plate(
///     pos_2015,
///     TectonicPlate::Eurasia,
///     PlateMotionModel::Itrf2014Pmm,
///     2015.0,
///     2025.0,
/// )?;
/// assert!((pos_2025.x_m - pos_2015.x_m + 0.158).abs() < 1.0e-3);
/// # Ok::<(), sidereon_core::frame_catalog::FrameCatalogError>(())
/// ```
pub fn propagate_position_on_plate(
    position: TerrestrialPositionM,
    plate: TectonicPlate,
    model: PlateMotionModel,
    from_epoch_year: f64,
    to_epoch_year: f64,
) -> Result<TerrestrialPositionM, FrameCatalogError> {
    validate_epoch(from_epoch_year)?;
    validate_epoch(to_epoch_year)?;
    let position = TerrestrialPositionM::from_array(position.as_array())?;
    let pole = require_pole(plate, model)?;
    let [wx, wy, wz] = pole.omega_rad_per_year();
    let [tx_dot, ty_dot, tz_dot] = model_translation_rate_m_per_year(model);
    let [x, y, z] = position.as_array();
    let dt = to_epoch_year - from_epoch_year;
    let (x_new, y_new, z_new) = if dt.is_finite() {
        let rx = wx * dt;
        let ry = wy * dt;
        let rz = wz * dt;
        let tx = tx_dot * dt;
        let ty = ty_dot * dt;
        let tz = tz_dot * dt;
        let xn = (1.0 * x + (-rz) * y + ry * z) + tx;
        let yn = (rz * x + 1.0 * y + (-rx) * z) + ty;
        let zn = ((-ry) * x + rx * y + 1.0 * z) + tz;
        (
            if xn.is_finite() {
                xn
            } else {
                exact_plate_component(x, from_epoch_year, to_epoch_year, -wz, y, wy, z, tx_dot)
            },
            if yn.is_finite() {
                yn
            } else {
                exact_plate_component(y, from_epoch_year, to_epoch_year, wz, x, -wx, z, ty_dot)
            },
            if zn.is_finite() {
                zn
            } else {
                exact_plate_component(z, from_epoch_year, to_epoch_year, -wy, x, wx, y, tz_dot)
            },
        )
    } else {
        (
            exact_plate_component(x, from_epoch_year, to_epoch_year, -wz, y, wy, z, tx_dot),
            exact_plate_component(y, from_epoch_year, to_epoch_year, wz, x, -wx, z, ty_dot),
            exact_plate_component(z, from_epoch_year, to_epoch_year, -wy, x, wx, y, tz_dot),
        )
    };
    TerrestrialPositionM::new(x_new, y_new, z_new)
}

#[allow(clippy::too_many_arguments)]
fn exact_plate_component(
    base: f64,
    from_epoch_year: f64,
    to_epoch_year: f64,
    omega_a: f64,
    coord_a: f64,
    omega_b: f64,
    coord_b: f64,
    trans_rate: f64,
) -> f64 {
    add_span_sum_products(
        base,
        from_epoch_year,
        to_epoch_year,
        [omega_a, omega_b, trans_rate],
        [coord_a, coord_b, 1.0],
    )
    .unwrap_or(f64::NAN)
}

/// Transform a Cartesian terrestrial coordinate from `(from, source_epoch_year)`
/// to `(to, target_epoch_year)` using a named tectonic plate and plate motion
/// model, composing with the catalog's published 14-parameter Helmert transforms.
///
/// Composition runs in three steps through [`PlateMotionModel::reference_frame`]:
/// 1. Transform `position` from `from` to `model.reference_frame()` at
///    `source_epoch_year` (identity when `from == model.reference_frame()`).
/// 2. Move the position within `model.reference_frame()` from
///    `source_epoch_year` to `target_epoch_year` with
///    [`propagate_position_on_plate`], and evaluate the model velocity at the
///    target position with [`plate_velocity`].
/// 3. Transform the moved position and model velocity from
///    `model.reference_frame()` to `to` at `target_epoch_year` (identity when
///    `to == model.reference_frame()`).
///
/// Routing through `model.reference_frame()` ensures plate-fixed realizations
/// such as [`TerrestrialFrame::Etrf2020`] do not double-count Eurasian plate
/// motion. Rigid-plate models are not valid in deforming zones or for vertical
/// motion.
///
/// # Examples
///
/// ```
/// use sidereon_core::frame_catalog::{
///     transform_between_epochs, PlateMotionModel, TectonicPlate, TerrestrialFrame,
///     TerrestrialPositionM,
/// };
///
/// // Move an ITRF2014 coordinate at 2010.0 to ITRF2020 at 2025.0 on Eurasia.
/// let wtzr = TerrestrialPositionM::new(4_075_580.685, 931_853.662, 4_801_568.046)?;
/// let state = transform_between_epochs(
///     wtzr,
///     TerrestrialFrame::Itrf2014,
///     2010.0,
///     TerrestrialFrame::Itrf2020,
///     2025.0,
///     TectonicPlate::Eurasia,
///     PlateMotionModel::Itrf2020Pmm,
/// )?;
/// assert!(state.velocity.is_some());
/// assert!((state.position.x_m - wtzr.x_m).abs() < 0.5);
/// # Ok::<(), sidereon_core::frame_catalog::FrameCatalogError>(())
/// ```
pub fn transform_between_epochs(
    position: TerrestrialPositionM,
    from: TerrestrialFrame,
    source_epoch_year: f64,
    to: TerrestrialFrame,
    target_epoch_year: f64,
    plate: TectonicPlate,
    model: PlateMotionModel,
) -> Result<TerrestrialState, FrameCatalogError> {
    validate_epoch(source_epoch_year)?;
    validate_epoch(target_epoch_year)?;
    let position = TerrestrialPositionM::from_array(position.as_array())?;
    let _ = require_pole(plate, model)?;
    let model_frame = model.reference_frame();

    let at_source = transform(position, None, from, model_frame, source_epoch_year)?;
    let moved = propagate_position_on_plate(
        at_source.position,
        plate,
        model,
        source_epoch_year,
        target_epoch_year,
    )?;
    let velocity_in_model = plate_velocity(moved, plate, model)?;
    transform(
        moved,
        Some(velocity_in_model),
        model_frame,
        to,
        target_epoch_year,
    )
}
