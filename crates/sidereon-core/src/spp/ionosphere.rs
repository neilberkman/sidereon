//! The broadcast ionosphere sets of a solve and the one each satellite takes.
//!
//! | System | Set | The set gives the delay on |
//! | --- | --- | --- |
//! | GPS, GLONASS, SBAS | GPS | L1 |
//! | BeiDou | BeiDou, otherwise GPS | B1I (BDS-SIS-ICD-B1I-3.0, 5.2.4.7), L1 for the GPS set |
//! | Galileo | NeQuick-G with `GAL`, otherwise GPS | the carrier, L1 for the GPS set |
//! | QZSS | QZSS inside the area the set is for, otherwise GPS | L1 (IS-QZSS-PNT-005, 5.9.3) |
//! | NavIC | NavIC of the L1 message inside the area it states, then of the L5 message inside the service area, otherwise GPS | L5 (IRNSS SPS ICD 1.1, 6.2.5.2 and appendix H; NavIC SPS ICD for L1 1.0, 6.2.2.6 and appendix H), L1 for the GPS set |
//!
//! The BeiDou set is evaluated with the geometry of its interface document, the others
//! as RTKLIB `ionmodel` does. The delay goes from that carrier to the satellite's by the
//! square of their ratio.

use std::borrow::Cow;
use std::ops::{Deref, DerefMut};

use super::{
    receive_epoch_gps_epoch, EphemerisSource, GalileoNequickCoeffs, KlobucharCoeffs, SolveInputs,
    SppError, SppInputErrorKind,
};
use crate::constants::{F_B1I_HZ, F_L1_HZ};
use crate::frame::Wgs84Geodetic;
use crate::id::{GnssSatelliteId, GnssSystem};
use crate::ionex::{beidou_klobuchar_b1i_m, klobuchar_unchecked, KlobucharParams};
use crate::sbas::SbasIonoGrid;

/// The area a broadcast Klobuchar set is for, by the geodetic position of the receiver.
/// The limits belong to the area.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct KlobucharArea {
    /// The least and the greatest longitude, degrees.
    pub longitude_deg: [f64; 2],
    /// The least and the greatest latitude, degrees.
    pub latitude_deg: [f64; 2],
}

impl KlobucharArea {
    /// The area between these longitudes and latitudes, each the least and the greatest
    /// in degrees.
    pub const fn new(longitude_deg: [f64; 2], latitude_deg: [f64; 2]) -> Self {
        Self {
            longitude_deg,
            latitude_deg,
        }
    }

    /// Whether `receiver` is in the area.
    pub fn contains(&self, receiver: Wgs84Geodetic) -> bool {
        let within = |[least, greatest]: [f64; 2], angle_rad: f64| {
            (least..=greatest).contains(&angle_rad.to_degrees())
        };
        within(self.latitude_deg, receiver.lat_rad) && within(self.longitude_deg, receiver.lon_rad)
    }
}

/// The Klobuchar set of the NavIC L1 message (`> ION I   L1NV KLOB`) with its area.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct NavicL1Klobuchar {
    /// The set, whose delay is that on L5.
    pub coefficients: KlobucharCoeffs,
    /// The area the message states for it.
    pub area: KlobucharArea,
}

impl NavicL1Klobuchar {
    /// A set for receivers in `area`.
    pub const fn new(coefficients: KlobucharCoeffs, area: KlobucharArea) -> Self {
        Self { coefficients, area }
    }
}

/// The areas of the sets that state none in their message.
const QZSS_WIDE_AREA: KlobucharArea = KlobucharArea::new([90.0, 180.0], [-60.0, 60.0]);
const QZSS_JAPAN_AREA: KlobucharArea = KlobucharArea::new([110.0, 160.0], [22.0, 50.0]);
const NAVIC_SERVICE_AREA: KlobucharArea = KlobucharArea::new([60.0, 105.0], [0.0, 40.0]);

/// The broadcast ionosphere coefficients a source states for one epoch
/// ([`EphemerisSource::broadcast_ionosphere_at_gpst_j2000_s`]).
///
/// A Klobuchar set of eight zeros counts as not stated.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[non_exhaustive]
pub struct BroadcastIonosphere {
    /// The GPS set (`GPSA`/`GPSB`).
    pub gps: Option<KlobucharCoeffs>,
    /// The BeiDou set (`BDSA`/`BDSB`), for the model of BDS-SIS-ICD-B1I-3.0, 5.2.4.7,
    /// whose delay is that on B1I.
    pub beidou: Option<KlobucharCoeffs>,
    /// The Galileo NeQuick-G coefficients (`GAL`).
    pub galileo: Option<GalileoNequickCoeffs>,
    /// The QZSS set for the wide area: receivers from 60° S to 60° N and from 90° E
    /// to 180° E (IS-QZSS-PNT-005, 5.9.3).
    pub qzss_wide_area: Option<KlobucharCoeffs>,
    /// The QZSS set for the area around Japan: receivers from 22° N to 50° N and from
    /// 110° E to 160° E (IS-QZSS-PNT-005, 5.9.3).
    pub qzss_japan_area: Option<KlobucharCoeffs>,
    /// The NavIC set, whose delay is that on L5, for receivers from the equator to
    /// 40° N and from 60° E to 105° E: the grid points IRNSS SPS ICD 1.1 lists for its
    /// service area (table 26).
    pub navic: Option<KlobucharCoeffs>,
    /// The NavIC set of the L1 message, whose delay is that on L5 too. Inside its area
    /// it is taken before [`navic`](Self::navic).
    pub navic_l1: Option<NavicL1Klobuchar>,
}

impl BroadcastIonosphere {
    /// Whether a set is stated. Eight zeros are not one.
    pub(crate) fn states_any(&self) -> bool {
        self.galileo.is_some()
            || stated_l1(self.navic_l1).is_some()
            || [
                self.gps,
                self.beidou,
                self.qzss_wide_area,
                self.qzss_japan_area,
                self.navic,
            ]
            .into_iter()
            .any(|set| stated(set).is_some())
    }

    /// These sets, and those of `other` where these state none.
    #[must_use]
    pub fn or(self, other: Self) -> Self {
        let first = |a: Option<KlobucharCoeffs>, b| stated(a).or(b);
        Self {
            gps: first(self.gps, other.gps),
            beidou: first(self.beidou, other.beidou),
            galileo: self.galileo.or(other.galileo),
            qzss_wide_area: first(self.qzss_wide_area, other.qzss_wide_area),
            qzss_japan_area: first(self.qzss_japan_area, other.qzss_japan_area),
            navic: first(self.navic, other.navic),
            navic_l1: stated_l1(self.navic_l1).or(other.navic_l1),
        }
    }
}

/// The ionosphere model a solution corrected the satellites of a system with
/// ([`ReceiverSolution::ionosphere_models`](super::ReceiverSolution::ionosphere_models)).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum AppliedIonosphere {
    /// The Klobuchar model with the GPS set, scaled from L1.
    GpsKlobuchar,
    /// The Klobuchar model of BDS-SIS-ICD-B1I-3.0, 5.2.4.7 with the BeiDou set, scaled
    /// from B1I.
    BeidouKlobuchar,
    /// NeQuick-G with the Galileo coefficients.
    NequickG,
    /// The Klobuchar model with the QZSS set for the wide area, scaled from L1.
    QzssWideAreaKlobuchar,
    /// The Klobuchar model with the QZSS set for the area around Japan, scaled from L1.
    QzssJapanAreaKlobuchar,
    /// The Klobuchar model with the NavIC set, scaled from L5.
    NavicKlobuchar,
    /// The SBAS ionosphere grid.
    SbasGrid,
}

/// The ionosphere correction the satellites of a system take.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum SppIonosphere<'a> {
    /// The Klobuchar model with a set that gives the delay on L1.
    Klobuchar(KlobucharCoeffs),
    /// The Klobuchar model with the BeiDou set, which gives the delay on B1I.
    BeidouKlobuchar(KlobucharCoeffs),
    /// The Klobuchar model with the QZSS set of the area the receiver is in, otherwise
    /// the GPS set.
    QzssKlobuchar {
        gps: KlobucharCoeffs,
        wide_area: Option<KlobucharCoeffs>,
        japan_area: Option<KlobucharCoeffs>,
    },
    /// The Klobuchar model with the NavIC set of the L1 message inside its area, with
    /// that of the L5 message inside the service area, otherwise with the GPS set.
    NavicKlobuchar {
        gps: KlobucharCoeffs,
        navic: Option<KlobucharCoeffs>,
        navic_l1: Option<NavicL1Klobuchar>,
    },
    /// NeQuick-G group delay from the Galileo effective-ionisation
    /// coefficients.
    NequickG(GalileoNequickCoeffs),
    /// Augmentation grid delay model.
    SbasGrid(&'a SbasIonoGrid),
}

impl SppIonosphere<'_> {
    /// The delay of the broadcast Klobuchar set for a receiver at `receiver`, in metres,
    /// and the carrier the delay is on, in hertz: RTKLIB `ionmodel`, and for the BeiDou
    /// set the model of BDS-SIS-ICD-B1I-3.0, 5.2.4.7. `None` for the other models.
    pub(crate) fn klobuchar_delay_m(
        &self,
        receiver: Wgs84Geodetic,
        az_rad: f64,
        el_rad: f64,
        gps_tow_s: f64,
    ) -> Option<(f64, f64)> {
        let (set, reference_hz) = self.klobuchar_at(receiver)?;
        let params = KlobucharParams {
            alpha: set.alpha,
            beta: set.beta,
        };
        let delay_m = if matches!(self, Self::BeidouKlobuchar(_)) {
            beidou_klobuchar_b1i_m(&params, receiver, az_rad, el_rad, gps_tow_s)
        } else {
            klobuchar_unchecked(&params, receiver, az_rad, el_rad, gps_tow_s, F_L1_HZ)
        };
        Some((delay_m, reference_hz))
    }

    /// The Klobuchar set for a receiver at `receiver` and the carrier its delay is on,
    /// in hertz. `None` for the other models.
    fn klobuchar_at(&self, receiver: Wgs84Geodetic) -> Option<(KlobucharCoeffs, f64)> {
        Some(match (*self, self.applied_at(receiver)) {
            (Self::Klobuchar(set), _) => (set, F_L1_HZ),
            (Self::BeidouKlobuchar(set), _) => (set, F_B1I_HZ),
            (
                Self::QzssKlobuchar {
                    japan_area: Some(set),
                    ..
                },
                AppliedIonosphere::QzssJapanAreaKlobuchar,
            )
            | (
                Self::QzssKlobuchar {
                    wide_area: Some(set),
                    ..
                },
                AppliedIonosphere::QzssWideAreaKlobuchar,
            )
            | (Self::QzssKlobuchar { gps: set, .. }, _) => (set, F_L1_HZ),
            (
                Self::NavicKlobuchar {
                    gps,
                    navic,
                    navic_l1,
                },
                _,
            ) => navic_set_at(navic, navic_l1, receiver)
                .map_or((gps, F_L1_HZ), |set| (set, navic_l5_hz())),
            (Self::NequickG(_) | Self::SbasGrid(_), _) => return None,
        })
    }

    /// The model for a receiver at `receiver`.
    pub(crate) fn applied_at(&self, receiver: Wgs84Geodetic) -> AppliedIonosphere {
        match self {
            Self::Klobuchar(_) => AppliedIonosphere::GpsKlobuchar,
            Self::BeidouKlobuchar(_) => AppliedIonosphere::BeidouKlobuchar,
            Self::QzssKlobuchar {
                wide_area,
                japan_area,
                ..
            } => {
                if japan_area.is_some() && QZSS_JAPAN_AREA.contains(receiver) {
                    AppliedIonosphere::QzssJapanAreaKlobuchar
                } else if wide_area.is_some() && QZSS_WIDE_AREA.contains(receiver) {
                    AppliedIonosphere::QzssWideAreaKlobuchar
                } else {
                    AppliedIonosphere::GpsKlobuchar
                }
            }
            Self::NavicKlobuchar {
                navic, navic_l1, ..
            } => {
                if navic_set_at(*navic, *navic_l1, receiver).is_some() {
                    AppliedIonosphere::NavicKlobuchar
                } else {
                    AppliedIonosphere::GpsKlobuchar
                }
            }
            Self::NequickG(_) => AppliedIonosphere::NequickG,
            Self::SbasGrid(_) => AppliedIonosphere::SbasGrid,
        }
    }
}

/// The NavIC set for a receiver at `receiver`, `None` outside the areas of the sets.
fn navic_set_at(
    navic: Option<KlobucharCoeffs>,
    navic_l1: Option<NavicL1Klobuchar>,
    receiver: Wgs84Geodetic,
) -> Option<KlobucharCoeffs> {
    navic_l1
        .filter(|set| set.area.contains(receiver))
        .map(|set| set.coefficients)
        .or(navic.filter(|_| NAVIC_SERVICE_AREA.contains(receiver)))
}

fn navic_l5_hz() -> f64 {
    super::carrier_frequency_hz(GnssSystem::Navic).unwrap_or(F_L1_HZ)
}

/// `set`, where it is not eight zeros.
fn stated(set: Option<KlobucharCoeffs>) -> Option<KlobucharCoeffs> {
    set.filter(|set| !set.is_unstated())
}

/// `set`, where its coefficients are not eight zeros.
fn stated_l1(set: Option<NavicL1Klobuchar>) -> Option<NavicL1Klobuchar> {
    set.filter(|set| !set.coefficients.is_unstated())
}

/// The refusal of a solve that needs the GPS set where neither the inputs nor the
/// product state one.
pub(crate) const MISSING_GPS_SET: SppError = SppError::InvalidInput {
    field: "klobuchar",
    kind: SppInputErrorKind::Missing,
};

/// Whether `error` is [`MISSING_GPS_SET`]. QZSS and NavIC need the GPS set outside the
/// area of their own, so this refusal can depend on the position a solve reached.
pub(crate) fn is_missing_gps_set(error: &SppError) -> bool {
    matches!(
        error,
        SppError::InvalidInput {
            field: "klobuchar",
            kind: SppInputErrorKind::Missing,
        }
    )
}

/// What a source states for the ionosphere of one solve ([`product_ionosphere`]).
#[derive(Debug, Clone, Default)]
pub(crate) struct ProductIonosphere {
    /// The coefficients of the navigation product.
    pub(crate) sets: BroadcastIonosphere,
    /// The SBAS grid, which the solve takes in place of coefficients.
    pub(crate) grid: Option<SbasIonoGrid>,
}

/// The inputs of a solve with the SBAS grid of the source or the coefficients of the
/// navigation product where they state none, and the product's sets [`SolveInputs`] has no field for.
#[derive(Debug, Clone)]
pub(crate) struct Prepared<'a> {
    inputs: Cow<'a, SolveInputs>,
    qzss_wide_area: Option<KlobucharCoeffs>,
    qzss_japan_area: Option<KlobucharCoeffs>,
    navic: Option<KlobucharCoeffs>,
    navic_l1: Option<NavicL1Klobuchar>,
}

impl Deref for Prepared<'_> {
    type Target = SolveInputs;

    fn deref(&self) -> &SolveInputs {
        &self.inputs
    }
}

impl DerefMut for Prepared<'_> {
    fn deref_mut(&mut self) -> &mut SolveInputs {
        self.inputs.to_mut()
    }
}

impl<'a> Prepared<'a> {
    /// `inputs` with the SBAS grid of `eph` or the sets of its navigation product at the
    /// receive epoch.
    pub(crate) fn new(
        eph: &dyn EphemerisSource,
        inputs: &'a SolveInputs,
    ) -> Result<Self, SppError> {
        Self::with_product(inputs, &product_ionosphere(eph, inputs))
    }

    /// `inputs` with the grid of `product` where they state no ionosphere, otherwise with
    /// its sets where they state none. A set the inputs state stays.
    ///
    /// The GPS set is required where the ionosphere is corrected by broadcast
    /// coefficients and a system without a set of its own is observed. The sets of QZSS
    /// and NavIC hold in an area, and [`applied_at`](Self::applied_at) requires the GPS
    /// set for a receiver outside it.
    pub(crate) fn with_product(
        inputs: &'a SolveInputs,
        product: &ProductIonosphere,
    ) -> Result<Self, SppError> {
        let sets = product.sets;
        let mut prepared = Self {
            inputs: Cow::Borrowed(inputs),
            qzss_wide_area: stated(sets.qzss_wide_area),
            qzss_japan_area: stated(sets.qzss_japan_area),
            navic: stated(sets.navic),
            navic_l1: stated_l1(sets.navic_l1),
        };
        if !reads_broadcast_sets(inputs) {
            return Ok(prepared);
        }
        if let Some(grid) = product.grid.as_ref().filter(|_| takes_source_grid(inputs)) {
            prepared.sbas_iono = Some(grid.clone());
            return Ok(prepared);
        }
        let beidou = stated(inputs.beidou_klobuchar).or(stated(sets.beidou));
        if beidou != inputs.beidou_klobuchar {
            prepared.beidou_klobuchar = beidou;
        }
        if inputs.galileo_nequick.is_none() && sets.galileo.is_some() {
            prepared.galileo_nequick = sets.galileo;
        }
        if inputs.klobuchar.is_unstated() {
            if let Some(gps) = stated(sets.gps) {
                prepared.klobuchar = gps;
            } else if prepared.observations.iter().any(|observation| {
                match observation.satellite_id.system {
                    GnssSystem::BeiDou => beidou.is_none(),
                    GnssSystem::Galileo => nequick_g(&prepared).is_none(),
                    GnssSystem::Qzss => {
                        prepared.qzss_wide_area.is_none() && prepared.qzss_japan_area.is_none()
                    }
                    GnssSystem::Navic => prepared.navic.is_none() && prepared.navic_l1.is_none(),
                    GnssSystem::Gps | GnssSystem::Glonass | GnssSystem::Sbas => true,
                }
            }) {
                return Err(MISSING_GPS_SET);
            }
        }
        Ok(prepared)
    }

    /// The model each system of `used` takes for a receiver at `receiver`, in the order
    /// of `used`; empty without the ionosphere.
    ///
    /// Refuses a system that takes the GPS set there where none is stated: QZSS and
    /// NavIC outside the areas of their sets. The iterations of a solve may pass through
    /// such a place, so this is for the position a solve reached.
    pub(crate) fn applied_at(
        &self,
        used: &[GnssSatelliteId],
        receiver: Wgs84Geodetic,
    ) -> Result<Vec<(GnssSystem, AppliedIonosphere)>, SppError> {
        let mut models: Vec<(GnssSystem, AppliedIonosphere)> = Vec::new();
        if !self.corrections.ionosphere {
            return Ok(models);
        }
        for system in used.iter().map(|satellite| satellite.system) {
            if models.iter().any(|&(held, _)| held == system) {
                continue;
            }
            let model = ionosphere_for(system, self).applied_at(receiver);
            if model == AppliedIonosphere::GpsKlobuchar && self.klobuchar.is_unstated() {
                return Err(MISSING_GPS_SET);
            }
            models.push((system, model));
        }
        Ok(models)
    }

    /// `inputs` as they are.
    #[cfg(all(test, sidereon_repo_tests))]
    pub(crate) fn stated(inputs: &'a SolveInputs) -> Self {
        Self {
            inputs: Cow::Borrowed(inputs),
            qzss_wide_area: None,
            qzss_japan_area: None,
            navic: None,
            navic_l1: None,
        }
    }

    pub(crate) fn into_owned(self) -> Prepared<'static> {
        Prepared {
            inputs: Cow::Owned(self.inputs.into_owned()),
            qzss_wide_area: self.qzss_wide_area,
            qzss_japan_area: self.qzss_japan_area,
            navic: self.navic,
            navic_l1: self.navic_l1,
        }
    }
}

/// Whether a solve of `inputs` evaluates broadcast ionosphere coefficients.
fn reads_broadcast_sets(inputs: &SolveInputs) -> bool {
    inputs.corrections.ionosphere && inputs.sbas_iono.is_none()
}

/// Whether a solve of `inputs` takes the SBAS grid of its source: the ionosphere is
/// corrected, and `inputs` state neither a grid nor coefficients of any system.
/// [`GalileoNequickCoeffs::USE_GPS_KLOBUCHAR`] states a model.
fn takes_source_grid(inputs: &SolveInputs) -> bool {
    reads_broadcast_sets(inputs)
        && inputs.klobuchar.is_unstated()
        && stated(inputs.beidou_klobuchar).is_none()
        && inputs.galileo_nequick.is_none()
}

/// What `eph` states for the ionosphere at the receive epoch of `inputs`: its SBAS grid,
/// where the solve takes it, otherwise the sets of its navigation product, or none where
/// the solve reads none: without the ionosphere, and where `inputs` state the set of
/// every observed system.
pub(crate) fn product_ionosphere(
    eph: &dyn EphemerisSource,
    inputs: &SolveInputs,
) -> ProductIonosphere {
    let grid = takes_source_grid(inputs)
        .then(|| eph.sbas_iono_grid_at_gpst_j2000_s(receive_gpst_j2000_s(eph, inputs)))
        .flatten();
    if grid.is_some() {
        return ProductIonosphere {
            grid,
            ..ProductIonosphere::default()
        };
    }
    let has_gps = !inputs.klobuchar.is_unstated();
    let states_all =
        inputs
            .observations
            .iter()
            .all(|observation| match observation.satellite_id.system {
                GnssSystem::BeiDou => stated(inputs.beidou_klobuchar).is_some(),
                GnssSystem::Galileo => match inputs.galileo_nequick {
                    Some(GalileoNequickCoeffs::USE_GPS_KLOBUCHAR) => has_gps,
                    Some(_) => true,
                    None => false,
                },
                GnssSystem::Gps | GnssSystem::Glonass | GnssSystem::Sbas => has_gps,
                GnssSystem::Qzss | GnssSystem::Navic => false,
            });
    if !reads_broadcast_sets(inputs) || states_all {
        return ProductIonosphere::default();
    }
    ProductIonosphere {
        sets: eph.broadcast_ionosphere_at_gpst_j2000_s(receive_gpst_j2000_s(eph, inputs)),
        grid: None,
    }
}

/// The receive epoch of `inputs` in GPS time, for the time scale `eph` is queried in.
pub(crate) fn receive_gpst_j2000_s(eph: &dyn EphemerisSource, inputs: &SolveInputs) -> f64 {
    match eph.query_time_scale() {
        None | Some(crate::astro::time::TimeScale::Gpst) => inputs.t_rx_j2000_s,
        Some(_) => receive_epoch_gps_epoch(None, inputs.t_rx_j2000_s, inputs.t_rx_second_of_day_s)
            .map_or(inputs.t_rx_j2000_s, |epoch| {
                let (whole_s, fraction_s) = epoch.parts();
                whole_s as f64 + fraction_s
            }),
    }
}

/// The NeQuick-G coefficients `inputs` give Galileo.
fn nequick_g(inputs: &SolveInputs) -> Option<GalileoNequickCoeffs> {
    inputs
        .galileo_nequick
        .filter(|coeffs| *coeffs != GalileoNequickCoeffs::USE_GPS_KLOBUCHAR)
}

/// The ionosphere model the satellites of `system` take: a supplied SBAS grid, where the
/// ionosphere is corrected, otherwise the set of the table above.
pub(crate) fn ionosphere_for<'a>(
    system: GnssSystem,
    inputs: &'a Prepared<'_>,
) -> SppIonosphere<'a> {
    if let Some(grid) = inputs
        .sbas_iono
        .as_ref()
        .filter(|_| inputs.corrections.ionosphere)
    {
        return SppIonosphere::SbasGrid(grid);
    }
    let gps = inputs.klobuchar;
    match system {
        GnssSystem::Galileo => {
            nequick_g(inputs).map_or(SppIonosphere::Klobuchar(gps), SppIonosphere::NequickG)
        }
        GnssSystem::BeiDou => inputs.beidou_klobuchar.map_or(
            SppIonosphere::Klobuchar(gps),
            SppIonosphere::BeidouKlobuchar,
        ),
        GnssSystem::Qzss => SppIonosphere::QzssKlobuchar {
            gps,
            wide_area: inputs.qzss_wide_area,
            japan_area: inputs.qzss_japan_area,
        },
        GnssSystem::Navic => SppIonosphere::NavicKlobuchar {
            gps,
            navic: inputs.navic,
            navic_l1: inputs.navic_l1,
        },
        GnssSystem::Gps | GnssSystem::Glonass | GnssSystem::Sbas => SppIonosphere::Klobuchar(gps),
    }
}
