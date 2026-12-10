use super::{event_finder, AlmanacError};
use crate::astro::constants::{
    astro::AU_M,
    physics::SPEED_OF_LIGHT_M_S,
    time::{DAYS_PER_JULIAN_CENTURY, J2000_JD, SECONDS_PER_DAY},
};
use crate::astro::events::discrete::{linspace, transitions};
use crate::astro::events::EventFinderError;
use crate::astro::frames::{
    nutation::{
        build_skyfield_nutation_matrix_unchecked, skyfield_event_nutation,
        skyfield_mean_obliquity_radians_unchecked,
    },
    precession::{build_icrs_to_j2000, compute_skyfield_precession_matrix_unchecked},
    transforms::{
        geodetic_to_itrs_au_from_km, mat3_vec3_mul_unchecked, north_east_up,
        skyfield_itrs_rotation, GeodeticStationKm,
    },
};
use crate::astro::math::mat3::{einsum_mxmxm, inline_rxr, inline_tr, Mat3};
use crate::astro::passes::{EventTime, UtcInstant};
use crate::astro::spk::{Spk, SpkError};
use crate::astro::time::scales::{interpolate_delta_t, tdb_minus_tt_series, TimeScales};
use core::f64::consts::{PI, TAU};

pub(super) const LIGHT_SPEED_AU_DAY: f64 = SPEED_OF_LIGHT_M_S * SECONDS_PER_DAY / AU_M;
/// Skyfield 1.54's `ANGVEL`, radians per second.
const EARTH_ANGULAR_VELOCITY_RAD_S: f64 = 7.292_115_0e-5;
/// Skyfield 1.54's `rmasses[399]`.
const EARTH_RECIPROCAL_MASS: f64 = 332_946.050_895;

pub(super) fn find<T: Copy + PartialEq>(
    start: UtcInstant,
    end: UtcInstant,
    step_seconds: f64,
    tolerance_seconds: f64,
    evaluate: impl FnMut(f64) -> Result<T, AlmanacError>,
) -> Result<Vec<(f64, T, T)>, AlmanacError> {
    // The window and control checks of the angular crossing search.
    event_finder(start, end, step_seconds, tolerance_seconds)?;
    let start_tt = start.event_tt();
    let end_tt = end.event_tt();
    if end_tt <= start_tt {
        return Ok(Vec::new());
    }
    let count = (end_tt - start_tt) / (step_seconds / SECONDS_PER_DAY);
    if count >= 1_000_000.0 {
        return Err(AlmanacError::Finder(EventFinderError::InvalidInput {
            field: "step_seconds",
            reason: "too many samples",
        }));
    }
    transitions(
        linspace(start_tt, end_tt, count as usize + 2),
        (tolerance_seconds / SECONDS_PER_DAY).max(end_tt.next_up() - end_tt),
        12,
        evaluate,
    )
}

/// Skyfield 1.54's `t.M` at the TT Julian date `tt`, `mxmxm(N, P, B)`, with
/// the IAU 2000B nutation Skyfield's almanac searches install when
/// `fast_nutation` is set and IAU 2000A otherwise. Returns the matrix, the
/// nutation in longitude and the true obliquity.
fn skyfield_m(
    tt: f64,
    time: EventTime,
    tdb_fraction: f64,
    fast_nutation: bool,
) -> (Mat3, f64, f64) {
    let tdb = time.whole + tdb_fraction;
    let mean = skyfield_mean_obliquity_radians_unchecked(tdb);
    let (psi, eps) = skyfield_event_nutation(tt, fast_nutation);
    let true_obliquity = mean + eps;
    let m = einsum_mxmxm(
        &build_skyfield_nutation_matrix_unchecked(mean, true_obliquity, psi),
        &compute_skyfield_precession_matrix_unchecked(tdb),
        &build_icrs_to_j2000(),
    );
    (m, psi, true_obliquity)
}

/// A Skyfield 1.54 observer at one TT instant: the barycentric position and
/// velocity of `earth.at(t)` or of `(earth + topos).at(t)`, and for the
/// latter the observer's GCRS offset from the geocentre.
struct Observer<'a> {
    spk: &'a Spk,
    time: EventTime,
    tdb_fraction: f64,
    position: [f64; 3],
    velocity: [f64; 3],
    geocentric_offset: Option<[f64; 3]>,
}

impl<'a> Observer<'a> {
    fn geocentric(spk: &'a Spk, time: EventTime, tdb_fraction: f64) -> Result<Self, AlmanacError> {
        let (position, velocity) = spk
            .barycentric_state_au(399, time.whole, tdb_fraction)
            .map_err(AlmanacError::Spk)?;
        Ok(Self {
            spk,
            time,
            tdb_fraction,
            position,
            velocity,
            geocentric_offset: None,
        })
    }

    /// `observe(target).apparent()`: the light-time corrected position of
    /// `target`, deflected by the Sun, Jupiter and Saturn (and, for an
    /// observer off the geocentre whose target stands at least 0.8 of the
    /// limb's angular radius from the nadir, by the Earth) and aberrated by
    /// the observer's velocity, in AU along the ICRS axes.
    fn apparent(&self, target: i32) -> Result<[f64; 3], AlmanacError> {
        let position = self
            .relative_position(target, self.tdb_fraction)
            .map_err(AlmanacError::Spk)?;
        let (mut position, light_time) = light_time_corrected(position, |delay| {
            self.relative_position(target, self.tdb_fraction - delay)
                .map_err(AlmanacError::Spk)
        })?;
        let target_light_time = light_time;
        for (center, barycenter, mass) in [(10, 10, 1.0), (599, 5, 1047.3486), (699, 6, 3497.898)] {
            let body = if self.spk.segments().iter().any(|s| s.target == center) {
                center
            } else {
                barycenter
            };
            let at_reception = match self.relative_position(body, self.tdb_fraction) {
                Ok(position) => position,
                Err(SpkError::UnknownBody { .. }) => continue,
                Err(error) => return Err(AlmanacError::Spk(error)),
            };
            let radius = length(position);
            let unit = position.map(|x| x / (radius + f64::MIN_POSITIVE));
            let delay = dot(unit, at_reception) / LIGHT_SPEED_AU_DAY;
            let mut closest = self.time;
            closest.fraction -= delay.clamp(0.0, target_light_time);
            let (deflector, _) = self
                .spk
                .barycentric_state_au(body, closest.whole, tdb_fraction(closest))
                .map_err(AlmanacError::Spk)?;
            let pe = std::array::from_fn(|i| self.position[i] - deflector[i]);
            add_deflection(&mut position, pe, mass);
        }
        if let Some(offset) = self.geocentric_offset {
            // Skyfield forms the Earth's deflection before the limb test,
            // from the same position.
            let deflection = deflection(position, offset, EARTH_RECIPROCAL_MASS);
            if nadir_angle(position, offset) >= 0.8 {
                if let Some(deflection) = deflection {
                    for i in 0..3 {
                        position[i] += deflection[i];
                    }
                }
            }
        }
        add_aberration(&mut position, self.velocity, light_time);
        Ok(position)
    }

    fn relative_position(&self, target: i32, tdb_fraction: f64) -> Result<[f64; 3], SpkError> {
        let (position, _) = self
            .spk
            .barycentric_state_au(target, self.time.whole, tdb_fraction)?;
        Ok(std::array::from_fn(|i| position[i] - self.position[i]))
    }
}

pub(super) struct EclipticObserver<'a> {
    observer: Observer<'a>,
    rotation: Mat3,
}

impl<'a> EclipticObserver<'a> {
    pub(super) fn new(spk: &'a Spk, tt: f64, fast_nutation: bool) -> Result<Self, AlmanacError> {
        let time = EventTime::new(tt);
        let tdb_fraction = tdb_fraction(time);
        let observer = Observer::geocentric(spk, time, tdb_fraction)?;
        let (m, _, true_obliquity) = skyfield_m(tt, time, tdb_fraction, fast_nutation);
        let (sin, cos) = (libm::sin(-true_obliquity), libm::cos(-true_obliquity));
        let ecliptic = [[1.0, 0.0, 0.0], [0.0, cos, -sin], [0.0, sin, cos]];
        Ok(Self {
            observer,
            rotation: inline_rxr(&ecliptic, &m),
        })
    }

    fn ecliptic(&self, target: i32) -> Result<[f64; 3], AlmanacError> {
        let position = self.observer.apparent(target)?;
        let [x, y, z] = mat3_vec3_mul_unchecked(&self.rotation, &position);
        if ![x, y, z].into_iter().all(f64::is_finite) || (x == 0.0 && y == 0.0) {
            return Err(undefined_longitude());
        }
        Ok([x, y, z])
    }

    pub(super) fn longitude(&self, target: i32) -> Result<f64, AlmanacError> {
        let [x, y, _] = self.ecliptic(target)?;
        Ok(wrap_radians(libm::atan2(y, x)))
    }

    /// `frame_latlon(ecliptic_frame)` latitude of the apparent position, in
    /// degrees.
    pub(super) fn latitude_deg(&self, target: i32) -> Result<f64, AlmanacError> {
        let [x, y, z] = self.ecliptic(target)?;
        Ok(libm::atan2(z, libm::hypot(x, y)) * 360.0 / TAU)
    }
}

/// A geodetic station as Skyfield 1.54's `wgs84.latlon` builds it: the ITRS
/// position in AU, its velocity from the Earth's rotation in AU per day, and
/// the north-east-up rotation `_R_latlon`.
pub(super) struct Topos {
    itrs: [f64; 3],
    velocity: [f64; 3],
    horizon: Mat3,
}

impl Topos {
    pub(super) fn new(station: &GeodeticStationKm) -> Self {
        let itrs = geodetic_to_itrs_au_from_km(
            station.latitude_deg,
            station.longitude_deg,
            station.altitude_km,
        );
        let [x, y, z] = itrs;
        let spin = EARTH_ANGULAR_VELOCITY_RAD_S * SECONDS_PER_DAY;
        Self {
            itrs,
            velocity: [-y, x, 0.0 * z].map(|v| v * spin),
            horizon: north_east_up(
                station.latitude_deg / 360.0 * TAU,
                station.longitude_deg / 360.0 * TAU,
            ),
        }
    }
}

/// `(earth + topos).at(t)` at a TT instant, with the frame rotations of that
/// instant's `Time`.
pub(super) struct TopocentricObserver<'a> {
    observer: Observer<'a>,
    m: Mat3,
    itrs: Mat3,
}

impl<'a> TopocentricObserver<'a> {
    /// Nutation is IAU 2000B with `fast_nutation`, as
    /// `almanac.meridian_transits` installs it, and IAU 2000A otherwise.
    /// UT1 comes from the embedded table's delta T at `tt`.
    pub(super) fn new(
        spk: &'a Spk,
        topos: &Topos,
        tt: f64,
        fast_nutation: bool,
    ) -> Result<Self, AlmanacError> {
        let time = EventTime::new(tt);
        let tdb_fraction = tdb_fraction(time);
        let (m, psi, _) = skyfield_m(tt, time, tdb_fraction, fast_nutation);
        let ut1_fraction = time.fraction - interpolate_delta_t(tt) / SECONDS_PER_DAY;
        let scales = TimeScales {
            jd_whole: time.whole,
            ut1_fraction,
            tt_fraction: time.fraction,
            tdb_fraction,
            jd_ut1: time.whole + ut1_fraction,
            jd_tt: tt,
            jd_tdb: time.whole + tdb_fraction,
            ut1_degraded: None,
        };
        let itrs = skyfield_itrs_rotation(&scales, psi, &m);
        let to_gcrs = inline_tr(&itrs);
        let offset = mat3_vec3_mul_unchecked(&to_gcrs, &topos.itrs);
        let offset_velocity = mat3_vec3_mul_unchecked(&to_gcrs, &topos.velocity);
        let mut observer = Observer::geocentric(spk, time, tdb_fraction)?;
        for i in 0..3 {
            observer.position[i] += offset[i];
            observer.velocity[i] += offset_velocity[i];
        }
        observer.geocentric_offset = Some(offset);
        Ok(Self { observer, m, itrs })
    }

    /// `almanac.meridian_transits`' state: whether the right ascension of
    /// date of the station, less that of the target's apparent position,
    /// lies in `[0, pi)` modulo `tau`.
    pub(super) fn west_of_meridian(&self, target: i32) -> Result<bool, AlmanacError> {
        let offset = self.observer.geocentric_offset.unwrap_or_default();
        let station = right_ascension(mat3_vec3_mul_unchecked(&self.m, &offset))?;
        let apparent = self.observer.apparent(target)?;
        let body = right_ascension(mat3_vec3_mul_unchecked(&self.m, &apparent))?;
        Ok((station - body).rem_euclid(TAU) < PI)
    }

    /// `altaz()` altitude of the target's apparent position, in degrees.
    pub(super) fn altitude_deg(&self, topos: &Topos, target: i32) -> Result<f64, AlmanacError> {
        let apparent = self.observer.apparent(target)?;
        let rotation = inline_rxr(&topos.horizon, &self.itrs);
        let [x, y, z] = mat3_vec3_mul_unchecked(&rotation, &apparent);
        if ![x, y, z].into_iter().all(f64::is_finite) || (x == 0.0 && y == 0.0 && z == 0.0) {
            return Err(AlmanacError::InvalidInput {
                field: "altitude",
                reason: "undefined",
            });
        }
        Ok(libm::atan2(z, libm::hypot(x, y)) * 360.0 / TAU)
    }
}

/// Right ascension as `to_spherical` gives it, `arctan2(y, x) % tau`.
fn right_ascension([x, y, z]: [f64; 3]) -> Result<f64, AlmanacError> {
    if ![x, y, z].into_iter().all(f64::is_finite) || (x == 0.0 && y == 0.0) {
        return Err(AlmanacError::InvalidInput {
            field: "right_ascension",
            reason: "undefined",
        });
    }
    Ok(wrap_radians(libm::atan2(y, x)))
}

/// Iterate the light time from the observer-relative `position` at the
/// observation time, with `retarded` giving the position for a delay in
/// days. Skyfield 1.54 refuses a light time that has not settled to within
/// `1e-12` day after ten updates.
fn light_time_corrected(
    mut position: [f64; 3],
    mut retarded: impl FnMut(f64) -> Result<[f64; 3], AlmanacError>,
) -> Result<([f64; 3], f64), AlmanacError> {
    let mut previous = 0.0;
    for _ in 0..10 {
        let delay = length(position) / LIGHT_SPEED_AU_DAY;
        if !delay.is_finite() || delay == 0.0 {
            return Err(undefined_longitude());
        }
        if (delay - previous).abs() < 1e-12 {
            return Ok((position, delay));
        }
        previous = delay;
        position = retarded(delay)?;
    }
    Err(AlmanacError::Frame("light time"))
}

pub(super) fn wrap_radians(radians: f64) -> f64 {
    radians.rem_euclid(TAU) + 0.0
}

fn undefined_longitude() -> AlmanacError {
    AlmanacError::InvalidInput {
        field: "ecliptic_longitude",
        reason: "undefined",
    }
}

pub(super) fn tdb_fraction(time: EventTime) -> f64 {
    let t = (time.whole - J2000_JD + time.fraction) / DAYS_PER_JULIAN_CENTURY;
    time.fraction + tdb_minus_tt_series(t) / SECONDS_PER_DAY
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub(super) fn length(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

fn add_deflection(position: &mut [f64; 3], pe: [f64; 3], mass: f64) {
    if let Some(deflection) = deflection(*position, pe, mass) {
        for i in 0..3 {
            position[i] += deflection[i];
        }
    }
}

/// Skyfield 1.54's `_compute_deflection` of `position` by a body of
/// reciprocal mass `mass` that the observer sees at `-pe`. `None` where
/// Skyfield's factor is zero (the body within one arcsecond of the line of
/// sight) or its quotient is undefined.
fn deflection(position: [f64; 3], pe: [f64; 3], mass: f64) -> Option<[f64; 3]> {
    const SOLAR_GM: f64 = 1.32712440017987e20;
    let pq = std::array::from_fn(|i| position[i] + pe[i]);
    let (pmag, qmag, emag) = (length(position), length(pq), length(pe));
    let unit = |v: [f64; 3], norm| v.map(|x| x / if norm == 0.0 { 1.0 } else { norm });
    let (phat, qhat, ehat) = (unit(position, pmag), unit(pq, qmag), unit(pe, emag));
    let edotp = dot(ehat, phat);
    if edotp.abs() > 0.99999999999 || emag == 0.0 {
        return None;
    }
    let pdotq = dot(phat, qhat);
    let qdote = dot(qhat, ehat);
    let fac1 = 2.0 * SOLAR_GM / (SPEED_OF_LIGHT_M_S * SPEED_OF_LIGHT_M_S * emag * AU_M * mass);
    let fac2 = 1.0 + qdote;
    (fac2 != 0.0)
        .then(|| std::array::from_fn(|i| fac1 * (pdotq * ehat[i] - edotp * qhat[i]) / fac2 * pmag))
}

/// The nadir angle of a target at `position` from an observer whose offset
/// from the geocentre is `observer`, as a fraction of the angular radius of
/// the Earth's limb: Skyfield 1.54's `compute_limb_angle`.
fn nadir_angle(position: [f64; 3], observer: [f64; 3]) -> f64 {
    const EARTH_RADIUS_AU: f64 = 6_378_136.6 / AU_M;
    let distance = dot(position, position).sqrt();
    let height = dot(observer, observer).sqrt();
    let limb = libm::asin((EARTH_RADIUS_AU / height).min(1.0));
    let cos_zenith = (dot(position, observer) / (distance * height)).clamp(-1.0, 1.0);
    (PI - libm::acos(cos_zenith)) / limb
}

pub(super) fn add_aberration(position: &mut [f64; 3], velocity: [f64; 3], light_time: f64) {
    let speed = length(velocity);
    let beta = speed / LIGHT_SPEED_AU_DAY;
    let gamma_i = (1.0 - beta * beta).sqrt();
    let cosd =
        dot(*position, velocity) / (light_time * LIGHT_SPEED_AU_DAY * speed + f64::MIN_POSITIVE);
    let p = beta * cosd;
    let q = (1.0 + p / (1.0 + gamma_i)) * light_time;
    for i in 0..3 {
        position[i] = (position[i] * gamma_i + q * velocity[i]) / (1.0 + p);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A target 1 AU away receding at `fraction` of the speed of light. Each
    /// update shrinks the light-time change by `fraction`, so the change
    /// after `k` updates is `fraction^k / c` days.
    fn receding(fraction: f64) -> Result<([f64; 3], f64), AlmanacError> {
        let speed = fraction * LIGHT_SPEED_AU_DAY;
        light_time_corrected([1.0, 0.0, 0.0], |delay| Ok([1.0 - speed * delay, 0.0, 0.0]))
    }

    #[test]
    fn light_time_stops_after_ten_updates() {
        // 0.2^9 / c = 3.0e-9 day after the last permitted update; the
        // change first drops below 1e-12 day after 14 updates.
        assert_eq!(receding(0.2), Err(AlmanacError::Frame("light time")));

        // 0.01^5 / c = 5.8e-13 day: settled after five updates, within
        // 0.01 / 0.99 of that change of the fixed point 1 / (c + v).
        let (position, delay) = receding(0.01).unwrap();
        let fixed_point = 1.0 / (1.01 * LIGHT_SPEED_AU_DAY);
        assert!((delay - fixed_point).abs() < 1e-14);
        assert_eq!(position[1..], [0.0, 0.0]);
    }
}
