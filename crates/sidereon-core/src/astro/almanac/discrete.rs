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
    transforms::mat3_vec3_mul_unchecked,
};
use crate::astro::math::mat3::{einsum_mxmxm, inline_rxr, Mat3};
use crate::astro::passes::{EventTime, UtcInstant};
use crate::astro::spk::{Spk, SpkError};
use crate::astro::time::scales::tdb_minus_tt_series;
use core::f64::consts::TAU;

const LIGHT_SPEED_AU_DAY: f64 = SPEED_OF_LIGHT_M_S * SECONDS_PER_DAY / AU_M;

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

pub(super) struct EclipticObserver<'a> {
    spk: &'a Spk,
    time: EventTime,
    tdb_fraction: f64,
    earth: [f64; 3],
    velocity: [f64; 3],
    rotation: Mat3,
}

impl<'a> EclipticObserver<'a> {
    pub(super) fn new(spk: &'a Spk, tt: f64, fast_nutation: bool) -> Result<Self, AlmanacError> {
        let time = EventTime::new(tt);
        let tdb_fraction = tdb_fraction(time);
        let tdb = time.whole + tdb_fraction;
        let (earth, velocity) = spk
            .barycentric_state_au(399, time.whole, tdb_fraction)
            .map_err(AlmanacError::Spk)?;
        let mean = skyfield_mean_obliquity_radians_unchecked(tdb);
        let (psi, eps) = skyfield_event_nutation(tt, fast_nutation);
        let true_obliquity = mean + eps;
        let (sin, cos) = (libm::sin(-true_obliquity), libm::cos(-true_obliquity));
        let ecliptic = [[1.0, 0.0, 0.0], [0.0, cos, -sin], [0.0, sin, cos]];
        let rotation = inline_rxr(
            &ecliptic,
            &einsum_mxmxm(
                &build_skyfield_nutation_matrix_unchecked(mean, true_obliquity, psi),
                &compute_skyfield_precession_matrix_unchecked(tdb),
                &build_icrs_to_j2000(),
            ),
        );
        Ok(Self {
            spk,
            time,
            tdb_fraction,
            earth,
            velocity,
            rotation,
        })
    }

    pub(super) fn longitude(&self, target: i32) -> Result<f64, AlmanacError> {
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
            let pe = std::array::from_fn(|i| self.earth[i] - deflector[i]);
            add_deflection(&mut position, pe, mass);
        }
        add_aberration(&mut position, self.velocity, light_time);
        let [x, y, z] = mat3_vec3_mul_unchecked(&self.rotation, &position);
        if ![x, y, z].into_iter().all(f64::is_finite) || (x == 0.0 && y == 0.0) {
            return Err(undefined_longitude());
        }
        Ok(wrap_radians(libm::atan2(y, x)))
    }

    fn relative_position(&self, target: i32, tdb_fraction: f64) -> Result<[f64; 3], SpkError> {
        let (position, _) = self
            .spk
            .barycentric_state_au(target, self.time.whole, tdb_fraction)?;
        Ok(std::array::from_fn(|i| position[i] - self.earth[i]))
    }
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

fn tdb_fraction(time: EventTime) -> f64 {
    let t = (time.whole - J2000_JD + time.fraction) / DAYS_PER_JULIAN_CENTURY;
    time.fraction + tdb_minus_tt_series(t) / SECONDS_PER_DAY
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn length(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

fn add_deflection(position: &mut [f64; 3], pe: [f64; 3], mass: f64) {
    const SOLAR_GM: f64 = 1.32712440017987e20;
    let pq = std::array::from_fn(|i| position[i] + pe[i]);
    let (pmag, qmag, emag) = (length(*position), length(pq), length(pe));
    let unit = |v: [f64; 3], norm| v.map(|x| x / if norm == 0.0 { 1.0 } else { norm });
    let (phat, qhat, ehat) = (unit(*position, pmag), unit(pq, qmag), unit(pe, emag));
    let edotp = dot(ehat, phat);
    if edotp.abs() > 0.99999999999 || emag == 0.0 {
        return;
    }
    let pdotq = dot(phat, qhat);
    let qdote = dot(qhat, ehat);
    let fac1 = 2.0 * SOLAR_GM / (SPEED_OF_LIGHT_M_S * SPEED_OF_LIGHT_M_S * emag * AU_M * mass);
    let fac2 = 1.0 + qdote;
    if fac2 != 0.0 {
        for i in 0..3 {
            position[i] += fac1 * (pdotq * ehat[i] - edotp * qhat[i]) / fac2 * pmag;
        }
    }
}

fn add_aberration(position: &mut [f64; 3], velocity: [f64; 3], light_time: f64) {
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
