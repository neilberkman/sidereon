//! Local orbital frames of a state: the radial, along-track and cross-track
//! triad, and the Orekit 13.1.10 `LOFType.QSW` and `LOFType.TNW` rotations
//! from inertial axes, with the components of a vector on each.
//!
//! The vectors are scaled by powers of two, so the frames and components keep
//! their last places for states of any finite magnitude. Where Hipparchus'
//! binary64 construction of a rotation meets a zero or non-finite axis, the
//! rotation is formed with an unbounded exponent ([`Wide`]) or from
//! extended-exponent axes ([`ScaledF64`]).

use crate::astro::frames::iers2010::rotation::{orthogonal_matrix_quaternion, Rotation};
use crate::astro::math::ad::{ScaledF64, ScaledVec3, Vec3};
use crate::astro::math::vec3::{cross3, dot3, norm3, unit3};
use crate::astro::math::wide::{cross, norm_sq, Real, Wide};

fn finite3(v: [f64; 3]) -> bool {
    v.iter().all(|c| c.is_finite())
}

/// The largest magnitude in `values`, `0.0` for none; a NaN is passed over.
pub(crate) fn largest_magnitude(values: &[f64]) -> f64 {
    values
        .iter()
        .fold(0.0_f64, |largest, x| largest.max(x.abs()))
}

/// The exponent `e` with `2^e <= largest < 2^(e + 1)`, for a positive finite
/// `largest`.
pub(crate) fn binary_exponent(largest: f64) -> Option<i32> {
    (largest.is_finite() && largest > 0.0).then(|| libm::ilogb(largest))
}

/// `v` scaled by the power of two `2^-e` that brings its largest component
/// into `[1, 2)`, with `e`; `None` for a zero or non-finite vector.
///
/// Scaling by a power of two is exact, so a direction formed from the result
/// rounds exactly as the direction of `v` does wherever the squares and
/// products of `v` neither overflow nor underflow, and stays finite where
/// they would. A component more than `2^1022` times smaller than the largest
/// loses low bits to the subnormal range, far below the last place of the
/// direction or the length.
pub(crate) fn exponent_split(v: [f64; 3]) -> Option<([f64; 3], i32)> {
    if !finite3(v) {
        return None;
    }
    let exponent = binary_exponent(largest_magnitude(&v))?;
    Some((v.map(|c| libm::scalbn(c, -exponent)), exponent))
}

/// The vector of [`exponent_split`] without its exponent.
fn exponent_normalized(v: [f64; 3]) -> Option<[f64; 3]> {
    exponent_split(v).map(|(scaled, _)| scaled)
}

/// `|v|` with no overflow or underflow in the squares: [`norm3`] of `v` scaled
/// by a power of two, scaled back. It equals [`norm3`] bit for bit wherever
/// that neither overflows nor underflows.
pub(crate) fn scaled_norm3(v: [f64; 3]) -> f64 {
    match binary_exponent(largest_magnitude(&v)) {
        Some(exponent) => libm::scalbn(norm3(v.map(|c| libm::scalbn(c, -exponent))), exponent),
        None => norm3(v),
    }
}

/// `a b - c d` within about a unit in the last place of the result however
/// far the two products cancel: the rounding error of `c d` is recovered
/// exactly with a fused multiply-add and added back (Kahan). That holds where
/// neither product overflows or underflows.
fn difference_of_products(a: f64, b: f64, c: f64, d: f64) -> f64 {
    let cd = c * d;
    let cd_error = libm::fma(-c, d, cd);
    libm::fma(a, b, -cd) + cd_error
}

/// `a b - c d` of four finite factors of any magnitude, as `m` and `e` with
/// `a b - c d = m 2^e` to about a unit in the last place of `m`; `(0.0, 0)`
/// where both products are zero.
///
/// Each factor is scaled by a power of two so that the larger product falls
/// in `[1, 4)` and both products keep their exponents relative to each other,
/// and [`difference_of_products`] of the scaled factors gives `m`. Neither
/// scaled product overflows. The smaller one reaches the subnormal range only
/// where it is more than `2^1020` times smaller than the larger, far below the
/// last place of `m`; and two scaled products that cancel are multiples of
/// `2^-105`, so a difference that is not zero is at least that and `m` never
/// underflows.
fn scaled_difference_of_products(a: f64, b: f64, c: f64, d: f64) -> (f64, i32) {
    let product_exponent =
        |x: f64, y: f64| (x != 0.0 && y != 0.0).then(|| libm::ilogb(x) + libm::ilogb(y));
    let Some(exponent) = product_exponent(a, b).max(product_exponent(c, d)) else {
        return (0.0, 0);
    };
    let scaled = |x: f64, y: f64| {
        if x == 0.0 || y == 0.0 {
            (0.0, 0.0)
        } else {
            let x_exponent = libm::ilogb(x);
            (
                libm::scalbn(x, -x_exponent),
                libm::scalbn(y, x_exponent - exponent),
            )
        }
    };
    let (a, b) = scaled(a, b);
    let (c, d) = scaled(c, d);
    (difference_of_products(a, b, c, d), exponent)
}

/// `r x v` of two finite vectors as `m` and `e` with `r x v = m 2^e` and the
/// largest component of `m` in `[1, 2)`; `None` where `r x v` is the zero
/// vector, a zero vector or two parallel ones.
///
/// Each component is a [`scaled_difference_of_products`] of the components of
/// `r` and `v` as given, so it is within about a unit in its last place
/// however near parallel the two are and however far their magnitudes, or the
/// magnitudes of their components, spread over the exponent range.
fn scaled_cross(r: [f64; 3], v: [f64; 3]) -> Option<([f64; 3], i32)> {
    let components = [
        scaled_difference_of_products(r[1], v[2], r[2], v[1]),
        scaled_difference_of_products(r[2], v[0], r[0], v[2]),
        scaled_difference_of_products(r[0], v[1], r[1], v[0]),
    ];
    let exponent = components
        .iter()
        .filter(|(m, _)| *m != 0.0)
        .map(|(m, e)| libm::ilogb(*m) + e)
        .max()?;
    Some((
        components.map(|(m, e)| libm::scalbn(m, e - exponent)),
        exponent,
    ))
}

/// The unit normal `(r x v) / |r x v|` of the plane of two vectors; `None`
/// for a zero or non-finite vector, or two parallel ones.
///
/// Where the two are more than 30 degrees from parallel this is the plain
/// cross product of the vectors scaled by powers of two ([`exponent_split`]),
/// whose rounding is a few units in the last place of the result. Nearer to
/// parallel the plain products cancel and the rounding turns the direction,
/// so the normal is then the direction of [`scaled_cross`] of the vectors as
/// given: each component is rounded once, which keeps the normal at right
/// angles to `r` to the last place, and no component underflows or is lost to
/// the scaling however small the angle is.
fn orbit_normal_direction(r: [f64; 3], v: [f64; 3]) -> Option<[f64; 3]> {
    let r_scaled = exponent_normalized(r)?;
    let v_scaled = exponent_normalized(v)?;
    let plain = cross3(r_scaled, v_scaled);
    let normal = if norm3(plain) >= 0.5 * norm3(r_scaled) * norm3(v_scaled) {
        unit3(plain)
    } else {
        unit3(scaled_cross(r, v)?.0)
    }?;
    finite3(normal).then_some(normal)
}

/// The unit orbit normal of `(r, v)` with the sine of the angle between the
/// two; `None` for a zero or non-finite vector, or two parallel ones.
///
/// Both come from [`scaled_cross`], and the sine is
/// `|r x v| / (|r| |v|)` formed from the scaled vectors with the powers of two
/// applied once at the end, so it holds its last places for vectors of any
/// magnitude however near parallel they are. It underflows to zero only
/// below `2^-1074`.
pub(crate) fn orbit_normal(r: [f64; 3], v: [f64; 3]) -> Option<([f64; 3], f64)> {
    let (r_scaled, r_exponent) = exponent_split(r)?;
    let (v_scaled, v_exponent) = exponent_split(v)?;
    let (momentum, momentum_exponent) = scaled_cross(r, v)?;
    let normal = unit3(momentum)?;
    let sine = libm::scalbn(
        norm3(momentum) / (norm3(r_scaled) * norm3(v_scaled)),
        momentum_exponent - r_exponent - v_exponent,
    );
    Some((normal, sine))
}

/// The unit vectors of the orbit frame of `(r, v)`: the radial direction
/// wherever `r` is a non-zero finite vector, and the along-track and
/// cross-track directions where `v` is one too and is not parallel to `r`.
///
/// The radial direction is formed from `r` scaled by a power of two and the
/// cross-track one by [`orbit_normal_direction`], which leaves every rounding
/// of a navigation state as it is and keeps a state of any finite magnitude,
/// or a velocity a hair from the position, from losing its frame.
#[allow(clippy::type_complexity)]
fn orbit_frame(r: [f64; 3], v: [f64; 3]) -> (Option<[f64; 3]>, Option<([f64; 3], [f64; 3])>) {
    let radial_hat = exponent_normalized(r).and_then(unit3);
    let plane = orbit_normal_direction(r, v)
        .zip(radial_hat)
        .map(|(cross_hat, radial_hat)| (cross3(cross_hat, radial_hat), cross_hat));
    (radial_hat, plane)
}

/// Project a difference vector onto the radial/along-track/cross-track triad of
/// the orbit defined by position `r` and velocity `v`. Radial is along `r`,
/// cross-track along the angular momentum `r x v`, along-track completes the
/// right-handed set; an axis `(r, v)` does not define ([`orbit_frame`]) is the
/// zero vector.
///
/// `d` is scaled by a power of two before it is projected and the components
/// are scaled back, so a difference whose length is finite has finite
/// components; for any other the scaling is exact and changes nothing.
pub(crate) fn project_rac(d: [f64; 3], r: [f64; 3], v: [f64; 3]) -> (f64, f64, f64) {
    let (radial_hat, plane) = orbit_frame(r, v);
    let radial_hat = radial_hat.unwrap_or([0.0, 0.0, 0.0]);
    let (along_hat, cross_hat) = plane.unwrap_or(([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]));
    let exponent = binary_exponent(largest_magnitude(&d)).unwrap_or(0);
    let d_scaled = d.map(|c| libm::scalbn(c, -exponent));
    let component = |axis: [f64; 3]| libm::scalbn(dot3(d_scaled, axis), exponent);
    (
        component(radial_hat),
        component(along_hat),
        component(cross_hat),
    )
}

/// The components of `d` on the `LOFType.QSW` frame of `(r, v)`, or on its
/// `LOFType.TNW` frame with `tnw`.
pub(crate) fn local_orbital_components(
    d: [f64; 3],
    r: [f64; 3],
    v: [f64; 3],
    tnw: bool,
) -> [f64; 3] {
    let Some(rotation) = local_orbital_rotation(r, v, tnw) else {
        return recovered_orbital_components(d, r, v, tnw).unwrap_or([f64::NAN; 3]);
    };
    let components = rotation.apply(d);
    if finite3(components) {
        return components;
    }
    // Scale the orbit normal independently of the position and velocity.
    if tnw {
        let (t, n, w) = project_rac(d, v, r);
        [t, -n, -w]
    } else {
        let (r, t, n) = project_rac(d, r, v);
        [r, t, n]
    }
}

pub(crate) fn local_orbital_rotation(r: [f64; 3], v: [f64; 3], tnw: bool) -> Option<Rotation> {
    local_orbital_rotation_with(r, v, tnw, cross, reference_frame_unit)
}

/// Orekit's `LOFType.QSW.rotationFromInertial` in binary64: `None` where an
/// axis of Hipparchus' two-pair rotation has a zero or non-finite squared
/// norm, so that Hipparchus throws or carries a non-finite intermediate.
pub(crate) fn qsw_reference_rotation(r: [f64; 3], v: [f64; 3]) -> Option<Rotation> {
    local_orbital_rotation(r, v, false)
}

/// The `LOFType.QSW` rotation from inertial axes of a finite state; `None`
/// where `r` is zero or `r x v` is the zero vector.
///
/// This is [`qsw_reference_rotation`] wherever that completes. Elsewhere it is
/// [`qsw_unbounded_rotation`], the same construction with an unbounded
/// exponent, and where that meets a zero axis too (Hipparchus' compensated
/// cross product cancelling to zero), the extended-exponent rotation of
/// [`recovered_orbital_axes`].
pub(crate) fn qsw_rotation(r: [f64; 3], v: [f64; 3]) -> Option<Rotation> {
    if !triad_is_defined(r, v) {
        return None;
    }
    qsw_reference_rotation(r, v)
        .or_else(|| qsw_unbounded_rotation(r, v))
        .or_else(|| {
            let axes = recovered_orbital_axes(r, v, false)?;
            let q = recovered_orbital_quaternion(axes.map(unit_scaled_axis)).map(ScaledF64::to_f64);
            q.iter()
                .all(|c| c.is_finite())
                .then(|| Rotation::from_components(q))
        })
}

/// [`qsw_reference_rotation`] evaluated in [`Wide`] arithmetic: Hipparchus'
/// operations, in Hipparchus' order, each rounded to 53 bits without overflow
/// or underflow, and the quaternion rounded once to binary64. It equals the
/// binary64 rotation wherever every binary64 intermediate is zero or normal,
/// and it is unchanged by scaling `r` and `v` by powers of two. `None` where an
/// axis is zero.
pub(crate) fn qsw_unbounded_rotation(r: [f64; 3], v: [f64; 3]) -> Option<Rotation> {
    let unit = |axis: [Wide; 3]| {
        // `Vector3D.normalize`: `scalarMultiply(1 / getNorm())`.
        let norm_sq = norm_sq(axis);
        (!norm_sq.is_zero()).then(|| {
            let inverse = Wide::from(1.0) / norm_sq.sqrt();
            axis.map(|c| inverse * c)
        })
    };
    local_orbital_rotation_with(r.map(Wide::from), v.map(Wide::from), false, cross, unit)
}

fn reference_frame_unit(axis: [f64; 3]) -> Option<[f64; 3]> {
    let [x, y, z] = axis;
    let axis = Vec3::new(x, y, z);
    let norm_sq = axis.norm_sq();
    (norm_sq > 0.0 && norm_sq.is_finite())
        .then(|| axis.normalize())
        .flatten()
        .map(|unit| [unit.x, unit.y, unit.z])
}

/// Hipparchus `Rotation(u1, u2, PLUS_I, PLUS_K)` with `u1` the position (QSW)
/// or the velocity (TNW) and `u2` the momentum `r x v`, in binary64 or
/// [`Wide`] arithmetic, with the given cross product and normalization.
fn local_orbital_rotation_with<T: Real>(
    r: [T; 3],
    v: [T; 3],
    tnw: bool,
    mut cross: impl FnMut([T; 3], [T; 3]) -> [T; 3],
    mut unit: impl FnMut([T; 3]) -> Option<[T; 3]>,
) -> Option<Rotation> {
    let momentum = cross(r, v);
    let mut axes = |first: [T; 3], second| -> Option<[[T; 3]; 3]> {
        let third = unit(cross(first, second))?;
        let second = unit(cross(third, first))?;
        let first = unit(first)?;
        Some([first, second, third])
    };
    let (zero, one) = (T::from(0.0), T::from(1.0));
    let source = axes(if tnw { v } else { r }, momentum)?;
    let target = axes([one, zero, zero], [zero, zero, one])?;
    let matrix = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            T::linear_combination_3(
                source[0][j],
                target[0][i],
                source[1][j],
                target[1][i],
                source[2][j],
                target[2][i],
            )
        })
    });
    let q = orthogonal_matrix_quaternion(matrix).map(T::to_f64);
    q.iter()
        .all(|c| c.is_finite())
        .then(|| Rotation::from_components(q))
}

/// Whether the rotation is recovered or its binary64 frame has normal intermediates.
#[cfg(any(feature = "orbit-scoring-fuzz", test))]
#[doc(hidden)]
pub fn rtn_length_check_applies(r: [f64; 3], v: [f64; 3]) -> bool {
    use std::cell::Cell;

    fn least_bit_exponent(x: f64) -> i32 {
        let bits = x.to_bits();
        let field = ((bits >> 52) & 0x7ff) as i32;
        let significand = (bits & ((1_u64 << 52) - 1)) | (u64::from(field != 0) << 52);
        field.max(1) - 1075 + significand.trailing_zeros() as i32
    }

    let normal = |x: f64| x == 0.0 || x.is_normal();
    let clean = Cell::new(r.into_iter().chain(v).all(normal));
    let certified_cross = |a: [f64; 3], b: [f64; 3]| {
        // The compensated cross product also uses the low parts of each
        // product. Certify their range using the smallest possible nonzero
        // term, including in a cancellation.
        for (i, j) in [(0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)] {
            let (a, b) = (a[i], b[j]);
            if a != 0.0
                && b != 0.0
                && (least_bit_exponent(a) + least_bit_exponent(b) < -1022 || !(a * b).is_finite())
            {
                clean.set(false);
            }
        }
        let result = cross(a, b);
        clean.set(clean.get() && result.into_iter().all(normal));
        result
    };
    let certified_unit = |axis: [f64; 3]| {
        let result = reference_frame_unit(axis)?;
        clean.set(
            clean.get()
                && axis.into_iter().all(|c| c == 0.0 || (c * c).is_normal())
                && axis
                    .into_iter()
                    .zip(result)
                    // A matrix entry can be halved twice in the quaternion formula.
                    .all(|(a, b)| a == 0.0 || (b.is_normal() && least_bit_exponent(b) >= -1020)),
        );
        Some(result)
    };
    local_orbital_rotation_with(r, v, false, certified_cross, certified_unit).is_none()
        || clean.get()
}

/// Form the reference rotation's basis in extended-exponent arithmetic.
/// The momentum and the two in-plane axes each retain their own exponents.
pub(crate) fn recovered_orbital_axes(
    r: [f64; 3],
    v: [f64; 3],
    tnw: bool,
) -> Option<[(ScaledVec3, ScaledF64); 3]> {
    let scaled = |[x, y, z]: [f64; 3]| ScaledVec3::from_vec3(Vec3::new(x, y, z));
    let r = scaled(r);
    let v = scaled(v);
    let first = if tnw { v } else { r };
    let with_norm = |axis: ScaledVec3| {
        let norm_sq = axis
            .x
            .mul(axis.x)
            .add(axis.y.mul(axis.y))
            .add(axis.z.mul(axis.z));
        (!norm_sq.is_zero()).then(|| (axis, norm_sq.sqrt()))
    };
    let transverse = with_norm(r.cross(v).cross(first))?;
    let normal = with_norm(first.cross(unit_scaled_axis(transverse)))?;
    Some([with_norm(first)?, transverse, normal])
}

pub(crate) fn unit_scaled_axis((axis, norm): (ScaledVec3, ScaledF64)) -> ScaledVec3 {
    axis.scalar_mul(ScaledF64::from_f64(1.0).div(norm))
}

fn project_scaled_axis(axis: ScaledVec3, difference: ScaledVec3) -> ScaledF64 {
    // Scale the largest coordinate to one and divide by the norm after the
    // dot product. Equal-magnitude coordinates then share an exact scale.
    let largest = [axis.x, axis.y, axis.z]
        .into_iter()
        .filter(|c| !c.is_zero())
        .max_by(|a, b| a.e.cmp(&b.e).then_with(|| a.m.abs().total_cmp(&b.m.abs())))
        .expect("nonzero recovered axis");
    let axis = axis.scalar_div(scaled_magnitude(largest));
    axis.dot(difference).div(axis.dot(axis).sqrt())
}

fn scaled_magnitude(c: ScaledF64) -> ScaledF64 {
    ScaledF64 {
        m: c.m.abs(),
        e: c.e,
    }
}

pub(crate) fn recovered_orbital_quaternion([x, y, z]: [ScaledVec3; 3]) -> [ScaledF64; 4] {
    let one = ScaledF64::from_f64(1.0);
    let half = ScaledF64::from_f64(0.5);
    let quarter = ScaledF64::from_f64(0.25);
    let threshold = ScaledF64::from_f64(-0.19);
    let trace = x.x.add(y.y).add(z.z);
    let a = |trace: ScaledF64| half.mul(trace.add(one).sqrt());
    if trace.sub(threshold).m > 0.0 {
        let q = a(trace);
        let s = quarter.div(q);
        return [
            q,
            s.mul(y.z.sub(z.y)),
            s.mul(z.x.sub(x.z)),
            s.mul(x.y.sub(y.x)),
        ];
    }
    let trace = x.x.sub(y.y).sub(z.z);
    if trace.sub(threshold).m > 0.0 {
        let q = a(trace);
        let s = quarter.div(q);
        return [
            s.mul(y.z.sub(z.y)),
            q,
            s.mul(x.y.add(y.x)),
            s.mul(x.z.add(z.x)),
        ];
    }
    let trace = y.y.sub(x.x).sub(z.z);
    if trace.sub(threshold).m > 0.0 {
        let q = a(trace);
        let s = quarter.div(q);
        return [
            s.mul(z.x.sub(x.z)),
            s.mul(x.y.add(y.x)),
            q,
            s.mul(y.z.add(z.y)),
        ];
    }
    let q = a(z.z.sub(x.x).sub(y.y));
    let s = quarter.div(q);
    [
        s.mul(x.y.sub(y.x)),
        s.mul(x.z.add(z.x)),
        s.mul(y.z.add(z.y)),
        q,
    ]
}

fn recovered_orbital_components(
    d: [f64; 3],
    r: [f64; 3],
    v: [f64; 3],
    tnw: bool,
) -> Option<[f64; 3]> {
    let axes = recovered_orbital_axes(r, v, tnw)?;
    let [x, y, z] = d.map(ScaledF64::from_f64);
    let difference = ScaledVec3 { x, y, z };
    let projected = axes.map(|(axis, _)| project_scaled_axis(axis, difference));
    let [a, b, c, e] = recovered_orbital_quaternion(axes.map(unit_scaled_axis));
    let s = b.mul(x).add(c.mul(y)).add(e.mul(z));
    let two = ScaledF64::from_f64(2.0);
    let rotated = [
        two.mul(a.mul(x.mul(a).sub(c.mul(z).sub(e.mul(y)))).add(s.mul(b)))
            .sub(x),
        two.mul(a.mul(y.mul(a).sub(e.mul(x).sub(b.mul(z)))).add(s.mul(c)))
            .sub(y),
        two.mul(a.mul(z.mul(a).sub(b.mul(y).sub(c.mul(x)))).add(s.mul(e)))
            .sub(z),
    ];
    // The quaternion formula can cancel large terms when an axis is nearly
    // aligned with a coordinate direction. Use the axis projections if that
    // cancellation or a subnormal difference limits component accuracy.
    let tolerance = ScaledF64::from_f64(16.0 * f64::EPSILON);
    let roundoff_only = rotated.into_iter().zip(projected).all(|(a, b)| {
        scaled_magnitude(a.sub(b))
            .sub(tolerance.mul(scaled_magnitude(b)))
            .m
            <= 0.0
    });
    if roundoff_only && !d.iter().any(|c| c.is_subnormal()) {
        let components = rotated.map(ScaledF64::to_f64);
        if finite3(components) {
            return Some(components);
        }
    }
    Some(projected.map(ScaledF64::to_f64))
}

/// Whether `(r, v)` has a radial direction and an orbit normal, as
/// [`project_rac`] forms them.
pub(crate) fn triad_is_defined(r: [f64; 3], v: [f64; 3]) -> bool {
    orbit_frame(r, v).1.is_some()
}
