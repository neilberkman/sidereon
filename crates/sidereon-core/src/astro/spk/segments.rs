//! State evaluators for additional DAF/SPK segment types.

use super::interpolation::{self, Epochs, MAX_WINDOW};
use super::propagation::{
    d_mod_checked, exact_dyadic_rem_twopi, exact_dyadic_sin_cos, exact_f64_sin_cos_product,
    mxv_checked, prop2b_native_checked, prop2b_scaled_state, prop2b_with_scaled_dt, scaled_cmp,
    scaled_sin_cos, scaled_vrotv, scaled_vsep_s, vcross_checked, vdot_checked, vhat_checked,
    vnorm_checked, vproj_checked, vsep_checked, ExactDyadic,
};
use super::{
    all_finite, chbval, chbval_checked, evaluate_mda_record, f64_to_usize, is_inertial_frame,
    recover_spk_components_checked, segment_end_address, segment_start_address, DafByteOrder,
    SpkError, SpkSegmentDescriptor, SpkStateVector, State6,
};
use crate::astro::body_frames::pck;
use crate::astro::body_frames::spice_math::{
    cspice_pi, cspice_twopi, scaled_cross, scaled_dot, scaled_norm_2, scaled_sum3, scaled_vhat_s,
    ScaledF64,
};
use core::cmp::Ordering;
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive};

#[derive(Clone, Copy)]
struct SegmentWords<'a> {
    bytes: &'a [u8],
    order: DafByteOrder,
}

impl<'a> SegmentWords<'a> {
    fn new(
        bytes: &'a [u8],
        order: DafByteOrder,
        segment: &SpkSegmentDescriptor,
        et: f64,
        context: &'static str,
    ) -> Result<Self, SpkError> {
        finite(et, "ET")?;
        finite(segment.start_et, "segment start ET")?;
        finite(segment.stop_et, "segment stop ET")?;
        if segment.start_et > segment.stop_et {
            return Err(layout("segment coverage bounds"));
        }
        if et < segment.start_et || et > segment.stop_et {
            return Err(SpkError::OutOfCoverage {
                et,
                start_et: segment.start_et,
                stop_et: segment.stop_et,
            });
        }
        if !is_inertial_frame(segment.frame) {
            return Err(SpkError::NonInertialFrameRotation {
                from: segment.frame,
                to: 1,
            });
        }
        let start = (segment_start_address(segment)? - 1)
            .checked_mul(8)
            .ok_or(layout(context))?;
        let end = segment_end_address(segment)?
            .checked_mul(8)
            .ok_or(layout(context))?;
        let bytes = bytes.get(start..end).ok_or(SpkError::Truncated {
            context,
            needed: end,
            actual: bytes.len(),
        })?;
        Ok(Self { bytes, order })
    }

    fn len(self) -> usize {
        self.bytes.len() / 8
    }

    fn read(self, word: usize, field: &'static str) -> Result<f64, SpkError> {
        if word >= self.len() {
            return Err(layout(field));
        }
        self.order.read_f64(self.bytes, word * 8, field)
    }

    fn value(self, word: usize, field: &'static str) -> Result<f64, SpkError> {
        finite(self.read(word, field)?, field)
    }

    fn integer(self, word: usize, field: &'static str) -> Result<usize, SpkError> {
        let value = self.read(word, field)?;
        if value > i32::MAX as f64 {
            return Err(SpkError::InvalidDoubleField { field, value });
        }
        f64_to_usize(value, field)
    }

    fn read_array<const N: usize>(
        self,
        start: usize,
        field: &'static str,
    ) -> Result<[f64; N], SpkError> {
        let mut output = [0.0; N];
        for (i, value) in output.iter_mut().enumerate() {
            *value = self.value(start + i, field)?;
        }
        Ok(output)
    }
}

fn layout(context: &'static str) -> SpkError {
    SpkError::InvalidSegmentLayout { context }
}

fn finite(value: f64, field: &'static str) -> Result<f64, SpkError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(SpkError::InvalidDoubleField { field, value })
    }
}

fn state(values: State6<f64>, field: &'static str) -> Result<SpkStateVector, SpkError> {
    for value in values {
        finite(value, field)?;
    }
    let [x, y, z, vx, vy, vz] = values;
    Ok(SpkStateVector {
        position_km: [x, y, z],
        velocity_km_s: [vx, vy, vz],
    })
}

fn expect_type(segment: &SpkSegmentDescriptor, expected: i32) -> Result<(), SpkError> {
    if segment.data_type == expected {
        Ok(())
    } else {
        Err(SpkError::UnsupportedSegmentType {
            expected,
            actual: segment.data_type,
        })
    }
}

/// An explicit epoch table followed by one copy of every 100th epoch.
struct EpochTable<'a> {
    words: SegmentWords<'a>,
    start: usize,
    count: usize,
    field: &'static str,
}

impl<'a> EpochTable<'a> {
    fn validate(
        words: SegmentWords<'a>,
        start: usize,
        count: usize,
        directory_count: usize,
        field: &'static str,
        directory_field: &'static str,
    ) -> Result<Self, SpkError> {
        let end = start.checked_add(count).ok_or(layout(field))?;
        if count == 0
            || end
                .checked_add(directory_count)
                .ok_or(layout(directory_field))?
                > words.len()
        {
            return Err(layout(field));
        }
        let table = Self {
            words,
            start,
            count,
            field,
        };
        let mut previous = f64::NEG_INFINITY;
        for i in 0..count {
            let epoch = table.get(i)?;
            if epoch <= previous {
                return Err(SpkError::InvalidDoubleField {
                    field,
                    value: epoch,
                });
            }
            previous = epoch;
            if (i + 1).is_multiple_of(100) && i / 100 < directory_count {
                let value = words.value(end + i / 100, directory_field)?;
                if value != epoch {
                    return Err(SpkError::InvalidDoubleField {
                        field: directory_field,
                        value,
                    });
                }
            }
        }
        Ok(table)
    }

    fn get(&self, i: usize) -> Result<f64, SpkError> {
        if i >= self.count {
            return Err(layout(self.field));
        }
        self.words.value(self.start + i, self.field)
    }

    /// Number of epochs preceding the request, optionally including a match.
    fn rank(&self, et: f64, include_match: bool) -> Result<usize, SpkError> {
        let mut low = 0;
        let mut high = self.count;
        while low < high {
            let mid = low + (high - low) / 2;
            let epoch = self.get(mid)?;
            if epoch < et || (include_match && epoch == et) {
                low = mid + 1;
            } else {
                high = mid;
            }
        }
        Ok(low)
    }
}

/// Evaluate a type-1 SPK segment (fixed-size modified difference arrays).
///
/// At a record epoch, the difference line ending at that epoch is used.
pub fn evaluate_type1_state(
    bytes: &[u8],
    order: DafByteOrder,
    segment: &SpkSegmentDescriptor,
    et: f64,
) -> Result<SpkStateVector, SpkError> {
    const DIM: usize = 15;
    const LINE: usize = 4 * DIM + 11;
    expect_type(segment, 1)?;
    let words = SegmentWords::new(bytes, order, segment, et, "type-1 segment")?;
    let count = words.integer(words.len() - 1, "type-1 record count")?;
    let directory_count = count / 100;
    let epochs_start = count
        .checked_mul(LINE)
        .ok_or(layout("type-1 record count"))?;
    let expected = epochs_start.checked_add(count + directory_count + 1);
    if expected != Some(words.len()) {
        return Err(layout("type-1 record count and segment length"));
    }
    let epochs = EpochTable::validate(
        words,
        epochs_start,
        count,
        directory_count,
        "type-1 epoch",
        "type-1 epoch directory",
    )?;
    let index = epochs.rank(et, false)?;
    if index == count {
        return Err(layout("type-1 record epochs end before the requested ET"));
    }
    let mut record = [0.0; LINE + 1];
    record[1..].copy_from_slice(&words.read_array::<LINE>(index * LINE, "type-1 difference line")?);
    evaluate_mda_record(&record, DIM, et, true)
}

/// Evaluate a type-14 SPK segment (unequally spaced Chebyshev expansions).
///
/// Each record has six independent expansions. At a shared interval
/// boundary, the record starting there takes precedence.
pub fn evaluate_type14_state(
    bytes: &[u8],
    order: DafByteOrder,
    segment: &SpkSegmentDescriptor,
    et: f64,
) -> Result<SpkStateVector, SpkError> {
    expect_type(segment, 14)?;
    SegmentWords::new(bytes, order, segment, et, "type-14 segment")?;
    let (count, packet) = pck::type14_packet(
        bytes,
        order,
        segment_start_address(segment)?,
        segment_end_address(segment)?,
        et,
    )?;
    let mid = finite(packet[0], "type-14 MID")?;
    let radius = finite(packet[1], "type-14 RADIUS")?;
    if radius <= 0.0 {
        return Err(SpkError::InvalidDoubleField {
            field: "type-14 RADIUS",
            value: radius,
        });
    }
    for &coefficient in &packet[2..] {
        finite(coefficient, "type-14 coefficient")?;
    }
    let mut native = [0.0; 6];
    let mut range_ok = [true; 6];
    for axis in 0..6 {
        let start = 2 + axis * count;
        (native[axis], range_ok[axis]) =
            chbval_checked(&packet[start..start + count], mid, radius, et);
    }
    let values = recover_spk_components_checked(native, range_ok, "type-14 state", || {
        let mut exact = core::array::from_fn(|_| num_rational::BigRational::default());
        for (axis, value) in exact.iter_mut().enumerate() {
            let start = 2 + axis * count;
            *value = chbval(&packet[start..start + count], mid, radius, et)?;
        }
        Ok(exact)
    })?;
    state(values, "type-14 state")
}

macro_rules! polynomial_evaluator {
    ($name:ident, $data_type:literal, $description:literal) => {
        #[doc = $description]
        pub fn $name(
            bytes: &[u8],
            order: DafByteOrder,
            segment: &SpkSegmentDescriptor,
            et: f64,
        ) -> Result<SpkStateVector, SpkError> {
            expect_type(segment, $data_type)?;
            polynomial_state(bytes, order, segment, et)
        }
    };
}

polynomial_evaluator!(
    evaluate_type8_state,
    8,
    "Evaluate a type-8 SPK segment with equally spaced Lagrange interpolation."
);
polynomial_evaluator!(
    evaluate_type9_state,
    9,
    "Evaluate a type-9 SPK segment with unequally spaced Lagrange interpolation."
);
polynomial_evaluator!(
    evaluate_type12_state,
    12,
    "Evaluate a type-12 SPK segment with equally spaced Hermite interpolation."
);
polynomial_evaluator!(
    evaluate_type13_state,
    13,
    "Evaluate a type-13 SPK segment with unequally spaced Hermite interpolation."
);

fn polynomial_state(
    bytes: &[u8],
    order: DafByteOrder,
    segment: &SpkSegmentDescriptor,
    et: f64,
) -> Result<SpkStateVector, SpkError> {
    let data_type = segment.data_type;
    let equal = matches!(data_type, 8 | 12);
    let hermite = matches!(data_type, 12 | 13);
    let (context, count_field, window_field, state_field) = match data_type {
        8 => (
            "type-8 segment",
            "type-8 state count",
            "type-8 degree",
            "type-8 state",
        ),
        9 => (
            "type-9 segment",
            "type-9 state count",
            "type-9 degree",
            "type-9 state",
        ),
        12 => (
            "type-12 segment",
            "type-12 state count",
            "type-12 window size minus one",
            "type-12 state",
        ),
        _ => (
            "type-13 segment",
            "type-13 state count",
            "type-13 window size minus one",
            "type-13 state",
        ),
    };
    let words = SegmentWords::new(bytes, order, segment, et, context)?;
    let trailer = if equal { 4 } else { 2 };
    let trailer_start = words.len().checked_sub(trailer).ok_or(layout(context))?;
    let count = words.integer(words.len() - 1, count_field)?;
    let degree = words.integer(words.len() - 2, window_field)?;
    let degree_bounds = if hermite { 0..=13 } else { 1..=27 };
    if !degree_bounds.contains(&degree) || degree >= count {
        return Err(layout(window_field));
    }
    let window = degree + 1;
    let packet_words = count.checked_mul(6).ok_or(layout(count_field))?;
    let mut times = [0.0; MAX_WINDOW];
    let (first, epochs) = if equal {
        if packet_words != trailer_start {
            return Err(layout(count_field));
        }
        let (epoch_field, step_field) = if hermite {
            ("type-12 initial epoch", "type-12 step")
        } else {
            ("type-8 initial epoch", "type-8 step")
        };
        let start = words.value(trailer_start, epoch_field)?;
        let step = words.value(trailer_start + 1, step_field)?;
        if step <= 0.0 {
            return Err(SpkError::InvalidDoubleField {
                field: step_field,
                value: step,
            });
        }
        let diff = et - start;
        let offset = diff / step;
        // SPKR08 uses the nearest sample for an odd window and the
        // truncated offset for an even window.
        let index = if !window.is_multiple_of(2) {
            nearest_integer(offset)
        } else {
            offset.trunc()
        };
        let window_ok = diff.is_finite()
            && offset.is_finite()
            && index.is_finite()
            && index >= f64::from(i32::MIN + 1)
            && index <= f64::from(i32::MAX - 1);
        let first = if window_ok {
            let max_idx = count - window + degree / 2;
            let idx = if index <= 0.0 {
                0usize
            } else if index >= max_idx as f64 {
                max_idx
            } else {
                index as usize
            };
            idx.saturating_sub(degree / 2).min(count - window)
        } else {
            exact_equal_window_first(et, start, step, window, degree, count)
        };
        let shift = first as f64 * step;
        let first_epoch = start + shift;
        let first_epoch_ok = window_ok && shift.is_finite() && first_epoch.is_finite();
        (
            first,
            Epochs::Equal {
                start,
                first_index: first,
                first_epoch,
                first_epoch_ok,
                step,
            },
        )
    } else {
        let directory = (count - 1) / 100;
        if packet_words.checked_add(count + directory) != Some(trailer_start) {
            return Err(layout(count_field));
        }
        let (epoch_field, directory_field) = if hermite {
            ("type-13 epoch", "type-13 epoch directory")
        } else {
            ("type-9 epoch", "type-9 epoch directory")
        };
        let table = EpochTable::validate(
            words,
            packet_words,
            count,
            directory,
            epoch_field,
            directory_field,
        )?;
        let rank = table.rank(et, false)?;
        let low = rank.saturating_sub(1);
        let mut middle = low;
        if !window.is_multiple_of(2) && rank > 0 && rank < count {
            let t_low = table.get(low)?;
            let t_rank = table.get(rank)?;
            let d_hi = et - t_rank;
            let d_lo = et - t_low;
            let closer_to_rank = if d_lo.is_finite() && d_hi.is_finite() {
                d_hi.abs() <= d_lo.abs()
            } else {
                let r = |v| BigRational::from_float(v).expect("finite epoch");
                (r(et) - r(t_rank)).abs() <= (r(et) - r(t_low)).abs()
            };
            if closer_to_rank {
                middle = rank;
            }
        }
        let first = middle.saturating_sub(degree / 2).min(count - window);
        for (i, epoch) in times[..window].iter_mut().enumerate() {
            *epoch = table.get(first + i)?;
        }
        (first, Epochs::Unequal(&times[..window]))
    };

    let mut packets = [[0.0; 6]; MAX_WINDOW];
    for (i, packet) in packets[..window].iter_mut().enumerate() {
        *packet = words.read_array((first + i) * 6, state_field)?;
    }
    let mut output = [0.0; 6];
    if hermite {
        for axis in 0..3 {
            (output[axis], output[axis + 3]) =
                hermite_component(&packets[..window], axis, epochs, et, state_field)?;
        }
    } else {
        for (axis, value) in output.iter_mut().enumerate() {
            *value = lagrange_component(&packets[..window], axis, epochs, et, state_field)?;
        }
    }
    state(output, state_field)
}

fn exact_equal_window_first(
    et: f64,
    start: f64,
    step: f64,
    window: usize,
    degree: usize,
    count: usize,
) -> usize {
    let r = |v| BigRational::from_float(v).expect("finite epoch");
    let offset = (r(et) - r(start)) / r(step);
    let idx: BigInt = if !window.is_multiple_of(2) {
        let half = BigRational::new(1.into(), 2.into());
        if offset.is_negative() {
            -((half - offset).floor().to_integer())
        } else {
            (offset + half).floor().to_integer()
        }
    } else {
        offset.trunc().to_integer()
    };
    let shifted = idx - BigInt::from(degree / 2);
    if shifted <= BigInt::ZERO {
        0
    } else {
        let max_first = count - window;
        if shifted >= BigInt::from(max_first) {
            max_first
        } else {
            shifted.to_usize().unwrap_or(max_first)
        }
    }
}

fn nearest_integer(value: f64) -> f64 {
    // SPICELIB's NINT evaluates the addition before taking the floor.
    if value >= 0.0 {
        (value + 0.5).floor()
    } else {
        -(0.5 - value).floor()
    }
}

fn lagrange_component<const N: usize>(
    packets: &[[f64; N]],
    axis: usize,
    epochs: Epochs<'_>,
    et: f64,
    field: &'static str,
) -> Result<f64, SpkError> {
    let mut values = [0.0; MAX_WINDOW];
    for (value, packet) in values.iter_mut().zip(packets) {
        *value = packet[axis];
    }
    interpolation::lagrange(epochs, &values[..packets.len()], et, field)
}

fn hermite_component<const N: usize>(
    packets: &[[f64; N]],
    axis: usize,
    epochs: Epochs<'_>,
    et: f64,
    field: &'static str,
) -> Result<(f64, f64), SpkError> {
    let mut values = [[0.0; 2]; MAX_WINDOW];
    for (pair, packet) in values.iter_mut().zip(packets) {
        *pair = [packet[axis], packet[axis + 3]];
    }
    interpolation::hermite(epochs, &values[..packets.len()], et, field)
}

fn hermite_value_component<const N: usize>(
    packets: &[[f64; N]],
    axis: usize,
    epochs: Epochs<'_>,
    et: f64,
    field: &'static str,
) -> Result<f64, SpkError> {
    let mut values = [[0.0; 2]; MAX_WINDOW];
    for (pair, packet) in values.iter_mut().zip(packets) {
        *pair = [packet[axis], packet[axis + 3]];
    }
    interpolation::hermite_value(epochs, &values[..packets.len()], et, field)
}

/// Evaluate a type-18 SPK segment (ESOC subtypes 0 and 1).
///
/// The interpolation window shrinks at the ends of the sample interval.
pub fn evaluate_type18_state(
    bytes: &[u8],
    order: DafByteOrder,
    segment: &SpkSegmentDescriptor,
    et: f64,
) -> Result<SpkStateVector, SpkError> {
    expect_type(segment, 18)?;
    let words = SegmentWords::new(bytes, order, segment, et, "type-18 segment")?;
    let record = EsocSegment::read(words, false)?;
    record.evaluate(et)
}

/// Evaluate a type-19 SPK segment (piecewise ESOC subtypes 0, 1 and 2).
///
/// At shared interval endpoints the segment's boundary-selection flag
/// determines which mini-segment supplies the interpolation data.
pub fn evaluate_type19_state(
    bytes: &[u8],
    order: DafByteOrder,
    segment: &SpkSegmentDescriptor,
    et: f64,
) -> Result<SpkStateVector, SpkError> {
    expect_type(segment, 19)?;
    let words = SegmentWords::new(bytes, order, segment, et, "type-19 segment")?;
    let trailers = words
        .len()
        .checked_sub(2)
        .ok_or(layout("type-19 control words"))?;
    let select = words.value(trailers, "type-19 interval selection flag")?;
    if select != -1.0 && select != 1.0 {
        return Err(layout("type-19 interval selection flag"));
    }
    let count = words.integer(trailers + 1, "type-19 interval count")?;
    let directory = count / 100;
    let boundaries = count + 1;
    let ptr_base = trailers
        .checked_sub(boundaries)
        .ok_or(layout("type-19 mini-segment pointers"))?;
    let bound_base = ptr_base
        .checked_sub(boundaries + directory)
        .ok_or(layout("type-19 interval count"))?;
    let times = EpochTable::validate(
        words,
        bound_base,
        boundaries,
        directory,
        "type-19 interval boundary",
        "type-19 interval directory",
    )?;
    if count == 0 || segment.start_et < times.get(0)? || segment.stop_et > times.get(count)? {
        return Err(layout("type-19 interpolation interval coverage"));
    }
    let selected = times
        .rank(et, select == 1.0)?
        .saturating_sub(1)
        .min(count - 1);
    let mut begin = words.integer(ptr_base, "type-19 first mini-segment pointer")?;
    if begin != 1 {
        return Err(layout("type-19 first mini-segment pointer"));
    }
    let mut result = None;
    for i in 0..count {
        let next = words.integer(ptr_base + i + 1, "type-19 mini-segment pointer")?;
        if next <= begin || next > bound_base + 1 {
            return Err(layout("type-19 mini-segment pointer"));
        }
        let mini = SegmentWords {
            bytes: &words.bytes[(begin - 1) * 8..(next - 1) * 8],
            order,
        };
        let record = EsocSegment::read(mini, true)?;
        if record.epochs.get(0)? > times.get(i)?
            || record.epochs.get(record.epochs.count - 1)? < times.get(i + 1)?
        {
            return Err(layout("type-19 mini-segment epoch coverage"));
        }
        if i == selected {
            result = Some(record);
        }
        begin = next;
    }
    if begin != bound_base + 1 {
        return Err(layout("type-19 final mini-segment pointer"));
    }
    result.ok_or(layout("type-19 interval index"))?.evaluate(et)
}

struct EsocSegment<'a> {
    epochs: EpochTable<'a>,
    window: usize,
    subtype: usize,
    state_field: &'static str,
}

impl<'a> EsocSegment<'a> {
    fn read(words: SegmentWords<'a>, piecewise: bool) -> Result<Self, SpkError> {
        let (subtype_field, window_field, count_field, epoch_field, directory_field, state_field) =
            if piecewise {
                (
                    "type-19 subtype",
                    "type-19 window size",
                    "type-19 packet count",
                    "type-19 packet epoch",
                    "type-19 packet directory",
                    "type-19 state",
                )
            } else {
                (
                    "type-18 subtype",
                    "type-18 window size",
                    "type-18 packet count",
                    "type-18 packet epoch",
                    "type-18 packet directory",
                    "type-18 state",
                )
            };
        let trailer = words.len().checked_sub(3).ok_or(layout(count_field))?;
        let subtype = words.integer(trailer, subtype_field)?;
        let (packet_size, max_window) = match (piecewise, subtype) {
            (false, 0) => (12, 8),
            (false, 1) => (6, 16),
            (true, 0) => (12, 14),
            (true, 1) => (6, 28),
            // SPKR19 validates subtype 2 with `mxwnsz[2] = 28` (even, 2..=28).
            (true, 2) => (6, 28),
            _ => return Err(layout(subtype_field)),
        };
        let window = words.integer(trailer + 1, window_field)?;
        if !(2..=max_window).contains(&window) || !window.is_multiple_of(2) {
            return Err(layout(window_field));
        }
        let count = words.integer(trailer + 2, count_field)?;
        if count < 2 {
            return Err(layout(count_field));
        }
        let directory_count = (count - 1) / 100;
        let epoch_start = count.checked_mul(packet_size).ok_or(layout(count_field))?;
        if epoch_start.checked_add(count + directory_count) != Some(trailer) {
            return Err(layout(count_field));
        }
        let epochs = EpochTable::validate(
            words,
            epoch_start,
            count,
            directory_count,
            epoch_field,
            directory_field,
        )?;
        Ok(Self {
            epochs,
            window,
            subtype,
            state_field,
        })
    }

    fn evaluate(&self, et: f64) -> Result<SpkStateVector, SpkError> {
        let low = self.epochs.rank(et, false)?.max(1);
        // SPKR18 and SPKR19 cap each half-window independently. A stored
        // window larger than the packet count can still describe valid data.
        let left = (self.window / 2).min(low);
        let right = (self.window / 2).min(self.epochs.count - low);
        let first = low - left;
        let n = left + right;
        let mut times = [0.0; MAX_WINDOW];
        for (i, time) in times[..n].iter_mut().enumerate() {
            *time = self.epochs.get(first + i)?;
        }
        let epochs = Epochs::Unequal(&times[..n]);
        let words = self.epochs.words;
        let mut output = [0.0; 6];
        if self.subtype == 0 {
            let mut packets = [[0.0; 12]; MAX_WINDOW];
            for (i, packet) in packets[..n].iter_mut().enumerate() {
                *packet = words.read_array((first + i) * 12, self.state_field)?;
            }
            for axis in 0..3 {
                output[axis] =
                    hermite_value_component(&packets[..n], axis, epochs, et, self.state_field)?;
                output[axis + 3] =
                    hermite_value_component(&packets[..n], axis + 6, epochs, et, self.state_field)?;
            }
        } else {
            let mut packets = [[0.0; 6]; MAX_WINDOW];
            for (i, packet) in packets[..n].iter_mut().enumerate() {
                *packet = words.read_array((first + i) * 6, self.state_field)?;
            }
            if self.subtype == 1 {
                for (axis, value) in output.iter_mut().enumerate() {
                    *value = lagrange_component(&packets[..n], axis, epochs, et, self.state_field)?;
                }
            } else {
                for axis in 0..3 {
                    (output[axis], output[axis + 3]) =
                        hermite_component(&packets[..n], axis, epochs, et, self.state_field)?;
                }
            }
        }
        state(output, self.state_field)
    }
}

/// Evaluate a type-17 SPK segment (equinoctial elements with secular rates).
pub fn evaluate_type17_state(
    bytes: &[u8],
    order: DafByteOrder,
    segment: &SpkSegmentDescriptor,
    et: f64,
) -> Result<SpkStateVector, SpkError> {
    expect_type(segment, 17)?;
    let words = SegmentWords::new(bytes, order, segment, et, "type-17 segment")?;
    if words.len() != 12 {
        return Err(layout("type-17 record length"));
    }
    let rec: [f64; 12] = words.read_array(0, "type-17 record")?;
    let [_epoch, a, h0, k0, ..] = rec;
    if a <= 0.0 {
        return Err(SpkError::InvalidDoubleField {
            field: "type-17 semi-major axis",
            value: a,
        });
    }
    let ecc_s = scaled_norm_2(ScaledF64::from_f64(h0), ScaledF64::from_f64(k0));
    let ecc = ecc_s.to_f64();
    if ecc > 0.9 {
        return Err(SpkError::InvalidDoubleField {
            field: "type-17 eccentricity",
            value: ecc,
        });
    }

    if let Some(native) = type17_native_checked(rec, et)? {
        return state(native, "type-17 state");
    }
    let scaled = type17_scaled(rec, et)?;
    state(scaled, "type-17 state")
}

/// Evaluate SPK type 17 on the SPICELIB `EQNCPV` binary64 path when every
/// computed intermediate stays finite.
fn type17_native_checked(rec: [f64; 12], et: f64) -> Result<Option<State6<f64>>, SpkError> {
    use libm::{cos, sin, sqrt};

    let [epoch, a, h0, k0, longitude, p0, q0, periapse_rate, longitude_rate, node_rate, ra, dec] =
        rec;
    let h0_2 = h0 * h0;
    let k0_2 = k0 * k0;
    let ecc2_0 = h0_2 + k0_2;
    let ecc0 = sqrt(ecc2_0);
    if !all_finite(&[h0_2, k0_2, ecc2_0, ecc0]) {
        return Ok(None);
    }

    let sa = sin(ra);
    let ca = cos(ra);
    let sd = sin(dec);
    let cd = cos(dec);
    let m01 = -ca * sd;
    let m02 = ca * cd;
    let m11 = -sa * sd;
    let m12 = sa * cd;
    if !all_finite(&[sa, ca, sd, cd, m01, m02, m11, m12]) {
        return Ok(None);
    }
    let transform = [[-sa, m01, m02], [ca, m11, m12], [0.0, cd, sd]];

    let dt = et - epoch;
    let periapse = dt * periapse_rate;
    let can = cos(periapse);
    let san = sin(periapse);
    let h_a = h0 * can;
    let h_b = k0 * san;
    let h = h_a + h_b;
    let k_a = k0 * can;
    let k_b = h0 * san;
    let k = k_a - k_b;

    let node = dt * node_rate;
    let cn = cos(node);
    let sn = sin(node);
    let p_a = p0 * cn;
    let p_b = q0 * sn;
    let p = p_a + p_b;
    let q_a = q0 * cn;
    let q_b = p0 * sn;
    let q = q_a - q_b;

    let prate = periapse_rate - node_rate;
    let h2 = h * h;
    let k2 = k * k;
    let omh2 = 1.0 - h2;
    let omh2k2 = omh2 - k2;
    let root_om = sqrt(omh2k2);
    let b_den = root_om + 1.0;
    let b = 1.0 / b_den;

    let p2 = p * p;
    let q2 = q * q;
    let den_1 = p2 + 1.0;
    let den = den_1 + q2;
    let di = 1.0 / den;
    let f0_num = 1.0 - p2 + q2;
    let f1_a = p * 2.0;
    let f1_num = f1_a * q;
    let f2_num = p * -2.0;
    let g1_num = p2 + 1.0 - q2;
    let g2_num = q * 2.0;
    let f = [f0_num * di, f1_num * di, f2_num * di];
    let g = [f1_num * di, g1_num * di, g2_num * di];

    let mldt_dt = longitude_rate * dt;
    let (mod_ml, mod_ok) = d_mod_checked(mldt_dt, cspice_twopi());
    let ml = longitude + mod_ml;

    if !(mod_ok
        && all_finite(&[
            dt, periapse, can, san, h_a, h_b, h, k_a, k_b, k, node, cn, sn, p_a, p_b, p, q_a, q_b,
            q, prate, h2, k2, omh2, omh2k2, root_om, b_den, b, p2, q2, den_1, den, di, f0_num,
            f1_a, f1_num, f2_num, g1_num, g2_num, f[0], f[1], f[2], g[0], g[1], g[2], mldt_dt, ml,
        ]))
    {
        return Ok(None);
    }

    let Some(eccentric_longitude) = kepleq_native_checked(ml, h, k)? else {
        return Ok(None);
    };
    let sf = sin(eccentric_longitude);
    let cf = cos(eccentric_longitude);
    let bh2 = b * h2;
    let om_bh2 = 1.0 - bh2;
    let x1_a = om_bh2 * cf;
    let hk = h * k;
    let hkb = hk * b;
    let x1_b = hkb * sf;
    let x1_c = x1_b - k;
    let x1_in = x1_a + x1_c;
    let x1 = a * x1_in;

    let bk2 = b * k2;
    let om_bk2 = 1.0 - bk2;
    let y1_a = om_bk2 * sf;
    let y1_b = hkb * cf;
    let y1_c = y1_b - h;
    let y1_in = y1_a + y1_c;
    let y1 = a * y1_in;

    let rb_a = h * sf;
    let rb_b = k * cf;
    let rb = rb_a + rb_b;
    let one_minus_rb = 1.0 - rb;
    let r = a * one_minus_rb;
    let ra1 = longitude_rate * a;
    let ra2 = ra1 * a;
    let speed_scale = ra2 / r;

    let hb = h * b;
    let hbrb = hb * rb;
    let dx1_in = -sf + hbrb;
    let dx1 = speed_scale * dx1_in;
    let kb = k * b;
    let kbrb = kb * rb;
    let dy1_in = cf - kbrb;
    let dy1 = speed_scale * dy1_in;

    let pr_over_lr = periapse_rate / longitude_rate;
    let nfac = 1.0 - pr_over_lr;
    let dx_a = nfac * dx1;
    let dx_b = prate * y1;
    let dx = dx_a - dx_b;
    let dy_a = nfac * dy1;
    let dy_b = prate * x1;
    let dy = dy_a + dy_b;

    if !all_finite(&[
        sf,
        cf,
        bh2,
        om_bh2,
        x1_a,
        hk,
        hkb,
        x1_b,
        x1_c,
        x1_in,
        x1,
        bk2,
        om_bk2,
        y1_a,
        y1_b,
        y1_c,
        y1_in,
        y1,
        rb_a,
        rb_b,
        rb,
        one_minus_rb,
        r,
        ra1,
        ra2,
        speed_scale,
        hb,
        hbrb,
        dx1_in,
        dx1,
        kb,
        kbrb,
        dy1_in,
        dy1,
        pr_over_lr,
        nfac,
        dx_a,
        dx_b,
        dx,
        dy_a,
        dy_b,
        dy,
    ]) {
        return Ok(None);
    }

    let mut position = [0.0; 3];
    for i in 0..3 {
        let pa = x1 * f[i];
        let pb = y1 * g[i];
        let ps = pa + pb;
        if !all_finite(&[pa, pb, ps]) {
            return Ok(None);
        }
        position[i] = ps;
    }
    let temp0 = -node_rate * position[1];
    let temp1 = node_rate * position[0];
    if !all_finite(&[temp0, temp1]) {
        return Ok(None);
    }
    let temp = [temp0, temp1, 0.0];
    let mut velocity = [0.0; 3];
    for i in 0..3 {
        let va = dx * f[i];
        let vb = dy * g[i];
        let s1 = temp[i] + va;
        let vs = s1 + vb;
        if !all_finite(&[va, vb, s1, vs]) {
            return Ok(None);
        }
        velocity[i] = vs;
    }
    let ([x, y, z], pos_ok) = mxv_checked(&transform, position);
    let ([vx, vy, vz], vel_ok) = mxv_checked(&transform, velocity);
    if !(pos_ok && vel_ok) {
        return Ok(None);
    }
    Ok(Some([x, y, z, vx, vy, vz]))
}

/// KEPLEQ and KPSOLV on the SPICELIB binary64 path, returning `Ok(None)` when
/// any computed intermediate is non-finite.
fn kepleq_native_checked(ml: f64, h: f64, k: f64) -> Result<Option<f64>, SpkError> {
    use libm::{cos, sin, sqrt};

    let h2 = h * h;
    let k2 = k * k;
    let ecc2 = h2 + k2;
    if ecc2 >= 0.81 || !ecc2.is_finite() {
        return Err(SpkError::InvalidDoubleField {
            field: "type-17 squared eccentricity",
            value: ecc2,
        });
    }
    finite(ml, "type-17 mean longitude")?;
    let sh = sin(ml);
    let ch = cos(ml);
    let hr_a = -h * ch;
    let hr_b = k * sh;
    let hr = hr_a + hr_b;
    let kr_a = h * sh;
    let kr_b = k * ch;
    let kr = kr_a + kr_b;
    let hr2 = hr * hr;
    let kr2 = kr * kr;
    let ecc_rot2 = hr2 + kr2;
    if ecc_rot2 >= 1.0 || !ecc_rot2.is_finite() {
        return Err(SpkError::InvalidDoubleField {
            field: "type-17 squared eccentricity",
            value: ecc_rot2,
        });
    }
    let ecc = sqrt(ecc_rot2);
    if !all_finite(&[
        sh, ch, hr_a, hr_b, hr, kr_a, kr_b, kr, hr2, kr2, ecc_rot2, ecc,
    ]) {
        return Ok(None);
    }
    let (mut lower, mut upper) = if hr < 0.0 {
        (-ecc, 0.0)
    } else if hr > 0.0 {
        (0.0, ecc)
    } else {
        return Ok(Some(ml + 0.0));
    };
    let one_minus_ecc = 1.0 - ecc;
    let inv_ome = 1.0 / one_minus_ecc;
    if !all_finite(&[one_minus_ecc, inv_ome]) {
        return Ok(None);
    }
    let iterations = (nearest_integer(inv_ome) as usize).clamp(1, 32);
    let mut x = 0.0;
    for _ in 0..iterations {
        let sum = lower + upper;
        let half = sum * 0.5;
        x = half.min(upper).max(lower);
        let cx = cos(x);
        let sx = sin(x);
        let t1 = hr * cx;
        let t2 = kr * sx;
        let r1 = x - t1;
        let residual = r1 - t2;
        if !all_finite(&[sum, half, x, cx, sx, t1, t2, r1, residual]) {
            return Ok(None);
        }
        if residual > 0.0 {
            upper = x;
        } else {
            lower = x;
        }
    }
    for _ in 0..5 {
        let cosx = cos(x);
        let sinx = sin(x);
        let t1 = hr * cosx;
        let t2 = kr * sinx;
        let r1 = x - t1;
        let residual = r1 - t2;
        let s1 = hr * sinx;
        let s2 = kr * cosx;
        let s_a = s1 + 1.0;
        let slope = s_a - s2;
        let step = residual / slope;
        let next_x = x - step;
        if !all_finite(&[
            cosx, sinx, t1, t2, r1, residual, s1, s2, s_a, slope, step, next_x,
        ]) {
            return Ok(None);
        }
        x = next_x;
    }
    let out = ml + x;
    if !out.is_finite() {
        return Ok(None);
    }
    Ok(Some(out))
}

/// Overflow- and underflow-free type-17 equinoctial evaluation in `ScaledF64`.
fn type17_scaled(rec: [f64; 12], et: f64) -> Result<State6<f64>, SpkError> {
    use libm::{cos, sin};

    let [epoch, a, h0, k0, longitude, p0, q0, periapse_rate, longitude_rate, node_rate, ra, dec] =
        rec;
    let a_s = ScaledF64::from_f64(a);
    let h0_s = ScaledF64::from_f64(h0);
    let k0_s = ScaledF64::from_f64(k0);
    let p0_s = ScaledF64::from_f64(p0);
    let q0_s = ScaledF64::from_f64(q0);
    let pr_s = ScaledF64::from_f64(periapse_rate);
    let lr_s = ScaledF64::from_f64(longitude_rate);
    let nr_s = ScaledF64::from_f64(node_rate);

    let (sa_s, ca_s) = scaled_sin_cos(ScaledF64::from_f64(ra));
    let (sd_s, cd_s) = scaled_sin_cos(ScaledF64::from_f64(dec));
    let transform = [
        [sa_s.neg(), ca_s.neg().mul(sd_s), ca_s.mul(cd_s)],
        [ca_s, sa_s.neg().mul(sd_s), sa_s.mul(cd_s)],
        [ScaledF64::ZERO, cd_s, sd_s],
    ];

    let (san_s, can_s) = exact_f64_sin_cos_product(et, epoch, periapse_rate);
    let h_s = h0_s.mul(can_s).add(k0_s.mul(san_s));
    let k_s = k0_s.mul(can_s).sub(h0_s.mul(san_s));
    let ecc2_s = h_s.mul(h_s).add(k_s.mul(k_s));
    let ecc2 = ecc2_s.to_f64();
    if ecc2 >= 0.81 || !ecc2.is_finite() {
        return Err(SpkError::InvalidDoubleField {
            field: "type-17 squared eccentricity",
            value: ecc2,
        });
    }

    let (sn_s, cn_s) = exact_f64_sin_cos_product(et, epoch, node_rate);
    let p_s = p0_s.mul(cn_s).add(q0_s.mul(sn_s));
    let q_s = q0_s.mul(cn_s).sub(p0_s.mul(sn_s));
    let prate_s = pr_s.sub(nr_s);

    let b_s = ScaledF64::ONE.div(ScaledF64::ONE.sub(ecc2_s).sqrt().add(ScaledF64::ONE));
    let p2_s = p_s.mul(p_s);
    let q2_s = q_s.mul(q_s);
    let den_s = scaled_sum3(p2_s, ScaledF64::ONE, q2_s);
    let two_pq = p_s.mul(q_s).mul_f64(2.0).div(den_s);
    let f_s = [
        scaled_sum3(ScaledF64::ONE, p2_s.neg(), q2_s).div(den_s),
        two_pq,
        p_s.mul_f64(-2.0).div(den_s),
    ];
    let g_s = [
        two_pq,
        scaled_sum3(p2_s, ScaledF64::ONE, q2_s.neg()).div(den_s),
        q_s.mul_f64(2.0).div(den_s),
    ];

    // Form `ml = longitude + (et - epoch) * longitude_rate` without lossy
    // pre-reduction: evaluate `libm::sin`/`libm::cos` directly on finite
    // binary64 angles when `dt * longitude_rate == 0`, and reduce exact dyadic
    // mean longitudes against true `pi` otherwise.
    let dt_zero = et == epoch || longitude_rate == 0.0;
    let ml_exact = if dt_zero {
        ExactDyadic::from_f64(longitude)
    } else {
        ExactDyadic::from_f64(longitude)
            .add(&ExactDyadic::diff(et, epoch).mul(&ExactDyadic::from_f64(longitude_rate)))
    };
    let (sh_s, ch_s) = if dt_zero {
        scaled_sin_cos(ScaledF64::from_f64(longitude))
    } else {
        exact_dyadic_sin_cos(&ml_exact)
    };
    let hr_s = h_s.neg().mul(ch_s).add(k_s.mul(sh_s));
    let kr_s = h_s.mul(sh_s).add(k_s.mul(ch_s));
    let ecc_rot_s = scaled_norm_2(hr_s, kr_s);
    // Decide the small-root linearization by `hr_s`, which bounds `|x| <= 10 * |hr|`:
    // for `|hr| < 2^-32`, `hr / (1 - kr)` has relative error `< 200 * hr^2 < 2^-56`.
    let x_s = if hr_s.m == 0.0 {
        ScaledF64::ZERO
    } else if hr_s.e < -32 {
        hr_s.div(ScaledF64::ONE.sub(kr_s))
    } else {
        let hr = hr_s.to_f64();
        let kr = kr_s.to_f64();
        let ecc_rot = ecc_rot_s.to_f64();
        let (mut lower, mut upper) = if hr < 0.0 {
            (-ecc_rot, 0.0)
        } else {
            (0.0, ecc_rot)
        };
        let iterations = (nearest_integer(1.0 / (1.0 - ecc_rot)) as usize).clamp(1, 32);
        let mut x = 0.0;
        for _ in 0..iterations {
            x = ((lower + upper) * 0.5).min(upper).max(lower);
            let residual = x - hr * cos(x) - kr * sin(x);
            if residual > 0.0 {
                upper = x;
            } else {
                lower = x;
            }
        }
        for _ in 0..5 {
            let cosx = cos(x);
            let sinx = sin(x);
            let residual = x - hr * cosx - kr * sinx;
            let slope = hr * sinx + 1.0 - kr * cosx;
            x -= residual / slope;
        }
        ScaledF64::from_f64(x)
    };
    let (sf_s, cf_s) = if x_s.m == 0.0 {
        (sh_s, ch_s)
    } else if !ml_exact.is_zero() && ml_exact.msb_exp() < -1021 {
        // `|ml| < 2^-1021` while `|x_s| < 0.9`; evaluate `sin`/`cos` on the
        // full angle `ml + x_s` so the small-angle linear form is used only
        // when the combined angle itself is `< 2^-1021`.
        scaled_sin_cos(ml_exact.to_scaled_f64().add(x_s))
    } else if ml_exact.is_zero() {
        scaled_sin_cos(x_s)
    } else {
        let (rem_hi, rem_lo) = exact_dyadic_rem_twopi(&ml_exact);
        if !rem_hi.is_normal() && x_s.e < -500 {
            let f_s = ScaledF64::from_f64(rem_hi)
                .add(ScaledF64::from_f64(rem_lo))
                .add(x_s);
            scaled_sin_cos(f_s)
        } else {
            let xf = x_s.to_f64();
            let s = rem_hi + xf;
            let v = s - rem_hi;
            let err = (rem_hi - (s - v)) + (xf - v);
            let f_lo = err + rem_lo;
            let sf = sin(s) + cos(s) * f_lo;
            let cf = cos(s) - sin(s) * f_lo;
            (ScaledF64::from_f64(sf), ScaledF64::from_f64(cf))
        }
    };

    let h2_s = h_s.mul(h_s);
    let k2_s = k_s.mul(k_s);
    let hkb_s = h_s.mul(k_s).mul(b_s);
    let x1_s = a_s.mul(scaled_sum3(
        ScaledF64::ONE.sub(b_s.mul(h2_s)).mul(cf_s),
        hkb_s.mul(sf_s),
        k_s.neg(),
    ));
    let y1_s = a_s.mul(scaled_sum3(
        ScaledF64::ONE.sub(b_s.mul(k2_s)).mul(sf_s),
        hkb_s.mul(cf_s),
        h_s.neg(),
    ));
    let rb_s = h_s.mul(sf_s).add(k_s.mul(cf_s));
    let one_minus_rb_s = ScaledF64::ONE.sub(rb_s);
    // Exact identity: `(1 - dlpdt / mldt) * (mldt * a^2 / (a * (1 - rb)))
    //   = (mldt - dlpdt) * a / (1 - rb)`, avoiding `a^2` overflow and `mldt == 0`.
    let eff_speed_s = lr_s.sub(pr_s).mul(a_s).div(one_minus_rb_s);
    let nfac_dx1_s = eff_speed_s.mul(sf_s.neg().add(h_s.mul(b_s).mul(rb_s)));
    let nfac_dy1_s = eff_speed_s.mul(cf_s.sub(k_s.mul(b_s).mul(rb_s)));
    let dx_s = nfac_dx1_s.sub(prate_s.mul(y1_s));
    let dy_s = nfac_dy1_s.add(prate_s.mul(x1_s));

    let pos_eq: [ScaledF64; 3] = core::array::from_fn(|i| x1_s.mul(f_s[i]).add(y1_s.mul(g_s[i])));
    let temp_eq = [
        nr_s.neg().mul(pos_eq[1]),
        nr_s.mul(pos_eq[0]),
        ScaledF64::ZERO,
    ];
    let vel_eq: [ScaledF64; 3] =
        core::array::from_fn(|i| scaled_sum3(temp_eq[i], dx_s.mul(f_s[i]), dy_s.mul(g_s[i])));
    let pos_out = [
        scaled_dot(transform[0], pos_eq).to_f64(),
        scaled_dot(transform[1], pos_eq).to_f64(),
        scaled_dot(transform[2], pos_eq).to_f64(),
    ];
    let vel_out = [
        scaled_dot(transform[0], vel_eq).to_f64(),
        scaled_dot(transform[1], vel_eq).to_f64(),
        scaled_dot(transform[2], vel_eq).to_f64(),
    ];
    Ok([
        pos_out[0], pos_out[1], pos_out[2], vel_out[0], vel_out[1], vel_out[2],
    ])
}

/// Evaluate a type-5 SPK segment (two-body propagation of discrete states).
///
/// Whenever every value computed by SPICELIB `SPKR05`/`SPKE05`/`PROP2B` is
/// finite, follows the C path operation by operation. Only when native
/// arithmetic overflows or triggers a SPICELIB range failure does
/// extended-exponent propagation take over, returning
/// [`SpkError::InvalidDoubleField`] if phase growth or near-parabolic
/// cancellation prevents certifying the state to binary64 precision.
pub fn evaluate_type5_state(
    bytes: &[u8],
    order: DafByteOrder,
    segment: &SpkSegmentDescriptor,
    et: f64,
) -> Result<SpkStateVector, SpkError> {
    use libm::{cos, sin};

    expect_type(segment, 5)?;
    let words = SegmentWords::new(bytes, order, segment, et, "type-5 segment")?;
    let control = words
        .len()
        .checked_sub(2)
        .ok_or(layout("type-5 control words"))?;
    let gm = words.value(control, "type-5 GM")?;
    if gm <= 0.0 {
        return Err(SpkError::InvalidDoubleField {
            field: "type-5 GM",
            value: gm,
        });
    }
    let count = words.integer(control + 1, "type-5 state count")?;
    let directory_count = count / 100;
    let epoch_start = count.checked_mul(6).ok_or(layout("type-5 state count"))?;
    if epoch_start.checked_add(count + directory_count) != Some(control) {
        return Err(layout("type-5 state count"));
    }
    let times = EpochTable::validate(
        words,
        epoch_start,
        count,
        directory_count,
        "type-5 epoch",
        "type-5 epoch directory",
    )?;
    let rank = times.rank(et, false)?;
    let lower = rank.saturating_sub(1);
    let upper = rank.min(count - 1);
    let t1 = times.get(lower)?;
    let t2 = times.get(upper)?;
    let left = words.read_array(lower * 6, "type-5 discrete state")?;
    let dt1 = et - t1;
    let dt1_s = ScaledF64::from_f64(et).sub(ScaledF64::from_f64(t1));
    if lower == upper {
        let first = prop2b_with_scaled_dt(gm, left, dt1, dt1_s, "type-5 two-body propagation")?;
        return state(first, "type-5 state");
    }
    let right = words.read_array(upper * 6, "type-5 discrete state")?;
    let dt2 = et - t2;
    let dt2_s = ScaledF64::from_f64(et).sub(ScaledF64::from_f64(t2));

    if dt1.is_finite() && dt2.is_finite() {
        if let (Some(first), Some(second)) = (
            prop2b_native_checked(gm, left, dt1),
            prop2b_native_checked(gm, right, dt2),
        ) {
            let numer = et - t1;
            let denom = t2 - t1;
            let pi = cspice_pi();
            let numer_pi = numer * pi;
            let arg = numer_pi / denom;
            let dargdt = pi / denom;
            let c = cos(arg);
            let s = sin(arg);
            let half_c = c * 0.5;
            let weight = half_c + 0.5;
            let omw = 1.0 - weight;
            let half_s = s * -0.5;
            let rate = half_s * dargdt;
            let mut ok = denom != 0.0
                && all_finite(&[
                    numer, denom, numer_pi, arg, dargdt, c, s, half_c, weight, omw, half_s, rate,
                ]);
            let mut blended = [0.0; 6];
            for i in 0..6 {
                let a = weight * first[i];
                let b = omw * second[i];
                let sum = a + b;
                if ok && !all_finite(&[a, b, sum]) {
                    ok = false;
                }
                blended[i] = sum;
            }
            for i in 0..3 {
                let a = rate * first[i];
                let b = -rate * second[i];
                let cross = a + b;
                let total = blended[i + 3] + cross;
                if ok && !all_finite(&[a, b, cross, total]) {
                    ok = false;
                }
                blended[i + 3] = total;
            }
            if ok {
                return state(blended, "type-5 state");
            }
        }
    }

    let gm_s = ScaledF64::from_f64(gm);
    let left_s = left.map(ScaledF64::from_f64);
    let right_s = right.map(ScaledF64::from_f64);
    if et == t2 {
        let _ = prop2b_scaled_state(gm_s, left_s, ScaledF64::ZERO, "type-5 two-body propagation")?;
        let second_s = prop2b_scaled_state(
            gm_s,
            right_s,
            ScaledF64::ZERO,
            "type-5 two-body propagation",
        )?;
        return state(second_s.map(ScaledF64::to_f64), "type-5 state");
    }
    let first_s = prop2b_scaled_state(gm_s, left_s, dt1_s, "type-5 two-body propagation")?;
    let second_s = prop2b_scaled_state(gm_s, right_s, dt2_s, "type-5 two-body propagation")?;
    let denom_s = ScaledF64::from_f64(t2).sub(ScaledF64::from_f64(t1));
    let u_s = dt1_s.div(denom_s);
    let v_s = ScaledF64::from_f64(t2)
        .sub(ScaledF64::from_f64(et))
        .div(denom_s);
    let pi = cspice_pi();
    let half = ScaledF64::from_f64(0.5);
    let (w_s, omw_s, sin_arg_s) = if scaled_cmp(u_s, half) != Ordering::Greater {
        let (sin_half, _) = scaled_sin_cos(u_s.mul_f64(pi * 0.5));
        let omw = sin_half.mul(sin_half);
        let (sin_arg, _) = scaled_sin_cos(u_s.mul_f64(pi));
        (ScaledF64::ONE.sub(omw), omw, sin_arg)
    } else {
        let (sin_half, _) = scaled_sin_cos(v_s.mul_f64(pi * 0.5));
        let w = sin_half.mul(sin_half);
        let (sin_arg, _) = scaled_sin_cos(v_s.mul_f64(pi));
        (w, ScaledF64::ONE.sub(w), sin_arg)
    };
    let dargdt_s = ScaledF64::from_f64(pi).div(denom_s);
    let rate_s = sin_arg_s.mul_f64(-0.5).mul(dargdt_s);
    let mut blended_s: [ScaledF64; 6] =
        core::array::from_fn(|i| w_s.mul(first_s[i]).add(omw_s.mul(second_s[i])));
    for i in 0..3 {
        blended_s[i + 3] = blended_s[i + 3].add(rate_s.mul(first_s[i].sub(second_s[i])));
    }
    state(blended_s.map(ScaledF64::to_f64), "type-5 state")
}

/// Evaluate a type-15 SPK segment (precessing conic).
///
/// Whenever every value computed by SPICELIB `SPKR15`/`SPKE15`/`PROP2B`/`VROTV`
/// is finite, follows the C path operation by operation. Only when native
/// arithmetic overflows or triggers a SPICELIB range failure does
/// extended-exponent propagation and precession take over, returning
/// [`SpkError::InvalidDoubleField`] if phase growth, near-parabolic
/// cancellation, or extreme precession angles prevent certifying the state to
/// binary64 precision.
pub fn evaluate_type15_state(
    bytes: &[u8],
    order: DafByteOrder,
    segment: &SpkSegmentDescriptor,
    et: f64,
) -> Result<SpkStateVector, SpkError> {
    expect_type(segment, 15)?;
    let words = SegmentWords::new(bytes, order, segment, et, "type-15 segment")?;
    if words.len() != 16 {
        return Err(layout("type-15 record length"));
    }
    let rec: [f64; 16] = words.read_array(0, "type-15 record")?;
    let [_epoch, tx, ty, tz, ax, ay, az, p, ecc, flag, px, py, pz, gm, _j2, radius] = rec;
    for (field, value, valid) in [
        ("type-15 semi-latus rectum", p, p > 0.0),
        ("type-15 eccentricity", ecc, ecc >= 0.0),
        ("type-15 GM", gm, gm > 0.0),
        ("type-15 equatorial radius", radius, radius >= 0.0),
        (
            "type-15 J2 flag",
            flag,
            flag >= f64::from(i32::MIN) && flag <= f64::from(i32::MAX),
        ),
    ] {
        if !valid {
            return Err(SpkError::InvalidDoubleField { field, value });
        }
    }
    let tp_raw = [tx, ty, tz];
    let pa_raw = [ax, ay, az];
    let pole_raw = [px, py, pz];
    let normalize_axis = |v: [f64; 3]| -> ([f64; 3], bool) {
        let (u, ok) = vhat_checked(v);
        if ok {
            return (u, true);
        }
        let vmax = v[0].abs().max(v[1].abs()).max(v[2].abs());
        if vmax == 0.0 || !vmax.is_finite() {
            return ([0.0; 3], false);
        }
        let d = [v[0] / vmax, v[1] / vmax, v[2] / vmax];
        let norm_d = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        ([d[0] / norm_d, d[1] / norm_d, d[2] / norm_d], false)
    };
    let (tp, tp_ok) = normalize_axis(tp_raw);
    let (pa, pa_ok) = normalize_axis(pa_raw);
    let (pole, _pole_ok) = normalize_axis(pole_raw);
    for (raw, unit, field) in [
        (tp_raw, tp, "type-15 trajectory pole"),
        (pa_raw, pa, "type-15 periapsis"),
        (pole_raw, pole, "type-15 central pole"),
    ] {
        if raw == [0.0; 3] || unit == [0.0; 3] {
            return Err(layout(field));
        }
    }
    let tp_s =
        scaled_vhat_s(ScaledF64::from_vec3(tp_raw)).ok_or(layout("type-15 trajectory pole"))?;
    let pa_s = scaled_vhat_s(ScaledF64::from_vec3(pa_raw)).ok_or(layout("type-15 periapsis"))?;
    let pole_s =
        scaled_vhat_s(ScaledF64::from_vec3(pole_raw)).ok_or(layout("type-15 central pole"))?;
    let ortho_dot = if tp_ok && pa_ok {
        let (dot, dot_ok) = vdot_checked(pa, tp);
        if dot_ok {
            dot
        } else {
            scaled_dot(pa_s, tp_s).to_f64()
        }
    } else {
        scaled_dot(pa_s, tp_s).to_f64()
    };
    if ortho_dot.abs() > 1e-5 {
        return Err(layout("type-15 periapsis and trajectory pole"));
    }

    if let Some(native) = type15_native_checked(rec, tp, pa, pole, et) {
        return state(native, "type-15 state");
    }
    let scaled = type15_scaled(rec, tp_s, pa_s, pole_s, et)?;
    state(scaled, "type-15 state")
}

/// Evaluate SPK type 15 on the SPICELIB `SPKE15` binary64 path when every
/// intermediate computed by the active mode stays finite.
fn type15_native_checked(
    rec: [f64; 16],
    tp: [f64; 3],
    pa: [f64; 3],
    pole: [f64; 3],
    et: f64,
) -> Option<State6<f64>> {
    use libm::{cos, sin, sqrt};

    let [epoch, _, _, _, _, _, _, p, ecc, flag_f, _, _, _, gm, j2, radius] = rec;
    let ep1 = ecc + 1.0;
    let periapsis = p / ep1;
    let gm_over_p = gm / p;
    let root_gp = sqrt(gm_over_p);
    let speed = root_gp * ep1;
    let (vdir, vdir_ok) = vcross_checked(tp, pa);
    let pos0 = [periapsis * pa[0], periapsis * pa[1], periapsis * pa[2]];
    let vel0 = [speed * vdir[0], speed * vdir[1], speed * vdir[2]];
    let dt = et - epoch;
    if !(vdir_ok
        && all_finite(&[
            ep1, periapsis, gm_over_p, root_gp, speed, pos0[0], pos0[1], pos0[2], vel0[0], vel0[1],
            vel0[2], dt,
        ]))
    {
        return None;
    }
    let result = prop2b_native_checked(
        gm,
        [pos0[0], pos0[1], pos0[2], vel0[0], vel0[1], vel0[2]],
        dt,
    )?;
    let flag = flag_f as i32;
    if flag == 3 || j2 == 0.0 || ecc >= 1.0 || periapsis <= radius {
        return Some(result);
    }

    let mut position = [result[0], result[1], result[2]];
    let mut velocity = [result[3], result[4], result[5]];
    let ecc2 = ecc * ecc;
    let oneme2 = 1.0 - ecc2;
    let op = oneme2 / p;
    let gm_oneme2 = gm * oneme2;
    let gm_op = gm_oneme2 / p;
    let root_gm_op = sqrt(gm_op);
    let dmdt = op * root_gm_op;
    let mean = dmdt * dt;
    let (mut theta, mod_ok) = d_mod_checked(mean, cspice_twopi());
    if theta.abs() > cspice_pi() {
        theta -= cspice_twopi().copysign(theta);
    }
    let (angle, angle_ok) = vsep_checked(pa, position);
    let k2pi = mean - theta;
    let signed_angle = if theta < 0.0 { -angle } else { angle };
    let anomaly = signed_angle + k2pi;
    let (cosinc, cosinc_ok) = vdot_checked(pole, tp);
    let ratio = radius / p;
    let ratio2 = ratio * ratio;
    let r1 = anomaly * 1.5;
    let r2 = r1 * j2;
    let rate = r2 * ratio2;

    if !(mod_ok
        && angle_ok
        && cosinc_ok
        && all_finite(&[
            ecc2, oneme2, op, gm_oneme2, gm_op, root_gm_op, dmdt, mean, theta, angle, k2pi,
            anomaly, cosinc, ratio, ratio2, r1, r2, rate,
        ]))
    {
        return None;
    }

    let rotate_checked = |vector: [f64; 3], axis: [f64; 3], angle: f64| -> Option<[f64; 3]> {
        let (axis_norm, axis_norm_ok) = vnorm_checked(axis);
        if !axis_norm_ok {
            return None;
        }
        if axis_norm == 0.0 {
            return Some(vector);
        }
        let (axis_u, axis_ok) = vhat_checked(axis);
        let (proj, proj_ok) = vproj_checked(vector, axis_u);
        let normal = [
            vector[0] - proj[0],
            vector[1] - proj[1],
            vector[2] - proj[2],
        ];
        let (cross, cross_ok) = vcross_checked(axis_u, normal);
        let c = cos(angle);
        let s = sin(angle);
        if !(axis_ok
            && proj_ok
            && cross_ok
            && all_finite(&[
                proj[0], proj[1], proj[2], normal[0], normal[1], normal[2], c, s,
            ]))
        {
            return None;
        }
        let mut out = [0.0; 3];
        for i in 0..3 {
            let cn = c * normal[i];
            let sc = s * cross[i];
            let plane = cn + sc;
            let total = plane + proj[i];
            if !all_finite(&[cn, sc, plane, total]) {
                return None;
            }
            out[i] = total;
        }
        Some(out)
    };

    if flag != 1 {
        let cosinc2 = cosinc * cosinc;
        let c2_25 = cosinc2 * 2.5;
        let dperi_fac = c2_25 - 0.5;
        let dperi = rate * dperi_fac;
        if !all_finite(&[cosinc2, c2_25, dperi_fac, dperi]) {
            return None;
        }
        position = rotate_checked(position, tp, dperi)?;
        velocity = rotate_checked(velocity, tp, dperi)?;
    }
    if flag != 2 {
        let dnode = -rate * cosinc;
        if !dnode.is_finite() {
            return None;
        }
        position = rotate_checked(position, pole, dnode)?;
        velocity = rotate_checked(velocity, pole, dnode)?;
    }
    Some([
        position[0],
        position[1],
        position[2],
        velocity[0],
        velocity[1],
        velocity[2],
    ])
}

/// Overflow- and underflow-free type-15 precessing-conic evaluation in `ScaledF64`.
fn type15_scaled(
    rec: [f64; 16],
    tp_s: [ScaledF64; 3],
    pa_s: [ScaledF64; 3],
    pole_s: [ScaledF64; 3],
    et: f64,
) -> Result<State6<f64>, SpkError> {
    let [epoch, _, _, _, _, _, _, p, ecc, flag_f, _, _, _, gm, j2, radius] = rec;
    let p_s = ScaledF64::from_f64(p);
    let ecc_s = ScaledF64::from_f64(ecc);
    let gm_s = ScaledF64::from_f64(gm);
    let j2_s = ScaledF64::from_f64(j2);
    let radius_s = ScaledF64::from_f64(radius);
    let ep1_s = ecc_s.add(ScaledF64::ONE);
    let periapsis_s = p_s.div(ep1_s);
    let speed_s = gm_s.div(p_s).sqrt().mul(ep1_s);
    let vdir_s = scaled_cross(tp_s, pa_s);
    let state0_s = [
        periapsis_s.mul(pa_s[0]),
        periapsis_s.mul(pa_s[1]),
        periapsis_s.mul(pa_s[2]),
        speed_s.mul(vdir_s[0]),
        speed_s.mul(vdir_s[1]),
        speed_s.mul(vdir_s[2]),
    ];
    let dt_s = ScaledF64::from_f64(et).sub(ScaledF64::from_f64(epoch));
    let prop_s = prop2b_scaled_state(gm_s, state0_s, dt_s, "type-15 two-body propagation")?;
    let flag = flag_f as i32;
    if flag == 3 || j2 == 0.0 || ecc >= 1.0 || !periapsis_s.gt_pos(radius_s) {
        return Ok(prop_s.map(ScaledF64::to_f64));
    }

    let mut pos_s = [prop_s[0], prop_s[1], prop_s[2]];
    let mut vel_s = [prop_s[3], prop_s[4], prop_s[5]];
    let oneme2_s = ScaledF64::ONE.sub(ecc_s).mul(ep1_s);
    let op_s = oneme2_s.div(p_s);
    let dmdt_s = op_s.mul(gm_s.mul(op_s).sqrt());
    let mean_s = dmdt_s.mul(dt_s);
    let pi = cspice_pi();
    let anomaly_s = if mean_s.m == 0.0 {
        ScaledF64::ZERO
    } else if mean_s.e <= 2 && mean_s.to_f64().abs() <= pi {
        let angle_s = scaled_vsep_s(pa_s, pos_s);
        if mean_s.m < 0.0 {
            angle_s.neg()
        } else {
            angle_s
        }
    } else {
        let (theta_hi, theta_lo) = exact_dyadic_rem_twopi(&ExactDyadic::from_scaled_f64(mean_s));
        let theta_s = ScaledF64::from_f64(theta_hi).add(ScaledF64::from_f64(theta_lo));
        let k2pi_s = mean_s.sub(theta_s);
        let angle_s = scaled_vsep_s(pa_s, pos_s);
        let signed_angle = if theta_s.m < 0.0 {
            angle_s.neg()
        } else {
            angle_s
        };
        signed_angle.add(k2pi_s)
    };

    let cosinc_s = scaled_dot(pole_s, tp_s);
    let ratio_s = radius_s.div(p_s);
    let rate_s = anomaly_s.mul_f64(1.5).mul(j2_s).mul(ratio_s.mul(ratio_s));
    let dnode_s = rate_s.neg().mul(cosinc_s);
    let dperi_s = rate_s.mul(
        cosinc_s
            .mul(cosinc_s)
            .mul_f64(2.5)
            .sub(ScaledF64::from_f64(0.5)),
    );
    let cosinc_nonzero_terms = (0..3).any(|i| pole_s[i].m != 0.0 && tp_s[i].m != 0.0);
    if flag != 1 && rate_s.m != 0.0 && rate_s.e > 12 {
        return Err(SpkError::InvalidDoubleField {
            field: "type-15 apsidal precession angle",
            value: dperi_s.to_f64(),
        });
    }
    if flag != 2 && rate_s.m != 0.0 && cosinc_nonzero_terms && rate_s.e > 12 {
        return Err(SpkError::InvalidDoubleField {
            field: "type-15 nodal precession angle",
            value: dnode_s.to_f64(),
        });
    }
    if flag != 1 {
        pos_s = scaled_vrotv(pos_s, tp_s, dperi_s);
        vel_s = scaled_vrotv(vel_s, tp_s, dperi_s);
    }
    if flag != 2 {
        pos_s = scaled_vrotv(pos_s, pole_s, dnode_s);
        vel_s = scaled_vrotv(vel_s, pole_s, dnode_s);
    }
    Ok([
        pos_s[0].to_f64(),
        pos_s[1].to_f64(),
        pos_s[2].to_f64(),
        vel_s[0].to_f64(),
        vel_s[1].to_f64(),
        vel_s[2].to_f64(),
    ])
}
