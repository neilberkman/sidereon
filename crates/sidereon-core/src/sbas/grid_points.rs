//! Selection of the ionospheric grid points of a pierce point from the IGP mask, and their
//! interpolation weights, as ICAO Annex 10 (Volume I, Appendix B, 3.5.5.5.3 and 3.5.5.5.4)
//! and DO-229 state them.

/// A grid point: latitude and longitude in degrees, the longitude in [-180, 180).
pub(super) type GridPoint = (i32, i32);

/// How far outside a triangle, as a fraction of the cell, rounding can place a pierce
/// point that lies on its edge.
const TRIANGLE_EDGE: f64 = 1.0e-12;

/// The grid points selected for a pierce point, with their weights.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct SelectedPoints {
    /// For a cell the south-west, south-east, north-west and north-east corners. One is
    /// absent where three points are selected.
    pub(super) points: [Option<GridPoint>; 4],
    /// Weights, none negative. That of an absent point is zero.
    pub(super) weights: [f64; 4],
    /// Position of the pierce point in the cell, east and north, as fractions of it. `None`
    /// poleward of 75 degrees, where there is no interpolation over three points.
    position: Option<(f64, f64)>,
}

impl SelectedPoints {
    /// The selection without the point at `corner`, which is not monitored: the other
    /// three where all four were selected and the pierce point lies in their triangle.
    pub(super) fn without(mut self, corner: usize) -> Option<Self> {
        if self.points.iter().any(Option::is_none) {
            return None;
        }
        let (x, y) = self.position?;
        self.weights = triangle_weights(corner, x, y)?;
        self.points[corner] = None;
        Some(self)
    }
}

/// The points that the mask selects for a pierce point at `lat_deg` in [-90, 90] and
/// `lon_deg` in [-180, 180), from the mask alone.
///
/// `in_mask` says whether the mask holds a point, and `polar_band` whether band 9 (for a
/// northern pierce point) or 10 (southern) is used, whose points at 85 degrees are 30
/// degrees apart and not 90.
///
/// Where several cells of one size are possible, the one whose south-west corner is the
/// nearest to the pierce point in latitude, then in longitude, is taken.
pub(super) fn select(
    lat_deg: f64,
    lon_deg: f64,
    in_mask: impl Fn(GridPoint) -> bool,
    polar_band: bool,
) -> Option<SelectedPoints> {
    let distance = lat_deg.abs();
    if distance > 85.0 {
        polar_cap(lat_deg, lon_deg, in_mask)
    } else if distance > 75.0 {
        polar_ring(lat_deg, lon_deg, in_mask, polar_band)
    } else {
        // Height, width and spacing of the longitudes of the cells, in this order.
        let sizes = if distance > 60.0 {
            [(5, 10, 10), (10, 10, 10)]
        } else {
            [(5, 5, 5), (10, 10, 5)]
        };
        sizes.into_iter().find_map(|(height, width, spacing)| {
            let cells = || {
                origins(lat_deg, height, 5).flat_map(move |south| {
                    origins(lon_deg, width, spacing).map(move |west| Cell {
                        corners: [
                            (south, wrapped(west)),
                            (south, wrapped(west + width)),
                            (south + height, wrapped(west)),
                            (south + height, wrapped(west + width)),
                        ],
                        x: (lon_deg - f64::from(west)) / f64::from(width),
                        y: (lat_deg - f64::from(south)) / f64::from(height),
                    })
                })
            };
            cells()
                .find_map(|cell| cell.four(&in_mask))
                .or_else(|| cells().find_map(|cell| cell.three(&in_mask)))
        })
    }
}

/// A cell of the grid and the position of the pierce point in it.
struct Cell {
    corners: [GridPoint; 4],
    x: f64,
    y: f64,
}

impl Cell {
    /// The four corners, if the mask holds them.
    fn four(&self, in_mask: impl Fn(GridPoint) -> bool) -> Option<SelectedPoints> {
        let (x, y) = (self.x, self.y);
        self.corners
            .iter()
            .all(|&corner| in_mask(corner))
            .then(|| SelectedPoints {
                points: self.corners.map(Some),
                weights: [(1.0 - x) * (1.0 - y), x * (1.0 - y), (1.0 - x) * y, x * y],
                position: Some((x, y)),
            })
    }

    /// Three corners, if the mask holds just three and their triangle holds the pierce
    /// point.
    fn three(&self, in_mask: impl Fn(GridPoint) -> bool) -> Option<SelectedPoints> {
        let points = self.corners.map(|corner| in_mask(corner).then_some(corner));
        let mut absent = (0..4).filter(|&corner| points[corner].is_none());
        let (Some(corner), None) = (absent.next(), absent.next()) else {
            return None;
        };
        Some(SelectedPoints {
            points,
            weights: triangle_weights(corner, self.x, self.y)?,
            position: Some((self.x, self.y)),
        })
    }
}

/// Weights of the corners of a cell without the one at `absent`: those of the plane through
/// the other three. `None` where the pierce point is outside their triangle.
fn triangle_weights(absent: usize, x: f64, y: f64) -> Option<[f64; 4]> {
    let mut weights = match absent {
        0 => [0.0, 1.0 - y, 1.0 - x, 0.0],
        1 => [1.0 - y, 0.0, 0.0, x],
        2 => [1.0 - x, 0.0, 0.0, y],
        _ => [0.0, x, y, 0.0],
    };
    // The rest is the weight of the point at the right angle, negative beyond the
    // hypotenuse. RTKLIB `sbsioncorr` subtracts in this order.
    let (right_angle, weight) = match absent {
        0 => (3, 1.0 - weights[2] - weights[1]),
        1 => (2, 1.0 - weights[0] - weights[3]),
        2 => (1, 1.0 - weights[0] - weights[3]),
        _ => (0, 1.0 - weights[2] - weights[1]),
    };
    if weight.is_nan() || weight < -TRIANGLE_EDGE {
        return None;
    }
    weights[right_angle] = weight.max(0.0);
    Some(weights)
}

/// Between 75 and 85 degrees: the two nearest points at 75, 10 degrees apart, and the two
/// nearest at 85. The points at 85 are interpolated to the longitudes of those at 75, which
/// comes to the same as the weights `1 - t` and `t` on their own row.
fn polar_ring(
    lat_deg: f64,
    lon_deg: f64,
    in_mask: impl Fn(GridPoint) -> bool,
    polar_band: bool,
) -> Option<SelectedPoints> {
    let south = lat_deg < 0.0;
    let sign = if south { -1 } else { 1 };
    let (spacing, first) = match (polar_band, south) {
        (true, false) => (30, 0),
        (true, true) => (30, 10),
        (false, false) => (90, 0),
        (false, true) => (90, 40),
    };
    let west_75 = floor_multiple(lon_deg, 10, 0);
    let west_85 = floor_multiple(lon_deg, spacing, first);
    let points = [
        (sign * 75, wrapped(west_75)),
        (sign * 75, wrapped(west_75 + 10)),
        (sign * 85, wrapped(west_85)),
        (sign * 85, wrapped(west_85 + spacing)),
    ];
    let x = (lon_deg - f64::from(west_75)) / 10.0;
    let t = (lon_deg - f64::from(west_85)) / f64::from(spacing);
    let y = (lat_deg.abs() - 75.0) / 10.0;
    points
        .iter()
        .all(|&point| in_mask(point))
        .then(|| SelectedPoints {
            points: points.map(Some),
            weights: [(1.0 - x) * (1.0 - y), x * (1.0 - y), (1.0 - t) * y, t * y],
            position: None,
        })
}

/// Poleward of 85 degrees: the four points at 85 that are 90 degrees apart, from the
/// nearest one to the west eastwards.
fn polar_cap(
    lat_deg: f64,
    lon_deg: f64,
    in_mask: impl Fn(GridPoint) -> bool,
) -> Option<SelectedPoints> {
    let (row, first) = if lat_deg < 0.0 { (-85, 40) } else { (85, 0) };
    let west = floor_multiple(lon_deg, 90, first);
    let points = [0, 90, 180, 270].map(|east| (row, wrapped(west + east)));
    let y = (lat_deg.abs() - 85.0) / 10.0;
    let x = (lon_deg - f64::from(west)) / 90.0 * (1.0 - 2.0 * y) + y;
    points
        .iter()
        .all(|&point| in_mask(point))
        .then(|| SelectedPoints {
            points: points.map(Some),
            weights: [(1.0 - x) * (1.0 - y), x * (1.0 - y), x * y, (1.0 - x) * y],
            position: None,
        })
}

/// The multiples of `spacing`, from the nearest one down, from which an interval of
/// `length` holds `value`.
fn origins(value: f64, length: i32, spacing: i32) -> impl Iterator<Item = i32> {
    let nearest = floor_multiple(value, spacing, 0);
    (0..=length / spacing)
        .map(move |step| nearest - step * spacing)
        .filter(move |origin| f64::from(origin + length) >= value)
}

/// The largest value that is not above `value` among `first` plus the multiples of
/// `spacing`.
fn floor_multiple(value: f64, spacing: i32, first: i32) -> i32 {
    let steps = libm::floor((value - f64::from(first)) / f64::from(spacing)) as i32;
    let multiple = steps * spacing + first;
    // The difference and the quotient can round up to the next one.
    if f64::from(multiple) > value {
        multiple - spacing
    } else {
        multiple
    }
}

/// A longitude in [-180, 180).
pub(super) fn wrapped(lon_deg: i32) -> i32 {
    (lon_deg + 180).rem_euclid(360) - 180
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;

    /// One rounding step west of 50 W the nearest points at 85 S are 140 W and 50 W, though
    /// the distance from 40 E rounds to 90 degrees.
    #[test]
    fn a_longitude_beside_a_meridian_keeps_its_side() {
        let lon_deg = -50.00000000000001;
        assert!(lon_deg < -50.0 && lon_deg - 40.0 == -90.0);
        let ring = select(-77.5, lon_deg, |_| true, false).expect("points");
        assert_eq!(
            ring.points,
            [(-75, -60), (-75, -50), (-85, -140), (-85, -50)].map(Some)
        );
        let cap = select(-86.0, lon_deg, |_| true, false).expect("points");
        assert_eq!(
            cap.points,
            [(-85, -140), (-85, -50), (-85, 40), (-85, 130)].map(Some)
        );
        for weight in ring.weights.into_iter().chain(cap.weights) {
            assert!(weight >= 0.0, "{weight:e}");
        }
        // 40 E is not selected, 140 W is.
        assert!(select(-77.5, lon_deg, |point| point != (-85, 40), false).is_some());
        assert!(select(-77.5, lon_deg, |point| point != (-85, -140), false).is_none());
    }

    /// Three corners have the weights of the plane through them, and a pierce point outside
    /// their triangle has none.
    #[test]
    fn three_corner_weights_refuse_points_outside_the_triangle() {
        assert_eq!(triangle_weights(3, 0.25, 0.5), Some([0.25, 0.25, 0.5, 0.0]));
        assert_eq!(triangle_weights(3, 0.75, 0.5), None);
        assert_eq!(triangle_weights(0, 0.75, 0.5), Some([0.0, 0.5, 0.25, 0.25]));
        assert_eq!(triangle_weights(0, 0.25, 0.5), None);
        assert_eq!(triangle_weights(1, 0.25, 0.5), Some([0.5, 0.0, 0.25, 0.25]));
        assert_eq!(triangle_weights(1, 0.75, 0.5), None);
        assert_eq!(triangle_weights(2, 0.75, 0.5), Some([0.25, 0.25, 0.0, 0.5]));
        assert_eq!(triangle_weights(2, 0.25, 0.5), None);
    }
}
