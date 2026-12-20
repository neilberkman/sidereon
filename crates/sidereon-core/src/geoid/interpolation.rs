//! Checked bilinear, NOAA NOS NGS 84 nine-point biquadratic, NOAA NGS `INTG`
//! v3.4 natural bicubic spline, no-data gap lookups, and frame-checked height
//! conversions on [`GeoidGrid`].

use super::datum::{
    GeoidInterpolation, GeoidLookupError, GeoidReference, GeoidReferenceFrame, GridRegistration,
};
use super::{GeoidGrid, ProjVgridshiftArithmetic, PROJ_DEG_TO_RAD};

/// Angular snap tolerance (`1e-4` deg = `0.36` arcsec) used by NOAA NGS
/// `INTG` v3.4 (`interg.c`) to return a grid node directly.
const NGS_INTG_NODE_SNAP_DEG: f64 = 1.0e-4;

impl GeoidGrid {
    /// Number of latitude rows in this grid.
    pub fn n_lat(&self) -> usize {
        self.n_lat
    }

    /// Number of longitude columns in this grid.
    pub fn n_lon(&self) -> usize {
        self.n_lon
    }

    /// Latitude spacing between adjacent samples, in degrees.
    pub fn dlat_deg(&self) -> f64 {
        self.dlat_deg
    }

    /// Longitude spacing between adjacent samples, in degrees.
    pub fn dlon_deg(&self) -> f64 {
        self.dlon_deg
    }

    /// Declared southern origin in degrees (node latitude for
    /// [`GridRegistration::NodeCentered`]; outer south edge for
    /// [`GridRegistration::CellCentered`]).
    pub fn lat_min_deg(&self) -> f64 {
        self.lat_min_deg
    }

    /// Declared western origin in degrees (node longitude for
    /// [`GridRegistration::NodeCentered`]; outer west edge for
    /// [`GridRegistration::CellCentered`]).
    pub fn lon_min_deg(&self) -> f64 {
        self.lon_min_deg
    }

    /// Effective latitude of row `0` (southmost sample centre) in degrees.
    pub fn node_lat_min_deg(&self) -> f64 {
        match self.registration {
            GridRegistration::NodeCentered => self.lat_min_deg,
            GridRegistration::CellCentered => self.lat_min_deg + 0.5 * self.dlat_deg,
        }
    }

    /// Effective longitude of column `0` (westmost sample centre) in degrees.
    pub fn node_lon_min_deg(&self) -> f64 {
        match self.registration {
            GridRegistration::NodeCentered => self.lon_min_deg,
            GridRegistration::CellCentered => self.lon_min_deg + 0.5 * self.dlon_deg,
        }
    }

    /// Effective latitude of the northmost sample centre in degrees.
    pub fn node_lat_max_deg(&self) -> f64 {
        axis_max_deg(self.node_lat_min_deg(), self.dlat_deg, self.n_lat)
    }

    /// Effective longitude of the eastmost sample centre in degrees.
    pub fn node_lon_max_deg(&self) -> f64 {
        axis_max_deg(self.node_lon_min_deg(), self.dlon_deg, self.n_lon)
    }

    /// Sample registration convention of this grid.
    pub fn registration(&self) -> GridRegistration {
        self.registration
    }

    /// Datum, reference frame, and agency metadata carried by this grid.
    pub fn reference(&self) -> &GeoidReference {
        &self.reference
    }

    /// Return a copy of this grid with updated datum and reference-frame metadata.
    pub fn with_reference(mut self, reference: GeoidReference) -> Self {
        self.reference = reference;
        self
    }

    /// Replace the datum and reference-frame metadata carried by this grid.
    pub fn set_reference(&mut self, reference: GeoidReference) {
        self.reference = reference;
    }

    /// Whether this grid contains any no-data nodes.
    pub fn has_nodata(&self) -> bool {
        self.nodata_mask
            .as_ref()
            .is_some_and(|mask| mask.iter().any(|&flag| flag))
    }

    /// Number of no-data nodes recorded in this grid.
    pub fn nodata_count(&self) -> usize {
        self.nodata_mask
            .as_ref()
            .map_or(0, |mask| mask.iter().filter(|&&flag| flag).count())
    }

    /// Whether sample `(row, col)` (0-based, south-to-north, west-to-east) is
    /// marked as no-data. Out-of-bounds indices return `false`.
    pub fn is_nodata(&self, row: usize, col: usize) -> bool {
        if row >= self.n_lat || col >= self.n_lon {
            return false;
        }
        self.is_nodata_unchecked(row, col)
    }

    pub(super) fn is_nodata_unchecked(&self, row: usize, col: usize) -> bool {
        self.nodata_mask
            .as_ref()
            .is_some_and(|mask| mask[row * self.n_lon + col])
    }

    /// Return the undulation sample (metres) at south-to-north `row` and
    /// west-to-east `col`, or `None` if out of bounds or marked no-data.
    pub fn sample_m(&self, row: usize, col: usize) -> Option<f64> {
        if row >= self.n_lat || col >= self.n_lon || self.is_nodata_unchecked(row, col) {
            return None;
        }
        Some(self.values_m[row * self.n_lon + col])
    }

    /// Verify that a caller's `coordinate_frame` matches the grid's recorded
    /// [`GeoidReference::reference_frame`].
    ///
    /// - Returns `Ok(())` when both frames match (including when both are
    ///   [`GeoidReferenceFrame::Unspecified`]).
    /// - Returns [`GeoidLookupError::UnspecifiedGridFrame`] when the grid's
    ///   frame is [`GeoidReferenceFrame::Unspecified`] and `coordinate_frame`
    ///   names a concrete frame (because binary `.bin` and `.gtx` headers do
    ///   not store a frame).
    /// - Returns [`GeoidLookupError::ReferenceFrameMismatch`] when the two
    ///   frames differ (for example, applying a `NAD 83(2011)` GEOID18 grid to
    ///   `WGS 84` or `ITRF2020` ellipsoidal heights).
    pub fn check_frame_compatibility(
        &self,
        coordinate_frame: &GeoidReferenceFrame,
    ) -> Result<(), GeoidLookupError> {
        let grid_frame = &self.reference.reference_frame;
        if grid_frame.matches(coordinate_frame) {
            return Ok(());
        }
        if *grid_frame == GeoidReferenceFrame::Unspecified {
            return Err(GeoidLookupError::UnspecifiedGridFrame {
                coordinate_frame: coordinate_frame.clone(),
            });
        }
        Err(GeoidLookupError::ReferenceFrameMismatch {
            grid_frame: grid_frame.clone(),
            coordinate_frame: coordinate_frame.clone(),
        })
    }

    /// Nine-point (`3x3`) biquadratic undulation interpolation (metres) at a
    /// geodetic position in **degrees**, evaluating the NOAA Technical
    /// Memorandum NOS NGS 84 Section 2 nine-point windowing and Newton-Gregory
    /// biquadratic polynomial equations in binary64.
    ///
    /// Evaluating in binary64 preserves full precision on binary64
    /// [`GeoidGrid`] samples rather than truncating to the legacy `real*4`
    /// Fortran listing (`biquad.f` / `qterp.f`) in NOS NGS 84 Section 4, while
    /// preserving `biquad.f`'s east/north tie-break at half-cell midpoints.
    ///
    /// Requires at least `3 x 3` grid nodes; returns
    /// [`GeoidLookupError::InsufficientGridSize`] on smaller grids,
    /// [`GeoidLookupError::CoordinateOutsideGrid`] outside the grid extent,
    /// [`GeoidLookupError::NoData`] if any of the 9 stencil nodes is no-data,
    /// and [`GeoidLookupError::NonFiniteCoordinate`] for non-finite inputs.
    ///
    /// Longitudes are accepted in either `[-180, 180]` or `[0, 360]` east
    /// convention, including windows crossing Greenwich or the antimeridian,
    /// and full-world grids wrap seamlessly across `360` degrees.
    ///
    /// # Examples
    ///
    /// ```
    /// use sidereon_core::GeoidGrid;
    ///
    /// // Exact quadratic surface z(lat, lon) = lat^2 + 2*lon + 3
    /// let mut values = Vec::new();
    /// for i in 0..3 {
    ///     let lat = 10.0 + i as f64;
    ///     for j in 0..3 {
    ///         let lon = 20.0 + j as f64;
    ///         values.push(lat * lat + 2.0 * lon + 3.0);
    ///     }
    /// }
    /// let grid = GeoidGrid::new(10.0, 20.0, 1.0, 1.0, 3, 3, values).unwrap();
    /// let n = grid.undulation_biquadratic_deg(11.3, 20.7).unwrap();
    /// let exact = 11.3_f64 * 11.3 + 2.0 * 20.7 + 3.0;
    /// assert!((n - exact).abs() <= 1.0e-12);
    /// ```
    pub fn undulation_biquadratic_deg(
        &self,
        lat_deg: f64,
        lon_deg: f64,
    ) -> Result<f64, GeoidLookupError> {
        if !lat_deg.is_finite() {
            return Err(GeoidLookupError::NonFiniteCoordinate { field: "latitude" });
        }
        if !lon_deg.is_finite() {
            return Err(GeoidLookupError::NonFiniteCoordinate { field: "longitude" });
        }
        if self.n_lat < 3 || self.n_lon < 3 {
            return Err(GeoidLookupError::InsufficientGridSize {
                min_rows: 3,
                min_cols: 3,
                rows: self.n_lat,
                cols: self.n_lon,
            });
        }

        let south = self.node_lat_min_deg();
        let north = self.node_lat_max_deg();
        if lat_deg < south || lat_deg > north {
            return Err(GeoidLookupError::CoordinateOutsideGrid { field: "latitude" });
        }

        let jla = biquad_clamped_index(lat_deg, south, self.dlat_deg, self.n_lat);
        let mut y = (lat_deg - self.dlat_deg * (jla as f64) - south) / self.dlat_deg;
        if !y.is_finite() {
            y = (lat_deg / self.dlat_deg - south / self.dlat_deg) - (jla as f64);
        }

        let west = self.node_lon_min_deg();
        let east = self.node_lon_max_deg();
        let (cols, x) = if self.is_global_longitude() {
            if self.columns_wrap_by_one_turn() {
                let dif = global_lon_offset_deg(lon_deg, west);
                let half_dlon = self.dlon_deg / 2.0;
                let rat = if half_dlon > 0.0 {
                    dif / half_dlon
                } else {
                    2.0 * (dif / self.dlon_deg)
                };
                let max_rat = (2 * self.n_lon) as f64;
                let ilo = (rat.floor().clamp(0.0, max_rat) as isize) + 1;
                let jlo_1based = if ilo.rem_euclid(2) != 0 {
                    (ilo + 1) / 2 - 1
                } else {
                    ilo / 2
                };
                let jlo = jlo_1based - 1;
                let mut x = (dif - self.dlon_deg * (jlo as f64)) / self.dlon_deg;
                if !x.is_finite() {
                    x = dif / self.dlon_deg - (jlo as f64);
                }
                let n = self.n_lon as isize;
                let cols = [
                    jlo.rem_euclid(n) as usize,
                    (jlo + 1).rem_euclid(n) as usize,
                    (jlo + 2).rem_euclid(n) as usize,
                ];
                (cols, x)
            } else {
                let aligned = (west + global_lon_offset_deg(lon_deg, west)).min(east);
                let jlo = biquad_clamped_index(aligned, west, self.dlon_deg, self.n_lon);
                let mut x = (aligned - self.dlon_deg * (jlo as f64) - west) / self.dlon_deg;
                if !x.is_finite() {
                    x = (aligned / self.dlon_deg - west / self.dlon_deg) - (jlo as f64);
                }
                ([jlo, jlo + 1, jlo + 2], x)
            }
        } else {
            let aligned = align_regional_lon_deg(lon_deg, west, east)?;
            let jlo = biquad_clamped_index(aligned, west, self.dlon_deg, self.n_lon);
            let mut x = (aligned - self.dlon_deg * (jlo as f64) - west) / self.dlon_deg;
            if !x.is_finite() {
                x = (aligned / self.dlon_deg - west / self.dlon_deg) - (jlo as f64);
            }
            ([jlo, jlo + 1, jlo + 2], x)
        };

        let mut stencil = [[0.0_f64; 3]; 3];
        let mut rows_interp = [0.0_f64; 3];
        for (dr, (stencil_row, out_row)) in
            stencil.iter_mut().zip(rows_interp.iter_mut()).enumerate()
        {
            let row = jla + dr;
            if self.is_nodata_unchecked(row, cols[0])
                || self.is_nodata_unchecked(row, cols[1])
                || self.is_nodata_unchecked(row, cols[2])
            {
                return Err(GeoidLookupError::NoData);
            }
            let f0 = self.sample(row, cols[0]);
            let f1 = self.sample(row, cols[1]);
            let f2 = self.sample(row, cols[2]);
            *stencil_row = [f0, f1, f2];
            *out_row = qterp(x, f0, f1, f2);
        }

        let mut value = qterp(y, rows_interp[0], rows_interp[1], rows_interp[2]);
        if !value.is_finite() && x.is_finite() && y.is_finite() {
            value = biquad_exact(x, y, &stencil);
        }
        if !value.is_finite() {
            return Err(GeoidLookupError::NonFiniteCoordinate { field: "height" });
        }
        Ok(value)
    }

    /// Nine-point (`3x3`) biquadratic undulation interpolation (metres) at a
    /// geodetic position in **radians**.
    ///
    /// Converts `lat_rad` and `lon_rad` to degrees (reducing finite longitudes
    /// whose radian-to-degree product overflows `f64` modulo `2*pi` on global
    /// grids) and evaluates [`GeoidGrid::undulation_biquadratic_deg`].
    pub fn undulation_biquadratic_rad(
        &self,
        lat_rad: f64,
        lon_rad: f64,
    ) -> Result<f64, GeoidLookupError> {
        if !lat_rad.is_finite() {
            return Err(GeoidLookupError::NonFiniteCoordinate { field: "latitude" });
        }
        if !lon_rad.is_finite() {
            return Err(GeoidLookupError::NonFiniteCoordinate { field: "longitude" });
        }
        if self.n_lat < 3 || self.n_lon < 3 {
            return Err(GeoidLookupError::InsufficientGridSize {
                min_rows: 3,
                min_cols: 3,
                rows: self.n_lat,
                cols: self.n_lon,
            });
        }
        let (lat_deg, lon_deg) = self.radians_to_grid_degrees(lat_rad, lon_rad)?;
        self.undulation_biquadratic_deg(lat_deg, lon_deg)
    }

    fn radians_to_grid_degrees(
        &self,
        lat_rad: f64,
        lon_rad: f64,
    ) -> Result<(f64, f64), GeoidLookupError> {
        if !lat_rad.is_finite() {
            return Err(GeoidLookupError::NonFiniteCoordinate { field: "latitude" });
        }
        if !lon_rad.is_finite() {
            return Err(GeoidLookupError::NonFiniteCoordinate { field: "longitude" });
        }
        let lat_deg = lat_rad.to_degrees();
        if !lat_deg.is_finite() {
            return Err(GeoidLookupError::CoordinateOutsideGrid { field: "latitude" });
        }
        let lon_deg = lon_rad.to_degrees();
        let lon_deg = if lon_deg.is_finite() {
            lon_deg
        } else if self.is_global_longitude() {
            let mut reduced = lon_rad.rem_euclid(2.0 * core::f64::consts::PI);
            if reduced >= 2.0 * core::f64::consts::PI {
                reduced = 0.0;
            }
            reduced.to_degrees()
        } else {
            return Err(GeoidLookupError::CoordinateOutsideGrid { field: "longitude" });
        };
        Ok((lat_deg, lon_deg))
    }

    /// Undulation interpolation (metres) at a geodetic position in **degrees**
    /// reproducing NOAA NGS's `INTG` v3.4 program (`interg.c`):
    ///
    /// 1. If the point lies within `1e-4` degrees (`0.36` arcsec) of the
    ///    southwest grid node, returns that node directly.
    /// 2. In the interior (`row >= 3`, `row + 3 < n_lat`, `col >= 3`,
    ///    `col + 3 < n_lon`), evaluates a `6x6` Forsberg natural bicubic spline
    ///    (`spline6.c`).
    /// 3. In the penultimate border (`row >= 2`, `row + 2 < n_lat`, `col >= 2`,
    ///    `col + 2 < n_lon`), evaluates a `4x4` Forsberg natural bicubic spline
    ///    (`spline4.c`).
    /// 4. On the outermost ring (or on small grids), falls back to `INTG`'s
    ///    bilinear formula (`bilin.c`), keeping all reads strictly within the
    ///    grid bounds.
    ///
    /// Any no-data node inside the active stencil returns
    /// [`GeoidLookupError::NoData`].
    pub fn undulation_ngs_intg_deg(
        &self,
        lat_deg: f64,
        lon_deg: f64,
    ) -> Result<f64, GeoidLookupError> {
        if !lat_deg.is_finite() {
            return Err(GeoidLookupError::NonFiniteCoordinate { field: "latitude" });
        }
        if !lon_deg.is_finite() {
            return Err(GeoidLookupError::NonFiniteCoordinate { field: "longitude" });
        }

        let south = self.node_lat_min_deg();
        let north = self.node_lat_max_deg();
        if lat_deg < south || lat_deg > north {
            return Err(GeoidLookupError::CoordinateOutsideGrid { field: "latitude" });
        }

        let west = self.node_lon_min_deg();
        let east = self.node_lon_max_deg();
        let wrap_cols = self.is_global_longitude() && self.columns_wrap_by_one_turn();
        let mut aligned_lon = if self.is_global_longitude() {
            let offset = global_lon_offset_deg(lon_deg, west);
            if wrap_cols {
                west + offset
            } else {
                (west + offset).min(east)
            }
        } else {
            align_regional_lon_deg(lon_deg, west, east)?
        };

        let mut row_counter = (lat_deg - south) / self.dlat_deg;
        if !row_counter.is_finite() {
            row_counter = lat_deg / self.dlat_deg - south / self.dlat_deg;
        }
        let mut col_counter = (aligned_lon - west) / self.dlon_deg;
        if !col_counter.is_finite() {
            col_counter = aligned_lon / self.dlon_deg - west / self.dlon_deg;
        }
        if wrap_cols && col_counter >= self.n_lon as f64 {
            aligned_lon = west;
            col_counter = 0.0;
        }
        let irown = (row_counter.floor() as usize).min(self.n_lat - 1);
        let icoln = if wrap_cols {
            (col_counter.floor() as usize) % self.n_lon
        } else {
            (col_counter.floor() as usize).min(self.n_lon - 1)
        };

        let irown_lat = axis_max_deg(south, self.dlat_deg, irown + 1);
        let icoln_lon = axis_max_deg(west, self.dlon_deg, icoln + 1);

        if (lat_deg - irown_lat).abs() <= NGS_INTG_NODE_SNAP_DEG
            && (aligned_lon - icoln_lon).abs() <= NGS_INTG_NODE_SNAP_DEG
        {
            if self.is_nodata_unchecked(irown, icoln) {
                return Err(GeoidLookupError::NoData);
            }
            return Ok(self.sample(irown, icoln));
        }

        let col_ok_6 = if wrap_cols {
            self.n_lon >= 6
        } else {
            icoln >= 3 && icoln + 3 < self.n_lon
        };
        let col_ok_4 = if wrap_cols {
            self.n_lon >= 4
        } else {
            icoln >= 2 && icoln + 2 < self.n_lon
        };

        let value = if irown >= 3 && irown + 3 < self.n_lat && col_ok_6 {
            let yy = f64::from(((row_counter - irown as f64) + 3.0) as f32);
            let xx = f64::from(((col_counter - col_counter.floor()) + 3.0) as f32);
            self.ngs_intg_spline::<6>(irown, icoln, xx, yy, 2, wrap_cols)?
        } else if irown >= 2 && irown + 2 < self.n_lat && col_ok_4 {
            let yy = f64::from(((row_counter - irown as f64) + 2.0) as f32);
            let xx = f64::from(((col_counter - col_counter.floor()) + 2.0) as f32);
            self.ngs_intg_spline::<4>(irown, icoln, xx, yy, 1, wrap_cols)?
        } else {
            let yy_f32 = (row_counter - irown as f64) as f32;
            let xx_f32 = (col_counter - col_counter.floor()) as f32;
            let yy = f64::from(yy_f32);
            let xx = f64::from(xx_f32);
            let onemyy = 1.0 - yy;
            let onemxx = 1.0 - xx;
            let col1 = if icoln + 1 < self.n_lon {
                icoln + 1
            } else if wrap_cols {
                0
            } else {
                icoln
            };
            if (north - lat_deg) < NGS_INTG_NODE_SNAP_DEG || irown + 1 >= self.n_lat {
                if self.is_nodata_unchecked(irown, icoln) || self.is_nodata_unchecked(irown, col1) {
                    return Err(GeoidLookupError::NoData);
                }
                let ll = self.sample(irown, icoln);
                let lr = self.sample(irown, col1);
                let denom = xx + onemxx;
                let primary = (ll * onemxx / denom) + (f64::from((lr as f32) * xx_f32) / denom);
                if primary.is_finite() {
                    primary
                } else {
                    linear_exact(ll, lr, xx)
                }
            } else {
                let row1 = irown + 1;
                if self.is_nodata_unchecked(irown, icoln)
                    || self.is_nodata_unchecked(irown, col1)
                    || self.is_nodata_unchecked(row1, icoln)
                    || self.is_nodata_unchecked(row1, col1)
                {
                    return Err(GeoidLookupError::NoData);
                }
                let ll = self.sample(irown, icoln);
                let lr = self.sample(irown, col1);
                let ul = self.sample(row1, icoln);
                let ur = self.sample(row1, col1);
                // Reproduces C `float`/`double` promotion in NOAA `INTG` v3.4 `bilin.c`:
                // `LL * onemyy * onemxx + LR * xx * onemyy + UL * onemxx * yy + UR * xx * yy`.
                let primary = ((ll * onemyy) * onemxx)
                    + (f64::from((lr as f32) * xx_f32) * onemyy)
                    + ((ul * onemxx) * yy)
                    + f64::from(((ur as f32) * xx_f32) * yy_f32);
                if primary.is_finite() {
                    primary
                } else {
                    bilinear_exact(ll, lr, ul, ur, xx, yy)
                }
            }
        };

        if !value.is_finite() {
            return Err(GeoidLookupError::NonFiniteCoordinate { field: "height" });
        }
        Ok(value)
    }

    /// NOAA NGS `INTG` v3.4 undulation interpolation (metres) at a geodetic
    /// position in **radians**.
    pub fn undulation_ngs_intg_rad(
        &self,
        lat_rad: f64,
        lon_rad: f64,
    ) -> Result<f64, GeoidLookupError> {
        let (lat_deg, lon_deg) = self.radians_to_grid_degrees(lat_rad, lon_rad)?;
        self.undulation_ngs_intg_deg(lat_deg, lon_deg)
    }

    fn ngs_intg_spline<const N: usize>(
        &self,
        irown: usize,
        icoln: usize,
        xx: f64,
        yy: f64,
        back_offset: usize,
        wrap_cols: bool,
    ) -> Result<f64, GeoidLookupError> {
        let mut grid_vals = [[0.0_f64; N]; N];
        let mut hc = [0.0_f64; N];
        let mut rr = [0.0_f64; N];
        let mut qq = [0.0_f64; N];

        let n_lon_i = self.n_lon as isize;
        let mut overflowed = false;
        for (dr, (row_vals, hc_slot)) in grid_vals.iter_mut().zip(hc.iter_mut()).enumerate() {
            let row = irown + dr - back_offset;
            for (dc, slot) in row_vals.iter_mut().enumerate() {
                let col = if wrap_cols {
                    (icoln as isize + dc as isize - back_offset as isize).rem_euclid(n_lon_i)
                        as usize
                } else {
                    icoln + dc - back_offset
                };
                if self.is_nodata_unchecked(row, col) {
                    return Err(GeoidLookupError::NoData);
                }
                *slot = self.sample(row, col);
            }
            initsp(row_vals, &mut rr, &mut qq);
            let h = eval_forsberg_spline(xx, row_vals, &rr);
            if !h.is_finite() {
                overflowed = true;
            }
            *hc_slot = h;
        }

        if !overflowed {
            initsp(&hc, &mut rr, &mut qq);
            let primary = eval_forsberg_spline(yy, &hc, &rr);
            if primary.is_finite() {
                return Ok(primary);
            }
        }

        Ok(ngs_intg_spline_exact(xx, yy, &grid_vals))
    }

    /// Checked undulation lookup (metres) in **radians** using `method`,
    /// returning [`GeoidLookupError::NoData`] when the interpolation stencil
    /// touches a no-data node.
    pub fn undulation_checked_rad(
        &self,
        lat_rad: f64,
        lon_rad: f64,
        method: GeoidInterpolation,
    ) -> Result<f64, GeoidLookupError> {
        match method {
            GeoidInterpolation::Bilinear => self.undulation_proj_checked_rad(
                lat_rad,
                self.reduce_checked_proj_lon_rad(lon_rad),
                ProjVgridshiftArithmetic::SeparateMultiplyAdd,
            ),
            GeoidInterpolation::BilinearProjFused => self.undulation_proj_checked_rad(
                lat_rad,
                self.reduce_checked_proj_lon_rad(lon_rad),
                ProjVgridshiftArithmetic::FusedMultiplyAdd,
            ),
            GeoidInterpolation::NgsBiquadratic => self.undulation_biquadratic_rad(lat_rad, lon_rad),
            GeoidInterpolation::NgsIntgSpline => self.undulation_ngs_intg_rad(lat_rad, lon_rad),
        }
    }

    /// Checked undulation lookup (metres) in **degrees** using `method`,
    /// returning [`GeoidLookupError::NoData`] when the interpolation stencil
    /// touches a no-data node.
    pub fn undulation_checked_deg(
        &self,
        lat_deg: f64,
        lon_deg: f64,
        method: GeoidInterpolation,
    ) -> Result<f64, GeoidLookupError> {
        match method {
            GeoidInterpolation::Bilinear => self.undulation_checked_rad(
                lat_deg * PROJ_DEG_TO_RAD,
                lon_deg * PROJ_DEG_TO_RAD,
                GeoidInterpolation::Bilinear,
            ),
            GeoidInterpolation::BilinearProjFused => self.undulation_checked_rad(
                lat_deg * PROJ_DEG_TO_RAD,
                lon_deg * PROJ_DEG_TO_RAD,
                GeoidInterpolation::BilinearProjFused,
            ),
            GeoidInterpolation::NgsBiquadratic => self.undulation_biquadratic_deg(lat_deg, lon_deg),
            GeoidInterpolation::NgsIntgSpline => self.undulation_ngs_intg_deg(lat_deg, lon_deg),
        }
    }

    /// Undulation lookup (metres) in **radians** returning an explicit gap
    /// (`Ok(None)`) when the interpolation stencil contains a no-data node,
    /// while returning typed [`GeoidLookupError`] values for non-finite inputs,
    /// out-of-grid coordinates, or insufficient grid dimensions.
    pub fn undulation_or_gap_rad(
        &self,
        lat_rad: f64,
        lon_rad: f64,
        method: GeoidInterpolation,
    ) -> Result<Option<f64>, GeoidLookupError> {
        match self.undulation_checked_rad(lat_rad, lon_rad, method) {
            Ok(v) => Ok(Some(v)),
            Err(GeoidLookupError::NoData) => Ok(None),
            Err(err) => Err(err),
        }
    }

    /// Undulation lookup (metres) in **degrees** returning an explicit gap
    /// (`Ok(None)`) when the interpolation stencil contains a no-data node.
    pub fn undulation_or_gap_deg(
        &self,
        lat_deg: f64,
        lon_deg: f64,
        method: GeoidInterpolation,
    ) -> Result<Option<f64>, GeoidLookupError> {
        match self.undulation_checked_deg(lat_deg, lon_deg, method) {
            Ok(v) => Ok(Some(v)),
            Err(GeoidLookupError::NoData) => Ok(None),
            Err(err) => Err(err),
        }
    }

    /// Frame-checked orthometric height `H = h - N` (metres) from an
    /// ellipsoidal height `h` and geodetic coordinates in **radians**.
    ///
    /// Refuses the conversion with [`GeoidLookupError::ReferenceFrameMismatch`]
    /// or [`GeoidLookupError::UnspecifiedGridFrame`] when `coordinate_frame`
    /// does not match [`GeoidGrid::reference`], and returns
    /// [`GeoidLookupError::NoData`] when the interpolation stencil touches a
    /// no-data node.
    pub fn orthometric_height_checked_rad(
        &self,
        ellipsoidal_height_m: f64,
        lat_rad: f64,
        lon_rad: f64,
        coordinate_frame: &GeoidReferenceFrame,
        method: GeoidInterpolation,
    ) -> Result<f64, GeoidLookupError> {
        if !ellipsoidal_height_m.is_finite() {
            return Err(GeoidLookupError::NonFiniteCoordinate { field: "height" });
        }
        self.check_frame_compatibility(coordinate_frame)?;
        let n = self.undulation_checked_rad(lat_rad, lon_rad, method)?;
        let h_ortho = ellipsoidal_height_m - n;
        if !h_ortho.is_finite() {
            return Err(GeoidLookupError::NonFiniteCoordinate { field: "height" });
        }
        Ok(h_ortho)
    }

    /// Frame-checked orthometric height `H = h - N` (metres) from an
    /// ellipsoidal height `h` and geodetic coordinates in **degrees**.
    ///
    /// # Examples
    ///
    /// ```
    /// use sidereon_core::geoid::{
    ///     GeoidGrid, GeoidInterpolation, GeoidLookupError, GeoidReference, GeoidReferenceFrame,
    /// };
    ///
    /// let grid = GeoidGrid::new(18.0, 293.0, 0.5, 0.5, 3, 3, vec![-40.0; 9])
    ///     .unwrap()
    ///     .with_reference(GeoidReference::geoid18_prvi());
    ///
    /// // Matching NAD 83(2011) succeeds: H = h - N = 100 - (-40) = 140 m.
    /// let h_ortho = grid
    ///     .orthometric_height_checked_deg(
    ///         100.0,
    ///         18.5,
    ///         -66.5,
    ///         &GeoidReferenceFrame::Nad83_2011,
    ///         GeoidInterpolation::NgsBiquadratic,
    ///     )
    ///     .unwrap();
    /// assert_eq!(h_ortho, 140.0);
    ///
    /// // Mixing GEOID18 with WGS 84 or ITRF2020 is refused.
    /// assert!(matches!(
    ///     grid.orthometric_height_checked_deg(
    ///         100.0,
    ///         18.5,
    ///         -66.5,
    ///         &GeoidReferenceFrame::Wgs84,
    ///         GeoidInterpolation::NgsBiquadratic,
    ///     ),
    ///     Err(GeoidLookupError::ReferenceFrameMismatch { .. })
    /// ));
    /// ```
    pub fn orthometric_height_checked_deg(
        &self,
        ellipsoidal_height_m: f64,
        lat_deg: f64,
        lon_deg: f64,
        coordinate_frame: &GeoidReferenceFrame,
        method: GeoidInterpolation,
    ) -> Result<f64, GeoidLookupError> {
        if !ellipsoidal_height_m.is_finite() {
            return Err(GeoidLookupError::NonFiniteCoordinate { field: "height" });
        }
        self.check_frame_compatibility(coordinate_frame)?;
        let n = self.undulation_checked_deg(lat_deg, lon_deg, method)?;
        let h_ortho = ellipsoidal_height_m - n;
        if !h_ortho.is_finite() {
            return Err(GeoidLookupError::NonFiniteCoordinate { field: "height" });
        }
        Ok(h_ortho)
    }

    /// Frame-checked ellipsoidal height `h = H + N` (metres) from an
    /// orthometric height `H` and geodetic coordinates in **radians**.
    pub fn ellipsoidal_height_checked_rad(
        &self,
        orthometric_height_m: f64,
        lat_rad: f64,
        lon_rad: f64,
        coordinate_frame: &GeoidReferenceFrame,
        method: GeoidInterpolation,
    ) -> Result<f64, GeoidLookupError> {
        if !orthometric_height_m.is_finite() {
            return Err(GeoidLookupError::NonFiniteCoordinate { field: "height" });
        }
        self.check_frame_compatibility(coordinate_frame)?;
        let n = self.undulation_checked_rad(lat_rad, lon_rad, method)?;
        let h_ellip = orthometric_height_m + n;
        if !h_ellip.is_finite() {
            return Err(GeoidLookupError::NonFiniteCoordinate { field: "height" });
        }
        Ok(h_ellip)
    }

    /// Frame-checked ellipsoidal height `h = H + N` (metres) from an
    /// orthometric height `H` and geodetic coordinates in **degrees**.
    pub fn ellipsoidal_height_checked_deg(
        &self,
        orthometric_height_m: f64,
        lat_deg: f64,
        lon_deg: f64,
        coordinate_frame: &GeoidReferenceFrame,
        method: GeoidInterpolation,
    ) -> Result<f64, GeoidLookupError> {
        if !orthometric_height_m.is_finite() {
            return Err(GeoidLookupError::NonFiniteCoordinate { field: "height" });
        }
        self.check_frame_compatibility(coordinate_frame)?;
        let n = self.undulation_checked_deg(lat_deg, lon_deg, method)?;
        let h_ellip = orthometric_height_m + n;
        if !h_ellip.is_finite() {
            return Err(GeoidLookupError::NonFiniteCoordinate { field: "height" });
        }
        Ok(h_ellip)
    }

    /// Frame-checked orthometric height `H = h - N` (metres) in **radians**,
    /// returning `Ok(None)` when the interpolation stencil touches a no-data
    /// node.
    pub fn orthometric_height_or_gap_rad(
        &self,
        ellipsoidal_height_m: f64,
        lat_rad: f64,
        lon_rad: f64,
        coordinate_frame: &GeoidReferenceFrame,
        method: GeoidInterpolation,
    ) -> Result<Option<f64>, GeoidLookupError> {
        match self.orthometric_height_checked_rad(
            ellipsoidal_height_m,
            lat_rad,
            lon_rad,
            coordinate_frame,
            method,
        ) {
            Ok(v) => Ok(Some(v)),
            Err(GeoidLookupError::NoData) => Ok(None),
            Err(err) => Err(err),
        }
    }

    /// Frame-checked orthometric height `H = h - N` (metres) in **degrees**,
    /// returning `Ok(None)` when the interpolation stencil touches a no-data
    /// node.
    pub fn orthometric_height_or_gap_deg(
        &self,
        ellipsoidal_height_m: f64,
        lat_deg: f64,
        lon_deg: f64,
        coordinate_frame: &GeoidReferenceFrame,
        method: GeoidInterpolation,
    ) -> Result<Option<f64>, GeoidLookupError> {
        match self.orthometric_height_checked_deg(
            ellipsoidal_height_m,
            lat_deg,
            lon_deg,
            coordinate_frame,
            method,
        ) {
            Ok(v) => Ok(Some(v)),
            Err(GeoidLookupError::NoData) => Ok(None),
            Err(err) => Err(err),
        }
    }

    /// Frame-checked ellipsoidal height `h = H + N` (metres) in **radians**,
    /// returning `Ok(None)` when the interpolation stencil touches a no-data
    /// node.
    pub fn ellipsoidal_height_or_gap_rad(
        &self,
        orthometric_height_m: f64,
        lat_rad: f64,
        lon_rad: f64,
        coordinate_frame: &GeoidReferenceFrame,
        method: GeoidInterpolation,
    ) -> Result<Option<f64>, GeoidLookupError> {
        match self.ellipsoidal_height_checked_rad(
            orthometric_height_m,
            lat_rad,
            lon_rad,
            coordinate_frame,
            method,
        ) {
            Ok(v) => Ok(Some(v)),
            Err(GeoidLookupError::NoData) => Ok(None),
            Err(err) => Err(err),
        }
    }

    /// Frame-checked ellipsoidal height `h = H + N` (metres) in **degrees**,
    /// returning `Ok(None)` when the interpolation stencil touches a no-data
    /// node.
    pub fn ellipsoidal_height_or_gap_deg(
        &self,
        orthometric_height_m: f64,
        lat_deg: f64,
        lon_deg: f64,
        coordinate_frame: &GeoidReferenceFrame,
        method: GeoidInterpolation,
    ) -> Result<Option<f64>, GeoidLookupError> {
        match self.ellipsoidal_height_checked_deg(
            orthometric_height_m,
            lat_deg,
            lon_deg,
            coordinate_frame,
            method,
        ) {
            Ok(v) => Ok(Some(v)),
            Err(GeoidLookupError::NoData) => Ok(None),
            Err(err) => Err(err),
        }
    }
}

/// Compute `origin + (count - 1) * delta` without spurious intermediate
/// overflow when `origin < 0` cancels a large `(count - 1) * delta` span.
fn axis_max_deg(origin: f64, delta: f64, count: usize) -> f64 {
    let steps = (count - 1) as f64;
    let span = steps * delta;
    if span.is_finite() {
        origin + span
    } else {
        let half = 0.5 * steps;
        let mid = origin + half * delta;
        mid + half * delta
    }
}

/// Align a regional longitude (degrees) into `[west, east]` by shifting by at
/// most one full turn (`±360` deg) when needed, leaving an in-range input
/// bit-for-bit untouched.
fn align_regional_lon_deg(lon_deg: f64, west: f64, east: f64) -> Result<f64, GeoidLookupError> {
    if lon_deg >= west && lon_deg <= east {
        return Ok(lon_deg);
    }
    let plus_turn = lon_deg + 360.0;
    if plus_turn >= west && plus_turn <= east {
        return Ok(plus_turn);
    }
    let minus_turn = lon_deg - 360.0;
    if minus_turn >= west && minus_turn <= east {
        return Ok(minus_turn);
    }
    Err(GeoidLookupError::CoordinateOutsideGrid { field: "longitude" })
}

/// Lowest 0-based row/column index of the `3x3` biquadratic window, matching
/// NOAA Technical Memorandum NOS NGS 84 (`biquad.f`) without integer overflow
/// on subnormal spacing or extreme finite extents.
fn biquad_clamped_index(coord: f64, origin: f64, delta: f64, count: usize) -> usize {
    let max_j = count - 2;
    if max_j == 1 {
        return 0;
    }
    let dif = coord - origin;
    let half_delta = delta / 2.0;
    let rat = if dif.is_finite() && half_delta > 0.0 {
        dif / half_delta
    } else {
        let scaled = if dif.is_finite() {
            dif / delta
        } else {
            coord / delta - origin / delta
        };
        2.0 * scaled
    };
    if !rat.is_finite() {
        return if rat.is_sign_negative() { 0 } else { max_j - 1 };
    }
    if rat <= 0.0 {
        return 0;
    }
    let upper_rat = 2.0 * (max_j as f64) + 1.0;
    if rat >= upper_rat {
        return max_j - 1;
    }
    let i = (rat as usize) + 1;
    // For positive integers `i`, NOS NGS 84's odd/even branch
    // (`(i + 1) / 2 - 1` for odd `i`, `i / 2` for even `i`) simplifies to `i / 2`.
    let j_1based = i / 2;
    j_1based.clamp(1, max_j) - 1
}

/// One-dimensional equidistant quadratic Newton-Gregory forward polynomial from
/// NOAA Technical Memorandum NOS NGS 84 (`qterp.f`), evaluated in binary64.
fn qterp(x: f64, f0: f64, f1: f64, f2: f64) -> f64 {
    let df0 = f1 - f0;
    let df1 = f2 - f1;
    let d2f0 = df1 - df0;
    f0 + x * df0 + 0.5 * x * (x - 1.0) * d2f0
}

/// Exact rational fallback for `qterp` / 2D biquadratic evaluation when finite
/// binary64 grid values overflow intermediate sums or differences.
fn biquad_exact(x: f64, y: f64, stencil: &[[f64; 3]; 3]) -> f64 {
    use num_rational::BigRational;
    use num_traits::ToPrimitive;

    let Some(xr) = BigRational::from_float(x) else {
        return f64::NAN;
    };
    let Some(yr) = BigRational::from_float(y) else {
        return f64::NAN;
    };
    let one = BigRational::from_integer(1.into());
    let half = BigRational::new(1.into(), 2.into());
    let q_exact = |t: &BigRational, f0: &BigRational, f1: &BigRational, f2: &BigRational| {
        let df0 = f1 - f0;
        let df1 = f2 - f1;
        let d2f0 = &df1 - &df0;
        f0 + t * &df0 + &half * t * (t - &one) * d2f0
    };
    let mut row_vals: Vec<BigRational> = Vec::with_capacity(3);
    for row in stencil {
        let f0 = BigRational::from_float(row[0]).expect("finite sample");
        let f1 = BigRational::from_float(row[1]).expect("finite sample");
        let f2 = BigRational::from_float(row[2]).expect("finite sample");
        row_vals.push(q_exact(&xr, &f0, &f1, &f2));
    }
    q_exact(&yr, &row_vals[0], &row_vals[1], &row_vals[2])
        .to_f64()
        .unwrap_or(f64::INFINITY)
}

/// Exact rational fallback for 1D linear interpolation on the top border of
/// NOAA `INTG` v3.4 when `f32` casts overflow on large finite `f64` grids.
fn linear_exact(ll: f64, lr: f64, xx: f64) -> f64 {
    use num_rational::BigRational;
    use num_traits::ToPrimitive;

    let Some(x) = BigRational::from_float(xx) else {
        return f64::NAN;
    };
    let one = BigRational::from_integer(1.into());
    let a = BigRational::from_float(ll).expect("finite sample");
    let b = BigRational::from_float(lr).expect("finite sample");
    (a * (one - &x) + b * x).to_f64().unwrap_or(f64::INFINITY)
}

/// Exact rational fallback for 2D bilinear interpolation on the outer ring of
/// NOAA `INTG` v3.4 when `f32` casts overflow on large finite `f64` grids.
fn bilinear_exact(ll: f64, lr: f64, ul: f64, ur: f64, xx: f64, yy: f64) -> f64 {
    use num_rational::BigRational;
    use num_traits::ToPrimitive;

    let (Some(x), Some(y)) = (BigRational::from_float(xx), BigRational::from_float(yy)) else {
        return f64::NAN;
    };
    let one = BigRational::from_integer(1.into());
    let west = &one - &x;
    let south = &one - &y;
    let v_ll = BigRational::from_float(ll).expect("finite sample");
    let v_lr = BigRational::from_float(lr).expect("finite sample");
    let v_ul = BigRational::from_float(ul).expect("finite sample");
    let v_ur = BigRational::from_float(ur).expect("finite sample");
    let lower = v_ll * &west + v_lr * &x;
    let upper = v_ul * west + v_ur * x;
    (lower * south + upper * y)
        .to_f64()
        .unwrap_or(f64::INFINITY)
}

/// Exact rational fallback for the `N x N` Forsberg natural cubic spline when
/// intermediate terms (such as `2.0 * yy[k]` in `initsp`) overflow `f64`.
fn ngs_intg_spline_exact<const N: usize>(xx: f64, yy: f64, grid_vals: &[[f64; N]; N]) -> f64 {
    use num_rational::BigRational;
    use num_traits::ToPrimitive;

    let (Some(xr), Some(yr)) = (BigRational::from_float(xx), BigRational::from_float(yy)) else {
        return f64::NAN;
    };
    let zero = BigRational::from_integer(0.into());
    let half = BigRational::new(1.into(), 2.into());
    let neg_half = BigRational::new((-1).into(), 2.into());
    let two = BigRational::from_integer(2.into());
    let three = BigRational::from_integer(3.into());
    let six = BigRational::from_integer(6.into());

    let initsp_exact = |vals: &[BigRational]| -> Vec<BigRational> {
        let mut qq = vec![zero.clone(); N];
        let mut rr = vec![zero.clone(); N];
        for k in 1..(N - 1) {
            let pp = &qq[k - 1] * &half + &two;
            qq[k] = &neg_half / &pp;
            let rhs = &three * (&vals[k + 1] - &two * &vals[k] + &vals[k - 1]) - &rr[k - 1] * &half;
            rr[k] = rhs / pp;
        }
        for k in (1..=(N - 2)).rev() {
            let next = &qq[k] * &rr[k + 1];
            rr[k] = &rr[k] + next;
        }
        rr
    };

    let eval_exact = |t_f64: f64, t: &BigRational, vals: &[BigRational], rr: &[BigRational]| {
        if t_f64 < 0.0 {
            &vals[0] + (t - &two) * (&vals[1] - &vals[0] - &rr[1] / &six)
        } else if t_f64 >= N as f64 {
            let n_plus_1 = BigRational::from_integer(((N + 1) as i64).into());
            &vals[N - 1] + (t - n_plus_1) * (&vals[N - 1] - &vals[N - 2] + &rr[N - 2] / &six)
        } else {
            let jj = (t_f64 as usize).clamp(1, N - 1);
            let frac = t - BigRational::from_integer((jj as i64).into());
            let c1 = &vals[jj] - &vals[jj - 1] - &rr[jj - 1] / &three - &rr[jj] / &six;
            let c2 = &rr[jj - 1] / &two;
            let c3 = (&rr[jj] - &rr[jj - 1]) / &six;
            &vals[jj - 1] + &frac * (c1 + &frac * (c2 + &frac * c3))
        }
    };

    let mut hc: Vec<BigRational> = Vec::with_capacity(N);
    for row in grid_vals {
        let vals: Vec<BigRational> = row
            .iter()
            .map(|&v| BigRational::from_float(v).expect("finite sample"))
            .collect();
        let rr = initsp_exact(&vals);
        hc.push(eval_exact(xx, &xr, &vals, &rr));
    }
    let rr = initsp_exact(&hc);
    eval_exact(yy, &yr, &hc, &rr)
        .to_f64()
        .unwrap_or(f64::INFINITY)
}

/// Free-boundary natural cubic spline moment initialization (`initsp.c` in
/// NOAA NGS `INTG` v3.4; Stoer 1972 / Forsberg 1983).
fn initsp<const N: usize>(yy: &[f64; N], rr: &mut [f64; N], qq: &mut [f64; N]) {
    qq[0] = 0.0;
    rr[0] = 0.0;
    for k in 1..(N - 1) {
        let pp = qq[k - 1] / 2.0 + 2.0;
        qq[k] = -0.5 / pp;
        rr[k] = (3.0 * (yy[k + 1] - 2.0 * yy[k] + yy[k - 1]) - rr[k - 1] / 2.0) / pp;
    }
    rr[N - 1] = 0.0;
    for k in (1..=(N - 2)).rev() {
        rr[k] += qq[k] * rr[k + 1];
    }
}

fn global_lon_offset_deg(lon_deg: f64, west: f64) -> f64 {
    let delta = lon_deg - west;
    let offset = if delta.is_finite() {
        delta.rem_euclid(360.0)
    } else {
        (lon_deg.rem_euclid(360.0) - west.rem_euclid(360.0)).rem_euclid(360.0)
    };
    if offset >= 360.0 {
        0.0
    } else {
        offset
    }
}

/// Evaluate the equidistant natural cubic spline (`spline.c` in NOAA NGS
/// `INTG` v3.4; Stoer 1972 / Forsberg 1983).
fn eval_forsberg_spline<const N: usize>(x: f64, yy: &[f64; N], rr: &[f64; N]) -> f64 {
    if x < 0.0 {
        yy[0] + (x - 2.0) * (yy[1] - yy[0] - rr[1] / 6.0)
    } else if x >= N as f64 {
        yy[N - 1] + (x - N as f64 - 1.0) * (yy[N - 1] - yy[N - 2] + rr[N - 2] / 6.0)
    } else {
        let jj = (x as usize).clamp(1, N - 1);
        let xx = x - jj as f64;
        yy[jj - 1]
            + xx * ((yy[jj] - yy[jj - 1] - rr[jj - 1] / 3.0 - rr[jj] / 6.0)
                + xx * (rr[jj - 1] / 2.0 + xx * (rr[jj] - rr[jj - 1]) / 6.0))
    }
}
