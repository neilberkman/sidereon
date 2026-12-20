//! The position solution for very uneven weights and for subsets close to one
//! cone.
//!
//! The normal equations of `subset_solutions` lose digits there: weights that
//! differ by `2^100` cancel in the determinant, and a subset that nearly has no
//! position enters with the square of its condition. This form works on the
//! rows themselves.
//!
//! ## Basis
//!
//! Of each clock the kept row with the largest weight is its reference row. With
//! `d_i` the line of sight of row `i` minus that of the reference row of its
//! clock, three more rows are chosen, each with the largest `w |d|^2` after the
//! directions of the earlier ones are taken out. The differences of the given
//! doubles are exact.
//!
//! Every other row is a combination of these basis rows: if `V` has the three
//! differences as its rows and `a_i V = d_i`, row `i` is its reference row plus
//! `a_ij` times the difference that belongs to `j`. Let `c_i` be its coefficients
//! times `sqrt(w_i / w_b)` for each basis row `b`. The unknowns are the ranges at the
//! basis rows times `sqrt(w_b)`, and their normal equations are
//!
//! ```text
//! M = I + sum c_i c_i^T
//! ```
//!
//! over the rows outside the basis. The heavy rows are in the basis, so the
//! `c_i` are not large and `M` is well conditioned whatever the weights are.
//!
//! ## Results
//!
//! A position component is the combination `f` of the unknowns. With the Cholesky
//! factor `L` of `M`, `t = L^-1 f` and `u = L^-T t`, its variance is the sum of
//! squares `t^T t` and the gain of row `i` is `sqrt(w_i) c_i^T u`; `c_i` is a unit
//! vector for a basis row.
//!
//! The formula for the separation from the residuals of the removed rows, which
//! `subset_solutions` documents, reads
//!
//! ```text
//! S_i^(k) - S_i = -sum_{j in E} sqrt(w_j) c_j^T u  R_ji
//! R_ji = [i = j] - sqrt(w_i / w_j) c_j^T M^-1 c_i
//! ```
//!
//! with `c_j` and `u` of the subset in the first line, and all of the all-in-view
//! solution in the second.

use smallvec::SmallVec;

use super::exact::Real;

/// Up to seven clocks and the position stay on the stack.
type Vector<T> = SmallVec<[T; 10]>;

/// One row of the geometry.
#[derive(Debug, Clone)]
pub(super) struct GradedRow<T> {
    pub clock: usize,
    pub line_of_sight: [f64; 3],
    /// `1 / sigma_int`.
    pub root_weight: T,
}

/// The solution of the kept rows.
pub(super) struct Graded<T> {
    /// Per clock its reference row, if it has a kept row.
    references: SmallVec<[Option<usize>; 8]>,
    pivots: [usize; 3],
    /// The adjugate and the inverse determinant of the matrix `V` whose rows are the
    /// differences of the pivots.
    adjugate: [[T; 3]; 3],
    inverse_determinant: T,
    /// `1 / sqrt(w)` of the basis rows: the references, then the pivots.
    inverse_roots: Vector<T>,
    /// `c_i` of the kept rows outside the basis.
    combinations: Vec<Option<Vector<T>>>,
    /// The Cholesky factor of `M` by rows, with the inverse of its diagonal.
    factor: Vec<T>,
    /// `u` per position component.
    solutions: [Vector<T>; 3],
    pub variances: [T; 3],
}

impl<T: Real> Graded<T> {
    /// `axes` are the position components as rows. `None` if doubles do not find
    /// a basis.
    pub(super) fn new(
        context: T::Context,
        rows: &[GradedRow<T>],
        kept: &[bool],
        clocks: usize,
        axes: &[[T; 3]; 3],
    ) -> Option<Self> {
        let weights: SmallVec<[f64; 32]> = rows
            .iter()
            .map(|row| {
                let root = row.root_weight.approx();
                root * root
            })
            .collect();
        let kept_rows = || (0..rows.len()).filter(|&index| kept[index]);
        let mut references: SmallVec<[Option<usize>; 8]> = SmallVec::from_elem(None, clocks);
        for index in kept_rows() {
            let reference = &mut references[rows[index].clock];
            if reference.is_none_or(|known: usize| weights[index] > weights[known]) {
                *reference = Some(index);
            }
        }
        let pivots = choose_pivots(rows, &weights, kept, &references)?;

        let difference = |index: usize| -> [T; 3] {
            let reference = references[rows[index].clock].unwrap_or(index);
            difference(context, &rows[index], &rows[reference])
        };
        let (adjugate, determinant) = adjugate(&pivots.map(difference));
        let one = T::from_f64(context, 1.0);
        let inverse_roots: Vector<T> = references
            .iter()
            .map(|reference| reference.map_or(one.clone(), |index| rows[index].root_weight.clone()))
            .chain(pivots.iter().map(|&index| rows[index].root_weight.clone()))
            .map(|root| one.div(&root))
            .collect();
        let mut graded = Self {
            references,
            pivots,
            adjugate,
            inverse_determinant: one.div(&determinant),
            inverse_roots,
            combinations: vec![None; rows.len()],
            factor: Vec::new(),
            solutions: std::array::from_fn(|_| Vector::new()),
            variances: std::array::from_fn(|_| T::from_f64(context, 0.0)),
        };

        let size = clocks + 3;
        let mut matrix = vec![T::from_f64(context, 0.0); size * size];
        for index in 0..size {
            matrix[index * size + index] = one.clone();
        }
        for index in kept_rows() {
            if graded.basis_index(rows, index).is_some() {
                continue;
            }
            let row = graded.coefficients(context, rows, index);
            for i in 0..size {
                for j in 0..=i {
                    let entry = &mut matrix[i * size + j];
                    *entry = entry.add(&row[i].mul(&row[j]));
                }
            }
            graded.combinations[index] = Some(row);
        }
        graded.factor = factorized(context, matrix, size);
        for (component, axis) in axes.iter().enumerate() {
            // axis = sum_j p_j v_j with the rows v_j of V.
            let shares = graded.combination(axis);
            let mut functional: Vector<T> = SmallVec::from_elem(T::from_f64(context, 0.0), size);
            graded.add_shares(rows, &shares, &mut functional);
            for (entry, scale) in functional.iter_mut().zip(&graded.inverse_roots) {
                *entry = entry.mul(scale);
            }
            let reduced = graded.solve_lower(functional);
            graded.variances[component] = dot(context, &reduced, &reduced);
            graded.solutions[component] = graded.solve_upper(reduced);
        }
        Some(graded)
    }

    fn size(&self) -> usize {
        self.references.len() + 3
    }

    fn basis_index(&self, rows: &[GradedRow<T>], index: usize) -> Option<usize> {
        let clock = rows[index].clock;
        if self.references[clock] == Some(index) {
            return Some(clock);
        }
        let position = self.pivots.iter().position(|&pivot| pivot == index)?;
        Some(self.references.len() + position)
    }

    /// The `a` with `a V = vector`. The determinant comes last: where `V` is close to
    /// singular its inverse is large, and the products with it cancel.
    fn combination(&self, vector: &[T; 3]) -> [T; 3] {
        std::array::from_fn(|column| {
            vector[0]
                .mul(&self.adjugate[0][column])
                .add(&vector[1].mul(&self.adjugate[1][column]))
                .add(&vector[2].mul(&self.adjugate[2][column]))
                .mul(&self.inverse_determinant)
        })
    }

    /// Add the differences of the pivots times `shares` to a combination of the
    /// basis rows.
    fn add_shares(&self, rows: &[GradedRow<T>], shares: &[T; 3], combination: &mut Vector<T>) {
        let clocks = self.references.len();
        for (position, share) in shares.iter().enumerate() {
            let entry = &mut combination[clocks + position];
            *entry = entry.add(share);
            let entry = &mut combination[rows[self.pivots[position]].clock];
            *entry = entry.sub(share);
        }
    }

    /// `c_i`, for a removed row as well. Of a clock without kept rows only the
    /// differences count, and the first of its rows serves as reference.
    fn coefficients(&self, context: T::Context, rows: &[GradedRow<T>], index: usize) -> Vector<T> {
        let zero = T::from_f64(context, 0.0);
        let one = T::from_f64(context, 1.0);
        let mut combination: Vector<T> = SmallVec::from_elem(zero, self.size());
        if let Some(basis) = self.basis_index(rows, index) {
            combination[basis] = one;
            return combination;
        }
        let row = &rows[index];
        let reference = self.references[row.clock]
            .or_else(|| rows.iter().position(|other| other.clock == row.clock));
        let vector = difference(context, row, &rows[reference.unwrap_or(index)]);
        if self.references[row.clock].is_some() {
            combination[row.clock] = one;
        }
        self.add_shares(rows, &self.combination(&vector), &mut combination);
        for (entry, scale) in combination.iter_mut().zip(&self.inverse_roots) {
            if entry.magnitude() > 0.0 {
                *entry = entry.mul(scale).mul(&row.root_weight);
            }
        }
        combination
    }

    /// The gain of a row on every position component, which for a removed row is
    /// what it would have with the solution of the subset.
    pub(super) fn gain(&self, context: T::Context, rows: &[GradedRow<T>], index: usize) -> [T; 3] {
        let root = &rows[index].root_weight;
        if let Some(basis) = self.basis_index(rows, index) {
            return std::array::from_fn(|axis| self.solutions[axis][basis].mul(root));
        }
        let new;
        let row = match &self.combinations[index] {
            Some(known) => known,
            None => {
                new = self.coefficients(context, rows, index);
                &new
            }
        };
        std::array::from_fn(|axis| dot(context, row, &self.solutions[axis]).mul(root))
    }

    /// `R_ji` for one row `j` and all `i`, with a solution that keeps all rows.
    pub(super) fn residuals(&self, context: T::Context, rows: &[GradedRow<T>], j: usize) -> Vec<T> {
        let row = self.coefficients(context, rows, j);
        let solved = self.solve_upper(self.solve_lower(row));
        let one = T::from_f64(context, 1.0);
        (0..rows.len())
            .map(|i| {
                let ratio = rows[i].root_weight.div(&rows[j].root_weight);
                let product = match (&self.combinations[i], self.basis_index(rows, i)) {
                    (Some(row), _) => dot(context, &solved, row),
                    (None, Some(basis)) => solved[basis].clone(),
                    (None, None) => dot(context, &solved, &self.coefficients(context, rows, i)),
                };
                let share = product.mul(&ratio).neg();
                if i == j {
                    share.add(&one)
                } else {
                    share
                }
            })
            .collect()
    }

    fn solve_lower(&self, mut vector: Vector<T>) -> Vector<T> {
        let size = self.size();
        for i in 0..size {
            for j in 0..i {
                let term = self.factor[i * size + j].mul(&vector[j]);
                vector[i] = vector[i].sub(&term);
            }
            vector[i] = vector[i].mul(&self.factor[i * size + i]);
        }
        vector
    }

    fn solve_upper(&self, mut vector: Vector<T>) -> Vector<T> {
        let size = self.size();
        for i in (0..size).rev() {
            for j in i + 1..size {
                let term = self.factor[j * size + i].mul(&vector[j]);
                vector[i] = vector[i].sub(&term);
            }
            vector[i] = vector[i].mul(&self.factor[i * size + i]);
        }
        vector
    }
}

/// The three rows whose differences span the position, in doubles.
fn choose_pivots<T>(
    rows: &[GradedRow<T>],
    weights: &[f64],
    kept: &[bool],
    references: &[Option<usize>],
) -> Option<[usize; 3]> {
    let mut rest: SmallVec<[(usize, [f64; 3]); 32]> = SmallVec::new();
    for (index, row) in rows.iter().enumerate().filter(|&(index, _)| kept[index]) {
        let reference = &rows[references[row.clock]?].line_of_sight;
        let sight = &row.line_of_sight;
        let vector = [0, 1, 2].map(|axis| sight[axis] - reference[axis]);
        rest.push((index, vector));
    }
    let square = |vector: &[f64; 3]| vector.iter().map(|value| value * value).sum::<f64>();
    let mut pivots = [0; 3];
    for pivot in &mut pivots {
        let size = |(index, vector): &(usize, [f64; 3])| weights[*index] * square(vector);
        let &(index, vector) = rest.iter().max_by(|a, b| size(a).total_cmp(&size(b)))?;
        let length = square(&vector);
        if length.is_nan() || length <= 0.0 {
            return None;
        }
        *pivot = index;
        rest.retain(|(other, _)| *other != index);
        for (_, other) in &mut rest {
            // Twice, for the rounding of the first time.
            for _ in 0..2 {
                let share = (0..3).map(|axis| other[axis] * vector[axis]).sum::<f64>() / length;
                for axis in 0..3 {
                    other[axis] -= share * vector[axis];
                }
            }
        }
    }
    Some(pivots)
}

fn difference<T: Real>(context: T::Context, a: &GradedRow<T>, b: &GradedRow<T>) -> [T; 3] {
    std::array::from_fn(|axis| {
        let value = |row: &GradedRow<T>| T::from_f64(context, row.line_of_sight[axis]);
        value(a).sub(&value(b))
    })
}

/// The adjugate of a matrix and its determinant.
fn adjugate<T: Real>(matrix: &[[T; 3]; 3]) -> ([[T; 3]; 3], T) {
    let cofactor = |row: usize, column: usize| {
        let (r, s) = ((row + 1) % 3, (row + 2) % 3);
        let (c, d) = ((column + 1) % 3, (column + 2) % 3);
        matrix[r][c]
            .mul(&matrix[s][d])
            .sub(&matrix[r][d].mul(&matrix[s][c]))
    };
    let cofactors: [[T; 3]; 3] =
        std::array::from_fn(|row| std::array::from_fn(|column| cofactor(row, column)));
    let determinant = matrix[0][0]
        .mul(&cofactors[0][0])
        .add(&matrix[0][1].mul(&cofactors[0][1]))
        .add(&matrix[0][2].mul(&cofactors[0][2]));
    let adjugate =
        std::array::from_fn(|row| std::array::from_fn(|column| cofactors[column][row].clone()));
    (adjugate, determinant)
}

/// The lower Cholesky factor of a positive definite matrix, with the inverse of
/// its diagonal.
fn factorized<T: Real>(context: T::Context, mut matrix: Vec<T>, size: usize) -> Vec<T> {
    let one = T::from_f64(context, 1.0);
    for i in 0..size {
        for j in 0..=i {
            let mut entry = matrix[i * size + j].clone();
            for k in 0..j {
                entry = entry.sub(&matrix[i * size + k].mul(&matrix[j * size + k]));
            }
            matrix[i * size + j] = if i == j {
                one.div(&entry.sqrt())
            } else {
                entry.mul(&matrix[j * size + j])
            };
        }
    }
    matrix
}

/// Dot product of two slices of any length in the arithmetic of `T`; `vec3` has
/// only binary64 forms of 3-vectors.
fn dot<T: Real>(context: T::Context, a: &[T], b: &[T]) -> T {
    a.iter()
        .zip(b)
        .fold(T::from_f64(context, 0.0), |sum, (a, b)| sum.add(&a.mul(b)))
}
