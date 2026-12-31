//! The place of each grid point in the lists of an ionospheric grid.

use super::grid_points::GridPoint;

/// Where a grid lists a point.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Place {
    /// Position among the usable points.
    Usable(usize),
    /// Position among the unavailable points.
    Unavailable(usize),
}

/// The places of the listed points, sorted by point. It follows from the lists: two
/// indexes compare equal, so that grids compare by their lists alone.
#[derive(Clone, Default)]
pub(super) struct PointIndex {
    places: Vec<(GridPoint, Place)>,
}

impl PartialEq for PointIndex {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl PointIndex {
    /// The index of a list of usable points, `None` for one that is not on the grid. Of
    /// several entries for one point the first is found.
    pub(super) fn of_usable(points: impl Iterator<Item = Option<GridPoint>>) -> Self {
        let mut places: Vec<(GridPoint, Place)> = points
            .enumerate()
            .filter_map(|(at, point)| Some((point?, Place::Usable(at))))
            .collect();
        places.sort_unstable();
        places.dedup_by_key(|(point, _)| *point);
        Self { places }
    }

    /// The place of `point`.
    pub(super) fn get(&self, point: GridPoint) -> Option<Place> {
        self.slot(point).ok().map(|slot| self.places[slot].1)
    }

    /// Enter `point`, appended to one of the lists at `place`.
    pub(super) fn insert(&mut self, point: GridPoint, place: Place) {
        match self.slot(point) {
            Ok(slot) => self.places[slot].1 = place,
            Err(slot) => self.places.insert(slot, (point, place)),
        }
    }

    /// Take out `point`, removed from its list, whose later points move up by one.
    pub(super) fn remove(&mut self, point: GridPoint) {
        let Ok(slot) = self.slot(point) else {
            return;
        };
        let (_, removed) = self.places.remove(slot);
        for (_, place) in &mut self.places {
            match (place, removed) {
                (Place::Usable(at), Place::Usable(gone))
                | (Place::Unavailable(at), Place::Unavailable(gone))
                    if *at > gone =>
                {
                    *at -= 1;
                }
                _ => {}
            }
        }
    }

    fn slot(&self, point: GridPoint) -> Result<usize, usize> {
        self.places.binary_search_by_key(&point, |&(at, _)| at)
    }
}
