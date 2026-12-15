/// Every pass that climbs above 10 degrees. AOS and LOS are the times the
/// satellite crosses 10 degrees, not the horizon.
fn passes_above_10_deg(
    satellite: &Satellite,
    station: GroundStation,
    start: UtcInstant,
    end: UtcInstant,
) -> Result<Vec<SatellitePass>, PassError> {
    // `PassFinderOptions` is `#[non_exhaustive]`: start from the defaults and
    // set the fields you need.
    let mut options = PassFinderOptions::default();
    options.elevation_mask_deg = 10.0;
    find_passes_for_satellite(satellite, station, start, end, options)
}
