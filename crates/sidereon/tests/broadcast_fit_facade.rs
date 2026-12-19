use sidereon::astro::time::model::GnssWeekTow;
use sidereon::broadcast_fit::{
    broadcast_record_fit_accuracy, fit_broadcast_ephemeris, quantize_broadcast_record,
    BroadcastFit, BroadcastFitAccuracy, BroadcastFitError, BroadcastFitMessage,
    BroadcastFitOptions, BroadcastQuantizeError, GPS_CNAV_A_REF_M,
    GPS_CNAV_OMEGA_DOT_REF_SEMICIRCLES_S,
};
use sidereon::ephemeris::{BroadcastRecord, EphemerisSource, NavMessage};
use sidereon::GnssSatelliteId;

#[test]
fn facade_reexports_the_broadcast_fit_module() {
    let lnav = BroadcastFitOptions::default();
    assert_eq!(lnav.message, BroadcastFitMessage::GpsLnav);
    assert_eq!(lnav.fit_interval_s, 14_400.0);
    assert_eq!(lnav.sample_step_s, 300.0);

    let cnav = BroadcastFitOptions::for_message(BroadcastFitMessage::GpsCnav);
    assert_eq!(cnav.fit_interval_s, 10_800.0);
    assert_eq!(
        BroadcastFitMessage::GpsCnav.nav_message(),
        NavMessage::GpsCnav
    );
    assert_eq!(BroadcastFitMessage::GpsLnav.reference_time_step_s(), 16.0);
    assert_eq!(BroadcastFitMessage::GpsCnav.reference_time_step_s(), 300.0);
    assert_eq!(GPS_CNAV_A_REF_M, 26_559_710.0);
    assert_eq!(GPS_CNAV_OMEGA_DOT_REF_SEMICIRCLES_S, -2.6e-9);

    let _fit: fn(
        &dyn EphemerisSource,
        GnssSatelliteId,
        GnssWeekTow,
        &BroadcastFitOptions,
    ) -> Result<BroadcastFit, BroadcastFitError> = fit_broadcast_ephemeris;
    let _accuracy: fn(
        &dyn EphemerisSource,
        &BroadcastRecord,
        &BroadcastFitOptions,
    ) -> Result<BroadcastFitAccuracy, BroadcastFitError> = broadcast_record_fit_accuracy;
    let _quantize: fn(&BroadcastRecord) -> Result<BroadcastRecord, BroadcastQuantizeError> =
        quantize_broadcast_record;
}
