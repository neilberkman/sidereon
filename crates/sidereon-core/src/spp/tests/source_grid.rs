//! The SBAS ionosphere grid of a source reaches a solve through every wrapping source.

use crate::ionex::NequickGArithmetic;
use crate::positioning::{RinexSppAssemblySource, RinexSppSource};
use crate::sbas::{SbasIgp, SbasIonoGrid};
use crate::scenario::{
    DeclaredScenarioSource, ScenarioExternalProduct, ScenarioExternalProductKind, SourceTranscript,
};
use crate::spp::{
    BroadcastIonosphere, EphemerisSource, KlobucharCoeffs, NequickGArithmeticSource,
    TransmitStateMemo, Ut1Tracked,
};
use crate::GnssSatelliteId;

/// A source that holds a grid for the first 100 seconds.
struct WithGrid;

fn grid() -> SbasIonoGrid {
    let point = SbasIgp {
        lat_deg: 50.0,
        lon_deg: 10.0,
        vertical_delay_m: 5.0,
        give_variance_m2: Some(0.3),
        t0_j2000_s: 0.0,
    };
    SbasIonoGrid::new(vec![point], 1)
}

impl EphemerisSource for WithGrid {
    fn position_clock_at_j2000_s(&self, _: GnssSatelliteId, _: f64) -> Option<([f64; 3], f64)> {
        None
    }

    fn sbas_iono_grid_at_gpst_j2000_s(&self, t_gpst_j2000_s: f64) -> Option<SbasIonoGrid> {
        (t_gpst_j2000_s <= 100.0).then(grid)
    }
}

#[test]
fn wrapping_sources_pass_the_grid_on() {
    let identity = ScenarioExternalProduct {
        kind: ScenarioExternalProductKind::Broadcast,
        product_id: "broadcast".to_owned(),
        content_digest: "sidereon-fnv64:0".to_owned(),
    };
    let declared = DeclaredScenarioSource::new(&WithGrid, identity);
    let assembled = RinexSppSource::new(&WithGrid);
    let arithmetic = NequickGArithmeticSource::new(&assembled, NequickGArithmetic::Fast);
    let sources: [(&str, &dyn EphemerisSource); 6] = [
        ("RinexSppSource", &assembled),
        ("NequickGArithmeticSource", &arithmetic),
        ("Ut1Tracked", &Ut1Tracked::new(&WithGrid)),
        ("TransmitStateMemo", &TransmitStateMemo::new(&WithGrid, 1)),
        ("DeclaredScenarioSource", &declared),
        ("SourceTranscript", &SourceTranscript::new(&WithGrid)),
    ];
    for (name, source) in sources {
        assert_eq!(
            source.sbas_iono_grid_at_gpst_j2000_s(100.0),
            Some(grid()),
            "{name}"
        );
        assert_eq!(source.sbas_iono_grid_at_gpst_j2000_s(101.0), None, "{name}");
    }
    let assembly: [&dyn RinexSppAssemblySource; 3] =
        [&assembled, &arithmetic, &Ut1Tracked::new(&assembled)];
    for source in assembly {
        assert_eq!(source.rinex_spp_sbas_iono_grid_at(100.0), Some(grid()));
        assert_eq!(source.rinex_spp_sbas_iono_grid_at(101.0), None);
    }

    // Stated coefficients go before the grid of the wrapped source; eight zeros are none.
    for (gps, expected) in [
        (KlobucharCoeffs::UNSTATED, Some(grid())),
        (KlobucharCoeffs::GPS_2004_01_01, None),
    ] {
        let sets = BroadcastIonosphere {
            gps: Some(gps),
            ..BroadcastIonosphere::default()
        };
        let stated = NequickGArithmeticSource::new(&assembled, NequickGArithmetic::Fast)
            .with_broadcast_ionosphere(sets);
        assert_eq!(stated.sbas_iono_grid_at_gpst_j2000_s(0.0), expected);
        assert_eq!(stated.rinex_spp_sbas_iono_grid_at(0.0), expected);
    }
}
