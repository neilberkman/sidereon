//! SBAS broadcast PRNs and slot ids.
use crate::id::{GnssSatelliteId, GnssSystem};

/// The SBAS broadcast PRN window, and the stored slot window it maps onto.
///
/// These two are the same 39 satellites written two ways: the broadcast PRN as
/// it appears in the SBAS signal and in the WAAS/EGNOS message definitions, and
/// the `S20`..`S58` slot form the IGS product formats use. The pairing, not the
/// shared `S01`..`S99` token range, is what bounds these converters.
const SBAS_BROADCAST_PRN_RANGE: core::ops::RangeInclusive<u16> = 120..=158;

/// The stored slot form of [`SBAS_BROADCAST_PRN_RANGE`].
const SBAS_SLOT_RANGE: core::ops::RangeInclusive<u16> = 20..=58;

/// The fixed offset between the two windows.
const SBAS_PRN_MINUS_SLOT: u16 = 100;

/// Convert an SBAS broadcast PRN to the library's slot-form satellite id.
///
/// Broadcast PRNs 120 through 158 map to SBAS slots 20 through 58; values
/// outside that interval return `None`.
pub fn sbas_prn_to_sat(broadcast_prn: u16) -> Option<GnssSatelliteId> {
    if !SBAS_BROADCAST_PRN_RANGE.contains(&broadcast_prn) {
        return None;
    }
    let slot = broadcast_prn.checked_sub(SBAS_PRN_MINUS_SLOT)?;
    GnssSatelliteId::new(GnssSystem::Sbas, u8::try_from(slot).ok()?).ok()
}

/// Convert an SBAS slot-form satellite id to its broadcast PRN.
///
/// Only the SBAS slots that a broadcast PRN exists for convert: slot 20 through
/// 58, giving PRN 120 through 158. Every other input returns `None` - an id from
/// another constellation, an SBAS slot outside the window (`S01`, `S19`, `S59`,
/// `S99` are all spellable satellite tokens but name no broadcast PRN), and a
/// `prn` that bypassed [`GnssSatelliteId::new`] through the public fields (`0`,
/// `100`, `255`). The shared satellite-token range is `1..=99` for every
/// constellation, so this check is the only thing standing between a widened id
/// and an invented PRN such as 101 or 355.
pub fn sat_to_sbas_prn(sat: GnssSatelliteId) -> Option<u16> {
    if sat.system != GnssSystem::Sbas {
        return None;
    }
    let slot = u16::from(sat.prn);
    if !SBAS_SLOT_RANGE.contains(&slot) {
        return None;
    }
    slot.checked_add(SBAS_PRN_MINUS_SLOT)
}
