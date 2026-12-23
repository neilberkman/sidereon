//! Solid Earth tide displacement for relative positioning (IERS Conventions
//! solid Earth tide model, via RTKLIB demo5 `75a2e562` `tides.c`).
//!
//! This module is a derived work of the IERS Conventions (2010) solid Earth
//! tide reference routine `DEHANTTIDEINEL.F` (and its companion routines
//! `ST1IDIU`, `ST1ISEM`, `ST1L1`, `STEP2DIU`, `STEP2LON`), translated to Rust via RTKLIB
//! demo5 `75a2e562` `tides.c` (`tidedisp` with solid Earth tides only and no
//! Earth orientation parameters, as `zdres` applies it to a receiver position).
//!
//! How this derived work is based upon and differs from the original Software:
//!
//! * It translates RTKLIB's C port of `DEHANTTIDEINEL.F` (`ST1IDIU`, `ST1ISEM`,
//!   `ST1L1`, `STEP2DIU`, `STEP2LON`) into Rust, fed the Sun and Moon of
//!   `sunmoonpos` (`sunpos_eci` and `moonpos_eci` rotated by `eci2ecef` with IAU
//!   1976 precession, IAU 1980 nutation and RTKLIB's GMST), preserving RTKLIB's
//!   floating-point operation order and 1970-based `gtime_t` arithmetic.
//! * It omits Step 3 permanent-tide removal, retains the routine's `DATDI`
//!   table (as RTKLIB `tides.c` does), uses portable `libm` trigonometric
//!   functions, and wraps the displacement in [`solid_tide_displacement`].
//! * All routine names have been changed from the IERS originals per clause
//!   3(c) of the IERS Conventions Software License.
//!
//! This Sidereon derived work is neither distributed by nor endorsed by the
//! IERS Conventions Center.
//!
//! IERS Conventions Software License: permission is granted to use this
//! software for any purpose, including commercial applications, free of charge,
//! and to distribute derived works subject to its conditions. The intact
//! notice ships as `IERS-CONVENTIONS-SOFTWARE-LICENSE.txt`. Results obtained
//! with this software acknowledge use of the IERS Conventions software.

// The loops keep the index arithmetic of RTKLIB's fixed-size C arrays.
#![allow(clippy::needless_range_loop)]

use crate::astro::constants::time::{
    DAYS_PER_JULIAN_CENTURY, SECONDS_PER_DAY, SECONDS_PER_DAY_I64, TT_MINUS_TAI_S,
};
use crate::astro::time::convert::J2000_UNIX_SECONDS as UNIX_TO_J2000_S;
use crate::astro::time::RtklibEpoch;

const PI: f64 = core::f64::consts::PI;
const D2R: f64 = PI / 180.0;
const AS2R: f64 = D2R / 3600.0;
const AU: f64 = 149597870691.0;
const RE_WGS84: f64 = 6378137.0;

/// RTKLIB `gtime_t`.
#[derive(Debug, Clone, Copy)]
struct GTime {
    time: i64,
    sec: f64,
}

fn epoch2time(ep: [f64; 6]) -> GTime {
    const DOY: [i64; 12] = [1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335];
    let (year, mon, day) = (ep[0] as i64, ep[1] as i64, ep[2] as i64);
    if !(1970..=2099).contains(&year) || !(1..=12).contains(&mon) {
        return GTime { time: 0, sec: 0.0 };
    }
    let days = (year - 1970) * 365 + (year - 1969) / 4 + DOY[(mon - 1) as usize] + day - 2
        + i64::from(year % 4 == 0 && mon >= 3);
    let sec = ep[5].floor() as i64;
    GTime {
        time: days * SECONDS_PER_DAY_I64 + (ep[3] as i64) * 3600 + (ep[4] as i64) * 60 + sec,
        sec: ep[5] - sec as f64,
    }
}

fn time2epoch(t: GTime) -> [f64; 6] {
    const MDAY: [i64; 48] = [
        31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30,
        31, 31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31,
        30, 31,
    ];
    let days = t.time / SECONDS_PER_DAY_I64;
    let sec = t.time - days * SECONDS_PER_DAY_I64;
    let mut day = days % 1461;
    let mut mon = 0;
    while mon < 48 {
        if day >= MDAY[mon] {
            day -= MDAY[mon];
        } else {
            break;
        }
        mon += 1;
    }
    [
        (1970 + days / 1461 * 4 + mon as i64 / 12) as f64,
        (mon % 12 + 1) as f64,
        (day + 1) as f64,
        (sec / 3600) as f64,
        (sec % 3600 / 60) as f64,
        (sec % 60) as f64 + t.sec,
    ]
}

fn timeadd(mut t: GTime, sec: f64) -> GTime {
    t.sec += sec;
    let tt = t.sec.floor();
    t.time += tt as i64;
    t.sec -= tt;
    t
}

fn timediff(t1: GTime, t2: GTime) -> f64 {
    (t1.time - t2.time) as f64 + t1.sec - t2.sec
}

/// RTKLIB's leap seconds: `{y, m, d, h, m, s, utc - gpst}`.
const LEAPS: [[f64; 7]; 18] = [
    [2017.0, 1.0, 1.0, 0.0, 0.0, 0.0, -18.0],
    [2015.0, 7.0, 1.0, 0.0, 0.0, 0.0, -17.0],
    [2012.0, 7.0, 1.0, 0.0, 0.0, 0.0, -16.0],
    [2009.0, 1.0, 1.0, 0.0, 0.0, 0.0, -15.0],
    [2006.0, 1.0, 1.0, 0.0, 0.0, 0.0, -14.0],
    [1999.0, 1.0, 1.0, 0.0, 0.0, 0.0, -13.0],
    [1997.0, 7.0, 1.0, 0.0, 0.0, 0.0, -12.0],
    [1996.0, 1.0, 1.0, 0.0, 0.0, 0.0, -11.0],
    [1994.0, 7.0, 1.0, 0.0, 0.0, 0.0, -10.0],
    [1993.0, 7.0, 1.0, 0.0, 0.0, 0.0, -9.0],
    [1992.0, 7.0, 1.0, 0.0, 0.0, 0.0, -8.0],
    [1991.0, 1.0, 1.0, 0.0, 0.0, 0.0, -7.0],
    [1990.0, 1.0, 1.0, 0.0, 0.0, 0.0, -6.0],
    [1988.0, 1.0, 1.0, 0.0, 0.0, 0.0, -5.0],
    [1985.0, 7.0, 1.0, 0.0, 0.0, 0.0, -4.0],
    [1983.0, 7.0, 1.0, 0.0, 0.0, 0.0, -3.0],
    [1982.0, 7.0, 1.0, 0.0, 0.0, 0.0, -2.0],
    [1981.0, 7.0, 1.0, 0.0, 0.0, 0.0, -1.0],
];

fn leap_epoch(leap: &[f64; 7]) -> [f64; 6] {
    [leap[0], leap[1], leap[2], leap[3], leap[4], leap[5]]
}

fn gpst2utc(t: GTime) -> GTime {
    for leap in &LEAPS {
        let tu = timeadd(t, leap[6]);
        if timediff(tu, epoch2time(leap_epoch(leap))) >= 0.0 {
            return tu;
        }
    }
    t
}

fn utc2gpst(t: GTime) -> GTime {
    for leap in &LEAPS {
        if timediff(t, epoch2time(leap_epoch(leap))) >= 0.0 {
            return timeadd(t, -leap[6]);
        }
    }
    t
}

const EP2000: [f64; 6] = [2000.0, 1.0, 1.0, 12.0, 0.0, 0.0];

fn time2sec(time: GTime) -> (f64, GTime) {
    let mut ep = time2epoch(time);
    let sec = ep[3] * 3600.0 + ep[4] * 60.0 + ep[5];
    ep[3] = 0.0;
    ep[4] = 0.0;
    ep[5] = 0.0;
    (sec, epoch2time(ep))
}

fn utc2gmst(t: GTime, ut1_utc: f64) -> f64 {
    let tut = timeadd(t, ut1_utc);
    let (ut, tut0) = time2sec(tut);
    let t1 = timediff(tut0, epoch2time(EP2000)) / SECONDS_PER_DAY / DAYS_PER_JULIAN_CENTURY;
    let t2 = t1 * t1;
    let t3 = t2 * t1;
    let gmst0 = 24110.54841 + 8640184.812866 * t1 + 0.093104 * t2 - 6.2e-6 * t3;
    let gmst = gmst0 + 1.002737909350795 * ut;
    (gmst % SECONDS_PER_DAY) * PI / (SECONDS_PER_DAY / 2.0)
}

fn ast_args(t: f64) -> [f64; 5] {
    const FC: [[f64; 5]; 5] = [
        [
            134.96340251,
            1717915923.2178,
            31.8792,
            0.051635,
            -0.00024470,
        ],
        [357.52910918, 129596581.0481, -0.5532, 0.000136, -0.00001149],
        [
            93.27209062,
            1739527262.8478,
            -12.7512,
            -0.001037,
            0.00000417,
        ],
        [
            297.85019547,
            1602961601.2090,
            -6.3706,
            0.006593,
            -0.00003169,
        ],
        [125.04455501, -6962890.2665, 7.4722, 0.007702, -0.00005939],
    ];
    let mut tt = [t, 0.0, 0.0, 0.0];
    for i in 1..4 {
        tt[i] = tt[i - 1] * t;
    }
    let mut f = [0.0; 5];
    for (fi, fc) in f.iter_mut().zip(FC) {
        *fi = fc[0] * 3600.0;
        for j in 0..4 {
            *fi += fc[j + 1] * tt[j];
        }
        *fi = (*fi * AS2R) % (2.0 * PI);
    }
    f
}

#[rustfmt::skip]
const NUT: [[f64; 10]; 106] = [
    [0.0, 0.0, 0.0, 0.0, 1.0, -6798.4, -171996.0, -174.2, 92025.0, 8.9],
    [0.0, 0.0, 2.0, -2.0, 2.0, 182.6, -13187.0, -1.6, 5736.0, -3.1],
    [0.0, 0.0, 2.0, 0.0, 2.0, 13.7, -2274.0, -0.2, 977.0, -0.5],
    [0.0, 0.0, 0.0, 0.0, 2.0, -3399.2, 2062.0, 0.2, -895.0, 0.5],
    [0.0, -1.0, 0.0, 0.0, 0.0, -365.3, -1426.0, 3.4, 54.0, -0.1],
    [1.0, 0.0, 0.0, 0.0, 0.0, 27.6, 712.0, 0.1, -7.0, 0.0],
    [0.0, 1.0, 2.0, -2.0, 2.0, 121.7, -517.0, 1.2, 224.0, -0.6],
    [0.0, 0.0, 2.0, 0.0, 1.0, 13.6, -386.0, -0.4, 200.0, 0.0],
    [1.0, 0.0, 2.0, 0.0, 2.0, 9.1, -301.0, 0.0, 129.0, -0.1],
    [0.0, -1.0, 2.0, -2.0, 2.0, 365.2, 217.0, -0.5, -95.0, 0.3],
    [-1.0, 0.0, 0.0, 2.0, 0.0, 31.8, 158.0, 0.0, -1.0, 0.0],
    [0.0, 0.0, 2.0, -2.0, 1.0, 177.8, 129.0, 0.1, -70.0, 0.0],
    [-1.0, 0.0, 2.0, 0.0, 2.0, 27.1, 123.0, 0.0, -53.0, 0.0],
    [1.0, 0.0, 0.0, 0.0, 1.0, 27.7, 63.0, 0.1, -33.0, 0.0],
    [0.0, 0.0, 0.0, 2.0, 0.0, 14.8, 63.0, 0.0, -2.0, 0.0],
    [-1.0, 0.0, 2.0, 2.0, 2.0, 9.6, -59.0, 0.0, 26.0, 0.0],
    [-1.0, 0.0, 0.0, 0.0, 1.0, -27.4, -58.0, -0.1, 32.0, 0.0],
    [1.0, 0.0, 2.0, 0.0, 1.0, 9.1, -51.0, 0.0, 27.0, 0.0],
    [-2.0, 0.0, 0.0, 2.0, 0.0, -205.9, -48.0, 0.0, 1.0, 0.0],
    [-2.0, 0.0, 2.0, 0.0, 1.0, 1305.5, 46.0, 0.0, -24.0, 0.0],
    [0.0, 0.0, 2.0, 2.0, 2.0, 7.1, -38.0, 0.0, 16.0, 0.0],
    [2.0, 0.0, 2.0, 0.0, 2.0, 6.9, -31.0, 0.0, 13.0, 0.0],
    [2.0, 0.0, 0.0, 0.0, 0.0, 13.8, 29.0, 0.0, -1.0, 0.0],
    [1.0, 0.0, 2.0, -2.0, 2.0, 23.9, 29.0, 0.0, -12.0, 0.0],
    [0.0, 0.0, 2.0, 0.0, 0.0, 13.6, 26.0, 0.0, -1.0, 0.0],
    [0.0, 0.0, 2.0, -2.0, 0.0, 173.3, -22.0, 0.0, 0.0, 0.0],
    [-1.0, 0.0, 2.0, 0.0, 1.0, 27.0, 21.0, 0.0, -10.0, 0.0],
    [0.0, 2.0, 0.0, 0.0, 0.0, 182.6, 17.0, -0.1, 0.0, 0.0],
    [0.0, 2.0, 2.0, -2.0, 2.0, 91.3, -16.0, 0.1, 7.0, 0.0],
    [-1.0, 0.0, 0.0, 2.0, 1.0, 32.0, 16.0, 0.0, -8.0, 0.0],
    [0.0, 1.0, 0.0, 0.0, 1.0, 386.0, -15.0, 0.0, 9.0, 0.0],
    [1.0, 0.0, 0.0, -2.0, 1.0, -31.7, -13.0, 0.0, 7.0, 0.0],
    [0.0, -1.0, 0.0, 0.0, 1.0, -346.6, -12.0, 0.0, 6.0, 0.0],
    [2.0, 0.0, -2.0, 0.0, 0.0, -1095.2, 11.0, 0.0, 0.0, 0.0],
    [-1.0, 0.0, 2.0, 2.0, 1.0, 9.5, -10.0, 0.0, 5.0, 0.0],
    [1.0, 0.0, 2.0, 2.0, 2.0, 5.6, -8.0, 0.0, 3.0, 0.0],
    [0.0, -1.0, 2.0, 0.0, 2.0, 14.2, -7.0, 0.0, 3.0, 0.0],
    [0.0, 0.0, 2.0, 2.0, 1.0, 7.1, -7.0, 0.0, 3.0, 0.0],
    [1.0, 1.0, 0.0, -2.0, 0.0, -34.8, -7.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 2.0, 0.0, 2.0, 13.2, 7.0, 0.0, -3.0, 0.0],
    [-2.0, 0.0, 0.0, 2.0, 1.0, -199.8, -6.0, 0.0, 3.0, 0.0],
    [0.0, 0.0, 0.0, 2.0, 1.0, 14.8, -6.0, 0.0, 3.0, 0.0],
    [2.0, 0.0, 2.0, -2.0, 2.0, 12.8, 6.0, 0.0, -3.0, 0.0],
    [1.0, 0.0, 0.0, 2.0, 0.0, 9.6, 6.0, 0.0, 0.0, 0.0],
    [1.0, 0.0, 2.0, -2.0, 1.0, 23.9, 6.0, 0.0, -3.0, 0.0],
    [0.0, 0.0, 0.0, -2.0, 1.0, -14.7, -5.0, 0.0, 3.0, 0.0],
    [0.0, -1.0, 2.0, -2.0, 1.0, 346.6, -5.0, 0.0, 3.0, 0.0],
    [2.0, 0.0, 2.0, 0.0, 1.0, 6.9, -5.0, 0.0, 3.0, 0.0],
    [1.0, -1.0, 0.0, 0.0, 0.0, 29.8, 5.0, 0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0, -1.0, 0.0, 411.8, -4.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0, 0.0, 29.5, -4.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, -2.0, 0.0, -15.4, -4.0, 0.0, 0.0, 0.0],
    [1.0, 0.0, -2.0, 0.0, 0.0, -26.9, 4.0, 0.0, 0.0, 0.0],
    [2.0, 0.0, 0.0, -2.0, 1.0, 212.3, 4.0, 0.0, -2.0, 0.0],
    [0.0, 1.0, 2.0, -2.0, 1.0, 119.6, 4.0, 0.0, -2.0, 0.0],
    [1.0, 1.0, 0.0, 0.0, 0.0, 25.6, -3.0, 0.0, 0.0, 0.0],
    [1.0, -1.0, 0.0, -1.0, 0.0, -3232.9, -3.0, 0.0, 0.0, 0.0],
    [-1.0, -1.0, 2.0, 2.0, 2.0, 9.8, -3.0, 0.0, 1.0, 0.0],
    [0.0, -1.0, 2.0, 2.0, 2.0, 7.2, -3.0, 0.0, 1.0, 0.0],
    [1.0, -1.0, 2.0, 0.0, 2.0, 9.4, -3.0, 0.0, 1.0, 0.0],
    [3.0, 0.0, 2.0, 0.0, 2.0, 5.5, -3.0, 0.0, 1.0, 0.0],
    [-2.0, 0.0, 2.0, 0.0, 2.0, 1615.7, -3.0, 0.0, 1.0, 0.0],
    [1.0, 0.0, 2.0, 0.0, 0.0, 9.1, 3.0, 0.0, 0.0, 0.0],
    [-1.0, 0.0, 2.0, 4.0, 2.0, 5.8, -2.0, 0.0, 1.0, 0.0],
    [1.0, 0.0, 0.0, 0.0, 2.0, 27.8, -2.0, 0.0, 1.0, 0.0],
    [-1.0, 0.0, 2.0, -2.0, 1.0, -32.6, -2.0, 0.0, 1.0, 0.0],
    [0.0, -2.0, 2.0, -2.0, 1.0, 6786.3, -2.0, 0.0, 1.0, 0.0],
    [-2.0, 0.0, 0.0, 0.0, 1.0, -13.7, -2.0, 0.0, 1.0, 0.0],
    [2.0, 0.0, 0.0, 0.0, 1.0, 13.8, 2.0, 0.0, -1.0, 0.0],
    [3.0, 0.0, 0.0, 0.0, 0.0, 9.2, 2.0, 0.0, 0.0, 0.0],
    [1.0, 1.0, 2.0, 0.0, 2.0, 8.9, 2.0, 0.0, -1.0, 0.0],
    [0.0, 0.0, 2.0, 1.0, 2.0, 9.3, 2.0, 0.0, -1.0, 0.0],
    [1.0, 0.0, 0.0, 2.0, 1.0, 9.6, -1.0, 0.0, 0.0, 0.0],
    [1.0, 0.0, 2.0, 2.0, 1.0, 5.6, -1.0, 0.0, 1.0, 0.0],
    [1.0, 1.0, 0.0, -2.0, 1.0, -34.7, -1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 2.0, 0.0, 14.2, -1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 2.0, -2.0, 0.0, 117.5, -1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, -2.0, 2.0, 0.0, -329.8, -1.0, 0.0, 0.0, 0.0],
    [1.0, 0.0, -2.0, 2.0, 0.0, 23.8, -1.0, 0.0, 0.0, 0.0],
    [1.0, 0.0, -2.0, -2.0, 0.0, -9.5, -1.0, 0.0, 0.0, 0.0],
    [1.0, 0.0, 2.0, -2.0, 0.0, 32.8, -1.0, 0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0, -4.0, 0.0, -10.1, -1.0, 0.0, 0.0, 0.0],
    [2.0, 0.0, 0.0, -4.0, 0.0, -15.9, -1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 2.0, 4.0, 2.0, 4.8, -1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 2.0, -1.0, 2.0, 25.4, -1.0, 0.0, 0.0, 0.0],
    [-2.0, 0.0, 2.0, 4.0, 2.0, 7.3, -1.0, 0.0, 1.0, 0.0],
    [2.0, 0.0, 2.0, 2.0, 2.0, 4.7, -1.0, 0.0, 0.0, 0.0],
    [0.0, -1.0, 2.0, 0.0, 1.0, 14.2, -1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, -2.0, 0.0, 1.0, -13.6, -1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 4.0, -2.0, 2.0, 12.7, 1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0, 2.0, 409.2, 1.0, 0.0, 0.0, 0.0],
    [1.0, 1.0, 2.0, -2.0, 2.0, 22.5, 1.0, 0.0, -1.0, 0.0],
    [3.0, 0.0, 2.0, -2.0, 2.0, 8.7, 1.0, 0.0, 0.0, 0.0],
    [-2.0, 0.0, 2.0, 2.0, 2.0, 14.6, 1.0, 0.0, -1.0, 0.0],
    [-1.0, 0.0, 0.0, 0.0, 2.0, -27.3, 1.0, 0.0, -1.0, 0.0],
    [0.0, 0.0, -2.0, 2.0, 1.0, -169.0, 1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 2.0, 0.0, 1.0, 13.1, 1.0, 0.0, 0.0, 0.0],
    [-1.0, 0.0, 4.0, 0.0, 2.0, 9.1, 1.0, 0.0, 0.0, 0.0],
    [2.0, 1.0, 0.0, -2.0, 0.0, 131.7, 1.0, 0.0, 0.0, 0.0],
    [2.0, 0.0, 0.0, 2.0, 0.0, 7.1, 1.0, 0.0, 0.0, 0.0],
    [2.0, 0.0, 2.0, -2.0, 1.0, 12.8, 1.0, 0.0, -1.0, 0.0],
    [2.0, 0.0, -2.0, 0.0, 1.0, -943.2, 1.0, 0.0, 0.0, 0.0],
    [1.0, -1.0, 0.0, -2.0, 0.0, -29.3, 1.0, 0.0, 0.0, 0.0],
    [-1.0, 0.0, 0.0, 1.0, 1.0, -388.3, 1.0, 0.0, 0.0, 0.0],
    [-1.0, -1.0, 0.0, 2.0, 1.0, 35.0, 1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 1.0, 0.0, 27.3, 1.0, 0.0, 0.0, 0.0],
];

fn nut_iau1980(t: f64, f: &[f64; 5]) -> (f64, f64) {
    let mut dpsi = 0.0;
    let mut deps = 0.0;
    for row in &NUT {
        let mut ang = 0.0;
        for j in 0..5 {
            ang += row[j] * f[j];
        }
        dpsi += (row[6] + row[7] * t) * libm::sin(ang);
        deps += (row[8] + row[9] * t) * libm::cos(ang);
    }
    (dpsi * (1e-4 * AS2R), deps * (1e-4 * AS2R))
}

fn rx(t: f64) -> [f64; 9] {
    let (c, s) = (libm::cos(t), libm::sin(t));
    [1.0, 0.0, 0.0, 0.0, c, -s, 0.0, s, c]
}

fn ry(t: f64) -> [f64; 9] {
    let (c, s) = (libm::cos(t), libm::sin(t));
    [c, 0.0, s, 0.0, 1.0, 0.0, -s, 0.0, c]
}

fn rz(t: f64) -> [f64; 9] {
    let (c, s) = (libm::cos(t), libm::sin(t));
    [c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0]
}

/// RTKLIB `matmul("NN", 3, 3, 3, ...)`, column-major.
fn mat3(a: &[f64; 9], b: &[f64; 9]) -> [f64; 9] {
    let mut c = [0.0; 9];
    for j in 0..3 {
        for i in 0..3 {
            let mut d = 0.0;
            for x in 0..3 {
                d += a[i + x * 3] * b[x + j * 3];
            }
            c[i + j * 3] = d;
        }
    }
    c
}

/// RTKLIB `matmul("NN", 3, 1, 3, ...)`.
fn mat3_vec(a: &[f64; 9], b: &[f64; 3]) -> [f64; 3] {
    core::array::from_fn(|i| {
        let mut d = 0.0;
        for x in 0..3 {
            d += a[i + x * 3] * b[x];
        }
        d
    })
}

fn eci2ecef(tutc: GTime, erpv: &[f64; 5]) -> [f64; 9] {
    let tgps = utc2gpst(tutc);
    let t = (timediff(tgps, epoch2time(EP2000)) + 19.0 + TT_MINUS_TAI_S)
        / SECONDS_PER_DAY
        / DAYS_PER_JULIAN_CENTURY;
    let t2 = t * t;
    let t3 = t2 * t;
    let f = ast_args(t);
    let ze = (2306.2181 * t + 0.30188 * t2 + 0.017998 * t3) * AS2R;
    let th = (2004.3109 * t - 0.42665 * t2 - 0.041833 * t3) * AS2R;
    let z = (2306.2181 * t + 1.09468 * t2 + 0.018203 * t3) * AS2R;
    let eps = (84381.448 - 46.8150 * t - 0.00059 * t2 + 0.001813 * t3) * AS2R;
    let p = mat3(&mat3(&rz(-z), &ry(th)), &rz(-ze));
    let (dpsi, deps) = nut_iau1980(t, &f);
    let n = mat3(&mat3(&rx(-eps - deps), &rz(-dpsi)), &rx(eps));
    let gmst = utc2gmst(tutc, erpv[2]);
    let mut gast = gmst + dpsi * libm::cos(eps);
    gast += (0.00264 * libm::sin(f[4]) + 0.000063 * libm::sin(2.0 * f[4])) * AS2R;
    let w = mat3(&ry(-erpv[0]), &rx(-erpv[1]));
    let r = mat3(&w, &rz(gast));
    let np = mat3(&n, &p);
    mat3(&r, &np)
}

fn sunpos_eci(tutc: GTime, erpv: &[f64; 5]) -> [f64; 3] {
    let tut = timeadd(tutc, erpv[2]);
    let t = timediff(tut, epoch2time(EP2000)) / SECONDS_PER_DAY / DAYS_PER_JULIAN_CENTURY;
    let eps = 23.439291 - 0.0130042 * t;
    let sine = libm::sin(eps * D2R);
    let cose = libm::cos(eps * D2R);
    let ms = 357.5277233 + 35999.05034 * t;
    let ls = 280.460
        + 36000.770 * t
        + 1.914666471 * libm::sin(ms * D2R)
        + 0.019994643 * libm::sin(2.0 * ms * D2R);
    let rs = AU
        * (1.000140612
            - 0.016708617 * libm::cos(ms * D2R)
            - 0.000139589 * libm::cos(2.0 * ms * D2R));
    let sinl = libm::sin(ls * D2R);
    let cosl = libm::cos(ls * D2R);
    [rs * cosl, rs * cose * sinl, rs * sine * sinl]
}

fn moonpos_eci(tutc: GTime, erpv: &[f64; 5]) -> [f64; 3] {
    let tut = timeadd(tutc, erpv[2]);
    let t = timediff(tut, epoch2time(EP2000)) / SECONDS_PER_DAY / DAYS_PER_JULIAN_CENTURY;
    let f = ast_args(t);
    let eps = 23.439291 - 0.0130042 * t;
    let sine = libm::sin(eps * D2R);
    let cose = libm::cos(eps * D2R);
    let lm = 218.32 + 481267.883 * t + 6.29 * libm::sin(f[0]) - 1.27 * libm::sin(f[0] - 2.0 * f[3])
        + 0.66 * libm::sin(2.0 * f[3])
        + 0.21 * libm::sin(2.0 * f[0])
        - 0.19 * libm::sin(f[1])
        - 0.11 * libm::sin(2.0 * f[2]);
    let pm = 5.13 * libm::sin(f[2]) + 0.28 * libm::sin(f[0] + f[2])
        - 0.28 * libm::sin(f[2] - f[0])
        - 0.17 * libm::sin(f[2] - 2.0 * f[3]);
    let rm = RE_WGS84
        / libm::sin(
            (0.9508
                + 0.0518 * libm::cos(f[0])
                + 0.0095 * libm::cos(f[0] - 2.0 * f[3])
                + 0.0078 * libm::cos(2.0 * f[3])
                + 0.0028 * libm::cos(2.0 * f[0]))
                * D2R,
        );
    let sinl = libm::sin(lm * D2R);
    let cosl = libm::cos(lm * D2R);
    let sinp = libm::sin(pm * D2R);
    let cosp = libm::cos(pm * D2R);
    [
        rm * cosp * cosl,
        rm * (cose * cosp * sinl - sine * sinp),
        rm * (sine * cosp * sinl + cose * sinp),
    ]
}

fn sunmoonpos(tutc: GTime, erpv: &[f64; 5]) -> ([f64; 3], [f64; 3]) {
    let u = eci2ecef(tutc, erpv);
    let rs = sunpos_eci(tutc, erpv);
    let rm = moonpos_eci(tutc, erpv);
    (mat3_vec(&u, &rs), mat3_vec(&u, &rm))
}

fn sqr(x: f64) -> f64 {
    x * x
}

/// RTKLIB `dot` over three elements, last to first.
fn dot3_reverse(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    let mut c = 0.0;
    for i in (0..3).rev() {
        c += a[i] * b[i];
    }
    c
}

/// RTKLIB `norm` over three elements: the square root of `dot3_reverse`.
///
/// Kept local: `vec3::norm3_ref` sums the squares from the first element.
fn norm3(a: &[f64; 3]) -> f64 {
    dot3_reverse(a, a).sqrt()
}

fn step2_long_period_correction(xsta: &[f64; 3], t: f64) -> [f64; 3] {
    const DATDI: [[f64; 9]; 5] = [
        [0., 0., 0., 1., 0., 0.47, 0.23, 0.16, 0.07],
        [0., 2., 0., 0., 0., -0.2, -0.12, -0.11, -0.05],
        [1., 0., -1., 0., 0., -0.11, -0.08, -0.09, -0.04],
        [2., 0., 0., 0., 0., -0.13, -0.11, -0.15, -0.07],
        [2., 0., 0., 1., 0., -0.05, -0.05, -0.06, -0.03],
    ];
    let mut s = ((t * 1.85139e-6 - 0.0014663889) * t + 481267.88194) * t + 218.31664563;
    let pr = (((t * 7e-9 + 2.1e-8) * t + 3.08889e-4) * t + 1.396971278) * t;
    s += pr;
    let mut h = (((t * -6.54e-9 + 2e-8) * t + 3.0322222e-4) * t + 36000.7697489) * t + 280.46645;
    let mut p =
        (((t * 5.263e-8 - 1.24991e-5) * t - 0.01032172222) * t + 4069.01363525) * t + 83.35324312;
    let mut zns =
        (((t * 1.65e-8 - 2.13944e-6) * t - 0.00207561111) * t + 1934.13626197) * t + 234.95544499;
    let mut ps =
        (((t * -3.34e-9 - 1.778e-8) * t + 4.5688889e-4) * t + 1.71945766667) * t + 282.93734098;
    let rsta = (xsta[0] * xsta[0] + xsta[1] * xsta[1] + xsta[2] * xsta[2]).sqrt();
    let sinphi = xsta[2] / rsta;
    let cosphi = (xsta[0] * xsta[0] + xsta[1] * xsta[1]).sqrt() / rsta;
    let cosla = xsta[0] / cosphi / rsta;
    let sinla = xsta[1] / cosphi / rsta;
    s %= 360.0;
    h %= 360.0;
    p %= 360.0;
    zns %= 360.0;
    ps %= 360.0;
    let mut xcorsta = [0.0; 3];
    for row in &DATDI {
        let thetaf = (row[0] * s + row[1] * h + row[2] * p + row[3] * zns + row[4] * ps) * D2R;
        let dr = row[5] * (sinphi * sinphi * 3.0 - 1.0) / 2.0 * libm::cos(thetaf)
            + row[7] * (sinphi * sinphi * 3.0 - 1.0) / 2.0 * libm::sin(thetaf);
        let dn = row[6] * (cosphi * sinphi * 2.0) * libm::cos(thetaf)
            + row[8] * (cosphi * sinphi * 2.0) * libm::sin(thetaf);
        let de = 0.0;
        xcorsta[0] += dr * cosla * cosphi - de * sinla - dn * sinphi * cosla;
        xcorsta[1] += dr * sinla * cosphi + de * cosla - dn * sinphi * sinla;
        xcorsta[2] += dr * sinphi + dn * cosphi;
    }
    xcorsta.map(|v| v / 1e3)
}

fn step2_diurnal_correction(xsta: &[f64; 3], fhr: f64, t: f64) -> [f64; 3] {
    #[rustfmt::skip]
    const DATDI: [[f64; 9]; 31] = [
        [-3., 0., 2., 0., 0., -0.01, 0., 0., 0.],
        [-3., 2., 0., 0., 0., -0.01, 0., 0., 0.],
        [-2., 0., 1., -1., 0., -0.02, 0., 0., 0.],
        [-2., 0., 1., 0., 0., -0.08, 0., -0.01, 0.01],
        [-2., 2., -1., 0., 0., -0.02, 0., 0., 0.],
        [-1., 0., 0., -1., 0., -0.10, 0., 0., 0.],
        [-1., 0., 0., 0., 0., -0.51, 0., -0.02, 0.03],
        [-1., 2., 0., 0., 0., 0.01, 0., 0., 0.],
        [0., -2., 1., 0., 0., 0.01, 0., 0., 0.],
        [0., 0., -1., 0., 0., 0.02, 0., 0., 0.],
        [0., 0., 1., 0., 0., 0.06, 0., 0., 0.],
        [0., 0., 1., 1., 0., 0.01, 0., 0., 0.],
        [0., 2., -1., 0., 0., 0.01, 0., 0., 0.],
        [1., -3., 0., 0., 1., -0.06, 0., 0., 0.],
        [1., -2., 0., -1., 0., 0.01, 0., 0., 0.],
        [1., -2., 0., 0., 0., -1.23, -0.07, 0.06, 0.01],
        [1., -1., 0., 0., -1., 0.02, 0., 0., 0.],
        [1., -1., 0., 0., 1., 0.04, 0., 0., 0.],
        [1., 0., 0., -1., 0., -0.22, 0.01, 0.01, 0.],
        [1., 0., 0., 0., 0., 12.00, -0.80, -0.67, -0.03],
        [1., 0., 0., 1., 0., 1.73, -0.12, -0.10, 0.],
        [1., 0., 0., 2., 0., -0.04, 0., 0., 0.],
        [1., 1., 0., 0., -1., -0.50, -0.01, 0.03, 0.],
        [1., 1., 0., 0., 1., 0.01, 0., 0., 0.],
        [0., 1., 0., 1., -1., -0.01, 0., 0., 0.],
        [1., 2., -2., 0., 0., -0.01, 0., 0., 0.],
        [1., 2., 0., 0., 0., -0.11, 0.01, 0.01, 0.],
        [2., -2., 1., 0., 0., -0.01, 0., 0., 0.],
        [2., 0., -1., 0., 0., -0.02, 0., 0., 0.],
        [3., 0., 0., 0., 0., 0., 0., 0., 0.],
        [3., 0., 0., 1., 0., 0., 0., 0., 0.],
    ];
    let mut s = ((t * 1.85139e-6 - 0.0014663889) * t + 481267.88194) * t + 218.31664563;
    let mut tau =
        fhr * 15. + 280.4606184 + ((t * -2.58e-8 + 3.8793e-4) * t + 36000.7700536) * t + (-s);
    let pr = (((t * 7e-9 + 2.1e-8) * t + 3.08889e-4) * t + 1.396971278) * t;
    s += pr;
    let mut h = (((t * -6.54e-9 + 2e-8) * t + 3.0322222e-4) * t + 36000.7697489) * t + 280.46645;
    let mut p =
        (((t * 5.263e-8 - 1.24991e-5) * t - 0.01032172222) * t + 4069.01363525) * t + 83.35324312;
    let mut zns =
        (((t * 1.65e-8 - 2.13944e-6) * t - 0.00207561111) * t + 1934.13626197) * t + 234.95544499;
    let mut ps =
        (((t * -3.34e-9 - 1.778e-8) * t + 4.5688889e-4) * t + 1.71945766667) * t + 282.93734098;
    s %= 360.0;
    tau %= 360.0;
    h %= 360.0;
    p %= 360.0;
    zns %= 360.0;
    ps %= 360.0;
    let rsta = (sqr(xsta[0]) + sqr(xsta[1]) + sqr(xsta[2])).sqrt();
    let sinphi = xsta[2] / rsta;
    let cosphi = (sqr(xsta[0]) + sqr(xsta[1])).sqrt() / rsta;
    let cosla = xsta[0] / cosphi / rsta;
    let sinla = xsta[1] / cosphi / rsta;
    let zla = libm::atan2(xsta[1], xsta[0]);
    let mut xcorsta = [0.0; 3];
    for row in &DATDI {
        let thetaf =
            (tau + row[0] * s + row[1] * h + row[2] * p + row[3] * zns + row[4] * ps) * D2R;
        let dr = row[5] * 2.0 * sinphi * cosphi * libm::sin(thetaf + zla)
            + row[6] * 2.0 * sinphi * cosphi * libm::cos(thetaf + zla);
        let dn = row[7] * (sqr(cosphi) - sqr(sinphi)) * libm::sin(thetaf + zla)
            + row[8] * (sqr(cosphi) - sqr(sinphi)) * libm::cos(thetaf + zla);
        let de =
            row[7] * sinphi * libm::cos(thetaf + zla) - row[8] * sinphi * libm::sin(thetaf + zla);
        xcorsta[0] += dr * cosla * cosphi - de * sinla - dn * sinphi * cosla;
        xcorsta[1] += dr * sinla * cosphi + de * cosla - dn * sinphi * sinla;
        xcorsta[2] += dr * sinphi + dn * cosphi;
    }
    xcorsta.map(|v| v / 1e3)
}

struct Station {
    sinphi: f64,
    cosphi: f64,
    sinla: f64,
    cosla: f64,
}

fn station(xsta: &[f64; 3]) -> Station {
    let rsta = norm3(xsta);
    let sinphi = xsta[2] / rsta;
    let cosphi = (sqr(xsta[0]) + sqr(xsta[1])).sqrt() / rsta;
    Station {
        sinphi,
        cosphi,
        sinla: xsta[1] / cosphi / rsta,
        cosla: xsta[0] / cosphi / rsta,
    }
}

fn step1_out_of_phase_diurnal(
    xsta: &[f64; 3],
    xsun: &[f64; 3],
    xmon: &[f64; 3],
    fac2sun: f64,
    fac2mon: f64,
) -> [f64; 3] {
    let (dhi, dli) = (-0.0025, -7e-4);
    let Station {
        sinphi,
        cosphi,
        sinla,
        cosla,
    } = station(xsta);
    let cos2phi = sqr(cosphi) - sqr(sinphi);
    let rmon = norm3(xmon);
    let rsun = norm3(xsun);
    let drsun =
        dhi * -3. * sinphi * cosphi * fac2sun * xsun[2] * (xsun[0] * sinla - xsun[1] * cosla)
            / (rsun * rsun);
    let drmon =
        dhi * -3. * sinphi * cosphi * fac2mon * xmon[2] * (xmon[0] * sinla - xmon[1] * cosla)
            / (rmon * rmon);
    let dnsun = dli * -3. * cos2phi * fac2sun * xsun[2] * (xsun[0] * sinla - xsun[1] * cosla)
        / (rsun * rsun);
    let dnmon = dli * -3. * cos2phi * fac2mon * xmon[2] * (xmon[0] * sinla - xmon[1] * cosla)
        / (rmon * rmon);
    let desun = dli * -3. * sinphi * fac2sun * xsun[2] * (xsun[0] * cosla + xsun[1] * sinla)
        / (rsun * rsun);
    let demon = dli * -3. * sinphi * fac2mon * xmon[2] * (xmon[0] * cosla + xmon[1] * sinla)
        / (rmon * rmon);
    let dr = drsun + drmon;
    let dn = dnsun + dnmon;
    let de = desun + demon;
    [
        dr * cosla * cosphi - de * sinla - dn * sinphi * cosla,
        dr * sinla * cosphi + de * cosla - dn * sinphi * sinla,
        dr * sinphi + dn * cosphi,
    ]
}

fn step1_out_of_phase_semidiurnal(
    xsta: &[f64; 3],
    xsun: &[f64; 3],
    xmon: &[f64; 3],
    fac2sun: f64,
    fac2mon: f64,
) -> [f64; 3] {
    let (dhi, dli) = (-0.0022, -7e-4);
    let Station {
        sinphi,
        cosphi,
        sinla,
        cosla,
    } = station(xsta);
    let costwola = sqr(cosla) - sqr(sinla);
    let sintwola = cosla * 2. * sinla;
    let rmon = norm3(xmon);
    let rsun = norm3(xsun);
    let s_sin = |x: &[f64; 3]| (sqr(x[0]) - sqr(x[1])) * sintwola - x[0] * 2. * x[1] * costwola;
    let s_cos = |x: &[f64; 3]| (sqr(x[0]) - sqr(x[1])) * costwola + x[0] * 2. * x[1] * sintwola;
    let drsun = -3.0 / 4.0 * dhi * sqr(cosphi) * fac2sun * s_sin(xsun) / sqr(rsun);
    let drmon = -3.0 / 4.0 * dhi * sqr(cosphi) * fac2mon * s_sin(xmon) / sqr(rmon);
    let dnsun = 3.0 / 2.0 * dli * sinphi * cosphi * fac2sun * s_sin(xsun) / sqr(rsun);
    let dnmon = 3.0 / 2.0 * dli * sinphi * cosphi * fac2mon * s_sin(xmon) / sqr(rmon);
    let desun = -3.0 / 2.0 * dli * cosphi * fac2sun * s_cos(xsun) / sqr(rsun);
    let demon = -3.0 / 2.0 * dli * cosphi * fac2mon * s_cos(xmon) / sqr(rmon);
    let dr = drsun + drmon;
    let dn = dnsun + dnmon;
    let de = desun + demon;
    [
        dr * cosla * cosphi - de * sinla - dn * sinphi * cosla,
        dr * sinla * cosphi + de * cosla - dn * sinphi * sinla,
        dr * sinphi + dn * cosphi,
    ]
}

fn step1_latitude_dependence(
    xsta: &[f64; 3],
    xsun: &[f64; 3],
    xmon: &[f64; 3],
    fac2sun: f64,
    fac2mon: f64,
) -> [f64; 3] {
    let (l1d, l1sd) = (0.0012, 0.0024);
    let Station {
        sinphi,
        cosphi,
        sinla,
        cosla,
    } = station(xsta);
    let rmon = norm3(xmon);
    let rsun = norm3(xsun);
    let mut l1 = l1d;
    let dnsun =
        -l1 * sqr(sinphi) * fac2sun * xsun[2] * (xsun[0] * cosla + xsun[1] * sinla) / sqr(rsun);
    let dnmon =
        -l1 * sqr(sinphi) * fac2mon * xmon[2] * (xmon[0] * cosla + xmon[1] * sinla) / sqr(rmon);
    let desun = l1
        * sinphi
        * (sqr(cosphi) - sqr(sinphi))
        * fac2sun
        * xsun[2]
        * (xsun[0] * sinla - xsun[1] * cosla)
        / sqr(rsun);
    let demon = l1
        * sinphi
        * (sqr(cosphi) - sqr(sinphi))
        * fac2mon
        * xmon[2]
        * (xmon[0] * sinla - xmon[1] * cosla)
        / sqr(rmon);
    let mut de = 3.0 * (desun + demon);
    let mut dn = 3.0 * (dnsun + dnmon);
    let mut xcorsta = [
        -de * sinla - dn * sinphi * cosla,
        de * cosla - dn * sinphi * sinla,
        dn * cosphi,
    ];
    l1 = l1sd;
    let costwola = sqr(cosla) - sqr(sinla);
    let sintwola = 2.0 * cosla * sinla;
    let s_cos = |x: &[f64; 3]| (sqr(x[0]) - sqr(x[1])) * costwola + x[0] * 2.0 * x[1] * sintwola;
    let s_sin = |x: &[f64; 3]| (sqr(x[0]) - sqr(x[1])) * sintwola - x[0] * 2.0 * x[1] * costwola;
    let dnsun = -l1 / 2.0 * sinphi * cosphi * fac2sun * s_cos(xsun) / sqr(rsun);
    let dnmon = -l1 / 2.0 * sinphi * cosphi * fac2mon * s_cos(xmon) / sqr(rmon);
    let desun = -l1 / 2.0 * sqr(sinphi) * cosphi * fac2sun * s_sin(xsun) / sqr(rsun);
    let demon = -l1 / 2.0 * sqr(sinphi) * cosphi * fac2mon * s_sin(xmon) / sqr(rmon);
    de = 3.0 * (desun + demon);
    dn = 3.0 * (dnsun + dnmon);
    xcorsta[0] += -de * sinla - dn * sinphi * cosla;
    xcorsta[1] += de * cosla - dn * sinphi * sinla;
    xcorsta[2] += dn * cosphi;
    xcorsta
}

fn inelastic_solid_earth_tide(
    tutc: GTime,
    xsta: &[f64; 3],
    xsun: &[f64; 3],
    xmon: &[f64; 3],
) -> [f64; 3] {
    let (h20, l20, h3, l3) = (0.6078, 0.0847, 0.292, 0.015);
    let rsta = (sqr(xsta[0]) + sqr(xsta[1]) + sqr(xsta[2])).sqrt();
    let rsun = (sqr(xsun[0]) + sqr(xsun[1]) + sqr(xsun[2])).sqrt();
    let rmon = (sqr(xmon[0]) + sqr(xmon[1]) + sqr(xmon[2])).sqrt();
    let scs = dot3_reverse(xsta, xsun);
    let scm = dot3_reverse(xsta, xmon);
    let scsun = scs / rsta / rsun;
    let scmon = scm / rsta / rmon;
    let cosphi = (sqr(xsta[0]) + sqr(xsta[1])).sqrt() / rsta;
    let h2 = h20 - (1.0 - 3.0 / 2.0 * sqr(cosphi)) * 6e-4;
    let l2 = l20 + (1.0 - 3.0 / 2.0 * sqr(cosphi)) * 2e-4;
    let p2sun = 3.0 * (h2 / 2.0 - l2) * sqr(scsun) - h2 / 2.0;
    let p2mon = 3.0 * (h2 / 2.0 - l2) * sqr(scmon) - h2 / 2.0;
    let p3sun = 5.0 / 2.0 * (h3 - l3 * 3.0) * (sqr(scsun) * scsun) + 3.0 / 2.0 * (l3 - h3) * scsun;
    let p3mon = 5.0 / 2.0 * (h3 - l3 * 3.0) * (sqr(scmon) * scmon) + 3.0 / 2.0 * (l3 - h3) * scmon;
    let x2sun = 3.0 * l2 * scsun;
    let x2mon = 3.0 * l2 * scmon;
    let x3sun = 3.0 / 2.0 * l3 * (sqr(scsun) * 5.0 - 1.0);
    let x3mon = 3.0 / 2.0 * l3 * (sqr(scmon) * 5.0 - 1.0);
    let mass_ratio_sun = 332946.0482;
    let mass_ratio_moon = 0.0123000371;
    let re = 6378136.6;
    let resun = re / rsun;
    let fac2sun = mass_ratio_sun * re * sqr(resun) * resun;
    let remon = re / rmon;
    let fac2mon = mass_ratio_moon * re * sqr(remon) * remon;
    let fac3sun = fac2sun * resun;
    let fac3mon = fac2mon * remon;
    let mut dxtide: [f64; 3] = core::array::from_fn(|i| {
        fac2sun * (x2sun * xsun[i] / rsun + p2sun * xsta[i] / rsta)
            + fac2mon * (x2mon * xmon[i] / rmon + p2mon * xsta[i] / rsta)
            + fac3sun * (x3sun * xsun[i] / rsun + p3sun * xsta[i] / rsta)
            + fac3mon * (x3mon * xmon[i] / rmon + p3mon * xsta[i] / rsta)
    });
    for xcorsta in [
        step1_out_of_phase_diurnal(xsta, xsun, xmon, fac2sun, fac2mon),
        step1_out_of_phase_semidiurnal(xsta, xsun, xmon, fac2sun, fac2mon),
        step1_latitude_dependence(xsta, xsun, xmon, fac2sun, fac2mon),
    ] {
        for i in 0..3 {
            dxtide[i] += xcorsta[i];
        }
    }
    let ep = time2epoch(tutc);
    let fhr = ep[3] + ep[4] / 60.0 + ep[5] / 3600.0;
    let tgps = utc2gpst(tutc);
    let t = timediff(tgps, epoch2time([2000.0, 1.0, 1.0, 11.0, 59.0, 8.816]))
        / SECONDS_PER_DAY
        / DAYS_PER_JULIAN_CENTURY;
    for xcorsta in [
        step2_diurnal_correction(xsta, fhr, t),
        step2_long_period_correction(xsta, t),
    ] {
        for i in 0..3 {
            dxtide[i] += xcorsta[i];
        }
    }
    dxtide
}

/// RTKLIB `tidedisp(gpst2utc(time), rr, 1, &nav->erp, ...)` without loaded
/// Earth orientation parameters: the solid Earth tide displacement of the
/// receiver at `rr` at the GPST epoch `time`, metres.
pub(super) fn solid_tide_displacement(time: RtklibEpoch, rr: &[f64; 3]) -> [f64; 3] {
    let (whole, fraction) = time.parts();
    let tutc = gpst2utc(GTime {
        time: whole + UNIX_TO_J2000_S,
        sec: fraction,
    });
    let erpv = [0.0; 5];
    if norm3(rr) <= 0.0 {
        return [0.0; 3];
    }
    let (rs, rm) = sunmoonpos(tutc, &erpv);
    inelastic_solid_earth_tide(tutc, rr, &rs, &rm)
}
