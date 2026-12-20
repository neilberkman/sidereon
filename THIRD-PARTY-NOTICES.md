# Third-Party Notices

sidereon is licensed under the MIT License (see LICENSE). It contains, ports,
or reimplements algorithms from the following third-party sources, and vendors
test data from some of them. All are permissive licenses; their required
attributions are reproduced below. No copyleft (GPL/LGPL/AGPL/MPL/EUPL/CDDL)
code or dependencies are included.

--------------------------------------------------------------------------------
## Orekit (Apache License 2.0)

Four CCSDS TDM KVN files under `crates/sidereon-core/tests/fixtures/tdm/`, named
`orekit_*.kvn`, are copied byte for byte from Orekit's
`src/test/resources/ccsds/tdm/kvn/`. Each file
carries whitespace or a line length CCSDS 503.0-B-2 forbids, which is what the
tests measure, so the bytes are kept as published rather than cleaned up.

The IERS 2010 Earth-orientation module includes Orekit 13.1.10's coefficient
tables and fundamental nutation arguments. The module adapts Orekit's frame
providers and Hipparchus 4.0.3's quaternion and interpolation arithmetic.
The DE binary ephemeris reader adapts Orekit's JPL loader, Chebyshev
evaluation and barycentric dates and translations.
The source copyright notices appear in the
[crate's third-party notices](crates/sidereon-core/THIRD-PARTY-NOTICES.md#orekit-13110-and-hipparchus-403).
The [Apache License, Version 2.0](crates/sidereon-core/APACHE-2.0.txt),
[Orekit NOTICE](crates/sidereon-core/OREKIT-NOTICE.txt) and
[Hipparchus NOTICE](crates/sidereon-core/HIPPARCHUS-NOTICE.txt) apply.

--------------------------------------------------------------------------------
## RTKLIB (BSD 2-Clause)

The integer least-squares (MLAMBDA/LAMBDA) routine is a Rust port of RTKLIB's
`lambda.c`. The broadcast ephemeris evaluators follow RTKLIB's `ephemeris.c`
(`eph2pos`, `eph2clk`, `geph2pos`, `geph2clk`, `seph2pos`, `deq`, `glorbit`) and its
ephemeris selection (`seleph`, `selgeph`, `selseph`, `satexclude`, `uniqnav`), and
`crates/sidereon-core/fixtures-generators/rtklib_oracle/rtklib_ephemeris_oracle.c`
contains those functions and `rtkcmn.c` time helpers copied from RTKLIB demo5 to
check the evaluators against RTKLIB. The full licence text is in
`crates/sidereon-core/RTKLIB-LICENSE.txt`.

The RTKLIB geometry, precise ephemeris, single-frequency SPP and HARDISP
evaluations also follow the corresponding RTKLIB equations and tables.

  Copyright (c) 2007-2020, T. Takasu, All rights reserved.

  Redistribution and use in source and binary forms, with or without
  modification, are permitted provided that the following conditions are met:

  1. Redistributions of source code must retain the above copyright notice,
     this list of conditions and the following disclaimer.
  2. Redistributions in binary form must reproduce the above copyright notice,
     this list of conditions and the following disclaimer in the documentation
     and/or other materials provided with the distribution.

  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
  AND ANY EXPRESS OR IMPLIED WARRANTIES ARE DISCLAIMED. IN NO EVENT SHALL THE
  COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
  INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES ARISING IN ANY WAY
  OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH
  DAMAGE.

--------------------------------------------------------------------------------
## ERFA (BSD 3-Clause)

Nutation/precession coefficient tables and conventions are derived from ERFA
(Essential Routines for Fundamental Astronomy), itself derived from IAU SOFA.

  Copyright (C) 2013-2023, NumFOCUS Foundation. All rights reserved.
  Licensed under the BSD 3-Clause License.

--------------------------------------------------------------------------------
## SciPy (BSD 3-Clause)

The trust-region least-squares solver (`trust-region-least-squares`) contains
Rust ports of corresponding SciPy least-squares routines.

  Copyright (c) 2001-2002 Enthought, Inc. 2003, SciPy Developers.
  All rights reserved.
  Licensed under the BSD 3-Clause License.

--------------------------------------------------------------------------------
## IERS Conventions Software

The solid-earth / ocean / pole tide displacement follows the IERS Conventions
reference routines (e.g. DEHANTTIDEINEL), used under the IERS Conventions
Software License. The IERS acknowledgment and derived-work description are
retained in the relevant source, and the intact license notice is reproduced in
`crates/sidereon-core/IERS-CONVENTIONS-SOFTWARE-LICENSE.txt`.
This Sidereon derived work is neither distributed by nor endorsed by the IERS
Conventions Center.

--------------------------------------------------------------------------------
## Reference BLAS and LAPACK (Modified BSD 3-Clause)

`crates/trust-region-least-squares/src/netlib.rs` ports the Reference BLAS and
LAPACK 3.12.1 thin-SVD (`DGESDD`) and BLAS routines used by trust-region least
squares.

  Copyright (c) 1992-2025 The University of Tennessee and The University
                          of Tennessee Research Foundation.  All rights
                          reserved.
  Copyright (c) 2000-2025 The University of California Berkeley. All
                          rights reserved.
  Copyright (c) 2006-2025 The University of Colorado Denver.  All rights
                          reserved.
  Licensed under the Modified BSD 3-Clause License.

--------------------------------------------------------------------------------
## GeographicLib (MIT)

`crates/sidereon-core/src/geodesic.rs` and
`crates/sidereon-core/src/geodesic/polygon.rs` port the ellipsoid geodesic
series, starting guesses, inverse solver, and `PolygonArea` of GeographicLib
2.2's `geodesic.c`. The full licence text is in
`crates/sidereon-core/GEOGRAPHICLIB-LICENSE.txt`.

  Copyright (c) 2012-2025, Charles Karney.
  Licensed under the MIT License.

--------------------------------------------------------------------------------
## Reference algorithms (no code copied)

The following informed reimplementations from public specifications/literature;
no source code was copied:

- SGP4 / SDP4: D. Vallado et al., "Revisiting Spacetrack Report #3" (AIAA), and
  the CelesTrak reference vectors (validation only).
- Frame/time-scale conventions cross-checked against Skyfield (MIT) and the IAU
  conventions.
- Galileo NeQuick-G: reimplemented from the Galileo OS SIS ICD "Ionospheric
  Correction Algorithm for Galileo Single Frequency Users"; MODIP and CCIR data
  tables transcribed as ITU-R / EU-JRC reference data (facts).
- NRLMSISE-00: U.S. Naval Research Laboratory (public domain).
- EGM96 geoid undulation grid (`crates/sidereon-core/src/egm96_geoid_1deg.bin`):
  Earth Gravitational Model 1996, a joint NIMA (now NGA) / NASA GSFC / Ohio State
  University model. As a work of the U.S. Government it is in the public domain
  and is distributed by NGA without restriction. The embedded file is the
  official 15-arcminute grid (`WW15MGH.DAC`) decimated to a 1-degree lattice;
  each sample is a genuine EGM96 undulation value at the corresponding node.
- Regional geoid test windows under `crates/sidereon-core/tests/fixtures/geoid/`:
  - `geoid18_prvi_window_le.bin`, `geoid18_prvi_window_be.bin`,
    `geoid18_prvi_window.gtx`, `geoid12b_alaska_antimeridian_le.bin`, and
    `geoid12b_alaska_antimeridian.gtx`: small windows cut from NOAA National
    Geodetic Survey GEOID18 (`g2018p0`) and GEOID12B (`g2012ba1` /
    `g2012a_alaska`) files. Works of the U.S. Government in the public domain
    (17 U.S.C. 105).
  - `raf18_greenwich_window.gtx`: small window cut from IGN France `RAF18.gtx`
    (via OSGeo `proj-datumgrid`), distributed under the Etalab Licence Ouverte
    v2.0.
  - `nrcan_ht2_nodata_window.gtx`: small window cut from Natural Resources
    Canada `HT2_2010v70.gtx` (via OSGeo `proj-datumgrid`), distributed under
    the Open Government Licence - Canada.
  - `colfftwg2020_dms_window.isg`: small window cut from V.N. Grigoriadis and
    G.S. Vergos (2020), `ColFFTWG2020`, GFZ Data Services / ISG
    (`doi:10.5880/isg.2020.003`), licensed under CC BY 4.0.
  - `qgeoidcol2023_deg_window.isg`: small window cut from Q. Liu, M. Schmidt,
    L. Sánchez, L. Moisés, and D. Cortez (2023), `QGeoidCOL2023`, GFZ Data
    Services / ISG (`doi:10.5880/isg.2023.007`), licensed under CC BY 4.0.
