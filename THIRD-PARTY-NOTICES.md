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

The solid-earth, ocean, pole, and zonal Earth tide implementations derive from
the IERS Conventions reference routines (`DEHANTTIDEINEL.F`, `ARG2.F`,
`HARDISP.F`, `RG_ZONT2.F`, and `FUNDARG.F`) in
`crates/sidereon-core/src/tides/mod.rs`,
`crates/sidereon-core/src/tides/ocean.rs`,
`crates/sidereon-core/src/tides/ocean_rtklib.rs`,
`crates/sidereon-core/src/rtk_filter/relpos_tide.rs`, and
`crates/sidereon-core/src/igs_erp/zonal_tides.rs`, used under the IERS
Conventions Software License. The IERS acknowledgments, renamed routines, and
derived-work descriptions are retained in each source file, and the intact
license notice is reproduced in
`crates/sidereon-core/IERS-CONVENTIONS-SOFTWARE-LICENSE.txt`.
This Sidereon derived work is neither distributed by nor endorsed by the IERS
Conventions Center.

--------------------------------------------------------------------------------
## Reference BLAS and LAPACK (Modified BSD 3-Clause)

`crates/trust-region-least-squares/src/netlib.rs` ports the Reference BLAS and
LAPACK 3.12.1 thin-SVD (`DGESDD`) and BLAS routines used by trust-region least
squares, and `crates/sidereon-core/src/astro/math/netlib.rs` (with its `lstsq`
and `small_matrix` submodules) ports unblocked Householder QR
(`DGEQR2`, `DLARFG`, `DLARF1F`), small-system least squares (`DGELSD` /
`DLALSD`), and small-matrix linear solve, inverse, and 2x2 symmetric
eigensolver routines (`DGESV`, `DGETRF2`, `DGETRS`, `DLASWP`, `DTRSM`,
`DLAEV2`). Full license texts ship in
`crates/trust-region-least-squares/NETLIB-LICENSE.txt` and
`crates/sidereon-core/NETLIB-LICENSE.txt`.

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
## NAIF CSPICE (NASA/JPL SPICE Rules)

`crates/sidereon-core/src/astro/spk.rs`, `crates/sidereon-core/src/astro/spk/`,
and `crates/sidereon-core/src/astro/body_frames/` follow the algorithms,
arithmetic order, and constants of NAIF CSPICE N0067 (SPK/DAF segment lookup and
evaluators, NAIF inertial frames, IAU WGCCRE 2015 / `pck00011.tpc` orientation
models, binary PCK types 2, 3, and 20, lunar PA/ME frames, ellipsoid and
surface geometry, and SPICELIB rotation/vector helpers).

SPICE is implemented and maintained by the California Institute of Technology /
Jet Propulsion Laboratory (JPL) under contract to NASA and sponsored by NASA's
Planetary Science Division. Per the NAIF Rules Regarding Use of SPICE
(`https://naif.jpl.nasa.gov/naif/rules.html`, JPL Clearance CL#05-2438): SPICE
components are publicly available without fee or licensing for non-commercial
and commercial use (TSPA export designation); redistribution of the unmodified
SPICE Toolkit requires prior written clearance from the NAIF manager, while
derived third-party SPICE-based software is permitted without NAIF support;
modifications must be noted; and acknowledgement of NASA's SPICE system is
encouraged. This Sidereon implementation is not supported or endorsed by NAIF,
JPL, Caltech, or NASA.

  THIS SOFTWARE AND ANY RELATED MATERIALS WERE CREATED BY THE CALIFORNIA
  INSTITUTE OF TECHNOLOGY (CALTECH) UNDER A U.S. GOVERNMENT CONTRACT WITH THE
  NATIONAL AERONAUTICS AND SPACE ADMINISTRATION (NASA). THE SOFTWARE IS
  TECHNOLOGY AND SOFTWARE PUBLICLY AVAILABLE UNDER U.S. EXPORT LAWS AND IS
  PROVIDED "AS-IS" TO THE RECIPIENT WITHOUT WARRANTY OF ANY KIND, INCLUDING ANY
  WARRANTIES OF PERFORMANCE OR MERCHANTABILITY OR FITNESS FOR A PARTICULAR USE
  OR PURPOSE (AS SET FORTH IN UNITED STATES UCC§2312-§2313) OR FOR ANY PURPOSE
  WHATSOEVER, FOR THE SOFTWARE AND RELATED MATERIALS, HOWEVER USED.

  IN NO EVENT SHALL CALTECH, ITS JET PROPULSION LABORATORY, OR NASA BE LIABLE
  FOR ANY DAMAGES AND/OR COSTS, INCLUDING, BUT NOT LIMITED TO, INCIDENTAL OR
  CONSEQUENTIAL DAMAGES OF ANY KIND, INCLUDING ECONOMIC DAMAGE OR INJURY TO
  PROPERTY AND LOST PROFITS, REGARDLESS OF WHETHER CALTECH, JPL, OR NASA BE
  ADVISED, HAVE REASON TO KNOW, OR, IN FACT, SHALL KNOW OF THE POSSIBILITY.

  RECIPIENT BEARS ALL RISK RELATING TO QUALITY AND PERFORMANCE OF THE SOFTWARE
  AND ANY RELATED MATERIALS, AND AGREES TO INDEMNIFY CALTECH AND NASA FOR ALL
  THIRD-PARTY CLAIMS RESULTING FROM THE ACTIONS OF RECIPIENT IN THE USE OF THE
  SOFTWARE

--------------------------------------------------------------------------------
## f2c (AT&T / Lucent Technologies / Bellcore Permission Notice)

`crates/sidereon-core/src/astro/body_frames/spice_math.rs` (`d_mod`, `pow_di`)
and `crates/sidereon-core/src/astro/spk/propagation.rs` (`d_mod`) port the
corresponding `f2c` / `libf2c` Fortran runtime helpers used by CSPICE.

  Copyright 1990 - 1997 by AT&T, Lucent Technologies and Bellcore.

  Permission to use, copy, modify, and distribute this software
  and its documentation for any purpose and without fee is hereby
  granted, provided that the above copyright notice appear in all
  copies and that both that the copyright notice and this
  permission notice and warranty disclaimer appear in supporting
  documentation, and that the names of AT&T, Bell Laboratories,
  Lucent or Bellcore or any of their entities not be used in
  advertising or publicity pertaining to distribution of the
  software without specific, written prior permission.

  AT&T, Lucent and Bellcore disclaim all warranties with regard to
  this software, including all implied warranties of
  merchantability and fitness.  In no event shall AT&T, Lucent or
  Bellcore be liable for any special, indirect or consequential
  damages or any damages whatsoever resulting from loss of use,
  data or profits, whether in an action of contract, negligence or
  other tortious action, arising out of or in connection with the
  use or performance of this software.

--------------------------------------------------------------------------------
## python-sgp4 (MIT) and Vallado / CelesTrak SGP4

`crates/sidereon-core/src/astro/sgp4/` and
`crates/sidereon-core/src/astro/tle.rs` port David Vallado's SGP4 C++
reference implementation distributed through CelesTrak and wrapped by
`python-sgp4` (`https://github.com/brandon-rhodes/python-sgp4`).

Reference citation requested by `python-sgp4` and CelesTrak:

  Vallado, David A., Paul Crawford, Richard Hujsak, and T.S. Kelso,
  "Revisiting Spacetrack Report #3," presented at the AIAA/AAS
  Astrodynamics Specialist Conference, Keystone, CO, 2006 August 21–24,
  AIAA 2006-6753 (`https://celestrak.org/publications/AIAA/2006-6753/`,
  `https://celestrak.org/software/vallado-sw.php`).

  The MIT License (MIT)
  Copyright © 2012–2016 Brandon Rhodes

  Permission is hereby granted, free of charge, to any person obtaining a copy
  of this software and associated documentation files (the "Software"), to deal
  in the Software without restriction, including without limitation the rights
  to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
  copies of the Software, and to permit persons to whom the Software is
  furnished to do so, subject to the following conditions:

  The above copyright notice and this permission notice shall be included in
  all copies or substantial portions of the Software.

  THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
  IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
  FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
  AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
  LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
  OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
  SOFTWARE.

--------------------------------------------------------------------------------
## FDLIBM (Sun Microsystems Permission Notice)

`crates/sidereon-core/src/astro/math/fdlibm.rs` ports the FDLIBM sine, cosine,
and binary64 argument-reduction routines (`e_rem_pio2`, `k_rem_pio2`, `k_sin`,
`k_cos`).

  Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.

  Developed at SunSoft, a Sun Microsystems, Inc. business.
  Permission to use, copy, modify, and distribute this
  software is freely granted, provided that this notice
  is preserved.

--------------------------------------------------------------------------------
## Reference algorithms (no code copied)

The following informed reimplementations from public specifications/literature;
no source code was copied:

- Frame/time-scale conventions cross-checked against Skyfield (MIT) and the IAU
  conventions.
- Galileo NeQuick-G: implemented from European Commission, "European GNSS
  (Galileo) Open Service: Ionospheric Correction Algorithm for Galileo Single
  Frequency Users", Issue 1.2, September 2016
  (https://www.gsc-europa.eu/sites/default/files/sites/all/files/Galileo_Ionospheric_Model.pdf).
  The embedded MODIP (`modipNeQG_wrapped.txt`) and monthly CCIR
  (`ccir11.txt`-`ccir22.txt`) tables in `crates/sidereon-core/src/ionex/nequick_g_data.rs`
  were converted from the document's Annex C text files to Rust arrays, and the
  Annex E verification rows in `crates/sidereon-core/tests/fixtures/nequick_g_galileo_annex_e.tsv`
  were extracted from Sections E.1-E.3 (pp. 49-51); `nequick_g_exact.tsv` beside it
  repeats their inputs. Source acknowledgement per
  European GNSS Service Centre Terms of Use
  (https://www.gsc-europa.eu/terms-of-use#copyright, authorising downloading,
  reproduction and use of all materials and documents published on the Website
  with source acknowledgement): © EU 2011-2026. Document copyright
  © European Commission, 2016, subject to the document's Terms of Use and
  Disclaimers (p. i).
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
- GNSS orbit test product
  `crates/sidereon-core/tests/fixtures/sp3/GFZ0OPSRAP_20263540000_01D_05M_ORB_E14_E18.SP3`:
  the records of two satellites cut from a file of B. Männel, A. Brandt,
  T. Nischan, A. Brack, P. Sakic, and M. Bradke (2020), `GFZ rapid product series
  for the IGS`, GFZ Data Services (`doi:10.5880/GFZ.1.1.2020.003`), licensed under
  CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).
- Files under `crates/sidereon-core/interface/files/`, which the shared
  cases read, and the values from them that cases state. Each file named here is
  an excerpt; copies of the files and the cases carry these notices:
  - `esbc_20200625.rnx`, `esbc_20200625.nav` and `esbc_20200625_beidou.nav`: two
    epochs of observations and broadcast records of the station ESBC00DNK; in the
    last file the BeiDou ionosphere coefficients of the header are made up. The
    Danish Agency for Climate Data (2026), `GNSS data of ESBC00DNK, Esbjerg,
    Denmark`, EPOS ERIC (`doi:10.60888/EPOS-GNSS-ESBC00DNK`), licensed under
    CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).
  - `gfz_20260430.sp3`: records of eight satellites from
    `GFZ0OPSFIN_20261200000_01D_05M_ORB.SP3`. B. Männel, A. Brandt, T. Nischan,
    A. Brack, P. Sakic, and M. Bradke (2020), `GFZ final product series for the
    International GNSS Service (IGS)`, GFZ Data Services
    (`doi:10.5880/GFZ.1.1.2020.002`), licensed under CC BY 4.0.
  - `cod_20260430.sp3` and `cod_20260430_gap.sp3`, the latter without one record:
    records of eight satellites from `COD0OPSFIN_20261200000_01D_05M_ORB.SP3`.
    R. Dach, S. Schaer, D. Arnold, E. Brockmann, M. Kalarus, M. Lasser,
    P. Stebler, and A. Jäggi (2024), `CODE final product series for the IGS`,
    Astronomical Institute, University of Bern (`doi:10.48350/197025`), a
    contribution to the International GNSS Service (IGS).
  - `igs_20260430.sp3`: records of eight satellites from
    `IGS0OPSFIN_20261200000_01D_15M_ORB.SP3`, the final orbit combination of the
    International GNSS Service (IGS) and its contributing organizations.
  - The IGS provides its products openly for scientific, educational, and
    commercial use without restriction and asks for this attribution: `IGS Data and
    Product Disclaimer and Terms of Use`, 5 August 2020
    (https://www.igs.org/wp-content/uploads/2020/09/IGS-Data-and-Product-Disclaimer-and-Terms-of-Use-200805.pdf).
    It gives no warranty; the products are not for life-critical functions.
  - `conjunction.cdm`: the second example message of `Conjunction Data Message`,
    Recommended Standard CCSDS 508.0-B-1, June 2013, Consultative Committee for
    Space Data Systems (CCSDS), which permits reasonable reuse of its publications
    with attribution (https://ccsds.org/publications/bluebooks/).
