# Third-Party Notices

`sidereon-core` is licensed under the MIT License, reproduced in `LICENSE`.

The crate contains or derives code and data from these permissively licensed
public sources:

- IERS Conventions software: the derived-work descriptions and renamed Rust
  routines are in `src/tides/mod.rs` (`DEHANTTIDEINEL.F`, official source
  accessed 2026-07-20:
  https://iers-conventions.obspm.fr/content/chapter7/software/dehanttideinel/DEHANTTIDEINEL.F),
  `src/tides/ocean.rs` (`ARG2.F`), `src/tides/ocean_rtklib.rs` (`HARDISP.F`,
  via RTKLIB `tides.c`), `src/rtk_filter/relpos_tide.rs` (`DEHANTTIDEINEL.F`,
  via RTKLIB demo5 `tides.c`),
  and `src/igs_erp/zonal_tides.rs` (Chapter 8 `RG_ZONT2.F` rev. 2011-12-20 and
  `FUNDARG.F` rev. 2010-02-25); the intact terms are in
  `IERS-CONVENTIONS-SOFTWARE-LICENSE.txt`.
  This Sidereon derived work is neither distributed by nor endorsed by the IERS
  Conventions Center.
- ERFA/SOFA: precession/nutation conventions and coefficient tables; the
  applicable terms are in `ERFA-LICENSE.txt`.
- The MLAMBDA/LAMBDA integer least-squares solver and the PPP measurement
  update use RTKLIB. The applicable terms are in `RTKLIB-LICENSE.txt`.
- SciPy: trust-region least-squares routines arrive through the separately
  packaged `trust-region-least-squares` dependency, which carries the SciPy
  license and derivation notice. The Cephes inverse-gamma and normal functions
  and Brent's root solver are covered by the [SciPy license](SCIPY-LICENSE.txt).
  Cephes Math Library copyright 1984–1995 Stephen L. Moshier. The
  inverse-gamma seed and Lanczos coefficients include Boost Math material
  copyright John Maddock 2006, under the
  [Boost Software License, Version 1.0](BOOST-LICENSE.txt).
  Brent's solver is credited to Charles Harris.
- Reference BLAS and LAPACK 3.12.1 (Modified BSD 3-Clause):
  `src/astro/math/netlib.rs`, `src/astro/math/netlib/lstsq.rs`, and
  `src/astro/math/netlib/small_matrix.rs` port unblocked
  Householder QR (`DGEQR2`, `DLARFG`, `DLARF1F`), small-system least squares
  (`DGELSD` / `DLALSD`), and small-matrix linear solve, inverse, and 2x2
  symmetric eigensolver routines (`DGESV`, `DGETRF2`, `DGETRS`, `DLASWP`,
  `DTRSM`, `DLAEV2`). The applicable terms are in
  [NETLIB-LICENSE.txt](NETLIB-LICENSE.txt).
- python-sgp4 (MIT) and Vallado / CelesTrak SGP4: `src/astro/sgp4/` and
  `src/astro/tle.rs` port David Vallado's C++ SGP4 implementation as wrapped
  by `python-sgp4`. Copyright 2012–2016 Brandon Rhodes; MIT license text and
  CelesTrak citation reproduced below.
- FDLIBM (Sun Microsystems Permission Notice): `src/astro/math/fdlibm.rs` ports
  FDLIBM sine, cosine, and binary64 Payne–Hanek argument reduction. Copyright
  (C) 1993 by Sun Microsystems, Inc.; permission notice reproduced below.
- GeographicLib 2.2: ellipsoid geodesic series, inverse solver, and
  `PolygonArea`. Copyright 2012–2025 Charles Karney. The
  [MIT license](GEOGRAPHICLIB-LICENSE.txt) applies.
- NAIF CSPICE N0067: SPK/DAF segment evaluation, NAIF inertial frames, IAU
  WGCCRE 2015 / `pck00011.tpc` orientation models, binary PCK types 2, 3, and
  20, lunar PA/ME frames, ellipsoid and surface geometry, and SPICELIB math
  helpers in `src/astro/spk*` and `src/astro/body_frames/`. Governed by the
  NAIF Rules Regarding Use of SPICE (`https://naif.jpl.nasa.gov/naif/rules.html`),
  reproduced below.
- f2c / libf2c: `d_mod` and `pow_di` runtime helpers in
  `src/astro/body_frames/spice_math.rs` and `src/astro/spk/propagation.rs`.
  Copyright 1990–1997 by AT&T, Lucent Technologies and Bellcore; permission
  notice reproduced below.
- Galileo NeQuick-G tables (`src/ionex/nequick_g_data.rs`): converted from the
  Annex C embedded text files (`modipNeQG_wrapped.txt`, `ccir11.txt`–`ccir22.txt`)
  of European Commission, *European GNSS (Galileo) Open Service: Ionospheric
  Correction Algorithm for Galileo Single Frequency Users*, Issue 1.2, September
  2016 (https://www.gsc-europa.eu/sites/default/files/sites/all/files/Galileo_Ionospheric_Model.pdf).
  Source acknowledgement per European GNSS Service Centre Terms of Use
  (https://www.gsc-europa.eu/terms-of-use#copyright, authorising downloading,
  reproduction and use of all materials and documents published on the Website
  with source acknowledgement): © EU 2011-2026. Document copyright
  © European Commission, 2016, subject to Terms of Use and Disclaimers (p. i).

No copyleft code is included.

## Orekit 13.1.10 and Hipparchus 4.0.3

The IERS 2010 Earth-orientation module includes Orekit's IERS coefficient
tables and nutation arguments. Its date, rotation and interpolation code
includes adaptations of the following Apache-2.0 sources.

- `AbsoluteDate.java`, `DateComponents.java`, `TimeComponents.java`,
  `UTCScale.java`, `UTCTAIOffset.java`, `UT1Scale.java`, `CIRFProvider.java`,
  `TIRFProvider.java`, `ITRFProvider.java`, `Transform.java`,
  `EOPHistory.java`, `IERSConventions.java`, `FundamentalNutationArguments.java`,
  `NutationCodec.java`, `PoissonSeries.java`, `PoissonSeriesParser.java`,
  `PolynomialParser.java`, `PolynomialNutation.java`, `SeriesTerm.java`,
  `TideTerm.java`, `LuniSolarTerm.java`, `PlanetaryTerm.java`,
  `GeneralTerm.java` and `NoFarPlanetsTerm.java`. Copyright 2002-2025 CS GROUP.
- `TimeOffset.java`. Copyright 2022-2025 Luc Maisonobe.
- `KinematicTransform.java`. Copyright 2022-2025 Romain Serra.
- `Rotation.java`, `Vector3D.java`, `HermiteInterpolator.java`, `FastMath.java`
  and `MathArrays.java`. Licensed to the Apache Software Foundation (ASF)
  under one or more contributor license agreements. Their headers refer
  to the Hipparchus NOTICE for copyright ownership and identify the
  modifications by the Hipparchus project.

The JPL DE binary reader also includes adaptations of these Orekit sources.

- `JPLEphemeridesLoader.java`, `PosVelChebyshev.java`, `JPLCelestialBody.java`,
  `Frame.java`, `TimeScale.java`, `TDBScale.java` and `TCBScale.java`.
  Copyright 2002–2025 CS GROUP.
- `JPLInertialTransformProvider.java`. Copyright 2002–2026 CS Group.

The analytic zonal propagators use the Eckstein-Hechler and Brouwer-Lyddane
models and orbital element calculations from Orekit, copyright 2002–2025
CS GROUP, with elementary functions and derivative arithmetic from
Hipparchus under the same Apache License.

The GNSS attitude module includes Orekit's `GNSSAttitudeContext`, turn
providers and `TurnSpan` (Copyright 2002–2025 CS GROUP), and Hipparchus'
`BracketingNthOrderBrentSolver`, `UnivariateSolverUtils`,
`UnivariateDerivative2` and `FieldVector3D` under the licenses above.

The conjunction module includes adaptations of Orekit's `DefaultEncounterLOF`,
`ShortTermEncounter2DDefinition`, `StateCovariance` and `Alfano2005`, and
Hipparchus' symmetric eigensolver, error function and FastMath tables, under
the Apache License above.

The DE440 test records are from the NASA/JPL ephemeris distributed with
orekit-data.

See the [Apache License, Version 2.0](APACHE-2.0.txt), the
[Orekit NOTICE](OREKIT-NOTICE.txt), and the
[Hipparchus NOTICE](HIPPARCHUS-NOTICE.txt).

## NAIF CSPICE (NASA/JPL SPICE Rules)

`src/astro/spk.rs`, `src/astro/spk/`, and `src/astro/body_frames/` follow the
algorithms, arithmetic order, and constants of NAIF CSPICE N0067. SPICE is
implemented and maintained by the California Institute of Technology / Jet
Propulsion Laboratory (JPL) under contract to NASA and sponsored by NASA's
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

## f2c (AT&T / Lucent Technologies / Bellcore Permission Notice)

`src/astro/body_frames/spice_math.rs` (`d_mod`, `pow_di`) and
`src/astro/spk/propagation.rs` (`d_mod`) port the corresponding `f2c` / `libf2c`
Fortran runtime helpers used by CSPICE.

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

## python-sgp4 (MIT) and Vallado / CelesTrak SGP4

`src/astro/sgp4/` and `src/astro/tle.rs` port David Vallado's SGP4 C++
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

## FDLIBM (Sun Microsystems Permission Notice)

`src/astro/math/fdlibm.rs` ports the FDLIBM sine, cosine, and binary64
argument-reduction routines (`e_rem_pio2`, `k_rem_pio2`, `k_sin`, `k_cos`).

  Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.

  Developed at SunSoft, a Sun Microsystems, Inc. business.
  Permission to use, copy, modify, and distribute this
  software is freely granted, provided that this notice
  is preserved.

## CORE-MATH (MIT)

The arguments listed in `fixtures-generators/generate_exact_math.py` as hard
cases, and with them those in `tests/fixtures/exact_math_mpmath.json`, are taken
from the lists of worst cases that CORE-MATH
(`https://gitlab.inria.fr/core-math/core-math`) keeps for its tests.

  Permission is hereby granted, free of charge, to any person obtaining a copy
  of this software and associated documentation files (the "Software"), to deal
  in the Software without restriction, including without limitation the rights
  to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
  copies of the Software, and to permit persons to whom the Software is
  furnished to do so, subject to the following conditions:

  The above copyright notice and this permission notice shall be included in all
  copies or substantial portions of the Software.

  THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
  IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
  FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
  AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
  LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
  OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
  SOFTWARE.

## Data files of the shared cases

- Files under `interface/files/`, which the shared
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
  - The elements of satellite 25544 in the cases of `passes` and `sgp4`, day 184 of
    2018: from `skyfield/tests/test_earth_satellites.py` of Skyfield, copyright
    2013-2018 Brandon Rhodes, MIT license:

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
