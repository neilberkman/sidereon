# Third-Party Notices

`sidereon-core` is licensed under the MIT License, reproduced in `LICENSE`.

The crate contains or derives code and data from these permissively licensed
public sources:

- IERS Conventions software: the derived-work descriptions and renamed Rust
  routines are in `src/tides/` (`DEHANTTIDEINEL.F`, official source accessed
  2026-07-20: https://iers-conventions.obspm.fr/content/chapter7/software/dehanttideinel/DEHANTTIDEINEL.F)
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
- Reference BLAS and LAPACK 3.12.1 (Modified BSD 3-Clause): `src/astro/math/netlib.rs`
  ports the thin-SVD (`DGESDD`) and BLAS routines used by trust-region least squares.
- GeographicLib 2.2: ellipsoid geodesic series, inverse solver, and
  `PolygonArea`. Copyright 2012–2025 Charles Karney. The
  [MIT license](GEOGRAPHICLIB-LICENSE.txt) applies.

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
