# sidereon-core

The complete engine behind [`sidereon`](https://crates.io/crates/sidereon): satellite
propagation and observation plus GNSS positioning, in one pure-Rust crate. It is the fold
of the propagation and GNSS layers. The GNSS layer is always present in this
single complete crate. The published crate excludes `tests/fixtures`, so `cargo test` on a
crates.io tarball runs a subset; 44 tests are gated on `cfg(sidereon_repo_tests)`, and the full
suite requires the repository.

## Propagation and observation

- **SGP4 / TLE:** TLE parsing and SGP4 propagation, validated bit-exact against the Vallado
  reference (see Credits).
- **Numerical propagation:** Cartesian state propagation under two-body and J2 gravity and
  additive perturbations. The default adaptive Dormand-Prince 8(5,3) integration is checked
  bit for bit against Orekit's numerical propagator; adaptive Dormand-Prince 5(4) and
  fixed-step RK4 remain selectable.
- **Frames and time:** ITRS/GCRS transforms with precession, nutation, and GAST, and the
  rotation between GCRS and the mean equator and equinox of date (IAU 2006 precession and frame
  bias, checked against Orekit); TT/TAI/UT1 time scales backed by IERS/IAU tables.
- **Sun and Moon:** low-precision analytic positions in GCRS for use with inertial states
  (checked against JPL DE440 through Orekit), in the mean-of-date frame of the series, and
  Earth-fixed.
- **Geometry and events:** topocentric look angles, pass prediction, eclipse/shadow
  geometry, and eclipse seasons with the shadow crossing of each revolution.
- **Conjunctions:** close-approach screening, collision probability, and RTN-frame covariance.
- **I/O:** TLE, CCSDS Orbit Mean-Elements Message / OMM (KVN, XML, and JSON; JSON behind the
  default-on `json` feature), and CCSDS Conjunction Data Message / CDM (KVN and XML). An OMM
  drives SGP4 bit-identically (0 ULP) to the equivalent TLE.

## GNSS positioning

- SP3 precise ephemeris and RINEX 3.x/4.x navigation (GPS, Galileo, BeiDou, GLONASS).
- Single-point positioning, double-differenced RTK with LAMBDA ambiguity resolution, and
  static precise point positioning.
- Broadcast Klobuchar ionosphere and Saastamoinen plus Niell troposphere.
- GNSS satellite attitude (`astro::attitude::gnss`): nominal yaw steering, the published
  noon/midnight turn and shadow laws of GPS IIA/IIR/IIF/III, GLONASS-M, Galileo IOV/FOC and
  BeiDou-2/-3, orbit-normal mode, and the Sun-fixed DYB frame, checked against Orekit.
- Batch orbit determination from SP3 or inertial positions (`orbit_determination`): the
  initial state with force-model parameters (cannonball SRP `C_R`, constant and
  once-per-revolution RTN empirical accelerations, or any parameter a force model lists),
  partials from variational equations (SRP with the gradient of its Earth or Earth and
  Moon shadow), covariance scaled by the variance factor, and RTN residuals, checked
  against Orekit's batch least-squares estimator.
- EGM96/EGM2008 geoid grids, including the public PROJ EGM96 GTX loader with
  explicit fused or separately rounded PROJ 9.3 interpolation.

## Exact-product cache transactions

`sidereon_core::exact_cache` provides one schema-v3 commit format for every
interface. It binds the complete product identity, explicit distribution
source, and SHA-256 digest and length of validated product, original archive,
and provenance bytes.

On Linux and macOS, `ExactProductCache` adds a bounded cross-process advisory
lock, immutable synchronized entry directories, atomic marker replacement,
verified locked or unlocked reads, and lock-scoped cleanup. Callers retain
transport and parsing responsibility: validate product semantics before
publication and parse the authenticated bytes again on a cache hit.
`prune_exact_cache` removes entries by age and total size on request. The full
audit and filesystem assumptions are documented in
[`docs/exact-product-cache-atomicity.md`](../../docs/exact-product-cache-atomicity.md).

For merged precise ephemerides, `Sp3ArtifactIdentity` separates exact,
reproducible artifact fields from retrieval observations.
`Sp3MergeInputIdentity` validates and canonically binds the complete artifact
set and `MergeOptions` into a versioned stable identifier that is unchanged by
cache hits or non-semantic contributor enumeration order. Precedence order is
bound when precedence combination is selected because it can change results.
Accepted `-0.0` tolerances canonicalize to `+0.0`, matching execution. Literal
cross-interface vectors for the public v1 encoding are committed at
[`golden/sp3-merge-input-v1.json`](golden/sp3-merge-input-v1.json).

## Parity bar

Every independently reproducible, libm-bound component (propagation, frames, time, SGP4,
ionosphere, troposphere, DOP, orbit and clock evaluation) is held to bit-exact (0 ULP)
parity against pinned references, proven by committed hex-float golden vectors. Solver
converged positions are sub-micron solver-agreement results, not a 0-ULP claim (the
linear-algebra step is BLAS-bound). 0 ULP is certified against a pinned target (OS/arch,
libm, toolchain, FMA policy); other platforms run the same algorithms but need their own
fixtures. Units are SI, with frame and datum encoded in the type system.

## Credits

The SGP4/SDP4 model is the public AIAA/Spacetrack theory. sidereon-core's SGP4 is a Rust
port of David Vallado's reference C++ (companion code to "Fundamentals of Astrodynamics and
Applications"), the same source the `sgp4` Python package ports. Credit to David Vallado and
the 2006 AIAA paper (Vallado, Crawford, Hujsak, Kelso). Vallado's C++ is used only as a
development-time parity oracle and is not distributed with this crate.

## License

MIT
