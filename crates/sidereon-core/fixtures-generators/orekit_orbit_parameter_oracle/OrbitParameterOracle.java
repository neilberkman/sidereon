// Cartesian position batch fits for GPS G03 of the 2020-06-25 CODE MGEX final orbit.
// Orekit fits initial Cartesian position and velocity with selected radiation
// pressure or empirical acceleration drivers using Gauss–Newton and QR.
//
// The force list is central gravity, zonal harmonics J2 through J6 in GCRF,
// Sun and Moon point masses, cannonball radiation pressure or ECOM2, the
// Schwarzschild correction, and any selected empirical QSW acceleration.
// The constant QSW terms use degree-0 polynomials. The periodic terms are
// linear in the sine or cosine of osculating argument of latitude.
//
// The analytic ephemeris follows the low-precision Sun and Moon series of
// RTKLIB demo5 sunpos_eci and moonpos_eci (Montenbruck and Gill) at TT,
// rotated from mean equator and equinox of date to GCRF by the EME2000 frame
// bias and IAU 2006 precession at TT (Orekit's IERS 2010 MOD frame). The
// series take sine and cosine from the portable libm shim (the libm crate
// 0.2.16) through PortableMath, as the RTKLIB Sun and Moon oracle is built.
// The TDB - TT series uses StrictMath, which specifies fdlibm sine and
// cosine. Both give binary64 results independent of the platform math
// library. The DE440 case uses the numerical ephemeris.
//
// The G03 arc is checked for full sunlight at every observation. The
// synthetic arcs use fractional epochs and cover penumbra and umbra.
// The SP3 reference covers both direct IERS 2010 frame evaluation and the
// factory-frame interpolation over all 289 observations. The interpolation
// cache anchors on its first request.
//
// Position observations have one metre standard deviation on each axis.
// The SP3 guess is the first GCRF position and the derivative of the degree-8
// Lagrange polynomial through the first nine samples at that epoch. Both
// are represented in kilometres before conversion to the estimator's SI input.
// Binary64 inputs and outputs are written as hexadecimal bit patterns.
//
// Usage: org.orekit.frames.OrbitParameterOracle <orekit-data dir> <source json> <sp3 file> <satellite> [--state-only] [--de440]
// Writes the fixture JSON to standard output.

package org.orekit.frames;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileReader;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.stream.IntStream;

import org.hipparchus.CalculusFieldElement;
import org.hipparchus.analysis.differentiation.Gradient;
import org.hipparchus.analysis.differentiation.GradientField;
import org.hipparchus.geometry.euclidean.threed.FieldVector3D;
import org.hipparchus.geometry.euclidean.threed.Vector3D;
import org.hipparchus.linear.QRDecomposer;
import org.hipparchus.linear.ArrayRealVector;
import org.hipparchus.linear.RealMatrix;
import org.hipparchus.ode.DenseOutputModel;
import org.hipparchus.ode.ExpandableODE;
import org.hipparchus.ode.ODEState;
import org.hipparchus.ode.ODEStateAndDerivative;
import org.hipparchus.ode.OrdinaryDifferentialEquation;
import org.hipparchus.ode.SecondaryODE;
import org.hipparchus.ode.nonstiff.DormandPrince853Integrator;
import org.hipparchus.ode.nonstiff.interpolators.DormandPrince853StateInterpolator;
import org.hipparchus.stat.correlation.PearsonsCorrelation;
import org.hipparchus.util.FastMath;
import org.hipparchus.optim.nonlinear.vector.leastsquares.GaussNewtonOptimizer;
import org.orekit.attitudes.FrameAlignedProvider;
import org.orekit.attitudes.LofOffset;
import org.orekit.bodies.CelestialBodyFactory;
import org.orekit.bodies.JPLEphemeridesLoader;
import org.orekit.bodies.JPLEphemeridesLoader.EphemerisType;
import org.orekit.bodies.OneAxisEllipsoid;
import org.orekit.data.DataContext;
import org.orekit.data.DirectoryCrawler;
import org.orekit.estimation.leastsquares.BatchLSEstimator;
import org.orekit.estimation.measurements.ObservableSatellite;
import org.orekit.estimation.measurements.Position;
import org.orekit.forces.ForceModel;
import org.orekit.forces.empirical.AccelerationModel;
import org.orekit.forces.empirical.ParametricAcceleration;
import org.orekit.forces.empirical.PolynomialAccelerationModel;
import org.orekit.forces.gravity.HolmesFeatherstoneAttractionModel;
import org.orekit.forces.gravity.NewtonianAttraction;
import org.orekit.forces.gravity.Relativity;
import org.orekit.forces.gravity.ThirdBodyAttraction;
import org.orekit.forces.gravity.potential.GravityFieldFactory;
import org.orekit.forces.gravity.potential.NormalizedSphericalHarmonicsProvider;
import org.orekit.forces.gravity.potential.TideSystem;
import org.orekit.forces.radiation.ECOM2;
import org.orekit.forces.radiation.IsotropicRadiationSingleCoefficient;
import org.orekit.forces.radiation.SolarRadiationPressure;
import org.orekit.orbits.CartesianOrbit;
import org.orekit.orbits.PositionAngleType;
import org.orekit.propagation.Propagator;
import org.orekit.propagation.SpacecraftState;
import org.orekit.propagation.FieldSpacecraftState;
import org.orekit.propagation.events.FieldEclipseDetector;
import org.orekit.propagation.conversion.DormandPrince853IntegratorBuilder;
import org.orekit.propagation.conversion.NumericalPropagatorBuilder;
import org.orekit.time.AbsoluteDate;
import org.orekit.time.FieldAbsoluteDate;
import org.orekit.time.TimeScale;
import org.orekit.time.TimeOffset;
import org.orekit.time.TimeScalesFactory;
import org.orekit.utils.Constants;
import org.orekit.utils.DerivativeStateUtils;
import org.orekit.utils.ExtendedPositionProvider;
import org.orekit.utils.IERSConventions;
import org.orekit.utils.ParameterDriver;
import org.orekit.utils.PVCoordinates;
import org.orekit.utils.TimeStampedPVCoordinates;

public final class OrbitParameterOracle {

    // sidereon-core constants (src/astro/constants.rs), SI units.
    static final double GM_EARTH = 398_600.4418e9;
    static final double RE_EARTH = 6_378.137 * 1000.0;
    static final double[] J = {0.0, 0.0, 1.082_626_68e-3, -2.532_656_485_332_235_5e-6,
        -1.619_621_591_367e-6, -2.272_960_828_686_982e-7, 5.406_812_391_070_848e-7};
    static final double GM_SUN = 132_712_440_041.939_38 * 1.0e9;
    static final double GM_MOON = 4_902.800_066e9;
    static final double AU_M = 149_597_870.700 * 1000.0;
    static final double SOLAR_PRESSURE = 4.56e-6;
    static final double MEAN_EARTH_RADIUS = 6_371.0 * 1000.0;
    static final double MONTENBRUCK_AU_M = 149_597_870_691.0;
    static final double WGS84_A_M = 6_378.137 * 1000.0;
    static final double DEG_TO_RAD = Math.PI / 180.0;
    static final double ARCSEC_TO_RAD = 4.848_136_811_095_359_935_899_141e-6;
    static final double DAYS_PER_JULIAN_CENTURY = 36_525.0;
    static final double SECONDS_PER_DAY = 86_400.0;

    static final double AREA_TO_MASS = 0.02;
    static final double CR_START = 1.0;
    static final double SIGMA_M = 1.0;
    static final double POSITION_TOLERANCE_M = 1.0e-6;
    static final double CONVERGENCE_THRESHOLD = 1.0e-3;
    static final double MIN_STEP_S = 1.0e-3;
    static final double MAX_STEP_S = 300.0;
    static final double ORBIT_POSITION_SCALE_M = 1.0e-3;
    static final double QR_THRESHOLD = 1.0e-11;
    static final double COVARIANCE_THRESHOLD = 1.0e-14;
    static final double WEIGHT = 1.0;
    static final int MAX_ITERATIONS = 40;
    static final int MAX_EVALUATIONS = 80;
    static final String CR_DRIVER = "reflection coefficient";

    static final String[] AXES = {"radial", "along", "cross"};
    static final Vector3D[] QSW = {Vector3D.PLUS_I, Vector3D.PLUS_J, Vector3D.PLUS_K};

    private OrbitParameterOracle() {}

    public static void main(String[] args) throws IOException {
        Locale.setDefault(Locale.ROOT);
        if (args.length > 4 && args[4].equals("--strict-math")) {
            writeStrictMath();
            return;
        }
        if (args.length > 4 && args[4].equals("--hipparchus-dp853")) {
            writeHipparchusDp853(args[1]);
            return;
        }
        DataContext.getDefault().getDataProvidersManager()
            .addProvider(new DirectoryCrawler(new File(args[0])));
        String provenance = args[1];
        String sp3Path = args[2];
        String satellite = args[3];

        Frame gcrf = FramesFactory.getGCRF();
        Frame itrf = FramesFactory.getITRF(IERSConventions.IERS_2010, false);
        TimeScale gps = TimeScalesFactory.getGPS();
        List<Sample> samples = readSp3(sp3Path, satellite, gps);
        AbsoluteDate t0 = samples.get(0).date;
        TimeScale utc = TimeScalesFactory.getUTC();
        int firstMjd = t0.getComponents(utc).getDate().getMJD() - 1;
        EOPHistory eop = FramesFactory.getEOPHistory(IERSConventions.IERS_2010, true);
        List<EOPEntry> entries = eop.getEntries().stream()
            .filter(e -> e.getMjd() >= firstMjd && e.getMjd() <= firstMjd + 4)
            .toList();
        Frame rawItrf = rawFrame(entries, gcrf);
        List<Sample> interpolatingSamples = new ArrayList<>();
        for (Sample sample : samples) {
            Sample interpolating = new Sample(sample.date, sample.itrf);
            interpolating.gcrf = itrf.getStaticTransformTo(gcrf, sample.date)
                .transformPosition(sample.itrf);
            interpolatingSamples.add(interpolating);
            sample.gcrf = FramesFactory.getNonInterpolatingTransform(rawItrf, gcrf, sample.date)
                .transformPosition(sample.itrf);
        }
        List<String> modes = Arrays.asList(args).subList(4, args.length);
        boolean stateOnly = modes.contains("--state-only");
        boolean useDe440 = modes.contains("--de440");
        ExtendedPositionProvider sun;
        ExtendedPositionProvider moon;
        if (stateOnly && useDe440) {
            String kernel = "lnxp1990\\.440";
            sun = new JPLEphemeridesLoader(kernel, EphemerisType.SUN)
                .loadCelestialBody(CelestialBodyFactory.SUN);
            moon = new JPLEphemeridesLoader(kernel, EphemerisType.MOON)
                .loadCelestialBody(CelestialBodyFactory.MOON);
        } else {
            sun = useDe440 ? CelestialBodyFactory.getSun() : new SeriesBody(false, gcrf);
            moon = useDe440 ? CelestialBodyFactory.getMoon() : new SeriesBody(true, gcrf);
        }
        OneAxisEllipsoid shadowBody = new OneAxisEllipsoid(MEAN_EARTH_RADIUS, 0.0, gcrf);

        Vector3D guessPositionKm = divideBy1000(samples.get(0).gcrf);
        Vector3D guessVelocityKmS = divideBy1000(lagrangeVelocity(samples, 9));
        CartesianOrbit guess = orbit(t0, guessPositionKm, guessVelocityKmS, gcrf);
        Vector3D guessVelocity = guess.getPVCoordinates().getVelocity();

        // The arc must stay in sunlight: both shadow models then give 1.
        SolarRadiationPressure lightingCheck = new SolarRadiationPressure(AU_M, SOLAR_PRESSURE, sun,
            shadowBody, new IsotropicRadiationSingleCoefficient(AREA_TO_MASS, CR_START));
        for (Sample sample : samples) {
            SpacecraftState state = new SpacecraftState(new CartesianOrbit(
                new TimeStampedPVCoordinates(sample.date, sample.gcrf, guessVelocity), gcrf,
                GM_EARTH));
            double ratio = lightingCheck.getLightingRatio(state);
            if (ratio != 1.0) {
                throw new IllegalStateException("satellite in shadow at " + sample.date
                    + ": lighting ratio " + ratio);
            }
        }

        StringBuilder out = new StringBuilder();
        if (useDe440 && !stateOnly) {
            runCase(out, "state_cr_de440", new String[] {"srp.cr"}, guess, samples,
                gcrf, sun, moon, shadowBody, t0, -1, 0, 1.0e-5);
            System.out.println(out.toString().trim());
            return;
        }
        out.append("{\n");
        out.append("  \"_source\": ").append(provenance).append(",\n");
        out.append("  \"sp3\": ").append(quote(new File(sp3Path).getName())).append(",\n");
        out.append("  \"satellite\": ").append(quote(satellite)).append(",\n");
        out.append("  \"force_model\": {\"gm_earth_m3_s2\": ").append(bits(GM_EARTH))
            .append(", \"re_earth_m\": ").append(bits(RE_EARTH))
            .append(", \"zonal_degrees\": [2, 3, 4, 5, 6]")
            .append(", \"gm_sun_m3_s2\": ").append(bits(GM_SUN))
            .append(", \"gm_moon_m3_s2\": ").append(bits(GM_MOON));
        if (!stateOnly) {
            out.append(", \"srp_pressure_n_m2\": ").append(bits(SOLAR_PRESSURE))
                .append(", \"srp_reference_distance_m\": ").append(bits(AU_M))
                .append(", \"area_to_mass_m2_kg\": ").append(bits(AREA_TO_MASS))
                .append(", \"cr_start\": ").append(bits(CR_START));
        }
        out.append(", \"relativity\": true},\n");
        out.append("  \"estimator\": {\"optimizer\": \"GaussNewtonOptimizer(QRDecomposer, false)\"")
            .append(", \"integrator\": \"DormandPrince853\"")
            .append(", \"position_tolerance_m\": ").append(bits(POSITION_TOLERANCE_M))
            .append(", \"min_step_s\": ").append(bits(MIN_STEP_S))
            .append(", \"max_step_s\": ").append(bits(MAX_STEP_S))
            .append(", \"orbit_position_scale_m\": ").append(bits(ORBIT_POSITION_SCALE_M))
            .append(", \"qr_threshold\": ").append(bits(QR_THRESHOLD))
            .append(", \"covariance_threshold\": ").append(bits(COVARIANCE_THRESHOLD))
            .append(", \"sigma_m\": ").append(bits(SIGMA_M))
            .append(", \"base_weight\": ").append(bits(WEIGHT))
            .append(", \"max_iterations\": ").append(MAX_ITERATIONS)
            .append(", \"max_evaluations\": ").append(MAX_EVALUATIONS)
            .append(", \"parameters_convergence_threshold\": ").append(bits(CONVERGENCE_THRESHOLD))
            .append("},\n");
        var initialEpoch = t0.accurateDurationFrom(AbsoluteDate.J2000_EPOCH);
        out.append("  \"initial_epoch_tt\": {\"seconds\": ").append(initialEpoch.getSeconds())
            .append(", \"attoseconds\": ").append(initialEpoch.getAttoSeconds()).append("},\n");

        out.append("  \"earth_orientation\": [\n");
        for (EOPEntry entry : entries) {
            int mjd = entry.getMjd();
            out.append("    {\"mjd_utc\": ").append(mjd)
                .append(", \"xp_arcsec\": ").append(bits(entry.getX() / Constants.ARC_SECONDS_TO_RADIANS))
                .append(", \"xp_rad\": ").append(bits(poleRadians(entry.getX())))
                .append(", \"yp_arcsec\": ").append(bits(entry.getY() / Constants.ARC_SECONDS_TO_RADIANS))
                .append(", \"yp_rad\": ").append(bits(poleRadians(entry.getY())))
                .append(", \"ut1_minus_utc_s\": ").append(bits(entry.getUT1MinusUTC()))
                .append(", \"lod_s\": ").append(bits(entry.getLOD()))
                .append(", \"dx_arcsec\": ").append(bits(entry.getDx() / Constants.ARC_SECONDS_TO_RADIANS))
                .append(", \"dx_rad\": ").append(bits(poleRadians(entry.getDx())))
                .append(", \"dy_arcsec\": ").append(bits(entry.getDy() / Constants.ARC_SECONDS_TO_RADIANS))
                .append(", \"dy_rad\": ").append(bits(poleRadians(entry.getDy())))
                .append(", \"x_rate_rad_s\": ").append(bits(entry.getXRate()))
                .append(", \"y_rate_rad_s\": ").append(bits(entry.getYRate()))
                .append("}").append(mjd < firstMjd + 4 ? ",\n" : "\n");
        }
        out.append("  ],\n");

        if (stateOnly) {
            out.append("  \"initial_guess\": ");
            writeGuess(out, guessPositionKm, guessVelocityKmS);
            out.append(",\n  \"state_only\": ");
            runCase(out, "state_only", new String[0], guess, samples, gcrf, sun, moon,
                shadowBody, t0, -2, 0, null);
            out.append("\n}\n");
            System.out.print(out);
            return;
        }
        out.append("  \"observations\": ");
        writeObservations(out, samples, gps, t0);
        out.append(",\n  \"interpolating_observations\": ");
        writeObservations(out, interpolatingSamples, gps, t0);
        out.append(",\n  \"initial_guess\": ");
        writeGuess(out, guessPositionKm, guessVelocityKmS);
        out.append(",\n");

        // Body positions and individual accelerations at the initial guess.
        out.append("  \"bodies\": [\n");
        for (int i = 0; i < samples.size(); i += 96) {
            AbsoluteDate date = samples.get(i).date;
            out.append("    {\"tt_j2000_s\": ").append(bits(ttSeconds(date)))
                .append(", \"sun_m\": ").append(vector(sun.getPosition(date, gcrf)))
                .append(", \"moon_m\": ").append(vector(moon.getPosition(date, gcrf)))
                .append("},\n");
        }
        out.setLength(out.length() - 2);
        out.append("\n  ],\n");
        SpacecraftState guessState = new SpacecraftState(guess).withMass(1.0);
        Map<String, ForceModel> forces = new LinkedHashMap<>();
        forces.put("central", new NewtonianAttraction(GM_EARTH));
        forces.put("zonal", zonal(gcrf));
        forces.put("sun", new ThirdBodyAttraction(sun, "Sun", GM_SUN));
        forces.put("moon", new ThirdBodyAttraction(moon, "Moon", GM_MOON));
        forces.put("srp_unit_cr", new SolarRadiationPressure(AU_M, SOLAR_PRESSURE, sun, shadowBody,
            new IsotropicRadiationSingleCoefficient(AREA_TO_MASS, 1.0)));
        forces.put("relativity", new Relativity(GM_EARTH));
        for (int axis = 0; axis < 3; axis++) {
            forces.put("empirical." + AXES[axis] + ".constant", constant(gcrf, axis, t0, 1.0e-9));
            forces.put("empirical." + AXES[axis] + ".cos", harmonic(gcrf, axis, true, 1.0e-9));
            forces.put("empirical." + AXES[axis] + ".sin", harmonic(gcrf, axis, false, 1.0e-9));
        }
        ECOM2 guessEcom2 = new ECOM2(2, 1, 0.0, sun, MEAN_EARTH_RADIUS);
        double[] guessEcom2Params = {
            -1.0e-9, 3.0e-10, -4.0e-10,
            -1.0e-7, 2.0e-9, 1.0e-10, -5.0e-10, 2.0e-10,
            5.0e-10
        };
        for (int k = 0; k < guessEcom2Params.length; k++) {
            guessEcom2.getParametersDrivers().get(k).setValue(guessEcom2Params[k]);
        }
        forces.put("ecom2_d4b1", guessEcom2);
        out.append("  \"accelerations_at_guess_m_s2\": ");
        writeAccelerations(out, forces, guessState);
        out.append(",\n  \"release_acceleration_guess\": ");
        Vector3D releasePosition = interpolatingSamples.get(0).gcrf;
        Vector3D releaseVelocity = lagrangeVelocity(interpolatingSamples, 9);
        writeGuess(out, divideBy1000(releasePosition), divideBy1000(releaseVelocity));
        SpacecraftState releaseGuess = new SpacecraftState(new CartesianOrbit(
            new TimeStampedPVCoordinates(t0, releasePosition, releaseVelocity), gcrf, GM_EARTH));
        forces.put("sun", new ThirdBodyAttraction(sun, "Sun", 132_712_440_041.939_38e9));
        out.append(",\n  \"release_acceleration_reference_m_s2\": ");
        writeAccelerations(out, forces, releaseGuess.withMass(1.0));
        out.append(",\n");

        String[][] cases = {
            {"state_cr", "srp.cr"},
            {"state_cr_rtn_constant", "srp.cr", "empirical.radial.constant",
                "empirical.along.constant", "empirical.cross.constant"},
            {"state_rtn_once_per_rev", "empirical.radial.constant", "empirical.radial.cos",
                "empirical.radial.sin", "empirical.along.constant", "empirical.along.cos",
                "empirical.along.sin", "empirical.cross.constant", "empirical.cross.cos",
                "empirical.cross.sin"},
            {"state_ecom2_d0b0", "ecom2.b0", "ecom2.d0", "ecom2.y0"},
            {"state_ecom2_d2b1", "ecom2.b0", "ecom2.b1c", "ecom2.b1s",
                "ecom2.d0", "ecom2.d2c", "ecom2.d2s", "ecom2.y0"},
            {"state_ecom2_d4b1", "ecom2.b0", "ecom2.b1c", "ecom2.b1s",
                "ecom2.d0", "ecom2.d2c", "ecom2.d4c", "ecom2.d2s", "ecom2.d4s", "ecom2.y0"},
            {"state_mixed_empirical", "empirical.cross.sin", "ecom2.y0", "empirical.along.constant",
                "ecom2.b0", "empirical.along.cos", "ecom2.d0"},
            {"state_cr_default_scales", "srp.cr", "empirical.cross.constant"},
        };
        int[][] degrees = {{-1, 0}, {-1, 0}, {-1, 0}, {0, 0}, {1, 1}, {2, 1}, {0, 0}, {-1, 0}};
        out.append("  \"cases\": [\n");
        for (int c = 0; c < cases.length; c++) {
            String[] estimated = Arrays.copyOfRange(cases[c], 1, cases[c].length);
            runCase(out, cases[c][0], estimated, guess, samples, gcrf, sun, moon, shadowBody, t0,
                degrees[c][0], degrees[c][1], c >= 6 ? null : 1.0e-5);
            out.append(c + 1 < cases.length ? ",\n" : "\n");
        }
        out.append("  ],\n  \"default_case\": ");
        runCase(out, "default_options", new String[] {}, guess, samples, gcrf, sun, moon,
            shadowBody, t0, -2, 0, null);
        out.append(",\n  \"default_case_de440\": ");
        runCase(out, "default_options_de440", new String[] {}, guess, samples, gcrf,
            CelestialBodyFactory.getSun(), CelestialBodyFactory.getMoon(), shadowBody, t0,
            -2, 0, null);
        out.append(",\n  \"interpolating_case\": ");
        runCase(out, "interpolating_state_cr", new String[] {"srp.cr"}, guess, interpolatingSamples,
            gcrf, sun, moon, shadowBody, t0, -1, 0, 1.0e-5);
        out.append(",\n  \"eclipse\": ");
        writeEclipse(out, "state_cr_penumbra", t0, gps, gcrf, sun, moon, shadowBody, false, AREA_TO_MASS, false);
        out.append(",\n  \"shadow_crossings\": ");
        writeEclipse(out, "state_cr_shadow_crossings", t0, gps, gcrf, sun, moon,
            shadowBody, true, AREA_TO_MASS, false);
        out.append(",\n  \"shadow_crossings_de440\": ");
        writeEclipse(out, "state_cr_shadow_crossings_de440", t0, gps, gcrf,
            CelestialBodyFactory.getSun(), CelestialBodyFactory.getMoon(), shadowBody, true, AREA_TO_MASS, false);
        out.append(",\n  \"shadow_crossings_de440_high_srp\": ");
        writeEclipse(out, "state_cr_shadow_crossings_de440_high_srp", t0, gps, gcrf,
            CelestialBodyFactory.getSun(), CelestialBodyFactory.getMoon(), shadowBody, true, 5.0, true);
        out.append(",\n  \"switch_evaluate_g_de440\": ");
        writeSwitchEvaluateG(out, t0, gcrf, CelestialBodyFactory.getSun(), shadowBody);
        out.append("\n}\n");
        System.out.print(out);
    }

    static void writeAccelerations(StringBuilder out, Map<String, ForceModel> forces,
                                   SpacecraftState state) {
        out.append("{\n");
        int written = 0;
        for (Map.Entry<String, ForceModel> entry : forces.entrySet()) {
            ForceModel model = entry.getValue();
            Vector3D acceleration = model.acceleration(state, model.getParameters(state.getDate()));
            out.append("    ").append(quote(entry.getKey())).append(": ").append(vector(acceleration))
                .append(++written < forces.size() ? ",\n" : "\n");
        }
        out.append("  }");
    }

    static void writeStrictMath() {
        List<Long> inputs = new ArrayList<>(List.of(0x400921fa00000000L, 0x413921fbffffffffL,
            0x413921fc00000000L, 0x413921fc00000001L, 0x434921fb54442d18L, 0x5fe921fb54442d18L,
            0x7fefffffffffffffL));
        for (long exponent = 1044; exponent < 2047; exponent += 11) {
            inputs.add(exponent << 52);
            inputs.add((exponent << 52) | 0x0008bd01843322a3L);
        }
        StringBuilder out = new StringBuilder("[\n");
        for (long magnitude : inputs) {
            for (long input : new long[] {magnitude, magnitude | Long.MIN_VALUE}) {
                double x = Double.longBitsToDouble(input);
                out.append("  [").append(bits(x)).append(", ").append(bits(StrictMath.sin(x)))
                    .append(", ").append(bits(StrictMath.cos(x))).append("],\n");
            }
        }
        out.setLength(out.length() - 2);
        System.out.println(out.append("\n]"));
    }

    static void writeHipparchusDp853(String provenance) {
        StringBuilder out = new StringBuilder("{\n  \"provenance\": ");
        out.append(provenance).append(",\n  \"dense_cases\": [\n");
        double[] starts = {1.5, 8.0};
        double[][] times = {
            {1.51, 1.62, 2.31, 5.74, 8.0},
            {7.99, 7.88, 7.19, 3.76, 1.5}
        };
        for (int c = 0; c < 2; c++) {
            final int[] evals = {0};
            DormandPrince853Integrator integ = new DormandPrince853Integrator(
                1.0e-6, 2.0, new double[] {1.0e-10, 2.0e-11}, new double[] {2.0e-12, 1.0e-11});
            ExpandableODE ode = new ExpandableODE(new OrdinaryDifferentialEquation() {
                public int getDimension() {
                    return 2;
                }
                public double[] computeDerivatives(double t, double[] y) {
                    evals[0]++;
                    return new double[] {y[1], -7.0 * y[0] + 0.25 * t};
                }
            });
            ode.addSecondaryEquations(new SecondaryODE() {
                public int getDimension() {
                    return 1;
                }
                public double[] computeDerivatives(double t, double[] primary, double[] primaryDot,
                                                   double[] secondary) {
                    return new double[] {primary[0] * primary[0]};
                }
            });
            DenseOutputModel model = new DenseOutputModel();
            integ.addStepHandler(model);
            integ.integrate(ode,
                new ODEState(starts[c], new double[] {1.25, -0.125}, new double[][] {{0.0}}),
                times[c][4]);
            out.append("    {\"start\": ").append(bits(starts[c]))
                .append(", \"evaluations\": ").append(evals[0])
                .append(", \"times\": [");
            for (int i = 0; i < times[c].length; i++) {
                out.append(i == 0 ? "" : ", ").append(bits(times[c][i]));
            }
            out.append("], \"states\": [\n");
            for (int i = 0; i < times[c].length; i++) {
                ODEStateAndDerivative s = model.getInterpolatedState(times[c][i]);
                double[] p = s.getPrimaryState();
                double[] sec = s.getSecondaryState(1);
                out.append("      [").append(bits(p[0])).append(", ").append(bits(p[1]))
                    .append(", ").append(bits(sec[0])).append("]")
                    .append(i + 1 < times[c].length ? ",\n" : "\n");
            }
            out.append("    ]}").append(c == 0 ? ",\n" : "\n");
        }
        out.append("  ],\n  \"one_ulp_returns\": [");
        ExpandableODE dummy = new ExpandableODE(new OrdinaryDifferentialEquation() {
            public int getDimension() {
                return 1;
            }
            public double[] computeDerivatives(double t, double[] y) {
                return new double[] {0.0};
            }
        });
        double start = 1.0;
        double[] ends = {start, Double.longBitsToDouble(Double.doubleToRawLongBits(start) + 1)};
        for (int i = 0; i < ends.length; i++) {
            ODEStateAndDerivative prev = new ODEStateAndDerivative(start, new double[] {1.0}, new double[] {0.0});
            ODEStateAndDerivative curr = new ODEStateAndDerivative(ends[i], new double[] {2.0}, new double[] {0.0});
            DormandPrince853StateInterpolator interp = new DormandPrince853StateInterpolator(
                true, new double[16][1], prev, curr, prev, curr, dummy.getMapper());
            double got = interp.getInterpolatedState(start).getPrimaryState()[0];
            out.append(i == 0 ? "" : ", ").append("{\"end\": ").append(bits(ends[i]))
                .append(", \"state\": ").append(bits(got)).append("}");
        }
        out.append("]\n}\n");
        System.out.print(out);
    }

    static void writeSwitchEvaluateG(StringBuilder out, AbsoluteDate date, Frame gcrf,
                                     ExtendedPositionProvider sun, OneAxisEllipsoid shadowBody) {
        AbsoluteDate t0 = date.shiftedBy(new TimeOffset(0, 123456789000000000L));
        var tt = t0.accurateDurationFrom(AbsoluteDate.J2000_EPOCH);
        Vector3D s = sun.getPosition(t0, gcrf).normalize();
        Vector3D o = s.orthogonal();
        Vector3D tan = Vector3D.crossProduct(s, o).normalize();
        Vector3D pos = new Vector3D(-26_000_000.0, s, 6_371_000.0, o);
        Vector3D vel = new Vector3D(-1_200.0, s, 4_200.0, tan);
        Vector3D acc = pos.scalarMultiply(-GM_EARTH / (pos.getNormSq() * pos.getNorm()))
            .add(new Vector3D(1.0e-4, -2.0e-4, 3.0e-4));
        CartesianOrbit orbit = new CartesianOrbit(new TimeStampedPVCoordinates(t0, pos, vel, acc), gcrf, GM_EARTH);
        SpacecraftState state = new SpacecraftState(
            orbit, FrameAlignedProvider.of(gcrf).getAttitude(orbit, t0, gcrf)).withMass(1.0);
        GradientField field = GradientField.getField(8);
        Gradient angularMargin = field.getZero().newInstance(1.0e-10);
        FieldEclipseDetector<Gradient> umbra = new FieldEclipseDetector<>(
            field, sun, Constants.SUN_RADIUS, shadowBody).withUmbra().withMargin(angularMargin.negate());
        FieldEclipseDetector<Gradient> penumbra = new FieldEclipseDetector<>(
            field, sun, Constants.SUN_RADIUS, shadowBody).withPenumbra().withMargin(angularMargin);
        out.append("{\"tt_seconds\": ").append(tt.getSeconds())
            .append(", \"tt_attoseconds\": ").append(tt.getAttoSeconds())
            .append(", \"position_m\": ").append(vector(pos))
            .append(", \"velocity_m_s\": ").append(vector(vel))
            .append(", \"acceleration_m_s2\": ").append(vector(acc))
            .append(", \"evaluations\": [\n");
        boolean[] dirs = {true, false};
        for (int d = 0; d < dirs.length; d++) {
            boolean forward = dirs[d];
            Gradient time = Gradient.variable(8, 7, 0.0);
            if (!forward) {
                time = time.negate();
            }
            FieldSpacecraftState<Gradient> fState = DerivativeStateUtils
                .buildSpacecraftStateGradient(field, state, FrameAlignedProvider.of(gcrf))
                .shiftedBy(time);
            FieldVector3D<Gradient> fSun = sun.getPosition(fState.getDate(), gcrf);
            FieldVector3D<Gradient> fPos = fState.getPosition();
            Gradient gu = umbra.g(fState);
            Gradient gp = penumbra.g(fState);
            out.append("    {\"forward\": ").append(forward)
                .append(", \"sun_grad7\": [").append(bits(fSun.getX().getPartialDerivative(7)))
                .append(", ").append(bits(fSun.getY().getPartialDerivative(7)))
                .append(", ").append(bits(fSun.getZ().getPartialDerivative(7))).append("]")
                .append(", \"shifted_pos_value\": [").append(bits(fPos.getX().getValue()))
                .append(", ").append(bits(fPos.getY().getValue()))
                .append(", ").append(bits(fPos.getZ().getValue())).append("]")
                .append(", \"umbra_value\": ").append(bits(gu.getValue()))
                .append(", \"umbra_grad\": [");
            for (int i = 0; i < 8; i++) {
                out.append(i == 0 ? "" : ", ").append(bits(gu.getPartialDerivative(i)));
            }
            out.append("], \"penumbra_value\": ").append(bits(gp.getValue()))
                .append(", \"penumbra_grad\": [");
            for (int i = 0; i < 8; i++) {
                out.append(i == 0 ? "" : ", ").append(bits(gp.getPartialDerivative(i)));
            }
            out.append("]}").append(d + 1 < dirs.length ? ",\n" : "\n");
        }
        out.append("  ]}");
    }

    static double poleRadians(double radians) {
        double arcseconds = radians / Constants.ARC_SECONDS_TO_RADIANS;
        return Constants.ARC_SECONDS_TO_RADIANS * arcseconds;
    }

    static Frame rawFrame(List<EOPEntry> entries, Frame gcrf) {
        List<EOPEntry> converted = entries.stream().map(e -> new EOPEntry(
            e.getMjd(), e.getUT1MinusUTC(), e.getLOD(), poleRadians(e.getX()), poleRadians(e.getY()),
            e.getXRate(), e.getYRate(), e.getDdPsi(), e.getDdEps(), poleRadians(e.getDx()),
            poleRadians(e.getDy()), e.getITRFType(), e.getDate(), e.getEopDataType())).toList();
        EOPHistory history = new EOPHistory(IERSConventions.IERS_2010, 3, converted, false,
            TimeScalesFactory.getTimeScales()).getEOPHistoryWithoutCachedTidalCorrection();
        Frame cirf = new Frame(gcrf, new CIRFProvider(history), "CIRF", true);
        Frame tirf = new Frame(cirf, new TIRFProvider(history, TimeScalesFactory.getUT1(history)), "TIRF");
        return new Frame(tirf, new ITRFProvider(history), "ITRF");
    }

    static Vector3D divideBy1000(Vector3D vector) {
        return new Vector3D(vector.getX() / 1000.0, vector.getY() / 1000.0, vector.getZ() / 1000.0);
    }

    static CartesianOrbit orbit(AbsoluteDate date, Vector3D positionKm, Vector3D velocityKmS, Frame frame) {
        return new CartesianOrbit(new TimeStampedPVCoordinates(date,
            positionKm.scalarMultiply(1000.0), velocityKmS.scalarMultiply(1000.0)), frame, GM_EARTH);
    }

    static void writeGuess(StringBuilder out, Vector3D positionKm, Vector3D velocityKmS) {
        out.append("{\"position_km\": ").append(vector(positionKm))
            .append(", \"velocity_km_s\": ").append(vector(velocityKmS)).append("}");
    }

    static void writeObservations(StringBuilder out, List<Sample> samples, TimeScale gps, AbsoluteDate t0) {
        out.append("[\n");
        for (int i = 0; i < samples.size(); i++) {
            Sample sample = samples.get(i);
            var tt = sample.date.accurateDurationFrom(AbsoluteDate.J2000_EPOCH);
            out.append("    {\"gps\": ").append(quote(sample.date.toString(gps)))
                .append(", \"tt_seconds\": ").append(tt.getSeconds())
                .append(", \"tt_attoseconds\": ").append(tt.getAttoSeconds())
                .append(", \"elapsed_s\": ").append(bits(sample.date.durationFrom(t0)))
                .append(", \"itrf_m\": ").append(vector(sample.itrf))
                .append(", \"gcrf_m\": ").append(vector(sample.gcrf))
                .append("}").append(i + 1 < samples.size() ? ",\n" : "\n");
        }
        out.append("  ]");
    }

    static void writeEclipse(StringBuilder out, String name, AbsoluteDate date, TimeScale gps, Frame gcrf,
                             ExtendedPositionProvider sun, ExtendedPositionProvider moon,
                             OneAxisEllipsoid shadowBody, boolean crossings, double areaToMass,
                             boolean eccentric) {
        AbsoluteDate t0 = date.shiftedBy(new TimeOffset(0, 123456789000000000L));
        Vector3D towardSun = sun.getPosition(t0, gcrf).normalize();
        Vector3D offset = towardSun.orthogonal();
        Vector3D tangent = Vector3D.crossProduct(towardSun, offset).normalize();
        Vector3D positionKm = new Vector3D(-26000.0, towardSun, 6371.0, offset);
        Vector3D velocityKmS = tangent.scalarMultiply(3.8);
        if (crossings) {
            double angle = 0.45;
            positionKm = new Vector3D(-26_500.0 * StrictMath.cos(angle), towardSun,
                2_000.0, offset, -26_500.0 * StrictMath.sin(angle), tangent);
            velocityKmS = eccentric
                ? new Vector3D(-4.3 * StrictMath.sin(angle), towardSun,
                    0.35, offset, 4.3 * StrictMath.cos(angle), tangent)
                : new Vector3D(-3.8 * StrictMath.sin(angle), towardSun,
                    3.8 * StrictMath.cos(angle), tangent);
        }
        CartesianOrbit guess = orbit(t0, positionKm, velocityKmS, gcrf);
        NumericalPropagatorBuilder builder = new NumericalPropagatorBuilder(guess,
            new DormandPrince853IntegratorBuilder(MIN_STEP_S, MAX_STEP_S, POSITION_TOLERANCE_M),
            PositionAngleType.TRUE, ORBIT_POSITION_SCALE_M);
        builder.setMass(1.0);
        builder.addForceModel(zonal(gcrf));
        builder.addForceModel(new ThirdBodyAttraction(sun, "Sun", GM_SUN));
        builder.addForceModel(new ThirdBodyAttraction(moon, "Moon", GM_MOON));
        SolarRadiationPressure srp = new SolarRadiationPressure(AU_M, SOLAR_PRESSURE, sun,
            shadowBody, new IsotropicRadiationSingleCoefficient(areaToMass, CR_START));
        builder.addForceModel(srp);
        builder.addForceModel(new Relativity(GM_EARTH));
        Propagator propagator = builder.buildPropagator();
        List<Sample> samples = new ArrayList<>();
        double minimumRatio = 1.0;
        double maximumRatio = 0.0;
        List<Integer> phases = new ArrayList<>();
        for (int i = 0; i <= (crossings ? 90 : 12); i++) {
            AbsoluteDate time = t0.shiftedBy(new TimeOffset((crossings ? 60L : 10L) * i,
                10_000_007_000_000_000L * i + 1_000_000_000L * i * i));
            SpacecraftState state = propagator.propagate(time);
            Sample sample = new Sample(time, Vector3D.ZERO);
            sample.gcrf = state.getPosition();
            samples.add(sample);
            double ratio = srp.getLightingRatio(state);
            minimumRatio = Math.min(minimumRatio, ratio);
            maximumRatio = Math.max(maximumRatio, ratio);
            int phase = ratio == 0.0 ? 0 : ratio == 1.0 ? 2 : 1;
            if (phases.isEmpty() || phases.get(phases.size() - 1) != phase) {
                phases.add(phase);
            }
        }
        if (crossings && !phases.equals(List.of(2, 1, 0, 1, 2))) {
            throw new IllegalStateException("shadow phase sequence " + phases);
        }
        if (!crossings && !(minimumRatio > 0 && maximumRatio < 1)) {
            throw new IllegalStateException("penumbra arc leaves penumbra");
        }
        out.append("{\"initial_guess\": ");
        writeGuess(out, positionKm, velocityKmS);
        out.append(",\n  \"area_to_mass_m2_kg\": ").append(bits(areaToMass));
        out.append(",\n  \"observations\": ");
        writeObservations(out, samples, gps, t0);
        out.append(",\n  \"lighting_at_guess\": ")
            .append(bits(srp.getLightingRatio(new SpacecraftState(guess))));
        out.append(",\n  \"srp_at_guess_m_s2\": ")
            .append(vector(srp.acceleration(new SpacecraftState(guess).withMass(1), srp.getParameters(t0))));
        out.append(",\n  \"case\": ");
        runCase(out, name, new String[] {"srp.cr"}, guess, samples, gcrf, sun, moon,
            shadowBody, t0, -1, 0, crossings ? null : 1.0e-2, areaToMass);
        out.append("}");
    }

    static void runCase(StringBuilder out, String name, String[] estimated, CartesianOrbit guess,
                        List<Sample> samples, Frame gcrf, ExtendedPositionProvider sun, ExtendedPositionProvider moon,
                        OneAxisEllipsoid shadowBody, AbsoluteDate t0, int nD, int nB,
                        Double crScale) {
        runCase(out, name, estimated, guess, samples, gcrf, sun, moon, shadowBody, t0, nD, nB, crScale, AREA_TO_MASS);
    }

    static void runCase(StringBuilder out, String name, String[] estimated, CartesianOrbit guess,
                        List<Sample> samples, Frame gcrf, ExtendedPositionProvider sun, ExtendedPositionProvider moon,
                        OneAxisEllipsoid shadowBody, AbsoluteDate t0, int nD, int nB,
                        Double crScale, double areaToMass) {
        List<String> selected = Arrays.asList(estimated);
        NumericalPropagatorBuilder builder = new NumericalPropagatorBuilder(guess,
            new DormandPrince853IntegratorBuilder(MIN_STEP_S, MAX_STEP_S, POSITION_TOLERANCE_M),
            PositionAngleType.TRUE, ORBIT_POSITION_SCALE_M);
        builder.setMass(1.0);
        builder.addForceModel(zonal(gcrf));
        builder.addForceModel(new ThirdBodyAttraction(sun, "Sun", GM_SUN));
        builder.addForceModel(new ThirdBodyAttraction(moon, "Moon", GM_MOON));
        if (nD >= 0) {
            // The arc is verified above to stay in full sunlight at every epoch,
            // so Orekit's ECOM2 is used unchanged.
            ECOM2 ecom2 = new ECOM2(nD, nB, 0.0, sun, MEAN_EARTH_RADIUS);
            for (ParameterDriver driver : ecom2.getParametersDrivers()) {
                driver.setSelected(false);
            }
            builder.addForceModel(ecom2);
        } else if (nD == -1) {
            builder.addForceModel(new SolarRadiationPressure(AU_M, SOLAR_PRESSURE, sun, shadowBody,
                new IsotropicRadiationSingleCoefficient(areaToMass, CR_START)));
        }
        builder.addForceModel(new Relativity(GM_EARTH));
        for (int axis = 0; axis < 3; axis++) {
            if (selected.contains("empirical." + AXES[axis] + ".constant")) {
                builder.addForceModel(constant(gcrf, axis, t0, 0.0));
            }
            if (selected.contains("empirical." + AXES[axis] + ".cos")) {
                builder.addForceModel(harmonic(gcrf, axis, true, 0.0));
            }
            if (selected.contains("empirical." + AXES[axis] + ".sin")) {
                builder.addForceModel(harmonic(gcrf, axis, false, 0.0));
            }
        }
        // Scales: the normalized step that ends the iteration is
        // CONVERGENCE_THRESHOLD times these, 1 um in position, 1e-8 in C_R and
        // 1e-15 m/s^2 in an empirical acceleration, below 1e-5 of the formal
        // standard deviations and above the integration noise of the
        // estimates.
        for (ParameterDriver driver : builder.getPropagationParametersDrivers().getDrivers()) {
            String sidereonName = sidereonName(driver.getName());
            if (sidereonName != null && selected.contains(sidereonName)) {
                driver.setSelected(true);
                if (crScale != null) {
                    driver.setScale(sidereonName.equals("srp.cr") ? crScale : 1.0e-12);
                }
            }
        }

        BatchLSEstimator estimator = new BatchLSEstimator(
            new GaussNewtonOptimizer(new QRDecomposer(QR_THRESHOLD), false), builder);
        ObservableSatellite observable = new ObservableSatellite(0);
        for (Sample sample : samples) {
            estimator.addMeasurement(new Position(sample.date, sample.gcrf, SIGMA_M, WEIGHT, observable));
        }
        // Iteration log on standard error: RMS of the weighted residuals and
        // the estimated force parameters after each evaluation.
        double[] seedRms = new double[1];
        estimator.setObserver((iteration, evaluation, orbits, orbital, propagation, measurement,
                               provider, lsp) -> {
            if (iteration == 1) {
                seedRms[0] = FastMath.sqrt(lsp.getChiSquare() / samples.size()) * SIGMA_M / WEIGHT;
            }
            StringBuilder line = new StringBuilder(name).append(" iteration ").append(iteration)
                .append(" rms ").append(num(lsp.getRMS()));
            for (ParameterDriver driver : orbital.getDrivers()) {
                line.append(' ').append(driver.getName()).append('=').append(num(driver.getValue(t0)));
            }
            for (ParameterDriver driver : propagation.getDrivers()) {
                line.append(' ').append(sidereonName(driver.getName())).append('=')
                    .append(num(driver.getValue(t0)));
            }
            System.err.println(line);
        });
        estimator.setParametersConvergenceThreshold(CONVERGENCE_THRESHOLD);
        estimator.setMaxIterations(MAX_ITERATIONS);
        estimator.setMaxEvaluations(MAX_EVALUATIONS);
        Propagator[] estimatedPropagators = estimator.estimate();

        List<String> order = new ArrayList<>(Arrays.asList("x", "y", "z", "vx", "vy", "vz"));
        List<? extends ParameterDriver> propagationDrivers =
            estimator.getPropagatorParametersDrivers(true).getDrivers();
        Map<String, Double> values = new LinkedHashMap<>();
        for (ParameterDriver driver : propagationDrivers) {
            String sidereonName = sidereonName(driver.getName());
            order.add(sidereonName);
            values.put(sidereonName, driver.getValue(t0));
        }
        RealMatrix covariance = estimator.getPhysicalCovariances(COVARIANCE_THRESHOLD);
        RealMatrix correlation = new PearsonsCorrelation().covarianceToCorrelation(covariance);
        int m = 3 * samples.size();
        int n = order.size();
        double chiSquare = estimator.getOptimum().getChiSquare();
        double[] diagonal = IntStream.range(0, n)
            .mapToDouble(i -> covariance.getEntry(i, i)).toArray();
        var sigma = new ArrayRealVector(diagonal).map(FastMath::sqrt);
        // Fit-unit sigmas are computed from Orekit's physical covariance.
        double[] fitDiagonal = IntStream.range(0, n)
            .mapToDouble(i -> diagonal[i] / (fitUnits(order.get(i)) * fitUnits(order.get(i))))
            .toArray();
        var fitSigma = new ArrayRealVector(fitDiagonal).map(FastMath::sqrt);

        SpacecraftState initial = estimatedPropagators[0].getInitialState();
        PVCoordinates initialPv = initial.getPVCoordinates(gcrf);

        // RTN residuals and RMS are computed from Orekit's propagated states.
        // The residuals are observed minus computed in the QSW (RTN) frame.
        Propagator propagator = estimatedPropagators[0];
        double[] sumSquares = new double[3];
        StringBuilder residuals = new StringBuilder();
        for (int i = 0; i < samples.size(); i++) {
            Sample sample = samples.get(i);
            SpacecraftState state = propagator.propagate(sample.date);
            PVCoordinates pv = state.getPVCoordinates(gcrf);
            Vector3D difference = sample.gcrf.subtract(pv.getPosition());
            Vector3D radial = pv.getPosition().normalize();
            Vector3D cross = pv.getMomentum().normalize();
            Vector3D along = Vector3D.crossProduct(cross, radial);
            double[] rtn = {difference.dotProduct(radial), difference.dotProduct(along),
                difference.dotProduct(cross)};
            for (int k = 0; k < 3; k++) {
                sumSquares[k] += rtn[k] * rtn[k];
            }
            residuals.append("        [").append(bits(rtn[0])).append(", ").append(bits(rtn[1]))
                .append(", ").append(bits(rtn[2])).append("]")
                .append(i + 1 < samples.size() ? ",\n" : "\n");
        }

        out.append("    {\n");
        out.append("      \"name\": ").append(quote(name)).append(",\n");
        out.append("      \"estimated\": ").append(stringList(Arrays.asList(estimated))).append(",\n");
        if (crScale == null) {
            out.append("      \"default_driver_scales\": true,\n");
        }
        if (nD >= 0) {
            out.append("      \"ecom2\": {\"n_d\": ").append(nD)
                .append(", \"n_b\": ").append(nB).append("},\n");
        }
        out.append("      \"iterations\": ").append(estimator.getIterationsCount()).append(",\n");
        out.append("      \"evaluations\": ").append(estimator.getEvaluationsCount()).append(",\n");
        out.append("      \"initial_position_m\": ").append(vector(initialPv.getPosition())).append(",\n");
        out.append("      \"initial_velocity_m_s\": ").append(vector(initialPv.getVelocity())).append(",\n");
        out.append("      \"fit_initial_position_km\": ")
            .append(vector(divideBy1000(initialPv.getPosition()))).append(",\n");
        out.append("      \"fit_initial_velocity_km_s\": ")
            .append(vector(divideBy1000(initialPv.getVelocity()))).append(",\n");
        if (name.equals("state_only")) {
            if (!propagationDrivers.isEmpty()) {
                throw new IllegalStateException("unexpected force parameter");
            }
            double start = ttSeconds(t0);
            double end = ttSeconds(samples.get(samples.size() - 1).date);
            double variance = estimator.getOptimum().getReducedChiSquare(n + 1);
            out.append("      \"seed_rms_3d_m\": ").append(bits(seedRms[0])).append(",\n");
            out.append("      \"covariance\": ");
            writeCovariance(out, covariance, order, true, variance);
            out.append(",\n      \"ledger\": {\"n\": ").append(samples.size())
                .append(", \"start_tt_s\": ").append(bits(start))
                .append(", \"end_tt_s\": ").append(bits(end)).append(",\n");
            writeRtnRms(out, sumSquares, samples.size());
            out.append("\n      }\n    }");
            return;
        }
        out.append("      \"parameters\": {");
        int index = 0;
        for (Map.Entry<String, Double> entry : values.entrySet()) {
            out.append(index++ == 0 ? "" : ", ").append(quote(entry.getKey())).append(": ")
                .append(bits(entry.getValue()));
        }
        out.append("},\n");
        out.append("      \"fit_parameters\": {");
        index = 0;
        for (Map.Entry<String, Double> entry : values.entrySet()) {
            out.append(index++ == 0 ? "" : ", ").append(quote(entry.getKey())).append(": ")
                .append(bits(entry.getValue() / fitUnits(entry.getKey())));
        }
        out.append("},\n");
        out.append("      \"parameter_order\": ").append(stringList(order)).append(",\n");
        out.append("      \"drivers\": {");
        for (int k = 0; k < propagationDrivers.size(); k++) {
            ParameterDriver driver = propagationDrivers.get(k);
            out.append(k == 0 ? "" : ", ").append(quote(sidereonName(driver.getName())))
                .append(": {\"reference\": ").append(bits(driver.getReferenceValue()))
                .append(", \"scale\": ").append(bits(driver.getScale()))
                .append(", \"minimum\": ").append(bits(driver.getMinValue()))
                .append(", \"maximum\": ").append(bits(driver.getMaxValue())).append("}");
        }
        out.append("},\n");
        out.append("      \"formal_sigmas\": [");
        for (int k = 0; k < n; k++) {
            out.append(k == 0 ? "" : ", ").append(bits(sigma.getEntry(k)));
        }
        out.append("],\n");
        out.append("      \"formal_sigmas_fit_units\": [");
        for (int k = 0; k < n; k++) {
            out.append(k == 0 ? "" : ", ").append(bits(fitSigma.getEntry(k)));
        }
        out.append("],\n");
        out.append("      \"covariance_unscaled\": ");
        writeCovariance(out, covariance, order, false, 1.0);
        out.append(",\n      \"covariance_fit_units\": ");
        writeCovariance(out, covariance, order, true, 1.0);
        out.append(",\n");
        out.append("      \"correlation\": [\n");
        for (int row = 0; row < n; row++) {
            out.append("        [");
            for (int column = 0; column < n; column++) {
                out.append(column == 0 ? "" : ", ").append(bits(correlation.getEntry(row, column)));
            }
            out.append("]").append(row + 1 < n ? ",\n" : "\n");
        }
        out.append("      ],\n");
        out.append("      \"weighted_position_residuals\": [\n");
        double[] weightedResiduals = estimator.getOptimum().getResiduals().toArray();
        for (int i = 0; i < samples.size(); i++) {
            int k = 3 * i;
            out.append("        [").append(bits(weightedResiduals[k])).append(", ")
                .append(bits(weightedResiduals[k + 1])).append(", ")
                .append(bits(weightedResiduals[k + 2])).append("]")
                .append(i + 1 < samples.size() ? ",\n" : "\n");
        }
        out.append("      ],\n");
        out.append("      \"residual_components\": ").append(m).append(",\n");
        out.append("      \"chi_square\": ").append(bits(chiSquare)).append(",\n");
        out.append("      \"variance_factor\": ").append(bits(estimator.getOptimum().getReducedChiSquare(n + 1))).append(",\n");
        out.append("      \"rms_m\": ").append(bits(estimator.getOptimum().getRMS())).append(",\n");
        out.append("      \"seed_rms_3d_m\": ").append(bits(seedRms[0])).append(",\n");
        writeRtnRms(out, sumSquares, samples.size());
        out.append(",\n      \"rtn_residuals_m\": [\n").append(residuals).append("      ]\n");
        out.append("    }");
    }

    static void writeRtnRms(StringBuilder out, double[] sumSquares, int count) {
        out.append("      \"rtn_rms_3d_m\": ").append(bits(FastMath.sqrt(
            sumSquares[0] / count + sumSquares[1] / count + sumSquares[2] / count))).append(",\n");
        out.append("      \"rtn_rms_m\": [").append(bits(Math.sqrt(sumSquares[0] / count)))
            .append(", ").append(bits(Math.sqrt(sumSquares[1] / count)))
            .append(", ").append(bits(Math.sqrt(sumSquares[2] / count))).append("]");
    }

    static void writeCovariance(StringBuilder out, RealMatrix covariance, List<String> order,
                                boolean fitUnits, double varianceFactor) {
        int n = order.size();
        out.append("[\n");
        for (int row = 0; row < n; row++) {
            out.append("        [");
            for (int column = 0; column < n; column++) {
                double value = covariance.getEntry(row, column);
                if (fitUnits) {
                    value /= fitUnits(order.get(row)) * fitUnits(order.get(column));
                }
                out.append(column == 0 ? "" : ", ").append(bits(varianceFactor * value));
            }
            out.append("]").append(row + 1 < n ? ",\n" : "\n");
        }
        out.append("      ]");
    }

    static double fitUnits(String name) {
        return name.length() <= 2 || name.startsWith("empirical.") ? 1000.0 : 1.0;
    }

    /** The sidereon parameter name of an Orekit driver, or null for others. */
    static String sidereonName(String driver) {
        if (driver.equals(CR_DRIVER)) {
            return "srp.cr";
        }
        if (driver.startsWith("empirical.")) {
            return driver.endsWith("[0]") ? driver.substring(0, driver.length() - 3) : driver;
        }
        String ecomPrefix = ECOM2.ECOM_COEFFICIENT + " ";
        if (driver.startsWith(ecomPrefix)) {
            String suffix = driver.substring(ecomPrefix.length());
            if (suffix.equals("B0")) {
                return "ecom2.b0";
            }
            if (suffix.equals("D0")) {
                return "ecom2.d0";
            }
            if (suffix.equals("Y0")) {
                return "ecom2.y0";
            }
            if (suffix.startsWith("Bcos")) {
                int idx = Integer.parseInt(suffix.substring(4));
                return "ecom2.b" + (2 * idx + 1) + "c";
            }
            if (suffix.startsWith("Bsin")) {
                int idx = Integer.parseInt(suffix.substring(4));
                return "ecom2.b" + (2 * idx + 1) + "s";
            }
            if (suffix.startsWith("Dcos")) {
                int idx = Integer.parseInt(suffix.substring(4));
                return "ecom2.d" + (2 * idx + 2) + "c";
            }
            if (suffix.startsWith("Dsin")) {
                int idx = Integer.parseInt(suffix.substring(4));
                return "ecom2.d" + (2 * idx + 2) + "s";
            }
        }
        return null;
    }

    static HolmesFeatherstoneAttractionModel zonal(Frame gcrf) {
        double[][] c = new double[7][];
        double[][] s = new double[7][];
        for (int degree = 0; degree <= 6; degree++) {
            c[degree] = new double[degree + 1];
            s[degree] = new double[degree + 1];
            if (degree >= 2) {
                c[degree][0] = -J[degree] / Math.sqrt(2.0 * degree + 1.0);
            }
        }
        NormalizedSphericalHarmonicsProvider provider = GravityFieldFactory.getNormalizedProvider(
            RE_EARTH, GM_EARTH, TideSystem.TIDE_FREE, c, s);
        return new HolmesFeatherstoneAttractionModel(gcrf, provider);
    }

    static ParametricAcceleration constant(Frame gcrf, int axis, AbsoluteDate t0, double value) {
        PolynomialAccelerationModel model =
            new PolynomialAccelerationModel("empirical." + AXES[axis] + ".constant", t0, 0);
        model.getParametersDrivers().get(0).setValue(value);
        return new ParametricAcceleration(QSW[axis], new LofOffset(gcrf, LOFType.QSW), model);
    }

    static ParametricAcceleration harmonic(Frame gcrf, int axis, boolean cosine, double value) {
        ArgumentOfLatitudeHarmonic model = new ArgumentOfLatitudeHarmonic(
            "empirical." + AXES[axis] + (cosine ? ".cos" : ".sin"), cosine);
        model.getParametersDrivers().get(0).setValue(value);
        return new ParametricAcceleration(QSW[axis], new LofOffset(gcrf, LOFType.QSW), model);
    }

    /**
     * Signed amplitude {@code a cos u} or {@code a sin u}, with {@code u} the argument of
     * latitude from the ascending node on the equator of the propagation frame:
     * {@code cos u = r_hat . n}, {@code sin u = r_hat . (h_hat x n)},
     * {@code n = (z x h_hat) / |z x h_hat|}.
     */
    static final class ArgumentOfLatitudeHarmonic implements AccelerationModel {
        private final boolean cosine;
        private final ParameterDriver driver;

        ArgumentOfLatitudeHarmonic(String name, boolean cosine) {
            this.cosine = cosine;
            this.driver = new ParameterDriver(name, 0.0, 0x1.0p-20, Double.NEGATIVE_INFINITY,
                Double.POSITIVE_INFINITY);
        }

        @Override
        public List<ParameterDriver> getParametersDrivers() {
            return List.of(driver);
        }

        @Override
        public double signedAmplitude(SpacecraftState state, double[] parameters) {
            Vector3D r = state.getPosition();
            Vector3D h = r.crossProduct(state.getPVCoordinates().getVelocity()).normalize();
            Vector3D node = Vector3D.PLUS_K.crossProduct(h).normalize();
            Vector3D radial = r.normalize();
            double value = cosine ? radial.dotProduct(node) : radial.dotProduct(h.crossProduct(node));
            return parameters[0] * value;
        }

        @Override
        public <T extends CalculusFieldElement<T>> T signedAmplitude(FieldSpacecraftState<T> state,
                                                                      T[] parameters) {
            FieldVector3D<T> r = state.getPosition();
            FieldVector3D<T> h = r.crossProduct(state.getPVCoordinates().getVelocity()).normalize();
            FieldVector3D<T> z = FieldVector3D.getPlusK(r.getX().getField());
            FieldVector3D<T> node = z.crossProduct(h).normalize();
            FieldVector3D<T> radial = r.normalize();
            T value = cosine ? radial.dotProduct(node) : radial.dotProduct(h.crossProduct(node));
            return parameters[0].multiply(value);
        }
    }

    /** Portable libm 0.2.16 sine and cosine for the analytic series. */
    static final class PortableMath {
        static {
            System.load(System.getProperty("portable.math.library"));
        }

        private PortableMath() {}

        static native double sin(double x);

        static native double cos(double x);
    }

    /** Analytic Sun or Moon at TT, expressed in GCRF in metres. */
    static final class SeriesBody implements ExtendedPositionProvider {
        private final boolean moon;
        private final Frame gcrf;
        private final Frame mod;

        SeriesBody(boolean moon, Frame gcrf) {
            this.moon = moon;
            this.gcrf = gcrf;
            this.mod = FramesFactory.getMOD(IERSConventions.IERS_2010);
        }

        @Override
        public Vector3D getPosition(AbsoluteDate date, Frame frame) {
            double tt = ttFromTdbJ2000Seconds(tdbFromTtJ2000Seconds(ttSeconds(date)));
            double centuries = tt * (1.0 / (DAYS_PER_JULIAN_CENTURY * SECONDS_PER_DAY));
            Vector3D meanOfDate = new Vector3D(series(centuries, moon));
            AbsoluteDate rotationDate = AbsoluteDate.J2000_EPOCH.shiftedBy(tt);
            Vector3D position = mod.getTransformTo(gcrf, rotationDate).transformVector(meanOfDate);
            return frame == gcrf ? position
                : gcrf.getStaticTransformTo(frame, date).transformPosition(position);
        }

        @Override
        public TimeStampedPVCoordinates getPVCoordinates(AbsoluteDate date, Frame frame) {
            // Velocity by a central difference; none of the force models here
            // reads it.
            Vector3D velocity = getPosition(date.shiftedBy(1.0), frame)
                .subtract(getPosition(date.shiftedBy(-1.0), frame)).scalarMultiply(0.5);
            return new TimeStampedPVCoordinates(date, getPosition(date, frame), velocity);
        }

        @Override
        public <T extends CalculusFieldElement<T>> FieldVector3D<T> getPosition(
                FieldAbsoluteDate<T> date, Frame frame) {
            T ttSec = date.durationFrom(AbsoluteDate.J2000_EPOCH);
            T tt = ttFromTdbJ2000SecondsField(tdbFromTtJ2000SecondsField(ttSec));
            T centuries = tt.multiply(1.0 / (DAYS_PER_JULIAN_CENTURY * SECONDS_PER_DAY));
            T[] mean = seriesField(centuries, moon);
            FieldVector3D<T> meanOfDate = new FieldVector3D<>(mean[0], mean[1], mean[2]);
            FieldAbsoluteDate<T> rotationDate = FieldAbsoluteDate
                .getJ2000Epoch(date.getField())
                .shiftedBy(tt);
            FieldVector3D<T> position = mod.getTransformTo(gcrf, rotationDate).transformVector(meanOfDate);
            return frame == gcrf ? position
                : gcrf.getStaticTransformTo(frame, date).transformPosition(position);
        }
    }

    static <T extends CalculusFieldElement<T>> T sinField(T x) {
        double v = x.getReal();
        double s = StrictMath.sin(v);
        double c = StrictMath.cos(v);
        if (x instanceof org.hipparchus.analysis.differentiation.Gradient g) {
            @SuppressWarnings("unchecked")
            T out = (T) g.compose(s, c);
            return out;
        }
        return x.getAddendum().multiply(c).add(s);
    }

    static <T extends CalculusFieldElement<T>> T seriesSinField(T x) {
        double v = x.getReal();
        double s = PortableMath.sin(v);
        double c = PortableMath.cos(v);
        if (x instanceof org.hipparchus.analysis.differentiation.Gradient g) {
            @SuppressWarnings("unchecked")
            T out = (T) g.compose(s, c);
            return out;
        }
        return x.getAddendum().multiply(c).add(s);
    }

    static <T extends CalculusFieldElement<T>> T seriesCosField(T x) {
        double v = x.getReal();
        double s = PortableMath.sin(v);
        double c = PortableMath.cos(v);
        if (x instanceof org.hipparchus.analysis.differentiation.Gradient g) {
            @SuppressWarnings("unchecked")
            T out = (T) g.compose(c, -s);
            return out;
        }
        return x.getAddendum().multiply(-s).add(c);
    }

    static <T extends CalculusFieldElement<T>> T tdbMinusTtSeriesField(T t) {
        return sinField(t.multiply(628.3076).add(6.2401)).multiply(0.001657)
            .add(sinField(t.multiply(575.3385).add(4.2970)).multiply(0.000022))
            .add(sinField(t.multiply(1256.6152).add(6.1969)).multiply(0.000014))
            .add(sinField(t.multiply(606.9777).add(4.0212)).multiply(0.000005))
            .add(sinField(t.multiply(52.9691).add(0.4444)).multiply(0.000005))
            .add(sinField(t.multiply(21.3299).add(5.5431)).multiply(0.000002))
            .add(t.multiply(0.000010).multiply(sinField(t.multiply(628.3076).add(4.2490))));
    }

    static <T extends CalculusFieldElement<T>> T tdbMinusTtSecondsField(T ttSec) {
        return tdbMinusTtSeriesField(ttSec.divide(DAYS_PER_JULIAN_CENTURY * SECONDS_PER_DAY));
    }

    static <T extends CalculusFieldElement<T>> T tdbFromTtJ2000SecondsField(T ttSec) {
        return ttSec.add(tdbMinusTtSecondsField(ttSec));
    }

    static <T extends CalculusFieldElement<T>> T ttFromTdbJ2000SecondsField(T tdbSec) {
        T first = tdbSec.subtract(tdbMinusTtSecondsField(tdbSec));
        return tdbSec.subtract(tdbMinusTtSecondsField(first));
    }

    static <T extends CalculusFieldElement<T>> T[] astArgsField(T t) {
        double[][] fc = {
            {134.96340251, 1717915923.2178, 31.8792, 0.051635, -0.00024470},
            {357.52910918, 129596581.0481, -0.5532, 0.000136, -0.00001149},
            {93.27209062, 1739527262.8478, -12.7512, -0.001037, 0.00000417},
            {297.85019547, 1602961601.2090, -6.3706, 0.006593, -0.00003169},
            {125.04455501, -6962890.2665, 7.4722, 0.007702, -0.00005939},
        };
        T zero = t.getField().getZero();
        T[] tt = org.hipparchus.util.MathArrays.buildArray(t.getField(), 4);
        tt[0] = t;
        for (int i = 1; i < 4; i++) {
            tt[i] = tt[i - 1].multiply(t);
        }
        T[] f = org.hipparchus.util.MathArrays.buildArray(t.getField(), 5);
        double twoPi = 2.0 * Math.PI;
        for (int i = 0; i < 5; i++) {
            T v = zero.newInstance(fc[i][0] * 3600.0);
            for (int j = 0; j < 4; j++) {
                v = v.add(tt[j].multiply(fc[i][j + 1]));
            }
            T rad = v.multiply(ARCSEC_TO_RAD);
            double reduced = rad.getReal() % twoPi;
            if (rad instanceof org.hipparchus.analysis.differentiation.Gradient g) {
                @SuppressWarnings("unchecked")
                T out = (T) g.compose(reduced, 1.0);
                f[i] = out;
            } else {
                f[i] = rad.getAddendum().add(reduced);
            }
        }
        return f;
    }

    static <T extends CalculusFieldElement<T>> T[] seriesField(T t, boolean moon) {
        T zero = t.getField().getZero();
        T[] f = astArgsField(t);
        T eps = zero.newInstance(23.439291).subtract(t.multiply(0.0130042));
        T epsRad = eps.multiply(DEG_TO_RAD);
        T sine = seriesSinField(epsRad);
        T cose = seriesCosField(epsRad);
        T[] out = org.hipparchus.util.MathArrays.buildArray(t.getField(), 3);
        if (!moon) {
            T ms = zero.newInstance(357.5277233).add(t.multiply(35999.05034));
            T msRad = ms.multiply(DEG_TO_RAD);
            T twoMsRad = ms.multiply(2.0).multiply(DEG_TO_RAD);
            T ls = zero.newInstance(280.460)
                .add(t.multiply(36000.770))
                .add(seriesSinField(msRad).multiply(1.914666471))
                .add(seriesSinField(twoMsRad).multiply(0.019994643));
            T rs = zero.newInstance(1.000140612)
                .subtract(seriesCosField(msRad).multiply(0.016708617))
                .subtract(seriesCosField(twoMsRad).multiply(0.000139589))
                .multiply(MONTENBRUCK_AU_M);
            T lsRad = ls.multiply(DEG_TO_RAD);
            T sinl = seriesSinField(lsRad);
            T cosl = seriesCosField(lsRad);
            out[0] = rs.multiply(cosl);
            out[1] = rs.multiply(cose).multiply(sinl);
            out[2] = rs.multiply(sine).multiply(sinl);
            return out;
        }
        T twoF0 = f[0].multiply(2.0);
        T twoF2 = f[2].multiply(2.0);
        T twoF3 = f[3].multiply(2.0);
        T lm = zero.newInstance(218.32)
            .add(t.multiply(481267.883))
            .add(seriesSinField(f[0]).multiply(6.29))
            .subtract(seriesSinField(f[0].subtract(twoF3)).multiply(1.27))
            .add(seriesSinField(twoF3).multiply(0.66))
            .add(seriesSinField(twoF0).multiply(0.21))
            .subtract(seriesSinField(f[1]).multiply(0.19))
            .subtract(seriesSinField(twoF2).multiply(0.11));
        T pm = seriesSinField(f[2]).multiply(5.13)
            .add(seriesSinField(f[0].add(f[2])).multiply(0.28))
            .subtract(seriesSinField(f[2].subtract(f[0])).multiply(0.28))
            .subtract(seriesSinField(f[2].subtract(twoF3)).multiply(0.17));
        T parallax = zero.newInstance(0.9508)
            .add(seriesCosField(f[0]).multiply(0.0518))
            .add(seriesCosField(f[0].subtract(twoF3)).multiply(0.0095))
            .add(seriesCosField(twoF3).multiply(0.0078))
            .add(seriesCosField(twoF0).multiply(0.0028));
        T sinParallax = seriesSinField(parallax.multiply(DEG_TO_RAD));
        double sp = sinParallax.getReal();
        double invSp = 1.0 / sp;
        double rmVal = WGS84_A_M / sp;
        double rmDer = -WGS84_A_M * (invSp * invSp);
        T rm;
        if (sinParallax instanceof org.hipparchus.analysis.differentiation.Gradient g) {
            @SuppressWarnings("unchecked")
            T outRm = (T) g.compose(rmVal, rmDer);
            rm = outRm;
        } else {
            rm = sinParallax.getAddendum().multiply(rmDer).add(rmVal);
        }
        T lmRad = lm.multiply(DEG_TO_RAD);
        T pmRad = pm.multiply(DEG_TO_RAD);
        T sinlm = seriesSinField(lmRad);
        T coslm = seriesCosField(lmRad);
        T sinp = seriesSinField(pmRad);
        T cosp = seriesCosField(pmRad);
        out[0] = rm.multiply(cosp).multiply(coslm);
        out[1] = rm.multiply(cose.multiply(cosp).multiply(sinlm).subtract(sine.multiply(sinp)));
        out[2] = rm.multiply(sine.multiply(cosp).multiply(sinlm).add(cose.multiply(sinp)));
        return out;
    }

    /** TT seconds past J2000 (2000-01-01T12:00:00 TT). */
    static double ttSeconds(AbsoluteDate date) {
        return date.durationFrom(AbsoluteDate.J2000_EPOCH);
    }

    /** TDB - TT series (seconds) at t Julian centuries of TT past J2000. */
    static double tdbMinusTtSeries(double t) {
        return 0.001657 * StrictMath.sin(628.3076 * t + 6.2401)
            + 0.000022 * StrictMath.sin(575.3385 * t + 4.2970)
            + 0.000014 * StrictMath.sin(1256.6152 * t + 6.1969)
            + 0.000005 * StrictMath.sin(606.9777 * t + 4.0212)
            + 0.000005 * StrictMath.sin(52.9691 * t + 0.4444)
            + 0.000002 * StrictMath.sin(21.3299 * t + 5.5431)
            + 0.000010 * t * StrictMath.sin(628.3076 * t + 4.2490);
    }

    /** sidereon-core tdb_minus_tt_seconds. */
    static double tdbMinusTtSeconds(double ttSeconds) {
        return tdbMinusTtSeries(ttSeconds / (DAYS_PER_JULIAN_CENTURY * SECONDS_PER_DAY));
    }

    /** sidereon-core tdb_from_tt_j2000_seconds. */
    static double tdbFromTtJ2000Seconds(double ttSeconds) {
        return ttSeconds + tdbMinusTtSeconds(ttSeconds);
    }

    /** sidereon-core tt_from_tdb_j2000_seconds. */
    static double ttFromTdbJ2000Seconds(double tdbSeconds) {
        double first = tdbSeconds - tdbMinusTtSeconds(tdbSeconds);
        return tdbSeconds - tdbMinusTtSeconds(first);
    }

    /** RTKLIB sunpos_eci and moonpos_eci low-precision series, same operations and order. */
    static double[] series(double t, boolean moon) {
        double[] f = astArgs(t);
        double eps = 23.439291 - 0.0130042 * t;
        double sine = PortableMath.sin(eps * DEG_TO_RAD);
        double cose = PortableMath.cos(eps * DEG_TO_RAD);
        if (!moon) {
            double ms = 357.5277233 + 35999.05034 * t;
            double ls = 280.460
                + 36000.770 * t
                + 1.914666471 * PortableMath.sin(ms * DEG_TO_RAD)
                + 0.019994643 * PortableMath.sin(2.0 * ms * DEG_TO_RAD);
            double rs = MONTENBRUCK_AU_M
                * (1.000140612
                    - 0.016708617 * PortableMath.cos(ms * DEG_TO_RAD)
                    - 0.000139589 * PortableMath.cos(2.0 * ms * DEG_TO_RAD));
            double sinl = PortableMath.sin(ls * DEG_TO_RAD);
            double cosl = PortableMath.cos(ls * DEG_TO_RAD);
            return new double[] {rs * cosl, rs * cose * sinl, rs * sine * sinl};
        }
        double lm = 218.32 + 481267.883 * t + 6.29 * PortableMath.sin(f[0])
            - 1.27 * PortableMath.sin(f[0] - 2.0 * f[3])
            + 0.66 * PortableMath.sin(2.0 * f[3])
            + 0.21 * PortableMath.sin(2.0 * f[0])
            - 0.19 * PortableMath.sin(f[1])
            - 0.11 * PortableMath.sin(2.0 * f[2]);
        double pm = 5.13 * PortableMath.sin(f[2]) + 0.28 * PortableMath.sin(f[0] + f[2])
            - 0.28 * PortableMath.sin(f[2] - f[0])
            - 0.17 * PortableMath.sin(f[2] - 2.0 * f[3]);
        double rm = WGS84_A_M
            / PortableMath.sin(
                (0.9508
                    + 0.0518 * PortableMath.cos(f[0])
                    + 0.0095 * PortableMath.cos(f[0] - 2.0 * f[3])
                    + 0.0078 * PortableMath.cos(2.0 * f[3])
                    + 0.0028 * PortableMath.cos(2.0 * f[0]))
                    * DEG_TO_RAD);
        double sinlm = PortableMath.sin(lm * DEG_TO_RAD);
        double coslm = PortableMath.cos(lm * DEG_TO_RAD);
        double sinp = PortableMath.sin(pm * DEG_TO_RAD);
        double cosp = PortableMath.cos(pm * DEG_TO_RAD);
        return new double[] {
            rm * cosp * coslm,
            rm * (cose * cosp * sinlm - sine * sinp),
            rm * (sine * cosp * sinlm + cose * sinp),
        };
    }

    /** Delaunay arguments, IAU 1980 coefficients, as RTKLIB ast_args: fmod, sign kept. */
    static double[] astArgs(double t) {
        double[][] fc = {
            {134.96340251, 1717915923.2178, 31.8792, 0.051635, -0.00024470},
            {357.52910918, 129596581.0481, -0.5532, 0.000136, -0.00001149},
            {93.27209062, 1739527262.8478, -12.7512, -0.001037, 0.00000417},
            {297.85019547, 1602961601.2090, -6.3706, 0.006593, -0.00003169},
            {125.04455501, -6962890.2665, 7.4722, 0.007702, -0.00005939},
        };
        double[] tt = new double[4];
        tt[0] = t;
        for (int i = 1; i < 4; i++) {
            tt[i] = tt[i - 1] * t;
        }
        double[] f = new double[5];
        double twoPi = 2.0 * Math.PI;
        for (int i = 0; i < 5; i++) {
            double v = fc[i][0] * 3600.0;
            for (int j = 0; j < 4; j++) {
                v += fc[i][j + 1] * tt[j];
            }
            f[i] = (v * ARCSEC_TO_RAD) % twoPi;
        }
        return f;
    }

    /** Derivative at the first sample of the Lagrange polynomial through the first count. */
    static Vector3D lagrangeVelocity(List<Sample> samples, int count) {
        AbsoluteDate t0 = samples.get(0).date;
        double[] t = new double[count];
        for (int i = 0; i < count; i++) {
            t[i] = samples.get(i).date.durationFrom(t0);
        }
        Vector3D velocity = Vector3D.ZERO;
        for (int j = 0; j < count; j++) {
            // d/dt of the j-th basis polynomial at t = t[0].
            double weight = 0.0;
            for (int k = 0; k < count; k++) {
                if (k == j) {
                    continue;
                }
                double term = 1.0 / (t[j] - t[k]);
                for (int l = 0; l < count; l++) {
                    if (l != j && l != k) {
                        term *= (t[0] - t[l]) / (t[j] - t[l]);
                    }
                }
                weight += term;
            }
            velocity = velocity.add(weight, samples.get(j).gcrf);
        }
        return velocity;
    }

    static final class Sample {
        final AbsoluteDate date;
        final Vector3D itrf;
        Vector3D gcrf;

        Sample(AbsoluteDate date, Vector3D itrf) {
            this.date = date;
            this.itrf = itrf;
        }
    }

    /** Positions of one satellite from an SP3-c/d file in GPS time, km to m. */
    static List<Sample> readSp3(String path, String satellite, TimeScale gps) throws IOException {
        List<Sample> samples = new ArrayList<>();
        try (BufferedReader reader = new BufferedReader(new FileReader(path))) {
            AbsoluteDate epoch = null;
            String line;
            while ((line = reader.readLine()) != null) {
                if (line.startsWith("* ")) {
                    String[] f = line.substring(1).trim().split("\\s+");
                    epoch = new AbsoluteDate(Integer.parseInt(f[0]), Integer.parseInt(f[1]),
                        Integer.parseInt(f[2]), Integer.parseInt(f[3]), Integer.parseInt(f[4]),
                        Double.parseDouble(f[5]), gps);
                } else if (line.startsWith("P" + satellite) && epoch != null) {
                    double x = Double.parseDouble(line.substring(4, 18).trim());
                    double y = Double.parseDouble(line.substring(18, 32).trim());
                    double z = Double.parseDouble(line.substring(32, 46).trim());
                    if (x == 0.0 && y == 0.0 && z == 0.0) {
                        continue;
                    }
                    samples.add(new Sample(epoch, new Vector3D(x * 1000.0, y * 1000.0, z * 1000.0)));
                }
            }
        }
        return samples;
    }

    static String num(double value) {
        if (Double.isNaN(value) || Double.isInfinite(value)) {
            throw new IllegalStateException("non-finite value in fixture");
        }
        return Double.toString(value);
    }

    static String bits(double value) {
        return quote(String.format(Locale.ROOT, "%016x", Double.doubleToRawLongBits(value)));
    }

    static String vector(Vector3D v) {
        return "[" + bits(v.getX()) + ", " + bits(v.getY()) + ", " + bits(v.getZ()) + "]";
    }

    static String quote(String s) {
        return "\"" + s.replace("\\", "\\\\").replace("\"", "\\\"") + "\"";
    }

    static String stringList(List<String> list) {
        StringBuilder b = new StringBuilder("[");
        for (int i = 0; i < list.size(); i++) {
            b.append(i == 0 ? "" : ", ").append(quote(list.get(i)));
        }
        return b.append("]").toString();
    }
}
