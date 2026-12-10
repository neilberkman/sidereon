package org.orekit.frames;

import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.File;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.math.BigDecimal;
import java.math.MathContext;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;

import org.hipparchus.geometry.euclidean.threed.Vector3D;
import org.hipparchus.linear.Array2DRowRealMatrix;
import org.hipparchus.linear.RealMatrix;
import org.hipparchus.ode.nonstiff.DormandPrince853Integrator;
import org.orekit.attitudes.FrameAlignedProvider;
import org.orekit.bodies.CelestialBody;
import org.orekit.bodies.CelestialBodyFactory;
import org.orekit.bodies.OneAxisEllipsoid;
import org.orekit.data.DataContext;
import org.orekit.data.DirectoryCrawler;
import org.orekit.forces.drag.DragForce;
import org.orekit.forces.drag.IsotropicDrag;
import org.orekit.forces.gravity.J2OnlyPerturbation;
import org.orekit.forces.gravity.HolmesFeatherstoneAttractionModel;
import org.orekit.forces.gravity.Relativity;
import org.orekit.forces.gravity.ThirdBodyAttraction;
import org.orekit.forces.gravity.potential.GravityFieldFactory;
import org.orekit.forces.gravity.potential.TideSystem;
import org.orekit.forces.radiation.IsotropicRadiationSingleCoefficient;
import org.orekit.forces.radiation.SolarRadiationPressure;
import org.orekit.models.earth.atmosphere.Atmosphere;
import org.orekit.orbits.CartesianOrbit;
import org.orekit.orbits.OrbitType;
import org.orekit.propagation.SpacecraftState;
import org.orekit.propagation.StateCovariance;
import org.orekit.propagation.StateCovarianceMatrixProvider;
import org.orekit.propagation.ToleranceProvider;
import org.orekit.propagation.numerical.NumericalPropagator;
import org.orekit.time.AbsoluteDate;
import org.orekit.time.FieldAbsoluteDate;
import org.orekit.time.TimeOffset;
import org.orekit.time.TimeScalesFactory;
import org.orekit.utils.Constants;
import org.orekit.utils.IERSConventions;
import org.orekit.utils.PVCoordinates;
import org.hipparchus.CalculusFieldElement;
import org.hipparchus.geometry.euclidean.threed.FieldVector3D;
import org.hipparchus.util.FastMath;

public final class NumericalOracle {
    private static final double MU = 398_600.441_8e9;
    private static final double SUN_GM = 132_712_440_041.939_38 * 1.0e9;
    private static final double MOON_GM = 4_902.800_066 * 1.0e9;
    private static final double EARTH_RADIUS = 6_378_137.0;
    private static final double EMPIRICAL_ALONG_M_S2 = 1000.0 * Math.scalb(1.0, -20);
    private static final Set<String> TRANSITION_CASES = Set.of("two_body", "j2", "full_earth",
        "third_bodies", "empirical_relativity_zonal", "j2_backward",
        "two_body_short", "two_body_short_backward", "two_body_millisecond",
        "two_body_millisecond_backward", "two_body_slow_short", "two_body_radial");
    private static final Set<String> COVARIANCE_CASES = Set.of("two_body", "two_body_short",
        "two_body_short_backward", "two_body_millisecond", "two_body_millisecond_backward",
        "two_body_slow_short", "full_earth", "egm96");

    public static void main(String[] args) throws IOException, InterruptedException {
        var managers = DataContext.getDefault().getDataProvidersManager();
        managers.addProvider(new DirectoryCrawler(new File(args[1])));
        managers.addProvider(new DirectoryCrawler(new File(args[0])));
        var cases = List.of("two_body", "j2", "full_earth", "drag", "full_earth_drag",
            "srp", "third_bodies", "egm96", "egm96_phase_b", "empirical_relativity_zonal",
            "j2_backward", "two_body_short", "two_body_short_backward", "two_body_millisecond",
            "two_body_millisecond_backward", "two_body_slow_short", "two_body_radial");
        var epochs = Files.readAllLines(Path.of(args[6])).stream().map(Epoch::parse).toList();
        var mathCalls = Files.readAllLines(Path.of(args[7])).stream().map(line -> {
            var fields = line.split(" ");
            return "\"%s\": %d".formatted(fields[0], Long.parseLong(fields[1]));
        }).toList();
        System.out.printf("{\"orekit\": \"13.1.10\", \"hipparchus\": \"4.0.3\", "
            + "\"atmosphere\": {\"model\": \"NRLMSISE-00 gtd7d\", \"revision\": \"%s\", "
            + "\"math\": \"libm 0.2.16\", \"flags\": \"-ffp-contract=off -fno-fast-math\", "
            + "\"solar_time\": \"UTC plus longitude converted to time, modulo one mean solar day\"}, "
            + "\"orekit_data_commit\": \"%s\", \"epochs\": {\"model\": \"Astronomical Almanac TDB−TT\", "
            + "\"arithmetic\": \"mpmath 1.4.1, 80 decimal digits\", \"libm\": \"0.2.16\", "
            + "\"intercepted_functions\": {%s}}, "
            + "\"covariance\": {\"provider\": \"StateCovarianceMatrixProvider\", \"frame\": \"GCRF\", "
            + "\"orbit_type\": \"Cartesian\", \"length_unit\": \"km\"}, "
            + "\"cases\": [\n",
            args[3], args[4], String.join(", ", mathCalls));
        var process = new ProcessBuilder(args[2]).redirectError(ProcessBuilder.Redirect.INHERIT).start();
        try (var input = process.outputWriter(); var output = process.inputReader()) {
            for (int i = 0; i < cases.size(); ++i) {
                if (i > 0) {
                    System.out.println(",");
                }
                writeCase(cases.get(i), input, output, Path.of(args[5]), epochs);
            }
        }
        if (process.waitFor() != 0) {
            throw new IllegalStateException("NRLMSISE-00 failed");
        }
        System.out.println("\n]}");
    }

    private static void writeCase(String name, BufferedWriter densityInput, BufferedReader densityOutput,
                                  Path gravityTable, List<Epoch> epochs) throws IOException {
        var frame = FramesFactory.getGCRF();
        boolean atmospheric = name.equals("drag") || name.equals("full_earth_drag");
        String group = switch (name) {
            case "two_body" -> "j2000";
            case "j2" -> "j2";
            case "j2_backward" -> "backward";
            case "two_body_short" -> "short";
            case "two_body_short_backward" -> "short_backward";
            case "two_body_millisecond" -> "millisecond";
            case "two_body_millisecond_backward" -> "millisecond_backward";
            case "two_body_slow_short" -> "slow_short";
            case "two_body_radial" -> "radial";
            default -> "modern";
        };
        var samples = epochs.stream().filter(epoch -> epoch.group().equals(group)).toList();
        var start = samples.getFirst().date();
        var p = name.equals("two_body_slow_short") ? new Vector3D(8_000_000.0, 0.0, 0.0)
            : new Vector3D(atmospheric ? EARTH_RADIUS + 500_000 : 7_000_000.0,
                name.equals("two_body") ? -0.0 : 0.0, 0.0);
        var v = atmospheric ? new Vector3D(0.0, Math.sqrt(398_600.441_8 / (p.getX() / 1000.0)) * 1000.0, 0.0)
            : name.equals("two_body_slow_short") ? new Vector3D(0.0, 1.25, 0.0)
            : name.equals("two_body_radial") ? Vector3D.ZERO : new Vector3D(500.0, 8_200.0, 1_100.0);
        var orbit = new CartesianOrbit(new PVCoordinates(p, v), frame, start, MU);
        List<EOPEntry> eop = List.of();
        Frame bodyFrame = frame;
        if (atmospheric || name.equals("egm96") || name.equals("egm96_phase_b")) {
            int mjd = start.getComponents(TimeScalesFactory.getUTC()).getDate().getMJD();
            eop = FramesFactory.getEOPHistory(IERSConventions.IERS_2010, true).getEntries()
                .stream().filter(entry -> Math.abs(entry.getMjd() - mjd) <= 3).toList();
            bodyFrame = OrbitParameterOracle.rawFrame(eop, frame);
        }
        for (var epoch : samples) {
            if (epoch.date().durationFrom(start) != epoch.elapsedTt()) {
                throw new IllegalStateException("elapsed TT differs from split TT epochs");
            }
        }

        var integrator = integrator(orbit);
        var propagator = propagator(name, orbit, integrator, bodyFrame, gravityTable, densityInput,
            densityOutput);
        var stepEnds = new ArrayList<Double>();
        propagator.getMultiplexer().add(interpolator ->
            stepEnds.add(interpolator.getCurrentState().getDate().durationFrom(start)));
        var generator = propagator.getEphemerisGenerator();
        SpacecraftState last = propagator.propagate(samples.getLast().date());
        var ephemeris = generator.getGeneratedEphemeris();
        var states = new ArrayList<SpacecraftState>();
        for (int i = 0; i < samples.size(); ++i) {
            states.add(i == 0 ? new SpacecraftState(orbit)
                : i == samples.size() - 1 ? last : ephemeris.propagate(samples.get(i).date()));
        }

        // Transition matrices from a second run with the matrices as
        // secondary equations, which leave the trajectory unchanged.
        List<RealMatrix> transitions = null;
        var covariances = new ArrayList<RealMatrix>();
        boolean withCovariance = COVARIANCE_CASES.contains(name);
        if (TRANSITION_CASES.contains(name) || withCovariance) {
            var linearized = propagator(name, orbit, integrator(orbit), bodyFrame, gravityTable,
                densityInput, densityOutput);
            var harvester = linearized.setupMatricesComputation("stm", null, null);
            StateCovarianceMatrixProvider provider = null;
            if (withCovariance) {
                // Common length scaling of position and velocity leaves the Cartesian STM
                // invariant, so the provider can transport the entries in km units directly.
                var matrix = new Array2DRowRealMatrix(6, 6);
                for (int axis = 0; axis < 6; ++axis) {
                    matrix.setEntry(axis, axis, 1.0e-6);
                }
                var initial = new StateCovariance(matrix, start, frame, OrbitType.CARTESIAN,
                    harvester.getPositionAngleType());
                provider = new StateCovarianceMatrixProvider("covariance", "stm", harvester, initial);
                provider.init(linearized.getInitialState(), samples.getLast().date());
            }
            var linearizedGenerator = linearized.getEphemerisGenerator();
            SpacecraftState linearizedLast = linearized.propagate(samples.getLast().date());
            var linearizedEphemeris = linearizedGenerator.getGeneratedEphemeris();
            transitions = new ArrayList<>();
            transitions.add(null);
            if (provider != null) {
                var initial = linearizedEphemeris.propagate(start);
                covariances.add(provider.getStateCovariance(initial).getMatrix());
            }
            for (int i = 1; i < samples.size(); ++i) {
                var state = i == samples.size() - 1 ? linearizedLast
                    : linearizedEphemeris.propagate(samples.get(i).date());
                if (!state.getPosition().equals(states.get(i).getPosition())
                    || !state.getVelocity().equals(states.get(i).getVelocity())) {
                    throw new IllegalStateException("transition matrices changed the trajectory");
                }
                transitions.add(harvester.getStateTransitionMatrix(state));
                if (provider != null) {
                    covariances.add(provider.getStateCovariance(state).getMatrix());
                }
            }
        }

        System.out.printf("  {\"name\": \"%s\", \"position_km\": %s, \"velocity_km_s\": %s, "
                + "\"accepted_steps\": %d, \"evaluations\": %d",
            name, kilometers(p), kilometers(v), stepEnds.size(), integrator.getEvaluations());
        if (!eop.isEmpty()) {
            System.out.println(", \"eop\": [");
            for (int i = 0; i < eop.size(); ++i) {
                var sample = eop.get(i);
                var values = List.of(sample.getX() / Constants.ARC_SECONDS_TO_RADIANS,
                    sample.getY() / Constants.ARC_SECONDS_TO_RADIANS, sample.getUT1MinusUTC(),
                    sample.getLOD(), sample.getDx() / Constants.ARC_SECONDS_TO_RADIANS,
                    sample.getDy() / Constants.ARC_SECONDS_TO_RADIANS, sample.getXRate(), sample.getYRate());
                System.out.printf("    [%d, %s]%s\n", sample.getMjd(),
                    String.join(", ", values.stream().map(OrbitParameterOracle::bits).toList()),
                    i + 1 == eop.size() ? "" : ",");
            }
            System.out.print("  ]");
        }
        if (name.equals("two_body")) {
            // An output epoch on an accepted step boundary.
            double boundary = stepEnds.get(2);
            var date = start.shiftedBy(boundary);
            if (date.durationFrom(start) != boundary) {
                throw new IllegalStateException("step boundary is not representable");
            }
            var state = ephemeris.propagate(date);
            System.out.printf(", \"step_boundary\": {\"elapsed_tt_s\": %s, \"position_km\": %s, "
                    + "\"velocity_km_s\": %s}",
                OrbitParameterOracle.bits(boundary), kilometers(state.getPosition()),
                kilometers(state.getVelocity()));
        }
        System.out.println(", \"samples\": [");
        for (int i = 0; i < samples.size(); ++i) {
            var epoch = samples.get(i);
            var state = states.get(i);
            String transition = transitions != null && i > 0
                ? ", \"state_transition\": " + matrixBits(transitions.get(i)) : "";
            String covariance = withCovariance
                ? ", \"covariance\": " + matrixBits(covariances.get(i)) : "";
            System.out.printf("    {\"tdb_s\": %s, \"elapsed_tt_s\": %s, "
                    + "\"position_km\": %s, \"velocity_km_s\": %s%s%s}%s\n",
                OrbitParameterOracle.bits(epoch.tdb()), OrbitParameterOracle.bits(epoch.elapsedTt()),
                kilometers(state.getPosition()), kilometers(state.getVelocity()), transition, covariance,
                i == samples.size() - 1 ? "" : ",");
        }
        System.out.print("  ]}");
    }

    private static String matrixBits(RealMatrix matrix) {
        var rows = new ArrayList<String>();
        for (var row : matrix.getData()) {
            var values = new ArrayList<String>();
            for (double value : row) {
                values.add(OrbitParameterOracle.bits(value));
            }
            rows.add("[" + String.join(", ", values) + "]");
        }
        return "[" + String.join(", ", rows) + "]";
    }

    private static DormandPrince853Integrator integrator(CartesianOrbit orbit) {
        double[][] tolerances = ToleranceProvider.getDefaultToleranceProvider(1.0e-9 * 1000.0)
            .getTolerances(orbit, OrbitType.CARTESIAN);
        return new DormandPrince853Integrator(1.0e-6, 3600.0, tolerances[0], tolerances[1]);
    }

    private static NumericalPropagator propagator(String name, CartesianOrbit orbit,
                                                  DormandPrince853Integrator integrator, Frame bodyFrame,
                                                  Path gravityTable, BufferedWriter densityInput,
                                                  BufferedReader densityOutput) throws IOException {
        var frame = orbit.getFrame();
        var propagator = new NumericalPropagator(integrator, FrameAlignedProvider.of(frame));
        propagator.setOrbitType(OrbitType.CARTESIAN);
        propagator.setInitialState(new SpacecraftState(orbit).withMass(1.0));
        switch (name) {
            case "j2", "j2_backward" ->
                propagator.addForceModel(new J2OnlyPerturbation(MU, EARTH_RADIUS, 1.082_626_68e-3, frame));
            case "full_earth", "full_earth_drag" -> {
                propagator.addForceModel(OrbitParameterOracle.zonal(frame));
                addThirdBodies(propagator);
                propagator.addForceModel(new Relativity(MU));
            }
            case "drag" -> { }
            case "srp" -> {
                var earth = new OneAxisEllipsoid(6_371_000.0, Constants.WGS84_EARTH_FLATTENING, frame);
                var srp = new SolarRadiationPressure(Constants.IAU_2012_ASTRONOMICAL_UNIT, 4.56e-6,
                    CelestialBodyFactory.getSun(), earth, new IsotropicRadiationSingleCoefficient(0.02, 1.3));
                srp.addOccultingBody(CelestialBodyFactory.getMoon(), Constants.MOON_EQUATORIAL_RADIUS);
                propagator.addForceModel(srp);
            }
            case "third_bodies" -> addThirdBodies(propagator);
            case "egm96" -> propagator.addForceModel(egm96(bodyFrame, gravityTable));
            case "egm96_phase_b" -> {
                propagator.addForceModel(egm96(bodyFrame, gravityTable));
                addThirdBodies(propagator);
                propagator.addForceModel(new Relativity(MU));
            }
            case "empirical_relativity_zonal" -> {
                propagator.addForceModel(OrbitParameterOracle.constant(frame, 1, orbit.getDate(),
                    EMPIRICAL_ALONG_M_S2));
                propagator.addForceModel(new Relativity(MU));
                propagator.addForceModel(OrbitParameterOracle.zonal(frame));
                addThirdBodies(propagator);
            }
            case "two_body", "two_body_short", "two_body_short_backward", "two_body_millisecond",
                 "two_body_millisecond_backward", "two_body_slow_short", "two_body_radial" -> { }
            default -> throw new IllegalArgumentException(name);
        }
        if (name.equals("drag") || name.equals("full_earth_drag")) {
            var earth = new OneAxisEllipsoid(EARTH_RADIUS, Constants.WGS84_EARTH_FLATTENING, bodyFrame);
            var atmosphere = new NeutralAtmosphere(earth, densityInput, densityOutput);
            propagator.addForceModel(new DragForce(atmosphere, new IsotropicDrag(0.02, 1.0)));
        }
        return propagator;
    }

    private static void addThirdBodies(NumericalPropagator propagator) {
        CelestialBody sun = CelestialBodyFactory.getSun();
        CelestialBody moon = CelestialBodyFactory.getMoon();
        propagator.addForceModel(new ThirdBodyAttraction(sun, "Sun", SUN_GM));
        propagator.addForceModel(new ThirdBodyAttraction(moon, "Moon", MOON_GM));
    }

    private static HolmesFeatherstoneAttractionModel egm96(Frame frame, Path table) throws IOException {
        int degree = 6;
        double[][] c = new double[degree + 1][];
        double[][] s = new double[degree + 1][];
        for (int i = 0; i <= degree; ++i) {
            c[i] = new double[i + 1];
            s[i] = new double[i + 1];
        }
        for (var line : Files.readAllLines(table)) {
            if (line.isBlank() || line.startsWith("#")) {
                continue;
            }
            var fields = line.strip().split("\\s+");
            int n = Integer.parseInt(fields[0]);
            int m = Integer.parseInt(fields[1]);
            if (n <= degree) {
                c[n][m] = Double.parseDouble(fields[2]);
                s[n][m] = Double.parseDouble(fields[3]);
            }
        }
        return new HolmesFeatherstoneAttractionModel(frame, GravityFieldFactory.getNormalizedProvider(
            EARTH_RADIUS, MU, TideSystem.TIDE_FREE, c, s));
    }

    private static String kilometers(Vector3D vector) {
        return OrbitParameterOracle.vector(new Vector3D(
            vector.getX() / 1000.0, vector.getY() / 1000.0, vector.getZ() / 1000.0));
    }

    private record Epoch(String group, double tdb, AbsoluteDate date, double elapsedTt) {
        static Epoch parse(String line) {
            var fields = line.split(" ");
            var tt = new TimeOffset(Long.parseLong(fields[2]), Long.parseLong(fields[3]));
            return new Epoch(fields[0], Double.parseDouble(fields[1]),
                AbsoluteDate.J2000_EPOCH.shiftedBy(tt), Double.parseDouble(fields[4]));
        }
    }

    private record NeutralAtmosphere(OneAxisEllipsoid earth, BufferedWriter input,
                                     BufferedReader output) implements Atmosphere {
        public Frame getFrame() { return earth.getBodyFrame(); }

        public double getDensity(AbsoluteDate date, Vector3D position, Frame frame) {
            var clock = date.getComponents(TimeScalesFactory.getUTC());
            var geodetic = earth.transform(position, frame, date);
            double seconds = clock.getTime().getSecondsInLocalDay();
            double latitude = FastMath.toDegrees(geodetic.getLatitude());
            double longitude = FastMath.toDegrees(geodetic.getLongitude());
            var day = BigDecimal.valueOf(86_400);
            var phase = new BigDecimal(seconds).add(new BigDecimal(longitude)
                .multiply(BigDecimal.valueOf(240))).remainder(day);
            if (phase.signum() < 0) {
                phase = phase.add(day);
            }
            double solarTime = phase.divide(BigDecimal.valueOf(3600), MathContext.DECIMAL128).doubleValue();
            try {
                input.write(clock.getDate().getDayOfYear() + " " + seconds + " "
                    + geodetic.getAltitude() / 1000.0 + " " + latitude + " " + longitude + " " + solarTime);
                input.newLine();
                input.flush();
                return Double.valueOf(output.readLine());
            } catch (IOException error) {
                throw new UncheckedIOException(error);
            }
        }

        public <T extends CalculusFieldElement<T>> T getDensity(
                FieldAbsoluteDate<T> date, FieldVector3D<T> position, Frame frame) {
            throw new UnsupportedOperationException();
        }
    }
}
