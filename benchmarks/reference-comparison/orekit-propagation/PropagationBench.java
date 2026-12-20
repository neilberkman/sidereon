// One day of numerical propagation with Orekit: Dormand-Prince 8(5,3) with
// the force model of the "full_earth" case of the committed Orekit numerical
// propagation fixture (NumericalOracle.java): central gravity, zonal J2 to J6
// in GCRF, DE440 Sun and Moon point masses and the Schwarzschild correction.
//
// prepare <inputs>
//     Appends the initial GCRF state, in km and km/s, to the epoch list.
// run <data dir> <ephemeris dir> <inputs> final|ephemeris <warm-up> <repetitions> <outputs|->
//     final: propagate one day and return the final state.
//     ephemeris: propagate one day with Orekit's ephemeris generator and
//     sample it at every listed epoch.

package org.orekit.frames;

import java.io.File;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.List;

import bench.Harness;
import org.hipparchus.geometry.euclidean.threed.Vector3D;
import org.hipparchus.ode.nonstiff.DormandPrince853Integrator;
import org.orekit.attitudes.FrameAlignedProvider;
import org.orekit.bodies.CelestialBodyFactory;
import org.orekit.data.DataContext;
import org.orekit.data.DirectoryCrawler;
import org.orekit.forces.gravity.Relativity;
import org.orekit.forces.gravity.ThirdBodyAttraction;
import org.orekit.orbits.CartesianOrbit;
import org.orekit.orbits.OrbitType;
import org.orekit.propagation.SpacecraftState;
import org.orekit.propagation.ToleranceProvider;
import org.orekit.propagation.numerical.NumericalPropagator;
import org.orekit.time.AbsoluteDate;
import org.orekit.time.TimeOffset;
import org.orekit.utils.PVCoordinates;

public final class PropagationBench {
    private static final double MU = 398_600.441_8e9;
    private static final double SUN_GM = 132_712_440_041.939_38 * 1.0e9;
    private static final double MOON_GM = 4_902.800_066 * 1.0e9;
    private static final Vector3D POSITION_M = new Vector3D(7_000_000.0, 0.0, 0.0);
    private static final Vector3D VELOCITY_M_S = new Vector3D(500.0, 8_200.0, 1_100.0);

    private PropagationBench() {}

    private record Result(List<SpacecraftState> states, int steps, int evaluations) {}

    private static Vector3D kilometres(Vector3D v) {
        return new Vector3D(v.getX() / 1000.0, v.getY() / 1000.0, v.getZ() / 1000.0);
    }

    private static double bits(String hex) {
        return Double.longBitsToDouble(Long.parseUnsignedLong(hex, 16));
    }

    private static String hex(Vector3D v) {
        return " " + Long.toHexString(Double.doubleToRawLongBits(v.getX()))
            + " " + Long.toHexString(Double.doubleToRawLongBits(v.getY()))
            + " " + Long.toHexString(Double.doubleToRawLongBits(v.getZ()));
    }

    private static Result propagate(CartesianOrbit orbit, List<AbsoluteDate> dates, boolean ephemeris) {
        double[][] tolerances = ToleranceProvider.getDefaultToleranceProvider(1.0e-9 * 1000.0)
            .getTolerances(orbit, OrbitType.CARTESIAN);
        var integrator = new DormandPrince853Integrator(1.0e-6, 3600.0, tolerances[0], tolerances[1]);
        var frame = orbit.getFrame();
        var propagator = new NumericalPropagator(integrator, FrameAlignedProvider.of(frame));
        propagator.setOrbitType(OrbitType.CARTESIAN);
        propagator.setInitialState(new SpacecraftState(orbit).withMass(1.0));
        propagator.addForceModel(OrbitParameterOracle.zonal(frame));
        propagator.addForceModel(new ThirdBodyAttraction(CelestialBodyFactory.getSun(), "Sun", SUN_GM));
        propagator.addForceModel(new ThirdBodyAttraction(CelestialBodyFactory.getMoon(), "Moon", MOON_GM));
        propagator.addForceModel(new Relativity(MU));
        int[] steps = {0};
        propagator.getMultiplexer().add(interpolator -> steps[0]++);
        var generator = ephemeris ? propagator.getEphemerisGenerator() : null;
        SpacecraftState last = propagator.propagate(dates.getLast());
        List<SpacecraftState> states = new ArrayList<>();
        if (ephemeris) {
            var trajectory = generator.getGeneratedEphemeris();
            states.add(new SpacecraftState(orbit));
            for (int i = 1; i < dates.size() - 1; i++) {
                states.add(trajectory.propagate(dates.get(i)));
            }
        }
        states.add(last);
        return new Result(states, steps[0], integrator.getEvaluations());
    }

    public static void main(String[] args) throws Exception {
        if (args[0].equals("prepare")) {
            Files.writeString(Path.of(args[1]), "initial" + hex(kilometres(POSITION_M))
                + hex(kilometres(VELOCITY_M_S)) + "\n", StandardOpenOption.APPEND);
            return;
        }
        var managers = DataContext.getDefault().getDataProvidersManager();
        managers.addProvider(new DirectoryCrawler(new File(args[2])));
        managers.addProvider(new DirectoryCrawler(new File(args[1])));
        List<AbsoluteDate> dates = new ArrayList<>();
        for (String line : Files.readAllLines(Path.of(args[3]))) {
            String[] f = line.split(" ");
            if (!f[0].equals("epoch")) {
                continue;
            }
            var tt = new TimeOffset(Long.parseLong(f[2]), Long.parseLong(f[3]));
            AbsoluteDate date = AbsoluteDate.J2000_EPOCH.shiftedBy(tt);
            if (!dates.isEmpty() && date.durationFrom(dates.getFirst()) != bits(f[4])) {
                throw new IllegalStateException("elapsed TT differs from the split TT epoch");
            }
            dates.add(date);
        }
        var orbit = new CartesianOrbit(new PVCoordinates(POSITION_M, VELOCITY_M_S),
            FramesFactory.getGCRF(), dates.getFirst(), MU);
        boolean ephemeris = switch (args[4]) {
            case "final" -> false;
            case "ephemeris" -> true;
            default -> throw new IllegalArgumentException(args[4]);
        };
        Result result = Harness.series(Integer.parseInt(args[5]), Integer.parseInt(args[6]),
            index -> propagate(orbit, dates, ephemeris));
        Harness.Lines out = new Harness.Lines(args[7]);
        for (SpacecraftState state : result.states()) {
            Vector3D p = kilometres(state.getPosition());
            Vector3D v = kilometres(state.getVelocity());
            out.add("position_km", p.getX(), p.getY(), p.getZ());
            out.add("velocity_km_s", v.getX(), v.getY(), v.getZ());
        }
        if (!ephemeris) {
            out.add("accepted_steps", result.steps());
            out.add("evaluations", result.evaluations());
        }
        out.write(args[7]);
    }
}
