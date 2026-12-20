// State-only batch least-squares fits of GPS SP3 arcs with Orekit's
// BatchLSEstimator, set up as the committed fixture
// tests/fixtures/orbit_determination/orbit_state_fit_orekit.json is made
// (OrbitParameterOracle.java, --state-only): Gauss-Newton with QR,
// DormandPrince853 propagation, zonal J2 to J6, Sun and Moon point masses and
// the Schwarzschild correction, positions rotated from ITRF to GCRF by the
// non-interpolating IERS 2010 frame over the orekit-data EOP.
//
// prepare <orekit-data> <sp3> <inputs>
//     Writes the EOP rows the fit uses and the GPS satellites of the product.
// run <orekit-data> <sp3> <inputs> analytic|de440 <satellites> <warm-up> <repetitions> <outputs|->
//     analytic: the fixture's analytic Sun and Moon series (needs
//     -Dportable.math.library); de440: Orekit's DE440 Sun and Moon.
//     <satellites> is one satellite such as G03, or "all" for every GPS
//     satellite of the product, fitted one after the other.
//     Prints the time of each call, then the part of it spent in the RTN
//     residual pass after the fitted state and covariance.

package org.orekit.frames;

import java.io.BufferedReader;
import java.io.File;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;

import bench.Harness;
import org.hipparchus.geometry.euclidean.threed.Vector3D;
import org.hipparchus.linear.QRDecomposer;
import org.hipparchus.linear.RealMatrix;
import org.hipparchus.optim.nonlinear.vector.leastsquares.GaussNewtonOptimizer;
import org.hipparchus.util.FastMath;
import org.orekit.bodies.CelestialBodyFactory;
import org.orekit.bodies.JPLEphemeridesLoader;
import org.orekit.bodies.JPLEphemeridesLoader.EphemerisType;
import org.orekit.data.DataContext;
import org.orekit.data.DirectoryCrawler;
import org.orekit.estimation.leastsquares.BatchLSEstimator;
import org.orekit.estimation.measurements.ObservableSatellite;
import org.orekit.estimation.measurements.Position;
import org.orekit.forces.gravity.Relativity;
import org.orekit.forces.gravity.ThirdBodyAttraction;
import org.orekit.orbits.CartesianOrbit;
import org.orekit.orbits.PositionAngleType;
import org.orekit.propagation.Propagator;
import org.orekit.propagation.conversion.DormandPrince853IntegratorBuilder;
import org.orekit.propagation.conversion.NumericalPropagatorBuilder;
import org.orekit.time.AbsoluteDate;
import org.orekit.time.TimeScale;
import org.orekit.time.TimeScalesFactory;
import org.orekit.utils.Constants;
import org.orekit.utils.ExtendedPositionProvider;
import org.orekit.utils.IERSConventions;
import org.orekit.utils.PVCoordinates;

import static org.orekit.frames.OrbitParameterOracle.*;

public final class OrbitFitBench {
    private OrbitFitBench() {}

    private record Fit(String satellite, PVCoordinates initial, double[][] covariance, int iterations,
                       double seedRms, double[] rtnRms, double rtnRms3d) {}

    private static long residualPassNs;

    private static List<EOPEntry> entries(AbsoluteDate t0) {
        int firstMjd = t0.getComponents(TimeScalesFactory.getUTC()).getDate().getMJD() - 1;
        return FramesFactory.getEOPHistory(IERSConventions.IERS_2010, true).getEntries().stream()
            .filter(e -> e.getMjd() >= firstMjd && e.getMjd() <= firstMjd + 4)
            .toList();
    }

    private static String hex(double... values) {
        StringBuilder out = new StringBuilder();
        for (double value : values) {
            out.append(' ').append(Long.toHexString(Double.doubleToRawLongBits(value)));
        }
        return out.toString();
    }

    /** Positions of all GPS satellites from an SP3-c/d file in one pass, PRN order, km to m. */
    static Map<String, List<Sample>> readGpsSp3(String path, TimeScale gps) throws IOException {
        Map<String, List<Sample>> arcs = new TreeMap<>();
        try (BufferedReader reader = Files.newBufferedReader(Path.of(path))) {
            AbsoluteDate epoch = null;
            String line;
            while ((line = reader.readLine()) != null) {
                if (line.startsWith("* ")) {
                    String[] f = line.substring(1).trim().split("\\s+");
                    epoch = new AbsoluteDate(Integer.parseInt(f[0]), Integer.parseInt(f[1]),
                        Integer.parseInt(f[2]), Integer.parseInt(f[3]), Integer.parseInt(f[4]),
                        Double.parseDouble(f[5]), gps);
                } else if (line.startsWith("PG") && epoch != null) {
                    String satellite = line.substring(1, 4);
                    List<Sample> samples = arcs.computeIfAbsent(satellite, ignored -> new ArrayList<>());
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
        return arcs;
    }

    /** One state-only fit, as OrbitParameterOracle.runCase with no SRP and no drivers. */
    private static Fit fit(String satellite, List<Sample> raw, Map<AbsoluteDate, Transform> transforms,
                           Frame gcrf, ExtendedPositionProvider sun, ExtendedPositionProvider moon) {
        List<Sample> samples = new ArrayList<>();
        for (Sample sample : raw) {
            Sample rotated = new Sample(sample.date, sample.itrf);
            rotated.gcrf = transforms.get(sample.date).transformPosition(sample.itrf);
            samples.add(rotated);
        }
        AbsoluteDate t0 = samples.get(0).date;
        CartesianOrbit guess = orbit(t0, divideBy1000(samples.get(0).gcrf),
            divideBy1000(lagrangeVelocity(samples, 9)), gcrf);
        NumericalPropagatorBuilder builder = new NumericalPropagatorBuilder(guess,
            new DormandPrince853IntegratorBuilder(MIN_STEP_S, MAX_STEP_S, POSITION_TOLERANCE_M),
            PositionAngleType.TRUE, ORBIT_POSITION_SCALE_M);
        builder.setMass(1.0);
        builder.addForceModel(zonal(gcrf));
        builder.addForceModel(new ThirdBodyAttraction(sun, "Sun", GM_SUN));
        builder.addForceModel(new ThirdBodyAttraction(moon, "Moon", GM_MOON));
        builder.addForceModel(new Relativity(GM_EARTH));
        BatchLSEstimator estimator = new BatchLSEstimator(
            new GaussNewtonOptimizer(new QRDecomposer(QR_THRESHOLD), false), builder);
        ObservableSatellite observable = new ObservableSatellite(0);
        for (Sample sample : samples) {
            estimator.addMeasurement(new Position(sample.date, sample.gcrf, SIGMA_M, WEIGHT, observable));
        }
        double[] seedRms = new double[1];
        estimator.setObserver((iteration, evaluation, orbits, orbital, propagation, measurement,
                               provider, lsp) -> {
            if (iteration == 1) {
                seedRms[0] = FastMath.sqrt(lsp.getChiSquare() / samples.size()) * SIGMA_M / WEIGHT;
            }
        });
        estimator.setParametersConvergenceThreshold(CONVERGENCE_THRESHOLD);
        estimator.setMaxIterations(MAX_ITERATIONS);
        estimator.setMaxEvaluations(MAX_EVALUATIONS);
        Propagator[] estimated = estimator.estimate();
        if (!estimator.getPropagatorParametersDrivers(true).getDrivers().isEmpty()) {
            throw new IllegalStateException("unexpected force parameter");
        }
        RealMatrix physical = estimator.getPhysicalCovariances(COVARIANCE_THRESHOLD);
        double variance = estimator.getOptimum().getReducedChiSquare(6 + 1);
        double[][] covariance = new double[6][6];
        for (int row = 0; row < 6; row++) {
            for (int column = 0; column < 6; column++) {
                double value = physical.getEntry(row, column);
                value /= fitUnits("x") * fitUnits("x");
                covariance[row][column] = variance * value;
            }
        }
        PVCoordinates initial = estimated[0].getInitialState().getPVCoordinates(gcrf);

        // RTN residuals of the observations against the fitted trajectory.
        long residualStart = System.nanoTime();
        Propagator propagator = estimated[0];
        double[] sumSquares = new double[3];
        for (Sample sample : samples) {
            PVCoordinates pv = propagator.propagate(sample.date).getPVCoordinates(gcrf);
            Vector3D difference = sample.gcrf.subtract(pv.getPosition());
            Vector3D radial = pv.getPosition().normalize();
            Vector3D cross = pv.getMomentum().normalize();
            Vector3D along = Vector3D.crossProduct(cross, radial);
            double[] rtn = {difference.dotProduct(radial), difference.dotProduct(along),
                difference.dotProduct(cross)};
            for (int k = 0; k < 3; k++) {
                sumSquares[k] += rtn[k] * rtn[k];
            }
        }
        int count = samples.size();
        double[] rtnRms = {Math.sqrt(sumSquares[0] / count), Math.sqrt(sumSquares[1] / count),
            Math.sqrt(sumSquares[2] / count)};
        double rtnRms3d = FastMath.sqrt(sumSquares[0] / count + sumSquares[1] / count
            + sumSquares[2] / count);
        residualPassNs += System.nanoTime() - residualStart;
        return new Fit(satellite, initial, covariance, estimator.getIterationsCount(), seedRms[0], rtnRms,
            rtnRms3d);
    }

    public static void main(String[] args) throws Exception {
        DataContext.getDefault().getDataProvidersManager()
            .addProvider(new DirectoryCrawler(new File(args[1])));
        String sp3 = args[2];
        Path inputs = Path.of(args[3]);
        Frame gcrf = FramesFactory.getGCRF();
        TimeScale gps = TimeScalesFactory.getGPS();
        Map<String, List<Sample>> arcs = readGpsSp3(sp3, gps);
        List<String> all = new ArrayList<>(arcs.keySet());
        if (all.isEmpty() || arcs.get(all.get(0)).isEmpty()) {
            throw new IllegalStateException("no GPS samples in SP3: " + sp3);
        }
        AbsoluteDate t0 = arcs.get(all.get(0)).get(0).date;
        List<EOPEntry> entries = entries(t0);
        if (args[0].equals("prepare")) {
            StringBuilder out = new StringBuilder("satellites ").append(String.join(" ", all)).append('\n');
            for (EOPEntry e : entries) {
                out.append("eop ").append(e.getMjd()).append(hex(
                    e.getX() / Constants.ARC_SECONDS_TO_RADIANS, e.getY() / Constants.ARC_SECONDS_TO_RADIANS,
                    e.getUT1MinusUTC(), e.getLOD(), e.getDx() / Constants.ARC_SECONDS_TO_RADIANS,
                    e.getDy() / Constants.ARC_SECONDS_TO_RADIANS, e.getXRate(), e.getYRate())).append('\n');
            }
            Files.writeString(inputs, out);
            return;
        }
        if (!Files.readAllLines(inputs).get(0).equals("satellites " + String.join(" ", all))) {
            throw new IllegalStateException("inputs were written from a different product");
        }

        Frame rawItrf = rawFrame(entries, gcrf);
        ExtendedPositionProvider sun;
        ExtendedPositionProvider moon;
        switch (args[4]) {
            case "analytic" -> {
                sun = new SeriesBody(false, gcrf);
                moon = new SeriesBody(true, gcrf);
            }
            case "de440" -> {
                String kernel = "lnxp1990\\.440";
                sun = new JPLEphemeridesLoader(kernel, EphemerisType.SUN)
                    .loadCelestialBody(CelestialBodyFactory.SUN);
                moon = new JPLEphemeridesLoader(kernel, EphemerisType.MOON)
                    .loadCelestialBody(CelestialBodyFactory.MOON);
            }
            default -> throw new IllegalArgumentException(args[4]);
        }
        List<String> satellites = args[5].equals("all") ? all : Arrays.asList(args[5].split(","));

        List<Fit> result = Harness.series(Integer.parseInt(args[6]), Integer.parseInt(args[7]), index -> {
            residualPassNs = 0;
            // One ITRF to GCRF rotation per epoch, shared by the satellites.
            Map<AbsoluteDate, Transform> transforms = new HashMap<>();
            List<Fit> fits = new ArrayList<>();
            for (String satellite : satellites) {
                for (Sample sample : arcs.get(satellite)) {
                    transforms.computeIfAbsent(sample.date,
                        date -> FramesFactory.getNonInterpolatingTransform(rawItrf, gcrf, date));
                }
                fits.add(fit(satellite, arcs.get(satellite), transforms, gcrf, sun, moon));
            }
            return fits;
        }, () -> residualPassNs);

        Harness.Lines out = new Harness.Lines(args[8]);
        for (Fit fit : result) {
            Vector3D p = divideBy1000(fit.initial().getPosition());
            Vector3D v = divideBy1000(fit.initial().getVelocity());
            out.add("position_km", p.getX(), p.getY(), p.getZ());
            out.add("velocity_km_s", v.getX(), v.getY(), v.getZ());
            for (double[] row : fit.covariance()) {
                out.add("covariance", row);
            }
            out.add("iterations", fit.iterations());
            out.add("seed_rms_3d_m", fit.seedRms());
            out.add("rtn_rms_m", fit.rtnRms());
            out.add("rtn_rms_3d_m", fit.rtnRms3d());
        }
        out.write(args[8]);
    }
}
