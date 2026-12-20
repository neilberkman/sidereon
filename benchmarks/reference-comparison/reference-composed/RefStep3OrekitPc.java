import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.lang.management.ManagementFactory;
import java.util.List;
import java.util.Locale;
import org.hipparchus.exception.LocalizedCoreFormats;
import org.hipparchus.exception.MathIllegalArgumentException;
import org.hipparchus.geometry.euclidean.threed.Vector3D;
import org.hipparchus.geometry.euclidean.twod.Vector2D;
import org.hipparchus.linear.Array2DRowRealMatrix;
import org.hipparchus.linear.EigenDecompositionSymmetric;
import org.hipparchus.linear.MatrixUtils;
import org.hipparchus.linear.RealMatrix;
import org.orekit.frames.Frame;
import org.orekit.frames.FramesFactory;
import org.orekit.orbits.CartesianOrbit;
import org.orekit.orbits.OrbitType;
import org.orekit.orbits.PositionAngleType;
import org.orekit.propagation.StateCovariance;
import org.orekit.ssa.collision.shorttermencounter.probability.twod.Alfano2005;
import org.orekit.ssa.collision.shorttermencounter.probability.twod.ShortTermEncounter2DDefinition;
import org.orekit.time.AbsoluteDate;
import org.orekit.utils.Constants;
import org.orekit.utils.PVCoordinates;

/**
 * Reference Chain 2 Step 3: two Cartesian states at TCA + stated covariances +
 * hard-body radius -> collision probability via Orekit 13.1.10 / Hipparchus 4.0.3
 * (ShortTermEncounter2DDefinition + Alfano2005).
 *
 * Reads binary64 hex inputs on stdin:
 *   Line 1: 9 hex words (cov_a row-major km^2), 9 hex words (cov_b row-major km^2),
 *           1 hex word (hard_body_radius_km)
 *   Subsequent lines: 12 hex words (pos_a[3] vel_a[3] pos_b[3] vel_b[3], km and km/s)
 *
 * Writes one metadata header line (# orekit=... hipparchus=... xbatch=...) followed
 * by one line per encounter with 5 binary64 hex words:
 *   miss_km relative_speed_km_s sigma_x_km sigma_z_km pc
 */
public class RefStep3OrekitPc {
    static final Frame FRAME = FramesFactory.getGCRF();
    static final AbsoluteDate DATE = AbsoluteDate.J2000_EPOCH;

    static double hexToDouble(String word) {
        String s = word.startsWith("0x") || word.startsWith("0X") ? word.substring(2) : word;
        return Double.longBitsToDouble(Long.parseUnsignedLong(s, 16));
    }

    static String doubleToHex(double value) {
        return String.format(Locale.ROOT, "%016x", Double.doubleToRawLongBits(value));
    }

    static String mavenVersion(Class<?> type, String id) throws Exception {
        var props = new java.util.Properties();
        try (var stream = type.getResourceAsStream("/META-INF/maven/" + id + "/pom.properties")) {
            if (stream == null) {
                throw new IllegalStateException("missing maven pom.properties for " + id);
            }
            props.load(stream);
        }
        return props.getProperty("version");
    }

    static CartesianOrbit orbit(double[] r, double[] v) {
        var pv = new PVCoordinates(
            new Vector3D(r).scalarMultiply(1000.0),
            new Vector3D(v).scalarMultiply(1000.0)
        );
        return new CartesianOrbit(pv, FRAME, DATE, Constants.WGS84_EARTH_MU);
    }

    static StateCovariance stateCov(double[][] c) {
        var m = MatrixUtils.createRealMatrix(6, 6);
        m.setSubMatrix(new Array2DRowRealMatrix(c).scalarMultiply(1e6).getData(), 0, 0);
        return new StateCovariance(m, DATE, FRAME, OrbitType.CARTESIAN, PositionAngleType.MEAN);
    }

    public static void main(String[] args) throws Exception {
        Locale.setDefault(Locale.ROOT);
        if (args.length != 1 && args.length != 5) {
            System.err.println(
                "usage: java RefStep3OrekitPc <pinned|ordinary> [--bench-warmup W --bench-repeat R]"
            );
            System.exit(2);
        }
        if (!args[0].equals("pinned") && !args[0].equals("ordinary")) {
            System.err.println("first argument must be pinned or ordinary");
            System.exit(2);
        }
        int benchWarmup = 0;
        int benchRepeat = 0;
        if (args.length == 5) {
            if (!args[1].equals("--bench-warmup") || !args[3].equals("--bench-repeat")) {
                System.err.println("expected --bench-warmup W --bench-repeat R");
                System.exit(2);
            }
            benchWarmup = Integer.parseInt(args[2]);
            benchRepeat = Integer.parseInt(args[4]);
        }
        boolean pinned = args[0].equals("pinned");
        String orekit = mavenVersion(CartesianOrbit.class, "org.orekit/orekit");
        String hipparchus = mavenVersion(Vector3D.class, "org.hipparchus/hipparchus-geometry");
        List<String> jvmArgs = ManagementFactory.getRuntimeMXBean().getInputArguments();
        boolean hasXbatch = jvmArgs.contains("-Xbatch");
        if (pinned) {
            if (!"13.1.10".equals(orekit) || !"4.0.3".equals(hipparchus)) {
                throw new IllegalStateException(
                    "pinned Orekit 13.1.10 / Hipparchus 4.0.3 required, found "
                    + orekit + " / " + hipparchus
                );
            }
            if (!hasXbatch) {
                throw new IllegalStateException("pinned Orekit run requires -Xbatch");
            }
        }
        System.out.printf(Locale.ROOT, "# orekit=%s hipparchus=%s java=%s xbatch=%s%n",
                          orekit, hipparchus, System.getProperty("java.version"), hasXbatch);

        BufferedReader reader = new BufferedReader(new InputStreamReader(System.in));
        String header = reader.readLine();
        if (header == null) {
            throw new IllegalStateException("missing covariance header line on stdin");
        }
        String[] htoks = header.trim().split("\\s+");
        if (htoks.length != 19) {
            throw new IllegalStateException("expected 19 header hex tokens, got " + htoks.length);
        }
        double[][] covA = new double[3][3];
        double[][] covB = new double[3][3];
        for (int i = 0; i < 9; i++) {
            covA[i / 3][i % 3] = hexToDouble(htoks[i]);
            covB[i / 3][i % 3] = hexToDouble(htoks[9 + i]);
        }
        double radiusKm = hexToDouble(htoks[18]);
        StateCovariance scA = stateCov(covA);
        StateCovariance scB = stateCov(covB);
        var alfano = new Alfano2005();

        if (benchRepeat > 0) {
            var states = new java.util.ArrayList<double[][]>();
            String line;
            while ((line = reader.readLine()) != null) {
                line = line.trim();
                if (line.isEmpty()) continue;
                String[] toks = line.split("\\s+");
                if (toks.length != 12) {
                    throw new IllegalStateException("expected 12 state hex tokens, got " + toks.length);
                }
                states.add(new double[][] {
                    {hexToDouble(toks[0]), hexToDouble(toks[1]), hexToDouble(toks[2])},
                    {hexToDouble(toks[3]), hexToDouble(toks[4]), hexToDouble(toks[5])},
                    {hexToDouble(toks[6]), hexToDouble(toks[7]), hexToDouble(toks[8])},
                    {hexToDouble(toks[9]), hexToDouble(toks[10]), hexToDouble(toks[11])}
                });
            }
            double sink = 0.0;
            for (int w = 0; w < benchWarmup; w++) {
                for (double[][] st : states) {
                    sink += evalEncounterPc(st[0], st[1], st[2], st[3], scA, scB, radiusKm, alfano);
                }
            }
            double[] samples = new double[benchRepeat];
            for (int r = 0; r < benchRepeat; r++) {
                long t0 = System.nanoTime();
                for (double[][] st : states) {
                    sink += evalEncounterPc(st[0], st[1], st[2], st[3], scA, scB, radiusKm, alfano);
                }
                samples[r] = (System.nanoTime() - t0) / 1.0e9;
            }
            StringBuilder sb = new StringBuilder();
            sb.append("{\"count\":").append(states.size())
              .append(",\"warmup\":").append(benchWarmup)
              .append(",\"sink\":").append(sink)
              .append(",\"samples_s\":[");
            for (int r = 0; r < benchRepeat; r++) {
                if (r > 0) sb.append(',');
                sb.append(String.format(Locale.ROOT, "%.9f", samples[r]));
            }
            sb.append("]}");
            System.out.println(sb);
            return;
        }

        String line;
        while ((line = reader.readLine()) != null) {
            line = line.trim();
            if (line.isEmpty()) continue;
            String[] toks = line.split("\\s+");
            if (toks.length != 12) {
                throw new IllegalStateException("expected 12 state hex tokens, got " + toks.length);
            }
            double[] ra = {hexToDouble(toks[0]), hexToDouble(toks[1]), hexToDouble(toks[2])};
            double[] va = {hexToDouble(toks[3]), hexToDouble(toks[4]), hexToDouble(toks[5])};
            double[] rb = {hexToDouble(toks[6]), hexToDouble(toks[7]), hexToDouble(toks[8])};
            double[] vb = {hexToDouble(toks[9]), hexToDouble(toks[10]), hexToDouble(toks[11])};

            var oa = orbit(ra, va);
            var ob = orbit(rb, vb);
            var encounter = new ShortTermEncounter2DDefinition(oa, scA, ob, scB, radiusKm * 1000.0);
            var pv = encounter.computeOtherRelativeToReferencePVInReferenceInertial();
            var lof = encounter.getEncounterFrame();
            var rot = lof.rotationFromInertial(DATE, oa.getPVCoordinates());
            var projPos = lof.projectOntoCollisionPlane(rot.applyTo(pv.getPosition()));
            double missKm = projPos.getNorm() / 1000.0;
            double relSpeedKmS = pv.getVelocity().getNorm() / 1000.0;

            RealMatrix combined = encounter.computeProjectedCombinedPositionalCovarianceMatrix();
            Vector2D miss = encounter.computeOtherPositionInRotatedCollisionPlane();
            RealMatrix diag;
            boolean asymmetric = false;
            try {
                diag = encounter.computeProjectedAndDiagonalizedCombinedPositionalCovarianceMatrix();
            } catch (MathIllegalArgumentException ex) {
                if (ex.getSpecifier() != LocalizedCoreFormats.NON_SYMMETRIC_MATRIX) {
                    throw ex;
                }
                RealMatrix sym = combined.copy();
                sym.setEntry(1, 0, sym.getEntry(0, 1));
                diag = new EigenDecompositionSymmetric(sym, 1e-8, false).getD();
                asymmetric = true;
            }
            double sxM = Math.sqrt(diag.getEntry(0, 0));
            double syM = Math.sqrt(diag.getEntry(1, 1));
            boolean suppressed = sxM == 0.0 && combined.getEntry(0, 1) == 0.0 && combined.getEntry(0, 0) > 0.0;
            double minorM = suppressed ? Math.sqrt(combined.getEntry(0, 0)) : sxM;
            double pc = (asymmetric || suppressed)
                ? alfano.compute(miss.getX(), miss.getY(), minorM, syM, radiusKm * 1000.0).getValue()
                : alfano.compute(encounter).getValue();

            // Sidereon reports sigma_x_km as the major deviation (syM / 1000) and
            // sigma_z_km as the minor deviation (minorM / 1000).
            System.out.printf(Locale.ROOT, "%s %s %s %s %s%n",
                              doubleToHex(missKm),
                              doubleToHex(relSpeedKmS),
                              doubleToHex(syM / 1000.0),
                              doubleToHex(minorM / 1000.0),
                              doubleToHex(pc));
        }
    }

    static double evalEncounterPc(
        double[] ra, double[] va, double[] rb, double[] vb,
        StateCovariance scA, StateCovariance scB, double radiusKm, Alfano2005 alfano
    ) {
        var oa = orbit(ra, va);
        var ob = orbit(rb, vb);
        var encounter = new ShortTermEncounter2DDefinition(oa, scA, ob, scB, radiusKm * 1000.0);
        RealMatrix combined = encounter.computeProjectedCombinedPositionalCovarianceMatrix();
        Vector2D miss = encounter.computeOtherPositionInRotatedCollisionPlane();
        RealMatrix diag;
        boolean asymmetric = false;
        try {
            diag = encounter.computeProjectedAndDiagonalizedCombinedPositionalCovarianceMatrix();
        } catch (MathIllegalArgumentException ex) {
            if (ex.getSpecifier() != LocalizedCoreFormats.NON_SYMMETRIC_MATRIX) {
                throw ex;
            }
            RealMatrix sym = combined.copy();
            sym.setEntry(1, 0, sym.getEntry(0, 1));
            diag = new EigenDecompositionSymmetric(sym, 1e-8, false).getD();
            asymmetric = true;
        }
        double sxM = Math.sqrt(diag.getEntry(0, 0));
        double syM = Math.sqrt(diag.getEntry(1, 1));
        boolean suppressed = sxM == 0.0 && combined.getEntry(0, 1) == 0.0 && combined.getEntry(0, 0) > 0.0;
        double minorM = suppressed ? Math.sqrt(combined.getEntry(0, 0)) : sxM;
        return (asymmetric || suppressed)
            ? alfano.compute(miss.getX(), miss.getY(), minorM, syM, radiusKm * 1000.0).getValue()
            : alfano.compute(encounter).getValue();
    }
}
