import java.util.Locale;
import java.util.function.DoubleSupplier;
import org.hipparchus.exception.MathRuntimeException;
import org.hipparchus.geometry.euclidean.threed.*;
import org.hipparchus.geometry.euclidean.twod.Vector2D;
import org.hipparchus.linear.*;
import org.orekit.frames.*;
import org.orekit.frames.encounter.*;
import org.orekit.orbits.*;
import org.orekit.propagation.StateCovariance;
import org.orekit.ssa.collision.shorttermencounter.probability.twod.*;
import org.orekit.time.AbsoluteDate;
import org.orekit.utils.*;

class ConjunctionOracle {
    static final Frame FRAME = FramesFactory.getGCRF();
    static final AbsoluteDate DATE = AbsoluteDate.J2000_EPOCH;
    static final ShortTermEncounter2DPOCMethod[] METHODS = {
        new Alfano2005(), new Chan1997(), new Laas2015(), new Patera2005()
    };

    record Body(double[] r, double[] v, double[][] c) {
        CartesianOrbit orbit() {
            var pv = new PVCoordinates(new Vector3D(r).scalarMultiply(1000),
                                       new Vector3D(v).scalarMultiply(1000));
            return new CartesianOrbit(pv, FRAME, DATE, Constants.WGS84_EARTH_MU);
        }

        StateCovariance covariance() {
            var m = MatrixUtils.createRealMatrix(6, 6);
            m.setSubMatrix(new Array2DRowRealMatrix(c).scalarMultiply(1e6).getData(), 0, 0);
            return new StateCovariance(m, DATE, FRAME, OrbitType.CARTESIAN, PositionAngleType.MEAN);
        }
    }

    static void bits(double... values) {
        for (double x : values) System.out.printf(" %016x", Double.doubleToRawLongBits(x));
    }

    static void matrix(RealMatrix m) {
        for (double[] row : m.getData()) bits(row);
    }

    static void run(String name, Body a, Body b, double radius) {
        var encounter = new ShortTermEncounter2DDefinition(a.orbit(), a.covariance(),
            b.orbit(), b.covariance(), radius * 1000);
        System.out.print(name);
        for (Body body : new Body[] {a, b}) {
            bits(body.r); bits(body.v);
            for (double[] row : body.c) bits(row);
        }
        bits(radius);
        var pv = encounter.computeOtherRelativeToReferencePVInReferenceInertial();
        var lof = encounter.getEncounterFrame();
        boolean central = pv.getPosition().getNorm() == 0;
        Rotation rotation;
        if (central) {
            // DefaultEncounterLOF cannot normalize the zero cross product.
            try {
                lof.rotationFromInertial(DATE, a.orbit().getPVCoordinates());
                throw new AssertionError("expected undefined encounter axes");
            } catch (MathRuntimeException expected) {
                rotation = Rotation.IDENTITY; // continuous limit along +X for this grid
            }
        } else {
            rotation = lof.rotationFromInertial(DATE, a.orbit().getPVCoordinates());
        }
        var rows = rotation.getMatrix();
        bits(rows[0]); bits(rows[2]); bits(rows[1]);
        for (Vector3D x : new Vector3D[] {pv.getPosition(), pv.getVelocity()})
            for (double v : x.toArray()) bits(v / 1000);
        var pos = lof.projectOntoCollisionPlane(rotation.applyTo(pv.getPosition()));
        bits(pos.getNorm()/1000, pv.getVelocity().getNorm()/1000);
        var r = new Array2DRowRealMatrix(rows);
        var supplied = new Array2DRowRealMatrix(a.c).add(new Array2DRowRealMatrix(b.c));
        matrix(lof.projectOntoCollisionPlane(r.multiply(supplied.multiplyTransposed(r))));

        RealMatrix combined;
        Vector2D miss;
        RealMatrix diag;
        boolean asymmetric = false;
        if (central) {
            combined = lof.projectOntoCollisionPlane(a.covariance().getMatrix()
                .add(b.covariance().getMatrix()).getSubMatrix(0, 2, 0, 2));
            miss = Vector2D.ZERO;
            diag = new EigenDecompositionSymmetric(combined, 1e-8, false).getD();
        } else {
            combined = encounter.computeProjectedCombinedPositionalCovarianceMatrix();
            miss = encounter.computeOtherPositionInRotatedCollisionPlane();
            try {
                diag = encounter.computeProjectedAndDiagonalizedCombinedPositionalCovarianceMatrix();
            } catch (org.hipparchus.exception.MathIllegalArgumentException ex) {
                if (ex.getSpecifier() != org.hipparchus.exception.LocalizedCoreFormats.NON_SYMMETRIC_MATRIX) throw ex;
                // The eigensolver reads the upper triangle. Its symmetry check can
                // reject transform noise in a nominally zero cross covariance.
                var symmetric = combined.copy();
                symmetric.setEntry(1, 0, symmetric.getEntry(0, 1));
                diag = new EigenDecompositionSymmetric(symmetric, 1e-8, false).getD();
                asymmetric = true;
            }
        }
        matrix(combined);
        double sx = Math.sqrt(diag.getEntry(0, 0)), sy = Math.sqrt(diag.getEntry(1, 1));
        // Hipparchus suppresses a positive diagonal variance below epsilon * max.
        // Alfano then divides by zero. Its scalar entry point accepts the
        // original diagonal dispersion for this axis-aligned encounter.
        boolean suppressed = sx == 0 && combined.getEntry(0, 1) == 0 && combined.getEntry(0, 0) > 0;
        double minor = suppressed ? Math.sqrt(combined.getEntry(0, 0)) : sx;
        if (suppressed && Double.isFinite(METHODS[0].compute(encounter).getValue()))
            throw new AssertionError("expected non-finite Alfano at zero dispersion");
        bits(miss.getX(), miss.getY(), minor, sy);
        final boolean scalar = central || suppressed || asymmetric;
        for (var method : METHODS) {
            DoubleSupplier value = () -> scalar
                ? method.compute(miss.getX(), miss.getY(), minor, sy, radius * 1000).getValue()
                : method.compute(encounter).getValue();
            try {
                bits(value.getAsDouble());
            } catch (MathRuntimeException | org.orekit.errors.OrekitException ex) {
                if (method instanceof Alfano2005) throw ex;
                System.out.print(" " + ex.getClass().getSimpleName());
            }
        }
        System.out.println();
    }

    static String version(Class<?> type, String id) throws Exception {
        var p = new java.util.Properties();
        try (var input = type.getResourceAsStream("/META-INF/maven/" + id + "/pom.properties")) { p.load(input); }
        return p.getProperty("version");
    }

    public static void main(String[] args) throws Exception {
        Locale.setDefault(Locale.ROOT);
        String orekit = version(CartesianOrbit.class, "org.orekit/orekit");
        String hip = version(Vector3D.class, "org.hipparchus/hipparchus-geometry");
        if (!"13.1.10".equals(orekit) || !"4.0.3".equals(hip))
            throw new IllegalStateException(orekit + " / " + hip);
        System.out.println("# Orekit 13.1.10 / Hipparchus 4.0.3, JDK 21 -Xbatch, GCRF at J2000");
        System.out.println("# name, two (r v C) in km, km/s and km^2, radius km, frame x y z, dr dv miss speed, supplied plane covariance km^2, orbital plane covariance m^2, rotated miss and ascending sigmas m, Alfano Chan Laas Patera");
        var a = new Body(new double[]{378.39559,4305.721887,5752.767554},
            new double[]{2.360800244,5.580331936,-4.322349039},
            new double[][]{{44.5757544811362,81.6751751052616,-67.8687662707124},
                           {81.6751751052616,158.453402956163,-128.616921644857},
                           {-67.8687662707124,-128.616921644858,105.490542562701}});
        var b = new Body(new double[]{374.5180598,4307.560983,5751.130418},
            new double[]{-5.388125081,-3.946827739,3.322820358},
            new double[][]{{2.31067077720423,1.69905293875632,-1.4170164577661},
                           {1.69905293875632,1.24957388457206,-1.04174164279599},
                           {-1.4170164577661,-1.04174164279599,0.869260558223714}});
        for (double radius : new double[]{.01, .02, .04}) run("omitron-" + radius, a, b, radius);
        run("oblique", new Body(new double[]{6721,81,-303}, new double[]{.82,7.12,-1.07}, a.c),
            new Body(new double[]{6721.012,80.982,-302.964},new double[]{.47,7.09,-1.19}, b.c), .025);
        var unit = new double[][]{{1,0,0},{0,1,0},{0,0,1}};
        run("head-on", new Body(new double[]{7000,0,0}, new double[]{0,7.5,0}, unit),
            new Body(new double[]{7000.1,0,0}, new double[]{0,-7.5,0},unit),.010);
        // GCRS relative state at the TCA candidate's JD 2458303.0.
        run("tca", new Body(new double[]{0.011940168694315056,-0.017049703327196217,0.00597829306791609},
            new double[]{0.11849189364580938,7.39960364295422,-1.1999689988986944},unit),
            new Body(new double[3],new double[3],unit), .010);
        // GCRS uncertainties at TCA with radial, transverse and normal acceleration noise.
        var tcaPrimary = new Body(new double[]{6.343608497165841,-27.11115574693828,-7.898423225414549},
            new double[]{-0.010974368011585042,0.0009792119730267,-0.012174994349986897},
            new double[][]{{23949.18563935066,4120.754711584425,29476.820340421535},
                           {4120.754711584425,1167.7698804372287,5245.1197554351465},
                           {29476.820340421535,5245.1197554351465,36678.30124055059}});
        var tcaSecondary = new Body(new double[3],new double[3],
            new double[][]{{14815.575737245932,2541.6652288304695,18316.331367896975},
                           {2541.6652288304695,694.3778989038299,3256.056615198289},
                           {18316.331367896975,3256.056615198289,22911.137940765508}});
        run("propagated-tca", tcaPrimary, tcaSecondary, .020);
        // The 4.4.0 propagation uses the other grouping of the covariance products.
        run("propagated-tca-4.4", new Body(tcaPrimary.r, tcaPrimary.v,
            new double[][]{{23949.18563935066,4120.754711584426,29476.82034042153},
                           {4120.754711584426,1167.7698804372287,5245.1197554351465},
                           {29476.82034042153,5245.1197554351465,36678.30124055059}}),
            tcaSecondary, .020);
        var tailCov = new double[][]{{.5,0,0},{0,2,0},{0,0,.5}};
        run("subnormal", new Body(new double[]{0,-7000,0},new double[]{7.5,0,0},tailCov),
            new Body(new double[]{38,-7000,0},new double[]{7.5,0,1},tailCov), .08);
        var thin = new double[][]{{5e-21,0,0},{0,.5,0},{0,0,.5}};
        run("suppressed-minor", new Body(new double[]{0,-7000,0},new double[]{7.5,0,0},thin),
            new Body(new double[]{2e-10,-7000,0},new double[]{7.5,0,1},thin), 1e-10);
        // TNW and the default encounter axes are aligned with GCRF.
        double[][] ellipses = {{1, .000001, 1.00001}, {.01, .03, 2}, {1e-14, 0, 1}};
        int index = 0;
        for (double[] e : ellipses) {
            var c = new double[][]{{e[0]/2, e[1]/2, 0}, {e[1]/2, e[2]/2, 0}, {0,0,.5}};
            a = new Body(new double[]{0,-7000,0}, new double[]{7.5,0,0}, c);
            for (double distance : new double[]{0, .00001, .25, 6, 39}) {
                b = new Body(new double[]{distance,-7000,0}, new double[]{7.5,0,1}, c);
                for (double radius : new double[]{.000001, .08})
                    run("grid-" + ++index, a, b, radius);
            }
        }
    }
}
