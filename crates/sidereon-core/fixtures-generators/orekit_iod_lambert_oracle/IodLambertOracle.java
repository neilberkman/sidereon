import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HexFormat;

import org.hipparchus.geometry.euclidean.threed.Vector3D;
import org.orekit.control.heuristics.lambert.LambertBoundaryConditions;
import org.orekit.control.heuristics.lambert.LambertBoundaryVelocities;
import org.orekit.control.heuristics.lambert.LambertSolver;
import org.orekit.estimation.iod.IodGauss;
import org.orekit.estimation.iod.IodGibbs;
import org.orekit.estimation.iod.IodHerrickGibbs;
import org.orekit.estimation.iod.IodLambert;
import org.orekit.frames.Frame;
import org.orekit.frames.FramesFactory;
import org.orekit.orbits.KeplerianMotionCartesianUtility;
import org.orekit.orbits.Orbit;
import org.orekit.time.AbsoluteDate;
import org.orekit.utils.PVCoordinates;

/**
 * Generates bit-exact IEEE-754 reference fixtures for initial orbit
 * determination (Gibbs, Herrick-Gibbs, Gauss) and Lambert transfers using
 * Orekit 13.1.10 and Hipparchus 4.0.3 in km and seconds.
 */
public final class IodLambertOracle {
    private static final double MU = 398600.4415;

    private static String hex(double value) {
        if (!Double.isFinite(value)) {
            throw new IllegalArgumentException("non-finite oracle entry: " + value);
        }
        return "\"0x" + HexFormat.of().toHexDigits(Double.doubleToRawLongBits(value)) + "\"";
    }

    private static String vecHex(Vector3D v) {
        return "[" + hex(v.getX()) + ", " + hex(v.getY()) + ", " + hex(v.getZ()) + "]";
    }

    private static String arrHex(double[] a) {
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < a.length; i++) {
            if (i > 0) {
                sb.append(", ");
            }
            sb.append(hex(a[i]));
        }
        return sb.append("]").toString();
    }

    private static Vector3D[] propagatePositions(
            Vector3D r0, Vector3D v0, double dt1, double dt2, double dt3) {
        Vector3D p1 = dt1 == 0.0 ? r0
                : KeplerianMotionCartesianUtility.predictPositionVelocity(dt1, r0, v0, MU).getPosition();
        Vector3D p2 = dt2 == 0.0 ? r0
                : KeplerianMotionCartesianUtility.predictPositionVelocity(dt2, r0, v0, MU).getPosition();
        Vector3D p3 = dt3 == 0.0 ? r0
                : KeplerianMotionCartesianUtility.predictPositionVelocity(dt3, r0, v0, MU).getPosition();
        return new Vector3D[]{p1, p2, p3};
    }

    private static void appendGibbsCase(
            StringBuilder out, boolean first, String name,
            Vector3D r1, Vector3D r2, Vector3D r3,
            double t1, double t2, double t3, Frame frame) {
        if (!first) {
            out.append(",\n");
        }
        AbsoluteDate epoch = AbsoluteDate.J2000_EPOCH;
        Orbit orbit = new IodGibbs(MU).estimate(
                frame, r1, epoch.shiftedBy(t1), r2, epoch.shiftedBy(t2), r3, epoch.shiftedBy(t3));
        double theta12 = Vector3D.angle(r1, r2);
        double theta23 = Vector3D.angle(r2, r3);
        out.append("    {\n")
           .append("      \"name\": \"").append(name).append("\",\n")
           .append("      \"r1\": ").append(vecHex(r1)).append(",\n")
           .append("      \"r2\": ").append(vecHex(r2)).append(",\n")
           .append("      \"r3\": ").append(vecHex(r3)).append(",\n")
           .append("      \"v2\": ").append(vecHex(orbit.getVelocity())).append(",\n")
           .append("      \"theta12\": ").append(hex(theta12)).append(",\n")
           .append("      \"theta23\": ").append(hex(theta23)).append("\n")
           .append("    }");
    }

    private static void appendHgibbsCase(
            StringBuilder out, boolean first, String name,
            Vector3D r1, Vector3D r2, Vector3D r3,
            double dt1, double dt2, double dt3, Frame frame) {
        if (!first) {
            out.append(",\n");
        }
        // Use exact dyadic Julian-day offsets (powers of 2 or multiples of 1/86400)
        // so (jd_i - jd_j) * 86400.0 matches Orekit's durationFrom(t_j) bit for bit.
        double jd0 = 2451545.0;
        double jd1 = jd0 + dt1 / 86400.0;
        double jd2 = jd0 + dt2 / 86400.0;
        double jd3 = jd0 + dt3 / 86400.0;
        double s21 = (jd2 - jd1) * 86400.0;
        double s31 = (jd3 - jd1) * 86400.0;
        AbsoluteDate t0 = AbsoluteDate.J2000_EPOCH;
        Orbit orbit = new IodHerrickGibbs(MU).estimate(
                frame, r1, t0, r2, t0.shiftedBy(s21), r3, t0.shiftedBy(s31));
        double theta12 = Vector3D.angle(r1, r2);
        double theta23 = Vector3D.angle(r2, r3);
        out.append("    {\n")
           .append("      \"name\": \"").append(name).append("\",\n")
           .append("      \"r1\": ").append(vecHex(r1)).append(",\n")
           .append("      \"r2\": ").append(vecHex(r2)).append(",\n")
           .append("      \"r3\": ").append(vecHex(r3)).append(",\n")
           .append("      \"jd\": ").append(arrHex(new double[]{jd1, jd2, jd3})).append(",\n")
           .append("      \"v2\": ").append(vecHex(orbit.getVelocity())).append(",\n")
           .append("      \"theta12\": ").append(hex(theta12)).append(",\n")
           .append("      \"theta23\": ").append(hex(theta23)).append("\n")
           .append("    }");
    }

    private static void appendGaussCase(
            StringBuilder out, boolean first, String name,
            double[] dec, double[] ra, double[] jd, double[] jdf,
            Vector3D[] sites, Frame frame) {
        if (!first) {
            out.append(",\n");
        }
        double tau1 = ((jd[0] - jd[1]) + (jdf[0] - jdf[1])) * 86400.0;
        double tau3 = ((jd[2] - jd[1]) + (jdf[2] - jdf[1])) * 86400.0;
        Vector3D[] los = new Vector3D[3];
        for (int i = 0; i < 3; i++) {
            los[i] = new Vector3D(ra[i], dec[i]);
        }
        AbsoluteDate t2 = AbsoluteDate.J2000_EPOCH;
        Orbit orbit = new IodGauss(MU).estimate(
                frame,
                sites[0], t2.shiftedBy(tau1), los[0],
                sites[1], t2, los[1],
                sites[2], t2.shiftedBy(tau3), los[2]);
        out.append("    {\n")
           .append("      \"name\": \"").append(name).append("\",\n")
           .append("      \"decl\": ").append(arrHex(dec)).append(",\n")
           .append("      \"rtasc\": ").append(arrHex(ra)).append(",\n")
           .append("      \"jd\": ").append(arrHex(jd)).append(",\n")
           .append("      \"jdf\": ").append(arrHex(jdf)).append(",\n")
           .append("      \"rseci\": [").append(vecHex(sites[0])).append(", ")
           .append(vecHex(sites[1])).append(", ").append(vecHex(sites[2])).append("],\n")
           .append("      \"r2\": ").append(vecHex(orbit.getPosition())).append(",\n")
           .append("      \"v2\": ").append(vecHex(orbit.getVelocity())).append("\n")
           .append("    }");
    }

    private static void appendLambertCase(
            StringBuilder out, boolean first, String name,
            Vector3D r1, Vector3D r2, boolean shortWay, double dt, Frame frame) {
        if (!first) {
            out.append(",\n");
        }
        AbsoluteDate t0 = AbsoluteDate.J2000_EPOCH;
        AbsoluteDate t1 = t0.shiftedBy(dt);
        LambertBoundaryConditions bc = new LambertBoundaryConditions(t0, r1, t1, r2, frame);
        LambertBoundaryVelocities v = new LambertSolver(MU).solve(shortWay, 0, bc);
        Orbit iodOrbit = new IodLambert(MU).estimate(frame, shortWay, 0, r1, t0, r2, t1);
        if (!v.getInitialVelocity().equals(iodOrbit.getVelocity())) {
            throw new IllegalStateException("IodLambert and LambertSolver disagreed on " + name);
        }
        out.append("    {\n")
           .append("      \"name\": \"").append(name).append("\",\n")
           .append("      \"r1\": ").append(vecHex(r1)).append(",\n")
           .append("      \"r2\": ").append(vecHex(r2)).append(",\n")
           .append("      \"short_way\": ").append(shortWay).append(",\n")
           .append("      \"dt\": ").append(hex(dt)).append(",\n")
           .append("      \"v1\": ").append(vecHex(v.getInitialVelocity())).append(",\n")
           .append("      \"v2\": ").append(vecHex(v.getTerminalVelocity())).append("\n")
           .append("    }");
    }

    private static void appendSyntheticGauss(
            StringBuilder out, boolean first, String name,
            Vector3D r0, Vector3D v0, double dt1, double dt3,
            Vector3D[] sites, Frame frame) {
        Vector3D[] pos = propagatePositions(r0, v0, dt1, 0.0, dt3);
        double[] dec = new double[3];
        double[] ra = new double[3];
        for (int i = 0; i < 3; i++) {
            Vector3D rho = pos[i].subtract(sites[i]);
            dec[i] = rho.getDelta();
            ra[i] = rho.getAlpha();
        }
        double[] jd = {2451545.0, 2451545.0, 2451545.0};
        double[] jdf = {dt1 / 86400.0, 0.0, dt3 / 86400.0};
        appendGaussCase(out, first, name, dec, ra, jd, jdf, sites, frame);
    }

    public static void main(String[] args) throws IOException {
        Frame gcrf = FramesFactory.getGCRF();
        StringBuilder out = new StringBuilder();
        out.append("{\n");
        out.append("  \"meta\": {\n");
        out.append("    \"reference\": \"Orekit 13.1.10 / Hipparchus 4.0.3\",\n");
        out.append("    \"java_version\": \"").append(System.getProperty("java.version")).append("\",\n");
        out.append("    \"mu_km3_s2\": ").append(MU).append(",\n");
        out.append("    \"units\": \"km, s, rad\"\n");
        out.append("  },\n");

        // --- Gibbs cases ---
        out.append("  \"gibbs\": [\n");
        appendGibbsCase(out, true, "polar_elliptic_arc",
                new Vector3D(0.0, 0.0, 6378.137),
                new Vector3D(0.0, -4464.696, -5102.509),
                new Vector3D(0.0, 5740.323, 3189.068),
                0.0, 2000.0, 4200.0, gcrf);
        appendGibbsCase(out, false, "inclined_elliptic_high_lat",
                new Vector3D(-294.32, 4265.1, 5986.7),
                new Vector3D(-1365.5, 3637.6, 6346.8),
                new Vector3D(-2940.3, 2473.7, 6555.8),
                0.0, 200.0, 400.0, gcrf);
        Vector3D[] circEq = propagatePositions(
                new Vector3D(7000.0, 0.0, 0.0),
                new Vector3D(0.0, Math.sqrt(MU / 7000.0), 0.0),
                0.0, 1200.0, 2400.0);
        appendGibbsCase(out, false, "circular_equatorial",
                circEq[0], circEq[1], circEq[2], 0.0, 1200.0, 2400.0, gcrf);
        Vector3D[] eccInc = propagatePositions(
                new Vector3D(6800.0, 1200.0, -800.0),
                new Vector3D(-1.5, 7.8, 3.2),
                0.0, 1500.0, 3600.0);
        appendGibbsCase(out, false, "eccentric_inclined",
                eccInc[0], eccInc[1], eccInc[2], 0.0, 1500.0, 3600.0, gcrf);
        Vector3D[] retro = propagatePositions(
                new Vector3D(8000.0, 0.0, 1000.0),
                new Vector3D(0.5, -6.8, 1.8),
                0.0, 1800.0, 3900.0);
        appendGibbsCase(out, false, "retrograde",
                retro[0], retro[1], retro[2], 0.0, 1800.0, 3900.0, gcrf);
        Vector3D[] hyper = propagatePositions(
                new Vector3D(7000.0, 0.0, 0.0),
                new Vector3D(1.0, 12.5, 2.0),
                -400.0, 0.0, 500.0);
        appendGibbsCase(out, false, "hyperbolic",
                hyper[0], hyper[1], hyper[2], -400.0, 0.0, 500.0, gcrf);
        out.append("\n  ],\n");

        // --- Herrick-Gibbs cases ---
        out.append("  \"hgibbs\": [\n");
        appendHgibbsCase(out, true, "short_arc_inclined",
                new Vector3D(3419.85564, 6019.82602, 2784.60022),
                new Vector3D(2935.91195, 6326.18324, 2660.59584),
                new Vector3D(2434.95202, 6597.38674, 2521.52311),
                0.0, 76.48, 153.04, gcrf);
        Vector3D[] hgCirc = propagatePositions(
                new Vector3D(7000.0, 0.0, 0.0),
                new Vector3D(0.0, Math.sqrt(MU / 7000.0), 0.0),
                -60.0, 0.0, 60.0);
        appendHgibbsCase(out, false, "circular_symmetric",
                hgCirc[0], hgCirc[1], hgCirc[2], -60.0, 0.0, 60.0, gcrf);
        Vector3D[] hgEcc = propagatePositions(
                new Vector3D(7200.0, -1500.0, 2100.0),
                new Vector3D(2.1, 7.4, -1.9),
                -45.0, 0.0, 75.0);
        appendHgibbsCase(out, false, "eccentric_asymmetric",
                hgEcc[0], hgEcc[1], hgEcc[2], -45.0, 0.0, 75.0, gcrf);
        Vector3D[] hgRetro = propagatePositions(
                new Vector3D(9000.0, 2000.0, -1000.0),
                new Vector3D(-1.2, -6.5, -2.3),
                -90.0, 0.0, 90.0);
        appendHgibbsCase(out, false, "retrograde_short",
                hgRetro[0], hgRetro[1], hgRetro[2], -90.0, 0.0, 90.0, gcrf);
        Vector3D[] hgHyper = propagatePositions(
                new Vector3D(7500.0, 500.0, -300.0),
                new Vector3D(2.0, 11.8, 3.1),
                -30.0, 0.0, 40.0);
        appendHgibbsCase(out, false, "hyperbolic_short",
                hgHyper[0], hgHyper[1], hgHyper[2], -30.0, 0.0, 40.0, gcrf);
        double copa4 = Math.toRadians(4.0);
        appendHgibbsCase(out, false, "out_of_plane_4deg",
                new Vector3D(
                        7000.0 * Math.cos(-0.01) * Math.cos(copa4),
                        7000.0 * Math.sin(-0.01) * Math.cos(copa4),
                        7000.0 * Math.sin(copa4)),
                new Vector3D(7000.0, 0.0, 0.0),
                new Vector3D(7000.0 * Math.cos(0.01), 7000.0 * Math.sin(0.01), 0.0),
                0.0, 10.0, 20.0, gcrf);
        out.append("\n  ],\n");

        // --- Gauss angles-only cases ---
        out.append("  \"gauss\": [\n");
        appendGaussCase(out, true, "mid_latitude_optical_arc",
                new double[]{Math.toRadians(-8.783), Math.toRadians(-12.074), Math.toRadians(-15.105)},
                new double[]{Math.toRadians(43.537), Math.toRadians(54.420), Math.toRadians(64.318)},
                new double[]{2451545.0, 2451545.0, 2451545.0},
                new double[]{0.0, 118.104 / 86400.0, 237.577 / 86400.0},
                new Vector3D[]{
                    new Vector3D(3489.8, 3430.2, 4078.5),
                    new Vector3D(3460.1, 3460.1, 4078.5),
                    new Vector3D(3429.9, 3490.1, 4078.5),
                }, gcrf);
        appendGaussCase(out, false, "platform_det_case",
                new double[]{Math.toRadians(-7.516836), Math.toRadians(25.113977), Math.toRadians(52.912362)},
                new double[]{Math.toRadians(0.939913), Math.toRadians(45.025748), Math.toRadians(78.856422)},
                new double[]{2456159.5, 2456159.5, 2456159.5},
                new double[]{0.0, 118.104 / 86400.0, 237.577 / 86400.0},
                new Vector3D[]{
                    new Vector3D(1344.143, 6068.601, 1429.311),
                    new Vector3D(1291.773, 6080.036, 1429.311),
                    new Vector3D(1238.514, 6091.119, 1429.311),
                }, gcrf);
        double we = 7.292115e-5;
        Vector3D[] leoSites = new Vector3D[3];
        double[] leoT = {-90.0, 0.0, 90.0};
        for (int i = 0; i < 3; i++) {
            double phi = we * leoT[i];
            leoSites[i] = new Vector3D(5500.0 * Math.cos(phi), 5500.0 * Math.sin(phi), 3200.0);
        }
        appendSyntheticGauss(out, false, "leo_inclined",
                new Vector3D(6400.0, 1500.0, 3500.0),
                new Vector3D(-2.5, 6.8, 1.9),
                -90.0, 90.0, leoSites, gcrf);
        Vector3D[] meoSites = new Vector3D[3];
        double[] meoT = {-300.0, 0.0, 300.0};
        for (int i = 0; i < 3; i++) {
            double phi = 0.4 + we * meoT[i];
            meoSites[i] = new Vector3D(6000.0 * Math.cos(phi), 6000.0 * Math.sin(phi), 2150.0);
        }
        appendSyntheticGauss(out, false, "meo_eccentric",
                new Vector3D(18000.0, 12000.0, 6000.0),
                new Vector3D(-2.2, 3.1, 1.4),
                -300.0, 300.0, meoSites, gcrf);
        Vector3D[] geoSites = new Vector3D[3];
        double[] geoT = {-600.0, 0.0, 600.0};
        for (int i = 0; i < 3; i++) {
            double phi = -0.2 + we * geoT[i];
            geoSites[i] = new Vector3D(5800.0 * Math.cos(phi), 5800.0 * Math.sin(phi), 2600.0);
        }
        appendSyntheticGauss(out, false, "geo_circular",
                new Vector3D(42164.0, 0.0, 0.0),
                new Vector3D(0.0, Math.sqrt(MU / 42164.0), 0.1),
                -600.0, 600.0, geoSites, gcrf);
        Vector3D[] heoSites = new Vector3D[3];
        double[] heoT = {-900.0, 0.0, 900.0};
        for (int i = 0; i < 3; i++) {
            double phi = 1.0 + we * heoT[i];
            heoSites[i] = new Vector3D(5000.0 * Math.cos(phi), 5000.0 * Math.sin(phi), 3900.0);
        }
        appendSyntheticGauss(out, false, "heo_above_50000km",
                new Vector3D(35000.0, 48000.0, 22000.0),
                new Vector3D(-1.6, 1.1, 0.9),
                -900.0, 900.0, heoSites, gcrf);
        appendSyntheticGauss(out, false, "retrograde_meo",
                new Vector3D(15000.0, 8000.0, 4000.0),
                new Vector3D(2.3, -3.5, 1.7),
                -300.0, 300.0, meoSites, gcrf);
        out.append("\n  ],\n");

        // --- Lambert cases (nrev = 0, well-conditioned) ---
        out.append("  \"lambert\": [\n");
        appendLambertCase(out, true, "equatorial_ellip_short",
                new Vector3D(15945.34, 0.0, 0.0),
                new Vector3D(12214.83899, 10249.46731, 0.0),
                true, 4560.0, gcrf);
        appendLambertCase(out, false, "equatorial_ellip_long",
                new Vector3D(15945.34, 0.0, 0.0),
                new Vector3D(12214.83899, 10249.46731, 0.0),
                false, 4560.0, gcrf);
        appendLambertCase(out, false, "inclined_elliptic_3600s",
                new Vector3D(5000.0, 10000.0, 2100.0),
                new Vector3D(-14600.0, 2500.0, 7000.0),
                true, 3600.0, gcrf);
        appendLambertCase(out, false, "circular_90_short",
                new Vector3D(7000.0, 0.0, 0.0),
                new Vector3D(0.0, 7000.0, 0.0),
                true, 1457.097, gcrf);
        appendLambertCase(out, false, "circular_90_long",
                new Vector3D(7000.0, 0.0, 0.0),
                new Vector3D(0.0, 7000.0, 0.0),
                false, 4371.291, gcrf);
        appendLambertCase(out, false, "hyperbolic_short",
                new Vector3D(15945.34, 0.0, 0.0),
                new Vector3D(12214.83899, 10249.46731, 0.0),
                true, 600.0, gcrf);
        appendLambertCase(out, false, "hyperbolic_long",
                new Vector3D(7000.0, 0.0, 0.0),
                new Vector3D(0.0, 9000.0, 2000.0),
                false, 900.0, gcrf);
        appendLambertCase(out, false, "inclined_retrograde",
                new Vector3D(7000.0, 1000.0, -500.0),
                new Vector3D(-3000.0, 6500.0, 2000.0),
                true, 1800.0, gcrf);
        appendLambertCase(out, false, "equatorial_retrograde",
                new Vector3D(8000.0, 0.0, 0.0),
                new Vector3D(4000.0, -7000.0, 0.0),
                true, 2200.0, gcrf);
        appendLambertCase(out, false, "geo_transfer",
                new Vector3D(6678.0, 0.0, 0.0),
                new Vector3D(-38000.0, 18000.0, 5000.0),
                true, 18500.0, gcrf);
        out.append("\n  ]\n");
        out.append("}\n");

        Files.createDirectories(Path.of(args[0]).getParent());
        Files.writeString(Path.of(args[0]), out.toString());
    }
}
