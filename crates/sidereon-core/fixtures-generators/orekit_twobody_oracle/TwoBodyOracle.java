// Orekit 13.1.10 / Hipparchus 4.0.3 reference fixture generator for two-body
// anomaly conversions, Keplerian/Circular/Equinoctial element conversions, and
// Keplerian propagation.
//
// Every floating-point value is printed as both a decimal double (for
// readability) and its exact raw IEEE 754 binary64 bit pattern in lowercase
// hexadecimal, preserving signed zeros and exact bit patterns.

import java.util.Locale;

import org.hipparchus.geometry.euclidean.threed.Vector3D;
import org.hipparchus.util.FastMath;
import org.orekit.frames.Frame;
import org.orekit.frames.FramesFactory;
import org.orekit.orbits.CircularOrbit;
import org.orekit.orbits.EquinoctialLongitudeArgumentUtility;
import org.orekit.orbits.EquinoctialOrbit;
import org.orekit.orbits.KeplerianAnomalyUtility;
import org.orekit.orbits.KeplerianOrbit;
import org.orekit.orbits.PositionAngleType;
import org.orekit.time.AbsoluteDate;
import org.orekit.utils.PVCoordinates;

public final class TwoBodyOracle {

    static final double MU_EARTH_KM3_S2 = 398600.4418;
    static final double MU_WGS72_KM3_S2 = 398600.8;
    static final double DEG = FastMath.PI / 180.0;
    static final double TAU = 2.0 * FastMath.PI;

    static String bits(double x) {
        return String.format(Locale.ROOT, "%016x", Double.doubleToRawLongBits(x));
    }

    static double normalize2pi(double angle) {
        double r = angle % TAU;
        if (r < 0.0) {
            r += TAU;
        }
        if (r == 0.0 || r >= TAU) {
            return 0.0;
        }
        return r;
    }

    static String vecJson(Vector3D v) {
        return String.format(
            Locale.ROOT,
            "[\"%s\", \"%s\", \"%s\"]",
            bits(v.getX()), bits(v.getY()), bits(v.getZ())
        );
    }

    static String arrJson(double[] vals) {
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < vals.length; i++) {
            if (i > 0) sb.append(", ");
            sb.append('"').append(bits(vals[i])).append('"');
        }
        sb.append(']');
        return sb.toString();
    }

    public static void main(String[] args) {
        String orekitJar = System.getProperty("oracle.orekitJar", "orekit-13.1.10.jar");
        String hipparchusJar = System.getProperty("oracle.hipparchusJar", "hipparchus-core-4.0.3.jar");
        String javaVersion = System.getProperty("java.runtime.version", System.getProperty("java.version"));

        Frame gcrf = FramesFactory.getGCRF();
        AbsoluteDate epoch = AbsoluteDate.J2000_EPOCH;

        StringBuilder out = new StringBuilder();
        out.append("{\n");
        out.append("  \"_source\": {\n");
        out.append("    \"generator\": \"crates/sidereon-core/fixtures-generators/orekit_twobody_oracle/generate.sh\",\n");
        out.append("    \"orekit\": \"").append(orekitJar).append("\",\n");
        out.append("    \"hipparchus\": \"").append(hipparchusJar).append("\",\n");
        out.append("    \"java\": \"").append(javaVersion).append("\"\n");
        out.append("  },\n");

        // 1. Elliptic anomaly conversions via KeplerianAnomalyUtility.
        double[] ellEccs = {
            0.0, 1.0e-12, 1.0e-6, 0.001, 0.05, 0.1712, 0.37255, 0.72, 0.95, 0.999, 0.999999, 1.0 - 1.0e-8
        };
        double[] ellAngles = {
            0.0, 1.0e-8, 0.05, 0.16666666666666666, 0.5, 1.2, FastMath.PI * 0.5,
            2.4, FastMath.PI - 1.0e-4, FastMath.PI, FastMath.PI + 0.3, 4.7, 6.2, TAU - 1.0e-7
        };
        out.append("  \"elliptic_anomalies\": [\n");
        boolean first = true;
        for (double e : ellEccs) {
            for (double ang : ellAngles) {
                if (!first) out.append(",\n");
                first = false;
                double mToE = normalize2pi(KeplerianAnomalyUtility.ellipticMeanToEccentric(e, ang));
                double mToV = normalize2pi(KeplerianAnomalyUtility.ellipticMeanToTrue(e, ang));
                double eToM = normalize2pi(KeplerianAnomalyUtility.ellipticEccentricToMean(e, ang));
                double eToV = normalize2pi(KeplerianAnomalyUtility.ellipticEccentricToTrue(e, ang));
                double vToE = normalize2pi(KeplerianAnomalyUtility.ellipticTrueToEccentric(e, ang));
                double vToM = normalize2pi(KeplerianAnomalyUtility.ellipticTrueToMean(e, ang));
                out.append(String.format(
                    Locale.ROOT,
                    "    {\"e\": \"%s\", \"angle\": \"%s\", \"m_to_e\": \"%s\", \"m_to_v\": \"%s\", \"e_to_m\": \"%s\", \"e_to_v\": \"%s\", \"v_to_e\": \"%s\", \"v_to_m\": \"%s\"}",
                    bits(e), bits(ang), bits(mToE), bits(mToV), bits(eToM), bits(eToV), bits(vToE), bits(vToM)
                ));
            }
        }
        out.append("\n  ],\n");

        // 2. Hyperbolic anomaly conversions via KeplerianAnomalyUtility.
        double[] hypEccs = {1.000001, 1.01, 1.2, 1.5, 2.0, 2.7696, 5.0, 50.0, 1.0e6};
        double[] hypMeans = {-1000.0, -40.69, -2.5, -0.01, -1.0e-7, 0.0, 1.0e-7, 0.01, 0.5, 2.5, 40.69, 1000.0, 1.0e8};
        out.append("  \"hyperbolic_mean\": [\n");
        first = true;
        for (double e : hypEccs) {
            for (double m : hypMeans) {
                if (!first) out.append(",\n");
                first = false;
                double h = KeplerianAnomalyUtility.hyperbolicMeanToEccentric(e, m);
                double nu = normalize2pi(KeplerianAnomalyUtility.hyperbolicMeanToTrue(e, m));
                out.append(String.format(
                    Locale.ROOT,
                    "    {\"e\": \"%s\", \"m\": \"%s\", \"h\": \"%s\", \"nu\": \"%s\"}",
                    bits(e), bits(m), bits(h), bits(nu)
                ));
            }
        }
        out.append("\n  ],\n");

        double[] hypHs = {-12.0, -3.4631, -0.5, -1.0e-5, 0.0, 1.0e-5, 0.5, 3.4631, 12.0};
        out.append("  \"hyperbolic_eccentric\": [\n");
        first = true;
        for (double e : hypEccs) {
            for (double h : hypHs) {
                if (!first) out.append(",\n");
                first = false;
                double m = KeplerianAnomalyUtility.hyperbolicEccentricToMean(e, h);
                double nu = normalize2pi(KeplerianAnomalyUtility.hyperbolicEccentricToTrue(e, h));
                out.append(String.format(
                    Locale.ROOT,
                    "    {\"e\": \"%s\", \"h\": \"%s\", \"m\": \"%s\", \"nu\": \"%s\"}",
                    bits(e), bits(h), bits(m), bits(nu)
                ));
            }
        }
        out.append("\n  ],\n");

        double[] hypNuFracs = {-0.99, -0.75, -0.25, -0.001, 0.0, 0.001, 0.25, 0.75, 0.99};
        out.append("  \"hyperbolic_true\": [\n");
        first = true;
        for (double e : hypEccs) {
            double limit = FastMath.acos(-1.0 / e);
            for (double frac : hypNuFracs) {
                if (!first) out.append(",\n");
                first = false;
                double nuSigned = frac * limit;
                double h = KeplerianAnomalyUtility.hyperbolicTrueToEccentric(e, nuSigned);
                double m = KeplerianAnomalyUtility.hyperbolicTrueToMean(e, nuSigned);
                out.append(String.format(
                    Locale.ROOT,
                    "    {\"e\": \"%s\", \"nu\": \"%s\", \"h\": \"%s\", \"m\": \"%s\"}",
                    bits(e), bits(nuSigned), bits(h), bits(m)
                ));
            }
        }
        out.append("\n  ],\n");

        // 3. Elliptical inclined and hyperbolic inclined KeplerianOrbit rv2coe / coe2rv / shiftedBy.
        double[][] kepStates = {
            // LEO inclined
            {6524.834, 6862.875, 6448.296, 4.901327, 5.533756, -1.976341, MU_EARTH_KM3_S2},
            // Retrograde inclined LEO
            {-6045.0, -3490.0, 2500.0, -3.457, 6.618, 2.533, 398600.0},
            // Molniya high-eccentricity critical inclination
            {-1529.894287, -2672.877357, -6150.115340, 8.717518, -4.989709, 0.0, MU_EARTH_KM3_S2},
            // Polar eccentric
            {0.0, 7200.0, 1500.0, -0.2, -1.1, 7.6, MU_EARTH_KM3_S2},
            // GTO near perigee
            {6678.0, 1200.0, 400.0, -1.5, 9.8, 1.3, MU_EARTH_KM3_S2},
            // Sun-synchronous retrograde
            {-4200.0, 5100.0, 2900.0, -5.8, -3.9, -2.6, MU_EARTH_KM3_S2},
            // Hyperbolic prograde flyby
            {7000.0, -1200.0, 3100.0, 5.2, 9.8, 4.1, MU_EARTH_KM3_S2},
            // Hyperbolic retrograde flyby
            {-4039.895, 4814.560, 3628.624, -10.38598, -4.77192, 1.74387, 398600.0},
            // High-eccentricity hyperbolic outbound
            {9500.0, 4200.0, -2800.0, 9.1, -7.4, 8.3, MU_EARTH_KM3_S2},
        };
        out.append("  \"keplerian_rv2coe\": [\n");
        for (int i = 0; i < kepStates.length; i++) {
            double[] s = kepStates[i];
            Vector3D r = new Vector3D(s[0], s[1], s[2]);
            Vector3D v = new Vector3D(s[3], s[4], s[5]);
            double mu = s[6];
            KeplerianOrbit ko = new KeplerianOrbit(new PVCoordinates(r, v), gcrf, epoch, mu);
            double p = Vector3D.crossProduct(r, v).getNormSq() / mu;
            if (i > 0) out.append(",\n");
            out.append(String.format(
                Locale.ROOT,
                "    {\"r\": %s, \"v\": %s, \"mu\": \"%s\", \"p\": \"%s\", \"a\": \"%s\", \"e\": \"%s\", \"i\": \"%s\", \"raan\": \"%s\", \"argp\": \"%s\", \"nu\": \"%s\"}",
                vecJson(r), vecJson(v), bits(mu), bits(p), bits(ko.getA()), bits(ko.getE()),
                bits(ko.getI()), bits(normalize2pi(ko.getRightAscensionOfAscendingNode())),
                bits(normalize2pi(ko.getPerigeeArgument())), bits(normalize2pi(ko.getTrueAnomaly()))
            ));
        }
        out.append("\n  ],\n");

        // 4. Circular inclined orbits via CircularOrbit.
        double[][] circSpecs = {
            // a, i_deg, raan_deg, arglat_deg
            {7000.0, 51.64, 120.0, 35.0},
            {7178.137, 98.19, 255.0, 210.0},
            {26560.0, 55.0, 310.0, 355.0},
            {8500.0, 90.0, 0.0, 90.0},
            {7500.0, 145.0, 40.0, 180.0},
        };
        out.append("  \"circular_rv2coe\": [\n");
        for (int i = 0; i < circSpecs.length; i++) {
            double[] c = circSpecs[i];
            KeplerianOrbit seed = new KeplerianOrbit(
                c[0], 0.0, c[1] * DEG, 0.0, c[2] * DEG, c[3] * DEG,
                PositionAngleType.TRUE, gcrf, epoch, MU_EARTH_KM3_S2
            );
            PVCoordinates pv = seed.getPVCoordinates();
            CircularOrbit co = new CircularOrbit(pv, gcrf, epoch, MU_EARTH_KM3_S2);
            KeplerianOrbit ko = new KeplerianOrbit(pv, gcrf, epoch, MU_EARTH_KM3_S2);
            double p = Vector3D.crossProduct(pv.getPosition(), pv.getVelocity()).getNormSq() / MU_EARTH_KM3_S2;
            if (i > 0) out.append(",\n");
            out.append(String.format(
                Locale.ROOT,
                "    {\"r\": %s, \"v\": %s, \"mu\": \"%s\", \"p\": \"%s\", \"a\": \"%s\", \"e\": \"%s\", \"i\": \"%s\", \"raan\": \"%s\", \"arglat\": \"%s\"}",
                vecJson(pv.getPosition()), vecJson(pv.getVelocity()), bits(MU_EARTH_KM3_S2),
                bits(p), bits(co.getA()), bits(ko.getE()), bits(co.getI()),
                bits(normalize2pi(co.getRightAscensionOfAscendingNode())),
                bits(normalize2pi(co.getAlphaV()))
            ));
        }
        out.append("\n  ],\n");

        // 5. Equatorial prograde orbits (circular & eccentric) via EquinoctialOrbit + KeplerianOrbit.
        double[][] eqEquatSpecs = {
            // a, e, lonper_deg, nu_deg
            {42164.17, 0.0, 0.0, 135.0},
            {7000.0, 0.0, 0.0, 310.0},
            {15000.0, 0.35, 42.5, 115.0},
            {24396.0, 0.73, 215.0, 290.0},
        };
        out.append("  \"equatorial_rv2coe\": [\n");
        for (int i = 0; i < eqEquatSpecs.length; i++) {
            double[] c = eqEquatSpecs[i];
            KeplerianOrbit seed = new KeplerianOrbit(
                c[0], c[1], 0.0, c[2] * DEG, 0.0, c[3] * DEG,
                PositionAngleType.TRUE, gcrf, epoch, MU_EARTH_KM3_S2
            );
            PVCoordinates pv = seed.getPVCoordinates();
            EquinoctialOrbit eo = new EquinoctialOrbit(pv, gcrf, epoch, MU_EARTH_KM3_S2);
            KeplerianOrbit ko = new KeplerianOrbit(pv, gcrf, epoch, MU_EARTH_KM3_S2);
            double p = Vector3D.crossProduct(pv.getPosition(), pv.getVelocity()).getNormSq() / MU_EARTH_KM3_S2;
            double lonper = normalize2pi(FastMath.atan2(eo.getEquinoctialEy(), eo.getEquinoctialEx()));
            double truelon = normalize2pi(eo.getLv());
            if (i > 0) out.append(",\n");
            out.append(String.format(
                Locale.ROOT,
                "    {\"r\": %s, \"v\": %s, \"mu\": \"%s\", \"circular\": %s, \"p\": \"%s\", \"a\": \"%s\", \"e\": \"%s\", \"i\": \"%s\", \"lonper\": \"%s\", \"nu\": \"%s\", \"truelon\": \"%s\"}",
                vecJson(pv.getPosition()), vecJson(pv.getVelocity()), bits(MU_EARTH_KM3_S2),
                c[1] == 0.0 ? "true" : "false",
                bits(p), bits(eo.getA()), bits(ko.getE()), bits(ko.getI()),
                bits(lonper), bits(normalize2pi(ko.getTrueAnomaly())), bits(truelon)
            ));
        }
        out.append("\n  ],\n");

        // 6. coe2rv via KeplerianOrbit.getPVCoordinates (elliptic, circular, equatorial, retrograde, hyperbolic).
        double[][] coe2rvCases = {
            // a, e, i_deg, raan_deg, argp_deg, nu_deg, mu, type(0=EI,1=EE,2=CI,3=CE)
            {8788.0, 0.1712, 153.2, 255.3, 20.07, 28.45, 398600.0, 0},
            {7078.137, 0.0012, 98.19, 30.0, 90.0, 215.0, MU_EARTH_KM3_S2, 0},
            {26600.0, 0.72, 63.43, 40.0, 270.0, 125.0, MU_EARTH_KM3_S2, 0},
            {15000.0, 0.4, 0.0, 0.0, 75.0, 140.0, MU_EARTH_KM3_S2, 1},
            {12000.0, 0.25, 180.0, 0.0, 210.0, 35.0, MU_EARTH_KM3_S2, 1},
            {7000.0, 0.0, 51.64, 120.0, 0.0, 240.0, MU_EARTH_KM3_S2, 2},
            {42164.17, 0.0, 0.0, 0.0, 0.0, 65.0, MU_EARTH_KM3_S2, 3},
            {8000.0, 0.0, 180.0, 0.0, 0.0, 285.0, MU_EARTH_KM3_S2, 3},
            {-16725.252851672685, 1.4, 30.0, 40.0, 60.0, 30.0, 398600.0, 0},
            {-12000.0, 2.2, 115.0, 200.0, 15.0, 320.0, MU_EARTH_KM3_S2, 0},
            {-9000.0, 1.8, 0.0, 0.0, 130.0, 45.0, MU_EARTH_KM3_S2, 1},
        };
        out.append("  \"coe2rv\": [\n");
        for (int i = 0; i < coe2rvCases.length; i++) {
            double[] c = coe2rvCases[i];
            double a = c[0], e = c[1], incl = c[2] * DEG, raan = c[3] * DEG, argp = c[4] * DEG, nu = c[5] * DEG, mu = c[6];
            int kind = (int) c[7];
            double p = a * (1.0 - e * e);
            double nuForOrekit = (e > 1.0 && nu > FastMath.PI) ? (nu - TAU) : nu;
            KeplerianOrbit ko = new KeplerianOrbit(a, e, incl, argp, raan, nuForOrekit, PositionAngleType.TRUE, gcrf, epoch, mu);
            PVCoordinates pv = ko.getPVCoordinates();
            if (i > 0) out.append(",\n");
            out.append(String.format(
                Locale.ROOT,
                "    {\"kind\": %d, \"p\": \"%s\", \"a\": \"%s\", \"e\": \"%s\", \"i\": \"%s\", \"raan\": \"%s\", \"argp\": \"%s\", \"nu\": \"%s\", \"mu\": \"%s\", \"r\": %s, \"v\": %s}",
                kind, bits(p), bits(a), bits(e), bits(incl), bits(raan), bits(argp), bits(nuForOrekit), bits(mu),
                vecJson(pv.getPosition()), vecJson(pv.getVelocity())
            ));
        }
        out.append("\n  ],\n");

        // 7. propagate_kepler via KeplerianOrbit.shiftedBy.
        double[][] propCases = {
            // a, e, i_deg, raan_deg, argp_deg, nu_deg, mu, dt
            {7000.0, 0.12, 51.0, 40.0, 25.0, 10.0, MU_EARTH_KM3_S2, 900.0},
            {7000.0, 0.12, 51.0, 40.0, 25.0, 10.0, MU_EARTH_KM3_S2, -1800.0},
            {26600.0, 0.72, 63.43, 40.0, 270.0, 15.0, MU_EARTH_KM3_S2, 21600.0},
            {24396.0, 0.73, 7.0, 10.0, 178.0, 350.0, MU_EARTH_KM3_S2, 86400.0},
            {-8000.0, 1.5, 35.0, 10.0, 20.0, 22.91831180523293, MU_EARTH_KM3_S2, 500.0},
            {-8000.0, 1.5, 35.0, 10.0, 20.0, 337.08168819476707, MU_EARTH_KM3_S2, 1200.0},
            {-15000.0, 2.7696, 20.0, 50.0, 100.0, 0.0, MU_EARTH_KM3_S2, 10800.0},
        };
        out.append("  \"propagate_kepler\": [\n");
        for (int i = 0; i < propCases.length; i++) {
            double[] c = propCases[i];
            double a = c[0], e = c[1], incl = c[2] * DEG, raan = c[3] * DEG, argp = c[4] * DEG, nu = c[5] * DEG, mu = c[6], dt = c[7];
            double p = a * (1.0 - e * e);
            double nuIn = (e > 1.0 && nu > FastMath.PI) ? (nu - TAU) : nu;
            double m0 = (e < 1.0)
                ? KeplerianAnomalyUtility.ellipticTrueToMean(e, nuIn)
                : KeplerianAnomalyUtility.hyperbolicTrueToMean(e, nuIn);
            KeplerianOrbit ko = new KeplerianOrbit(a, e, incl, argp, raan, m0, PositionAngleType.MEAN, gcrf, epoch, mu);
            KeplerianOrbit shifted = ko.shiftedBy(dt);
            double nuOut = normalize2pi(shifted.getTrueAnomaly());
            if (i > 0) out.append(",\n");
            out.append(String.format(
                Locale.ROOT,
                "    {\"p\": \"%s\", \"a\": \"%s\", \"e\": \"%s\", \"i\": \"%s\", \"raan\": \"%s\", \"argp\": \"%s\", \"nu\": \"%s\", \"mu\": \"%s\", \"dt\": \"%s\", \"nu_out\": \"%s\"}",
                bits(p), bits(a), bits(e), bits(incl), bits(raan), bits(argp), bits(nuIn), bits(mu), bits(dt), bits(nuOut)
            ));
        }
        out.append("\n  ],\n");

        // 8. EquinoctialOrbit rv2eq, eq2rv, rv2mee, eq2mee, mee2eq (prograde elliptic, incl. WGS-72 seed states).
        double[][] eqStates = {
            // Inclined eccentric LEO
            {6524.834, 6862.875, 6448.296, 4.901327, 5.533756, -1.976341, MU_EARTH_KM3_S2},
            // Circular equatorial GEO
            {42164.17, 0.0, 0.0, 0.0, 3.07466, 0.0, MU_EARTH_KM3_S2},
            // Elliptical equatorial GTO
            {6678.0, 0.0, 0.0, 0.0, 10.15, 0.0, MU_EARTH_KM3_S2},
            // Polar circular
            {0.0, 7000.0, 0.0, 0.0, 0.0, FastMath.sqrt(MU_EARTH_KM3_S2 / 7000.0), MU_EARTH_KM3_S2},
            // High-inclination sun-sync
            {-4200.0, 5100.0, 2900.0, -5.8, -3.9, -2.6, MU_EARTH_KM3_S2},
            // Molniya high eccentricity
            {-1529.894287, -2672.877357, -6150.115340, 8.717518, -4.989709, 0.0, MU_EARTH_KM3_S2},
            // ISS-like WGS-72 seed state
            {-6045.0, -3490.0, 2500.0, -3.457, 6.618, 2.533, MU_WGS72_KM3_S2},
            // Near-equatorial GEO WGS-72 seed state
            {29814.5, 29814.5, 10.0, -2.1741, 2.1741, 0.002, MU_WGS72_KM3_S2},
        };
        out.append("  \"equinoctial_rv2eq\": [\n");
        for (int i = 0; i < eqStates.length; i++) {
            double[] s = eqStates[i];
            Vector3D r = new Vector3D(s[0], s[1], s[2]);
            Vector3D v = new Vector3D(s[3], s[4], s[5]);
            double mu = s[6];
            EquinoctialOrbit eo = new EquinoctialOrbit(new PVCoordinates(r, v), gcrf, epoch, mu);
            double pMee = Vector3D.crossProduct(r, v).getNormSq() / mu;
            double lm = normalize2pi(eo.getLM());
            double lv = normalize2pi(eo.getLv());
            // Reconstruct PV from EquinoctialOrbit(a, ex, ey, hx, hy, lm, MEAN)
            EquinoctialOrbit eoFromMean = new EquinoctialOrbit(
                eo.getA(), eo.getEquinoctialEx(), eo.getEquinoctialEy(),
                eo.getHx(), eo.getHy(), lm, PositionAngleType.MEAN, gcrf, epoch, mu
            );
            PVCoordinates pvBack = eoFromMean.getPVCoordinates();
            double lvFromMean = normalize2pi(
                EquinoctialLongitudeArgumentUtility.meanToTrue(eo.getEquinoctialEx(), eo.getEquinoctialEy(), lm)
            );
            double lmFromTrue = normalize2pi(
                EquinoctialLongitudeArgumentUtility.trueToMean(eo.getEquinoctialEx(), eo.getEquinoctialEy(), lv)
            );
            if (i > 0) out.append(",\n");
            out.append(String.format(
                Locale.ROOT,
                "    {\"r\": %s, \"v\": %s, \"mu\": \"%s\", \"a\": \"%s\", \"h\": \"%s\", \"k\": \"%s\", \"p\": \"%s\", \"q\": \"%s\", \"lambda\": \"%s\", \"mee_p\": \"%s\", \"mee_l\": \"%s\", \"eq2rv_r\": %s, \"eq2rv_v\": %s, \"eq2mee_l\": \"%s\", \"mee2eq_lambda\": \"%s\"}",
                vecJson(r), vecJson(v), bits(mu),
                bits(eo.getA()), bits(eo.getEquinoctialEy()), bits(eo.getEquinoctialEx()),
                bits(eo.getHy()), bits(eo.getHx()), bits(lm),
                bits(pMee), bits(lv),
                vecJson(pvBack.getPosition()), vecJson(pvBack.getVelocity()),
                bits(lvFromMean), bits(lmFromTrue)
            ));
        }
        out.append("\n  ]\n");
        out.append("}\n");

        System.out.print(out.toString());
    }
}
