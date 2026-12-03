// Orekit reference for Eckstein-Hechler and Brouwer-Lyddane propagation and
// mean and osculating elements in EME2000. The output follows the _source
// member of the fixture. Every floating-point value is printed as its raw
// IEEE 754 bits in hexadecimal, round-tripping exactly, including signed zero.

import java.io.File;
import java.util.Locale;

import org.hipparchus.fraction.Fraction;
import org.hipparchus.geometry.euclidean.threed.Vector3D;
import org.orekit.attitudes.FrameAlignedProvider;
import org.orekit.data.DataContext;
import org.orekit.data.DirectoryCrawler;
import org.orekit.errors.OrekitException;
import org.orekit.frames.Frame;
import org.orekit.frames.FramesFactory;
import org.orekit.orbits.CartesianOrbit;
import org.orekit.orbits.CircularOrbit;
import org.orekit.orbits.KeplerianOrbit;
import org.orekit.orbits.Orbit;
import org.orekit.orbits.OrbitType;
import org.orekit.orbits.PositionAngleType;
import org.orekit.propagation.PropagationType;
import org.orekit.propagation.analytical.BrouwerLyddanePropagator;
import org.orekit.propagation.analytical.EcksteinHechlerPropagator;
import org.orekit.propagation.conversion.osc2mean.BrouwerLyddaneTheory;
import org.orekit.propagation.conversion.osc2mean.EcksteinHechlerTheory;
import org.orekit.propagation.conversion.osc2mean.FixedPointConverter;
import org.orekit.time.AbsoluteDate;
import org.orekit.time.TimeScalesFactory;
import org.orekit.utils.PVCoordinates;
import org.orekit.utils.units.Unit;

public final class AnalyticPropagatorOracle {

    static final Unit KM = Unit.KILOMETRE;
    static final Unit KM_S = KM.divide("km/s", Unit.SECOND);
    static final Unit KM3_S2 = KM.power(null, new Fraction(3))
                                 .divide("km³/s²", Unit.SECOND.power(null, Fraction.TWO));
    static final double MU_KM3_S2 = 398600.4418;
    static final double RE_KM = 6378.137;
    static final double MU = KM3_S2.toSI(MU_KM3_S2);
    static final double RE = KM.toSI(RE_KM);
    static final double C20 = -1.08262668e-3;
    static final double C30 = 2.5326564853322355e-6;
    static final double C40 = 1.619621591367e-6;
    static final double C50 = 2.272960828686982e-7;
    static final double C60 = -5.406812391070848e-7;

    static final double MASS = 1000.0;

    // Orekit's defaults for the two converters.
    static final double EH_EPSILON = 1.0e-11;
    static final int EH_MAX_ITER = 100;
    static final double BL_EPSILON = 1.0e-13;
    static final int BL_MAX_ITER = 200;

    // Offsets from the initial epoch, seconds: up to seven days ahead and one day back.
    static final double[] DTS = {0.0, 600.0, 3600.0, 21600.0, 86400.0, 259200.0, 604800.0, -86400.0};

    static final class Case {
        final String name;
        final double aKm, e, iDeg, paDeg, raanDeg, mDeg, m2;
        Case(String name, double aKm, double e, double iDeg, double paDeg, double raanDeg, double mDeg, double m2) {
            this.name = name; this.aKm = aKm; this.e = e; this.iDeg = iDeg; this.paDeg = paDeg;
            this.raanDeg = raanDeg; this.mDeg = mDeg; this.m2 = m2;
        }
    }

    static final Case[] COMMON = {
        new Case("leo_sso_700km",        7078.137,  0.0012,  98.19,  90.0,  30.0,  10.0, 0.0),
        new Case("leo_iss_like",         6778.137,  0.0005,  51.64,  45.0, 120.0, 200.0, 0.0),
        new Case("leo_low_inclination",  7178.137,  0.005,   10.0,  270.0, 300.0,  60.0, 0.0),
        new Case("leo_polar_e0p02",      7500.0,    0.02,    90.0,    0.0,   0.0,   0.0, 0.0),
        new Case("leo_retrograde",       7200.0,    0.003,  120.0,  135.0, 200.0, 330.0, 0.0),
        new Case("leo_e0p08",            8000.0,    0.08,    40.0,  100.0,  50.0, 250.0, 0.0),
        new Case("leo_near_circular",    7000.0,    1.0e-6,  45.0,    0.0,   0.0,   0.0, 0.0),
        new Case("meo_gps_like",        26559.7,    0.01,    55.0,   30.0, 250.0, 100.0, 0.0),
        new Case("meo_glonass_like",    25508.0,    0.001,   64.8,  330.0,  15.0,  45.0, 0.0),
        new Case("meo_galileo_like",    29600.318,  0.0002,  56.0,    0.0,  80.0, 300.0, 0.0),
        new Case("igso_beidou_like",    42164.17,   0.002,   55.0,  180.0, 118.0,  90.0, 0.0),
        new Case("geo_inclined_1p5deg", 42164.17,   0.0003,   1.5,  270.0,  75.0, 180.0, 0.0),
    };

    static final Case[] BL_ONLY = {
        new Case("heo_molniya_critical", 26600.0,   0.72,    63.43, 270.0,  40.0,  10.0, 0.0),
        new Case("gto",                  24396.0,   0.73,     7.0,  178.0,  10.0,   0.0, 0.0),
        new Case("leo_critical",          7200.0,   0.001,   63.43,  60.0, 210.0,  80.0, 0.0),
        new Case("leo_equatorial",        7000.0,   0.001,    0.0,    0.0,   0.0,  30.0, 0.0),
        new Case("leo_low_inclination_m2", 7178.137, 0.005,  10.0,  270.0, 300.0,  60.0, 1.0e-14),
    };

    static final Case[] BL_MEAN_ONLY = {
        new Case("negative_inclination", 7200.0, 0.1, -40.0, 45.0, 70.0, 120.0, 0.0),
        new Case("inclination_above_pi", 7200.0, 0.1, 220.0, 45.0, 70.0, 120.0, 0.0),
        new Case("mean_inside_reference_sphere", 6000.0, 0.001, 45.0, 0.0, 0.0, 30.0, 0.0),
    };

    static final Case[] EH_ERRORS = {
        new Case("eh_eccentricity_too_large", 7500.0, 0.15, 50.0, 0.0, 0.0, 0.0, 0.0),
        new Case("eh_critical_inclination",   7200.0, 0.001, 63.43, 0.0, 0.0, 0.0, 0.0),
        new Case("eh_critical_retrograde",    7200.0, 0.001, 116.57, 0.0, 0.0, 0.0, 0.0),
        new Case("eh_equatorial",             7000.0, 0.001, 0.0, 0.0, 0.0, 30.0, 0.0),
        new Case("eh_inside_reference_sphere", 6000.0, 0.001, 45.0, 0.0, 0.0, 0.0, 0.0),
    };

    static final Case[] BL_ERRORS = {
        new Case("bl_inside_reference_sphere", 6000.0, 0.001, 45.0, 0.0, 0.0, 0.0, 0.0),
        new Case("bl_diverging_fixed_point", 12000.0, 0.3, 179.99999, 40.0, 75.0, 120.0, 0.0),
        new Case("bl_retrograde_equatorial_band", 12000.0, 0.3, 179.999999997, 40.0, 75.0, 120.0, 0.0),
    };

    static Frame frame;
    static AbsoluteDate epoch;

    public static void main(String[] args) {
        Locale.setDefault(Locale.ROOT);
        String data = System.getenv("OREKIT_DATA");
        if (data == null) {
            throw new IllegalStateException("OREKIT_DATA is not set");
        }
        DataContext.getDefault().getDataProvidersManager().addProvider(new DirectoryCrawler(new File(data)));
        frame = FramesFactory.getEME2000();
        epoch = new AbsoluteDate(2024, 3, 15, 0, 0, 0.0, TimeScalesFactory.getUTC());

        StringBuilder out = new StringBuilder();
        out.append("  \"gravity\": {\"mu_km3_s2\": ").append(num(MU_KM3_S2))
           .append(", \"re_km\": ").append(num(RE_KM))
           .append(", \"c20\": ").append(num(C20))
           .append(", \"c30\": ").append(num(C30))
           .append(", \"c40\": ").append(num(C40))
           .append(", \"c50\": ").append(num(C50))
           .append(", \"c60\": ").append(num(C60)).append("},\n");
        out.append("  \"epoch_utc\": \"").append(epoch.toString()).append("\",\n");
        out.append("  \"eckstein_hechler_defaults\": {\"tolerance\": ").append(num(EH_EPSILON))
           .append(", \"max_iterations\": ").append(EH_MAX_ITER).append("},\n");
        out.append("  \"brouwer_lyddane_defaults\": {\"tolerance\": ").append(num(BL_EPSILON))
           .append(", \"max_iterations\": ").append(BL_MAX_ITER).append("},\n");

        out.append("  \"eckstein_hechler\": [\n");
        for (int k = 0; k < COMMON.length; k++) {
            out.append(ehCase(COMMON[k])).append(k + 1 < COMMON.length ? ",\n" : "\n");
        }
        out.append("  ],\n");

        out.append("  \"brouwer_lyddane\": [\n");
        Case[] bl = new Case[COMMON.length + BL_ONLY.length];
        System.arraycopy(COMMON, 0, bl, 0, COMMON.length);
        System.arraycopy(BL_ONLY, 0, bl, COMMON.length, BL_ONLY.length);
        for (int k = 0; k < bl.length; k++) {
            out.append(blCase(bl[k])).append(k + 1 < bl.length ? ",\n" : "\n");
        }
        out.append("  ],\n");

        out.append("  \"brouwer_lyddane_mean_only\": [\n");
        for (int k = 0; k < BL_MEAN_ONLY.length; k++) {
            out.append("    {\"name\": \"").append(BL_MEAN_ONLY[k].name).append("\",\n")
               .append(blFromMean(BL_MEAN_ONLY[k])).append("}")
               .append(k + 1 < BL_MEAN_ONLY.length ? ",\n" : "\n");
        }
        out.append("  ],\n");

        appendEcksteinHechlerMeanCases(out);
        appendLargeAngleCases(out);
        appendUndefinedBrouwerLyddaneInclination(out);
        appendScaledCases(out);

        out.append("  \"errors\": [\n");
        StringBuilder errs = new StringBuilder();
        for (Case c : EH_ERRORS) {
            appendError(errs, c.name, "eckstein_hechler", c, EH_EPSILON, EH_MAX_ITER);
        }
        for (Case c : BL_ERRORS) {
            appendError(errs, c.name, "brouwer_lyddane", c, BL_EPSILON, BL_MAX_ITER);
        }
        appendError(errs, "eh_not_converged", "eckstein_hechler", COMMON[7], EH_EPSILON, 1);
        appendError(errs, "bl_not_converged", "brouwer_lyddane", COMMON[7], BL_EPSILON, 1);
        out.append(errs.substring(0, errs.length() - 2)).append("\n");
        out.append("  ]\n");
        System.out.print(out);
    }

    static CartesianOrbit initial(Case c) {
        PVCoordinates pv = defining(c).getPVCoordinates();
        return new CartesianOrbit(new PVCoordinates(roundTrip(pv.getPosition(), KM),
                                                     roundTrip(pv.getVelocity(), KM_S)),
                                  frame, epoch, MU);
    }

    static Vector3D roundTrip(Vector3D v, Unit unit) {
        return new Vector3D(unit.toSI(unit.fromSI(v.getX())),
                            unit.toSI(unit.fromSI(v.getY())),
                            unit.toSI(unit.fromSI(v.getZ())));
    }

    /** The case's defining elements, read as mean elements. */
    static KeplerianOrbit defining(Case c) {
        return new KeplerianOrbit(KM.toSI(c.aKm), c.e, Math.toRadians(c.iDeg),
                                  Math.toRadians(c.paDeg), Math.toRadians(c.raanDeg),
                                  Math.toRadians(c.mDeg), PositionAngleType.MEAN,
                                  frame, epoch, MU);
    }

    static String ehCase(Case c) {
        System.err.println("eckstein_hechler " + c.name);
        CartesianOrbit osc = initial(c);
        StringBuilder s = new StringBuilder();
        s.append("    {\"name\": \"").append(c.name).append("\",\n");
        s.append("     \"initial\": ").append(pv(osc.getPVCoordinates())).append(",\n");

        // Orekit's default tolerance first; when its fixed point does not reach it,
        // the next looser one, so every case records the tolerance it was run at.
        double eps = EH_EPSILON;
        CircularOrbit mean = null;
        int iterations = 0;
        StringBuilder refused = new StringBuilder();
        String error = "";
        while (mean == null && eps <= 1.0e-9) {
            FixedPointConverter conv = new FixedPointConverter(
                new EcksteinHechlerTheory(RE, MU, C20, C30, C40, C50, C60), eps, EH_MAX_ITER, 1.0);
            try {
                mean = (CircularOrbit) OrbitType.CIRCULAR.convertType(conv.convertToMean(osc));
                iterations = conv.getIterationsNb();
            } catch (OrekitException e) {
                refused.append(refused.length() == 0 ? "" : ", ").append(num(eps));
                error = e.getSpecifier().toString();
                eps = Double.parseDouble("1e" + (Math.round(Math.log10(eps)) + 1));
            }
        }
        s.append("     \"max_iterations\": ").append(EH_MAX_ITER).append(",\n");
        s.append("     \"orekit_not_converged_at\": [").append(refused).append("],\n");
        if (mean == null) {
            s.append("     \"orekit_conversion_error\": \"").append(error).append("\",\n");
        } else {
            s.append("     \"tolerance\": ").append(num(eps)).append(",\n");
            s.append("     \"mean\": ").append(circ(mean)).append(",\n");
            s.append("     \"mean_iterations\": ").append(iterations).append(",\n");
            EcksteinHechlerPropagator prop = new EcksteinHechlerPropagator(
                osc, FrameAlignedProvider.of(frame), MASS, RE, MU, C20, C30, C40, C50, C60,
                PropagationType.OSCULATING, eps, EH_MAX_ITER);
            s.append("     \"samples\": [\n");
            for (int k = 0; k < DTS.length; k++) {
                s.append("       ").append(ehSample(prop, DTS[k]))
                 .append(k + 1 < DTS.length ? ",\n" : "\n");
            }
            s.append("     ],\n");
        }

        // Mean to osculating: a propagator started from the defining elements as
        // mean circular elements.
        CircularOrbit meanIn = (CircularOrbit) OrbitType.CIRCULAR.convertType(defining(c));
        meanIn = new CircularOrbit(meanIn.getA(), meanIn.getCircularEx(), meanIn.getCircularEy(),
                                   meanIn.getI(), meanIn.getRightAscensionOfAscendingNode(),
                                   meanIn.getAlphaM(), PositionAngleType.MEAN, frame, epoch, MU);
        EcksteinHechlerPropagator fromMean = new EcksteinHechlerPropagator(
            meanIn, FrameAlignedProvider.of(frame), MASS, RE, MU, C20, C30, C40, C50, C60,
            PropagationType.MEAN);
        s.append("     \"from_mean\": {\"mean\": ").append(circ(meanIn)).append(", \"samples\": [\n");
        for (int k = 0; k < DTS.length; k++) {
            s.append("       ").append(ehSample(fromMean, DTS[k]))
             .append(k + 1 < DTS.length ? ",\n" : "\n");
        }
        s.append("     ]}\n");
        s.append("    }");
        return s.toString();
    }

    static String blCase(Case c) {
        System.err.println("brouwer_lyddane " + c.name);
        CartesianOrbit osc = initial(c);
        StringBuilder s = new StringBuilder();
        s.append("    {\"name\": \"").append(c.name).append("\",\n");
        s.append("     \"m2\": ").append(num(c.m2)).append(",\n");
        s.append("     \"initial\": ").append(pv(osc.getPVCoordinates())).append(",\n");

        double eps = BL_EPSILON;
        KeplerianOrbit mean = null;
        int iterations = 0;
        StringBuilder refused = new StringBuilder();
        String error = "";
        while (mean == null && eps <= 1.0e-9) {
            FixedPointConverter conv = new FixedPointConverter(
                new BrouwerLyddaneTheory(RE, MU, C20, C30, C40, C50, c.m2), eps, BL_MAX_ITER, 1.0);
            try {
                mean = (KeplerianOrbit) OrbitType.KEPLERIAN.convertType(conv.convertToMean(osc));
                iterations = conv.getIterationsNb();
            } catch (OrekitException e) {
                refused.append(refused.length() == 0 ? "" : ", ").append(num(eps));
                error = e.getSpecifier().toString();
                eps = Double.parseDouble("1e" + (Math.round(Math.log10(eps)) + 1));
            }
        }
        s.append("     \"max_iterations\": ").append(BL_MAX_ITER).append(",\n");
        s.append("     \"orekit_not_converged_at\": [").append(refused).append("],\n");
        if (mean == null) {
            s.append("     \"orekit_conversion_error\": \"").append(error).append("\",\n");
        } else {
            s.append("     \"tolerance\": ").append(num(eps)).append(",\n");
            s.append("     \"mean\": ").append(kep(mean)).append(",\n");
            s.append("     \"mean_iterations\": ").append(iterations).append(",\n");
            BrouwerLyddanePropagator prop = new BrouwerLyddanePropagator(
                osc, FrameAlignedProvider.of(frame), MASS, RE, MU, C20, C30, C40, C50,
                PropagationType.OSCULATING, c.m2, eps, BL_MAX_ITER);
            s.append("     \"samples\": [\n");
            for (int k = 0; k < DTS.length; k++) {
                s.append("       ").append(blSample(prop, DTS[k]))
                 .append(k + 1 < DTS.length ? ",\n" : "\n");
            }
            s.append("     ],\n");
        }

        s.append(blFromMean(c)).append('\n');
        s.append("    }");
        return s.toString();
    }

    static StringBuilder blFromMean(Case c) {
        KeplerianOrbit meanIn = defining(c);
        BrouwerLyddanePropagator fromMean = new BrouwerLyddanePropagator(
            meanIn, FrameAlignedProvider.of(frame), MASS, RE, MU, C20, C30, C40, C50,
            PropagationType.MEAN, c.m2);
        StringBuilder s = new StringBuilder();
        s.append("     \"from_mean\": {\"mean\": ").append(kep(meanIn)).append(", \"samples\": [\n");
        for (int k = 0; k < DTS.length; k++) {
            s.append("       ").append(blSample(fromMean, DTS[k]))
             .append(k + 1 < DTS.length ? ",\n" : "\n");
        }
        return s.append("     ]}");
    }

    static String ehSample(EcksteinHechlerPropagator prop, double dt) {
        AbsoluteDate date = epoch.shiftedBy(dt);
        return "{\"dt_s\": " + num(date.durationFrom(epoch)) +
               ", \"state\": " + pv(prop.propagateOrbit(date).getPVCoordinates()) +
               ", \"osculating\": " + circ(prop.getOsculatingCircularOrbit(date)) + "}";
    }

    static String blSample(BrouwerLyddanePropagator prop, double dt) {
        AbsoluteDate date = epoch.shiftedBy(dt);
        KeplerianOrbit el = prop.propagateOrbit(date);
        return "{\"dt_s\": " + num(date.durationFrom(epoch)) +
               ", \"state\": " + pv(el.getPVCoordinates()) + ", \"osculating\": " + kep(el) + "}";
    }

    static void appendEcksteinHechlerMeanCases(StringBuilder out) {
        out.append("  \"eckstein_hechler_mean_only\": [\n");
        double near = 2.0e-5;
        double farther = 6.0e-5;
        for (double i : new double[] {farther, near, -near, Math.PI - farther,
                                      Math.PI - near, Math.PI + near}) {
            CircularOrbit mean = new CircularOrbit(KM.toSI(7000.0), 0.0, 0.05, i, 1.0, 0.8,
                                                   PositionAngleType.MEAN, frame, epoch, MU);
            appendEhMeanCase(out, mean, 0.0, 600.0);
            out.append(",\n");
        }
        for (double i : new double[] {-2.0, 5.0, 2.0 * Math.PI + 0.7, 1.0e16, -1.0e16, -0.3}) {
            CircularOrbit mean = new CircularOrbit(KM.toSI(7000.0), 0.001, 0.0005, i, 1.0, 0.8,
                                                   PositionAngleType.MEAN, frame, epoch, MU);
            appendEhMeanCase(out, mean, 0.0, 3600.0, 86400.0, -86400.0);
            out.append(",\n");
        }
        CircularOrbit belowRadius = new CircularOrbit(KM.toSI(6000.0), 0.001, 0.0, 0.8, 0.4, 0.6,
                                                       PositionAngleType.MEAN, frame, epoch, MU);
        appendEhMeanCase(out, belowRadius, DTS);
        out.append("\n  ],\n");
    }

    static void appendLargeAngleCases(StringBuilder out) {
        CircularOrbit circular = new CircularOrbit(KM.toSI(7200.0), 0.02, -0.01, 0.9, 160.1, -256.3,
                                                   PositionAngleType.MEAN, frame, epoch, MU);
        out.append("  \"eckstein_hechler_large_mean_angles\": [\n");
        appendEhMeanCase(out, circular, 0.0, 600.0);
        double[] angles = {1.0e16, -3.3e15, 7.0e12, 123456.789, 1.0e300};
        for (double angle : angles) {
            circular = new CircularOrbit(KM.toSI(7000.0), 0.001, 0.0, 0.5, angle, angle,
                                         PositionAngleType.MEAN, frame, epoch, MU);
            out.append(",\n");
            appendEhMeanCase(out, circular, 600.0);
        }
        out.append("\n  ],\n");

        KeplerianOrbit keplerian = new KeplerianOrbit(KM.toSI(7200.0), 0.02, 0.9, -192.2, 160.1, -256.3,
                                                      PositionAngleType.MEAN, frame, epoch, MU);
        BrouwerLyddanePropagator bl = new BrouwerLyddanePropagator(
            keplerian, FrameAlignedProvider.of(frame), MASS, RE, MU, C20, C30, C40, C50,
            PropagationType.MEAN, 0.0);
        out.append("  \"brouwer_lyddane_large_mean_angles\": {\"mean\": ").append(kep(keplerian))
           .append(",\n    \"samples\": [").append(blSample(bl, 0.0)).append(",\n      ")
           .append(blSample(bl, 600.0)).append("]},\n");

        // J3 and J5 cancel the frozen eccentricity and produce a large osculating latitude.
        double scale = 0x1.0p54;
        double c30 = 1.25 * scale;
        double c50 = -scale;
        circular = new CircularOrbit(RE, 0.05, 0.0, Math.PI / 2.0, 0.0, 0.0,
                                     PositionAngleType.MEAN, frame, epoch, MU);
        EcksteinHechlerPropagator eh = new EcksteinHechlerPropagator(
            circular, FrameAlignedProvider.of(frame), MASS, RE, MU, C20, c30, C40, c50, C60,
            PropagationType.MEAN);
        out.append("  \"eckstein_hechler_large_osculating_latitude\": {\"mean\": ").append(circ(circular))
           .append(", \"c30\": ").append(num(c30)).append(", \"c50\": ").append(num(c50))
           .append(",\n    \"sample\": ").append(ehSample(eh, 0.0)).append("},\n");
    }

    static void appendEhMeanCase(StringBuilder out, CircularOrbit mean, double... offsets) {
        EcksteinHechlerPropagator prop = new EcksteinHechlerPropagator(
            mean, FrameAlignedProvider.of(frame), MASS, RE, MU, C20, C30, C40, C50, C60,
            PropagationType.MEAN);
        out.append("    {\"mean\": ").append(circ(mean)).append(",\n     \"samples\": [");
        for (int k = 0; k < offsets.length; k++) {
            out.append(k == 0 ? "" : ",\n       ").append(ehSample(prop, offsets[k]));
        }
        out.append("]}");
    }

    static void appendUndefinedBrouwerLyddaneInclination(StringBuilder out) {
        KeplerianOrbit mean = new KeplerianOrbit(KM.toSI(12000.0), 0.3, Math.PI, 0.7, 1.3, 2.1,
                                                 PositionAngleType.MEAN, frame, epoch, MU);
        BrouwerLyddanePropagator prop = new BrouwerLyddanePropagator(
            mean, FrameAlignedProvider.of(frame), MASS, RE, MU, C20, C30, C40, C50,
            PropagationType.MEAN, 0.0);
        double dt = 600.0;
        AbsoluteDate date = epoch.shiftedBy(dt);
        if (!Double.isNaN(prop.propagateOrbit(date).getI())) {
            throw new IllegalStateException("expected undefined Brouwer-Lyddane inclination");
        }
        out.append("  \"brouwer_lyddane_undefined_inclination\": {\"mean\": ").append(kep(mean))
           .append(", \"dt_s\": ").append(num(date.durationFrom(epoch)))
           .append(", \"non_finite\": \"i_rad\"},\n");
    }

    static void appendScaledCases(StringBuilder out) {
        double mu = KM3_S2.toSI(Math.scalb(1e300, -980));
        double a = KM.toSI(7000.0);
        CircularOrbit circular = new CircularOrbit(a, 0.0, 0.0, 0.5, 0.0, 0.0,
                                                    PositionAngleType.MEAN, frame, epoch, mu);
        EcksteinHechlerPropagator eh = new EcksteinHechlerPropagator(
            circular, FrameAlignedProvider.of(frame), MASS, RE, mu, C20, C30, C40, C50, C60,
            PropagationType.MEAN);
        KeplerianOrbit keplerian = new KeplerianOrbit(a, 0.0, 0.5, 0.0, 0.0, 0.0,
                                                      PositionAngleType.MEAN, frame, epoch, mu);
        BrouwerLyddanePropagator bl = new BrouwerLyddanePropagator(
            keplerian, FrameAlignedProvider.of(frame), MASS, RE, mu, C20, C30, C40, C50,
            PropagationType.MEAN, 0.0);
        out.append("  \"scaled_gravity\": {\n    \"eckstein_hechler\": [").append(ehSample(eh, 0.0))
           .append(",\n      ").append(ehSample(eh, 480.5))
           .append("],\n    \"brouwer_lyddane\": [").append(blSample(bl, 0.0))
           .append(",\n      ").append(blSample(bl, 480.5)).append("]\n  },\n");

        a = KM.toSI(Math.scalb(1e306, -900));
        double radius = KM.toSI(Math.scalb(5e305, -900));
        circular = new CircularOrbit(a, 0.01, 0.002, 0.5, 0.6, 0.7,
                                      PositionAngleType.MEAN, frame, epoch, MU);
        eh = new EcksteinHechlerPropagator(circular, FrameAlignedProvider.of(frame), MASS,
            radius, MU, C20, C30, C40, C50, C60, PropagationType.MEAN);
        keplerian = new KeplerianOrbit(a, 0.01, 0.5, 0.4, 0.6, 0.7,
                                       PositionAngleType.MEAN, frame, epoch, MU);
        bl = new BrouwerLyddanePropagator(keplerian, FrameAlignedProvider.of(frame), MASS,
            radius, MU, C20, C30, C40, C50, PropagationType.MEAN, 0.0);
        out.append("  \"scaled_large_axis\": {\n    \"eckstein_hechler\": ").append(ehSample(eh, 0.0))
           .append(",\n    \"brouwer_lyddane\": ").append(blSample(bl, 0.0)).append("\n  },\n");

        a = KM.toSI(Math.scalb(1e125, -20));
        radius = KM.toSI(Math.scalb(5e124, -20));
        keplerian = new KeplerianOrbit(a, 0.01, 0.5, 0.0, 0.0, 0.0,
                                       PositionAngleType.MEAN, frame, epoch, MU);
        BrouwerLyddanePropagator noDrag = new BrouwerLyddanePropagator(
            keplerian, FrameAlignedProvider.of(frame), MASS, radius, MU, C20, C30, C40, C50,
            PropagationType.MEAN, 0.0);
        BrouwerLyddanePropagator withDrag = new BrouwerLyddanePropagator(
            keplerian, FrameAlignedProvider.of(frame), MASS, radius, MU, C20, C30, C40, C50,
            PropagationType.MEAN, Math.scalb(1e-196, 60));
        out.append("  \"scaled_drag\": [\n    ").append(blSample(noDrag, 0.0))
           .append(",\n    ").append(blSample(withDrag, 1.0)).append("\n  ],\n");

        double aKm = Math.scalb(2e155, -400);
        radius = KM.toSI(Math.scalb(1e155, -400));
        mu = KM3_S2.toSI(aKm);
        Vector3D position = new Vector3D(KM.toSI(aKm), 0.0, 0.0);
        Vector3D velocity = new Vector3D(0.0, 0.0, KM_S.toSI(1.0));
        CartesianOrbit state = new CartesianOrbit(new PVCoordinates(position, velocity), frame, epoch, mu);
        FixedPointConverter ehConverter = new FixedPointConverter(
            new EcksteinHechlerTheory(radius, mu, -1e-15, 0.0, 0.0, 0.0, 0.0),
            EH_EPSILON, EH_MAX_ITER, 1.0);
        FixedPointConverter blConverter = new FixedPointConverter(
            new BrouwerLyddaneTheory(radius, mu, -1e-15, 0.0, 0.0, 0.0, 0.0),
            BL_EPSILON, BL_MAX_ITER, 1.0);
        CircularOrbit ehMean = (CircularOrbit) OrbitType.CIRCULAR.convertType(ehConverter.convertToMean(state));
        KeplerianOrbit blMean = (KeplerianOrbit) OrbitType.KEPLERIAN.convertType(blConverter.convertToMean(state));
        out.append("  \"scaled_circular_polar\": {\n    \"eckstein_hechler\": ").append(circ(ehMean))
           .append(",\n    \"brouwer_lyddane\": ").append(kep(blMean)).append("\n  },\n");

        position = new Vector3D(KM.toSI(7000.0), KM.toSI(1250.0), KM.toSI(2500.0));
        velocity = new Vector3D(KM_S.toSI(-2.05), KM_S.toSI(6.4), KM_S.toSI(2.9));
        state = new CartesianOrbit(new PVCoordinates(position, velocity), frame, epoch, MU);
        ehConverter = new FixedPointConverter(
            new EcksteinHechlerTheory(RE, MU, C20, C30, C40, C50, C60), EH_EPSILON, EH_MAX_ITER, 1.0);
        blConverter = new FixedPointConverter(
            new BrouwerLyddaneTheory(RE, MU, C20, C30, C40, C50, 0.0), BL_EPSILON, BL_MAX_ITER, 1.0);
        ehMean = (CircularOrbit) OrbitType.CIRCULAR.convertType(ehConverter.convertToMean(state));
        blMean = (KeplerianOrbit) OrbitType.KEPLERIAN.convertType(blConverter.convertToMean(state));
        eh = new EcksteinHechlerPropagator(state, FrameAlignedProvider.of(frame), MASS, RE, MU,
            C20, C30, C40, C50, C60, PropagationType.OSCULATING, EH_EPSILON, EH_MAX_ITER);
        bl = new BrouwerLyddanePropagator(state, FrameAlignedProvider.of(frame), MASS, RE, MU,
            C20, C30, C40, C50, PropagationType.OSCULATING, 0.0, BL_EPSILON, BL_MAX_ITER);
        out.append("  \"scaled_oblique_eccentric\": {\n    \"initial\": ").append(pv(state.getPVCoordinates()))
           .append(",\n    \"eckstein_hechler\": {\"mean\": ").append(circ(ehMean))
           .append(", \"mean_iterations\": ").append(ehConverter.getIterationsNb())
           .append(", \"sample\": ").append(ehSample(eh, 0.0))
           .append("},\n    \"brouwer_lyddane\": {\"mean\": ").append(kep(blMean))
           .append(", \"mean_iterations\": ").append(blConverter.getIterationsNb())
           .append(", \"sample\": ").append(blSample(bl, 0.0)).append("}\n  },\n");
    }

    static void appendError(StringBuilder s, String name, String theory, Case c, double eps, int maxIter) {
        CartesianOrbit osc = initial(c);
        String specifier;
        String message;
        try {
            if (theory.equals("eckstein_hechler")) {
                new EcksteinHechlerPropagator(osc, FrameAlignedProvider.of(frame), MASS, RE, MU,
                                              C20, C30, C40, C50, C60, PropagationType.OSCULATING,
                                              eps, maxIter);
            } else {
                new BrouwerLyddanePropagator(osc, FrameAlignedProvider.of(frame), MASS, RE, MU,
                                             C20, C30, C40, C50, PropagationType.OSCULATING, c.m2,
                                             eps, maxIter);
            }
            specifier = "NONE";
            message = "";
        } catch (OrekitException e) {
            specifier = e.getSpecifier().toString();
            message = e.getMessage();
        }
        s.append("    {\"name\": \"").append(name)
         .append("\", \"theory\": \"").append(theory)
         .append("\", \"tolerance\": ").append(num(eps))
         .append(", \"max_iterations\": ").append(maxIter)
         .append(", \"initial\": ").append(pv(osc.getPVCoordinates()))
         .append(", \"orekit_error\": \"").append(specifier)
         .append("\", \"orekit_message\": \"").append(message.replace("\\", "\\\\").replace("\"", "\\\""))
         .append("\"},\n");
    }

    static String pv(PVCoordinates pv) {
        return "{\"position_km\": " + vector(pv.getPosition(), KM) +
               ", \"velocity_km_s\": " + vector(pv.getVelocity(), KM_S) + "}";
    }

    static String vector(Vector3D v, Unit unit) {
        return "[" + num(unit.fromSI(v.getX())) + ", " + num(unit.fromSI(v.getY())) +
               ", " + num(unit.fromSI(v.getZ())) + "]";
    }

    static String circ(CircularOrbit o) {
        return "{\"a_km\": " + num(KM.fromSI(o.getA())) + ", \"ex\": " + num(o.getCircularEx()) +
               ", \"ey\": " + num(o.getCircularEy()) + ", \"i\": " + num(o.getI()) +
               ", \"raan\": " + num(o.getRightAscensionOfAscendingNode()) +
               ", \"alpha_m\": " + num(o.getAlphaM()) + "}";
    }

    static String kep(KeplerianOrbit o) {
        return "{\"a_km\": " + num(KM.fromSI(o.getA())) + ", \"e\": " + num(o.getE()) +
               ", \"i\": " + num(o.getI()) + ", \"pa\": " + num(o.getPerigeeArgument()) +
               ", \"raan\": " + num(o.getRightAscensionOfAscendingNode()) +
               ", \"m\": " + num(o.getMeanAnomaly()) + "}";
    }

    static String num(double x) {
        if (!Double.isFinite(x)) {
            throw new IllegalStateException("non-finite value " + x);
        }
        return String.format(Locale.ROOT, "\"%016x\"", Double.doubleToRawLongBits(x));
    }
}
