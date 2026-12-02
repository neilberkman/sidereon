package org.orekit.forces.gravity;

import java.io.File;
import java.util.Locale;

import org.hipparchus.CalculusFieldElement;
import org.hipparchus.geometry.euclidean.threed.FieldVector3D;
import org.hipparchus.geometry.euclidean.threed.Vector3D;
import org.orekit.bodies.CelestialBody;
import org.orekit.bodies.CelestialBodyFactory;
import org.orekit.bodies.JPLEphemeridesLoader;
import org.orekit.bodies.JPLEphemeridesLoader.EphemerisType;
import org.orekit.data.BodiesElements;
import org.orekit.data.DataContext;
import org.orekit.data.DirectoryCrawler;
import org.orekit.data.FundamentalNutationArguments;
import org.orekit.forces.gravity.potential.NormalizedSphericalHarmonicsProvider.NormalizedSphericalHarmonics;
import org.orekit.forces.gravity.potential.TideSystem;
import org.orekit.frames.Frame;
import org.orekit.frames.FramesFactory;
import org.orekit.frames.Transform;
import org.orekit.time.AbsoluteDate;
import org.orekit.time.FieldAbsoluteDate;
import org.orekit.time.TimeScale;
import org.orekit.time.TimeScales;
import org.orekit.time.TimeVectorFunction;
import org.orekit.utils.IERSConventions;
import org.orekit.utils.TimeStampedPVCoordinates;

/**
 * IERS 2010 solid Earth tide corrections for degrees 2–4. The Sun and Moon
 * positions are supplied in Earth-fixed axes: Almanac approximations rotated
 * by GMST, analytic positions at the real epoch, and Orekit DE440 positions in
 * ITRF at that epoch. {@code SolidTidesField} runs in SI units (metres and
 * m³/s²), with DE440 positions as Orekit returns them. Step 2 takes UT1 as
 * TAI. The pole tide is disabled, and the zero-tide rows include the permanent
 * tide correction. The DE440 row uses Step 1 alone. Binary64 values are
 * recorded as hexadecimal bits.
 */
public class SolidTidesFieldOracle {

    // SI equivalents of sidereon-core GM_SUN_KM3_S2, GM_MOON_KM3_S2,
    // EGM96_MU_KM3_S2 and EGM96_REFERENCE_RADIUS_KM (m^3/s^2 and m).
    static final double GM_SUN = 1.3271244004193938e20;
    static final double GM_MOON = 4.902800066e12;
    static final double MU = 3.986004415e14;
    static final double AE = 6378136.3;
    static final TimeVectorFunction NO_STEP_2 = new TimeVectorFunction() {
        @Override
        public double[] value(AbsoluteDate date) {
            return new double[5];
        }

        @Override
        public <T extends CalculusFieldElement<T>> T[] value(FieldAbsoluteDate<T> date) {
            throw new UnsupportedOperationException();
        }
    };

    /** A tide-raising body at a position set before each evaluation. */
    static final class FixedBody implements CelestialBody {
        private final String name;
        private final double gm;
        private Vector3D position = Vector3D.ZERO;

        FixedBody(String name, double gm) {
            this.name = name;
            this.gm = gm;
        }

        void set(Vector3D position) {
            this.position = position;
        }

        public Frame getInertiallyOrientedFrame() {
            throw new UnsupportedOperationException();
        }

        public Frame getBodyOrientedFrame() {
            throw new UnsupportedOperationException();
        }

        public String getName() {
            return name;
        }

        public double getGM() {
            return gm;
        }

        @Override
        public Vector3D getPosition(AbsoluteDate date, Frame frame) {
            return position;
        }

        @Override
        public TimeStampedPVCoordinates getPVCoordinates(AbsoluteDate date, Frame frame) {
            return new TimeStampedPVCoordinates(date, position, Vector3D.ZERO);
        }

        public <T extends CalculusFieldElement<T>> FieldVector3D<T> getPosition(
                FieldAbsoluteDate<T> date, Frame frame) {
            throw new UnsupportedOperationException();
        }
    }

    static String d(double x) {
        return String.format(Locale.ROOT, "\"%016x\"", Double.doubleToRawLongBits(x));
    }

    static String vec(Vector3D v) {
        return "[" + d(v.getX()) + ", " + d(v.getY()) + ", " + d(v.getZ()) + "]";
    }

    static String coefficients(NormalizedSphericalHarmonics h) {
        StringBuilder out = new StringBuilder("[");
        boolean first = true;
        for (int n = 2; n <= 4; n++) {
            for (int m = 0; m <= n; m++) {
                if (!first) {
                    out.append(", ");
                }
                first = false;
                out.append(String.format(Locale.ROOT, "{\"degree\": %d, \"order\": %d, \"c\": %s, \"s\": %s}",
                    n, m, d(h.getNormalizedCnm(n, m)), d(h.getNormalizedSnm(n, m))));
            }
        }
        return out.append("]").toString();
    }

    static void writeRealEpoch(String name, String unit, AbsoluteDate date, SolidTidesField field,
                               Vector3D sun, Vector3D moon) {
        System.out.printf(Locale.ROOT,
            "  \"%s\": {\"sun_%s\": %s, \"moon_%s\": %s, \"tide_free\": %s},%n",
            name, unit, vec(sun), unit, vec(moon), coefficients(field.onDate(date)));
    }

    public static void main(String[] args) {
        if (args.length != 1) {
            throw new IllegalArgumentException("usage: SolidTidesFieldOracle <orekit-data>");
        }
        DataContext.getDefault().getDataProvidersManager()
            .addProvider(new DirectoryCrawler(new File(args[0])));
        TimeScales scales = DataContext.getDefault().getTimeScales();
        TimeScale tai = scales.getTAI();
        TimeScale tt = scales.getTT();
        IERSConventions conventions = IERSConventions.IERS_2010;
        TimeVectorFunction step2 = conventions.getTideFrequencyDependenceFunction(tai, scales);
        FundamentalNutationArguments arguments = conventions.getNutationArguments(tai, scales);
        double permanentTide = conventions.getPermanentTide();
        Frame frame = FramesFactory.getGCRF();
        FixedBody sun = new FixedBody("Sun", GM_SUN);
        FixedBody moon = new FixedBody("Moon", GM_MOON);
        SolidTidesField tideFree = new SolidTidesField(conventions.getLoveNumbers(), step2,
            permanentTide, null, frame, AE, MU, TideSystem.TIDE_FREE, sun, moon);
        SolidTidesField zeroTide = new SolidTidesField(conventions.getLoveNumbers(), step2,
            permanentTide, null, frame, AE, MU, TideSystem.ZERO_TIDE, sun, moon);
        AbsoluteDate j2000 = new AbsoluteDate(2000, 1, 1, 12, 0, 0.0, tt);
        double d2r = Math.PI / 180.0;

        AbsoluteDate realEpoch = new AbsoluteDate(2003, 5, 6, 13, 43, 32.125, scales.getUTC());
        Vector3D analyticSunKm = new Vector3D(Double.longBitsToDouble(0x419ecfa0ad572359L),
                                              Double.longBitsToDouble(0xc18f06e75b62019cL),
                                              Double.longBitsToDouble(0x418476289c6a038bL));
        Vector3D analyticMoonKm = new Vector3D(Double.longBitsToDouble(0x411249161dbe479aL),
                                               Double.longBitsToDouble(0x4107552c4e7b04edL),
                                               Double.longBitsToDouble(0x4105abb8065cbaeeL));
        sun.set(analyticSunKm.scalarMultiply(1000.0));
        moon.set(analyticMoonKm.scalarMultiply(1000.0));
        System.out.printf(Locale.ROOT, "  \"constants\": [%s, %s, %s, %s],%n",
            d(MU), d(AE), d(GM_SUN), d(GM_MOON));
        writeRealEpoch("real_epoch", "km", realEpoch, tideFree, analyticSunKm, analyticMoonKm);

        Frame itrf = FramesFactory.getITRF(conventions, false);
        CelestialBody deSunBody = new JPLEphemeridesLoader(".*\\.440", EphemerisType.SUN)
            .loadCelestialBody(CelestialBodyFactory.SUN);
        CelestialBody deMoonBody = new JPLEphemeridesLoader(".*\\.440", EphemerisType.MOON)
            .loadCelestialBody(CelestialBodyFactory.MOON);
        Transform toItrf = FramesFactory.getNonInterpolatingTransform(frame, itrf, realEpoch);
        Vector3D deSunM = toItrf.transformPosition(deSunBody.getPosition(realEpoch, frame));
        Vector3D deMoonM = toItrf.transformPosition(deMoonBody.getPosition(realEpoch, frame));
        sun.set(deSunM);
        moon.set(deMoonM);
        SolidTidesField step1 = new SolidTidesField(conventions.getLoveNumbers(), NO_STEP_2,
            permanentTide, null, frame, AE, MU, TideSystem.TIDE_FREE, sun, moon);
        writeRealEpoch("de440_real_epoch", "m", realEpoch, step1, deSunM, deMoonM);
        System.out.println("  \"epochs\": [");

        StringBuilder out = new StringBuilder();
        int count = 48;
        for (int k = 0; k < count; k++) {
            // Whole days from J2000.0 TT, from 1980 to 2045, and a day fraction
            // of (k * 613) mod 1024 parts in 1024.
            long days = -7305L + Math.round(k * (23742.0 / (count - 1)));
            int parts = (k * 613) % 1024;
            double fraction = parts / 1024.0;
            AbsoluteDate date = j2000.shiftedBy(days * 86400L).shiftedBy(fraction * 86400.0);
            BodiesElements e = arguments.evaluateAll(date);

            // Low-precision Sun and Moon (Astronomical Almanac, sections C and
            // D), equatorial of date, rotated to Earth-fixed axes by GMST.
            double t = days + fraction;
            double eps = (23.439 - 0.00000036 * t) * d2r;
            double g = (357.529 + 0.98560028 * t) * d2r;
            double q = 280.459 + 0.98564736 * t;
            double lam = (q + 1.915 * Math.sin(g) + 0.020 * Math.sin(2 * g)) * d2r;
            double rs = (1.00014 - 0.01671 * Math.cos(g) - 0.00014 * Math.cos(2 * g)) * 149597870.7;
            double lm = 218.316 + 13.176396 * t;
            double mm = (134.963 + 13.064993 * t) * d2r;
            double fm = (93.272 + 13.229350 * t) * d2r;
            double lamm = (lm + 6.289 * Math.sin(mm)) * d2r;
            double betm = 5.128 * Math.sin(fm) * d2r;
            double rm = 385001.0 - 20905.0 * Math.cos(mm);
            double gmst = e.getGamma() - Math.PI;
            Vector3D sunEq = new Vector3D(rs * Math.cos(lam), rs * Math.cos(eps) * Math.sin(lam),
                rs * Math.sin(eps) * Math.sin(lam));
            Vector3D moonEq = new Vector3D(rm * Math.cos(betm) * Math.cos(lamm),
                rm * (Math.cos(eps) * Math.cos(betm) * Math.sin(lamm) - Math.sin(eps) * Math.sin(betm)),
                rm * (Math.sin(eps) * Math.cos(betm) * Math.sin(lamm) + Math.cos(eps) * Math.sin(betm)));
            double c = Math.cos(gmst);
            double s = Math.sin(gmst);
            Vector3D sunFixed = new Vector3D(c * sunEq.getX() + s * sunEq.getY(),
                -s * sunEq.getX() + c * sunEq.getY(), sunEq.getZ());
            Vector3D moonFixed = new Vector3D(c * moonEq.getX() + s * moonEq.getY(),
                -s * moonEq.getX() + c * moonEq.getY(), moonEq.getZ());
            sun.set(sunFixed.scalarMultiply(1000.0));
            moon.set(moonFixed.scalarMultiply(1000.0));

            if (k > 0) {
                out.append(",\n");
            }
            out.append(String.format(Locale.ROOT,
                "    {\"jd_whole\": %s, \"tt_fraction\": %s, \"gamma\": %s, \"l\": %s, \"l_prime\": %s,"
                    + " \"f\": %s, \"d\": %s, \"omega\": %s, \"sun_km\": %s, \"moon_km\": %s,"
                    + " \"tide_free\": %s, \"zero_tide\": %s}",
                d(2451545.0 + days), d(fraction), d(e.getGamma()), d(e.getL()), d(e.getLPrime()),
                d(e.getF()), d(e.getD()), d(e.getOmega()), vec(sunFixed), vec(moonFixed),
                coefficients(tideFree.onDate(date)), coefficients(zeroTide.onDate(date))));
        }
        System.out.println(out);
    }
}
