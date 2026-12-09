package org.orekit.frames;

import java.io.File;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.TreeMap;
import java.util.jar.JarFile;

import org.hipparchus.geometry.euclidean.threed.Rotation;
import org.hipparchus.geometry.euclidean.threed.Vector3D;
import org.hipparchus.exception.MathRuntimeException;
import org.hipparchus.linear.MatrixUtils;
import org.hipparchus.linear.RealMatrix;
import org.hipparchus.util.FastMath;
import org.orekit.data.DataContext;
import org.orekit.data.DirectoryCrawler;
import org.orekit.orbits.CartesianOrbit;
import org.orekit.orbits.KeplerianOrbit;
import org.orekit.orbits.OrbitType;
import org.orekit.orbits.PositionAngleType;
import org.orekit.propagation.StateCovariance;
import org.orekit.time.AbsoluteDate;
import org.orekit.time.TimeScale;
import org.orekit.time.TimeScalesFactory;
import org.orekit.utils.CartesianDerivativesFilter;
import org.orekit.utils.Constants;
import org.orekit.utils.IERSConventions;
import org.orekit.utils.PVCoordinates;
import org.orekit.utils.TimeStampedPVCoordinates;
import org.orekit.utils.TimeStampedPVCoordinatesHermiteInterpolator;

/**
 * QSW and TNW projections of difference vectors for synthetic Keplerian states
 * and co-epoch IGS ultra-rapid and final SP3 position records.
 *
 * <p>The Earth-fixed velocity is the derivative of an 11-record Hermite
 * interpolant of the final positions. The GCRF state and difference are
 * evaluated twice: once with the IERS 2010 CIRF, TIRF and ITRF providers with
 * full EOP and direct subdaily corrections, and once with a zero-valued daily
 * EOP history covering the arc (zero dUT1, polar motion, LOD and celestial
 * pole offsets, with direct subdaily corrections). The ITRF projection uses
 * the Earth-fixed state and difference. Positions, velocities and clocks are
 * in m, m/s and s, encoded as binary64 bits.
 *
 * <p>With {@code --qsw}, writes {@code LOFType.QSW} rotation matrices,
 * {@code StateCovariance} frame changes to and from {@code LOFType.QSW_INERTIAL},
 * and {@code LOFType.QSW} transforms of deputy and chief-relative states, for
 * chief states in km and km/s.
 */
public final class LofOracle {

    /** Number of records in the Hermite interpolation of the final product. */
    private static final int HERMITE_POINTS = 11;
    private static final double ARCSEC = Constants.ARC_SECONDS_TO_RADIANS;

    /** Record indices of the final product at which states are written. */
    private static final int[] RECORD_INDICES = {0, 6, 12};

    private LofOracle() {
    }

    /** One SP3 epoch: its date and the position and clock of every satellite with a valid record. */
    private static final class Sp3Epoch {
        final AbsoluteDate date;
        final String label;
        final Map<String, Vector3D> positions = new TreeMap<>();
        final Map<String, Double> clocks = new TreeMap<>();

        Sp3Epoch(AbsoluteDate date, String label) {
            this.date = date;
            this.label = label;
        }
    }

    public static void main(String[] args) throws IOException {
        if (args.length > 0 && args[0].equals("--corpus")) {
            writeCorpus(args);
            return;
        }
        if (args.length > 0 && args[0].equals("--qsw")) {
            writeQsw();
            return;
        }
        if (args.length < 4) {
            throw new IllegalArgumentException(
                "usage: LofOracle <orekit-data> <orekit-data-commit> <final.sp3> <ult.sp3>..."
                    + " or LofOracle --corpus <input>...");
        }
        Locale.setDefault(Locale.ROOT);
        DataContext.getDefault().getDataProvidersManager()
            .addProvider(new DirectoryCrawler(new File(args[0])));
        String dataCommit = args[1];
        TimeScale gps = TimeScalesFactory.getGPS();
        Frame gcrf = FramesFactory.getGCRF();
        IERSConventions iers = IERSConventions.IERS_2010;
        var scales = TimeScalesFactory.getTimeScales();
        int mjd = new org.orekit.time.DateComponents(2026, 5, 13).getMJD();
        List<EOPEntry> entries = new ArrayList<>();
        List<EOPEntry> zeroEntries = new ArrayList<>();
        List<String> eop = new ArrayList<>();
        for (EOPEntry entry : FramesFactory.getEOPHistory(iers, false).getEntries()) {
            if (Math.abs(entry.getMjd() - mjd) <= 5) {
                double xp = entry.getX() / ARCSEC;
                double yp = entry.getY() / ARCSEC;
                double dx = entry.getDx() / ARCSEC;
                double dy = entry.getDy() / ARCSEC;
                entries.add(new EOPEntry(entry.getMjd(), entry.getUT1MinusUTC(), entry.getLOD(),
                    xp * ARCSEC, yp * ARCSEC, entry.getXRate(), entry.getYRate(),
                    entry.getDdPsi(), entry.getDdEps(), dx * ARCSEC, dy * ARCSEC,
                    entry.getITRFType(), entry.getDate(), entry.getEopDataType()));
                zeroEntries.add(new EOPEntry(entry.getMjd(), 0.0, 0.0,
                    0.0, 0.0, 0.0, 0.0,
                    0.0, 0.0, 0.0, 0.0,
                    entry.getITRFType(), entry.getDate(), entry.getEopDataType()));
                eop.add(String.format(Locale.ROOT,
                    "    [%d, %s, %s, %s, %s, %s, %s, %s, %s]", entry.getMjd(),
                    num(xp), num(yp), num(entry.getUT1MinusUTC()), num(entry.getLOD()),
                    num(dx), num(dy), nullable(entry.getXRate()), nullable(entry.getYRate())));
            }
        }
        EOPHistory history = new EOPHistory(iers, 3, entries, false, scales)
            .getEOPHistoryWithoutCachedTidalCorrection();
        Frame cirf = new Frame(gcrf, new CIRFProvider(history), "CIRF", true);
        Frame tirf = new Frame(cirf, new TIRFProvider(history, TimeScalesFactory.getUT1(history)), "TIRF");
        Frame itrf = new Frame(tirf, new ITRFProvider(history), "ITRF");

        EOPHistory zeroHistory = new EOPHistory(iers, 3, zeroEntries, false, scales)
            .getEOPHistoryWithoutCachedTidalCorrection();
        Frame cirfZero = new Frame(gcrf, new CIRFProvider(zeroHistory), "CIRF_ZERO", true);
        Frame tirfZero = new Frame(cirfZero,
            new TIRFProvider(zeroHistory, TimeScalesFactory.getUT1(zeroHistory)), "TIRF_ZERO");
        Frame itrfZero = new Frame(tirfZero, new ITRFProvider(zeroHistory), "ITRF_ZERO");

        StringBuilder out = new StringBuilder();
        out.append("{\n");
        out.append("  \"_source\": {\n");
        out.append("    \"generator\": \"fixtures-generators/orekit_lof_oracle/generate.sh\",\n");
        out.append("    \"orekit\": \"").append(bundleVersion(LOFType.class)).append("\",\n");
        out.append("    \"hipparchus\": \"").append(bundleVersion(FastMath.class)).append("\",\n");
        out.append("    \"java_runtime\": ").append(str(System.getProperty("java.runtime.version"))).append(",\n");
        out.append("    \"java_vendor\": ").append(str(System.getProperty("java.vendor"))).append(",\n");
        out.append("    \"orekit_data_commit\": \"").append(dataCommit).append("\",\n");
        out.append("    \"oracle\": \"org.orekit.frames.LOFType.QSW and LOFType.TNW, rotationFromInertial(pv).applyTo(d)\",\n");
        out.append("    \"sp3_states\": \"Final-product record r, clock, and record difference d = predicted - final, meters and seconds; Earth-fixed velocity from an ")
            .append(HERMITE_POINTS)
            .append("-record Hermite interpolation of the final positions (positions only); ITRF to GCRF with IERSConventions.IERS_2010, full EOP and zero daily EOP\",\n");
        out.append("    \"mu_m3_s2\": ").append(num(Constants.WGS84_EARTH_MU)).append("\n");
        out.append("  },\n");

        out.append("  \"eop_mjd\": ").append(mjd).append(",\n");
        out.append("  \"eop\": [\n").append(String.join(",\n", eop)).append("\n  ],\n");
        writeSynthetic(out, gcrf, gps);
        out.append(",\n");

        Sp3Product reference = Sp3Product.read(new File(args[2]), gps);
        out.append("  \"sp3\": {\n");
        out.append("    \"reference\": ").append(str(new File(args[2]).getName())).append(",\n");
        out.append("    \"sources\": [\n");
        for (int s = 3; s < args.length; s++) {
            Sp3Product source = Sp3Product.read(new File(args[s]), gps);
            writeSp3Source(out, reference, source, new File(args[s]).getName(), itrf, itrfZero, gcrf);
            out.append(s + 1 < args.length ? ",\n" : "\n");
        }
        out.append("    ]\n");
        out.append("  },\n");
        EOPHistory noDailyHistory = new EOPHistory(iers, 3, List.of(), false, scales)
            .getEOPHistoryWithoutCachedTidalCorrection();
        Frame noDailyCirf = new Frame(gcrf, new CIRFProvider(noDailyHistory), "CIRF", true);
        Frame noDailyTirf = new Frame(noDailyCirf,
            new TIRFProvider(noDailyHistory, TimeScalesFactory.getUT1(noDailyHistory)), "TIRF");
        Frame noDailyItrf = new Frame(noDailyTirf, new ITRFProvider(noDailyHistory), "ITRF");
        Sp3Product predicted = Sp3Product.read(new File(args[args.length - 1]), gps);
        writeScoringRegressions(out, reference, predicted, noDailyItrf, gcrf);
        out.append("}\n");
        System.out.print(out);
    }

    private static void writeScoringRegressions(StringBuilder out, Sp3Product reference,
                                                Sp3Product predicted, Frame itrf, Frame gcrf) {
        String sat = "G01";
        Sp3Product utc = new Sp3Product();
        AbsoluteDate start = new AbsoluteDate(2016, 12, 31, 23, 59, 58.0, TimeScalesFactory.getUTC());
        for (double t : new double[] {0.0, 1.0, 2.0, 2.5, 3.0}) {
            Sp3Epoch epoch = new Sp3Epoch(start.shiftedBy(t), "");
            double u = 0.3 + (2.0 * Math.PI / 43_082.0) * t;
            double inclination = Math.toRadians(55.0);
            double xi = 26_560.0 * FastMath.cos(u);
            double yi = 26_560.0 * FastMath.sin(u) * FastMath.cos(inclination);
            double z = 26_560.0 * FastMath.sin(u) * FastMath.sin(inclination);
            double angle = 7.292_115_146_7e-5 * t;
            double x = FastMath.cos(angle) * xi + FastMath.sin(angle) * yi;
            double y = FastMath.cos(angle) * yi - FastMath.sin(angle) * xi;
            epoch.positions.put(sat, new Vector3D(sp3Metres(x), sp3Metres(y), sp3Metres(z)));
            utc.epochs.add(epoch);
        }
        out.append("  \"scoring_regressions\": {\n");
        out.append("    \"utc_leap_second\": [\n");
        Vector3D offsetSource = new Vector3D(25.0e6, 4.5e6, 6.5e6);
        for (int index = 0; index < utc.epochs.size(); index++) {
            out.append(score(utc, sat, index, offsetSource, null, itrf, gcrf));
            out.append(index + 1 < utc.epochs.size() ? ",\n" : "\n");
        }
        out.append("    ],\n");

        Sp3Epoch last = reference.epochs.get(reference.epochs.size() - 1);
        last.positions.remove(sat);
        last.clocks.remove(sat);
        out.append("    \"sparse_g01\": [\n");
        for (int index = 0; index < reference.epochs.size() - 1; index++) {
            Sp3Epoch epoch = reference.epochs.get(index);
            Sp3Epoch source = predicted.at(epoch.date);
            double clock = (source.clocks.get(sat) - epoch.clocks.get(sat)) * Constants.SPEED_OF_LIGHT;
            out.append(score(reference, sat, index, source.positions.get(sat), clock, itrf, gcrf));
            out.append(index + 2 < reference.epochs.size() ? ",\n" : "\n");
        }
        out.append("    ],\n");

        double tiny = Math.scalb(1.0, -537);
        double huge = Math.scalb(1.0, 540);
        PVCoordinates qsw = new PVCoordinates(new Vector3D(tiny, tiny * 0.5, 0),
            new Vector3D(0, huge, 0));
        PVCoordinates tnw = new PVCoordinates(new Vector3D(huge, 0, 0),
            new Vector3D(0, tiny, tiny * 0.5));
        out.append("    \"qsw_subnormal_m\": ")
            .append(vec(LOFType.QSW.rotationFromInertial(qsw).applyTo(Vector3D.PLUS_I))).append(",\n");
        out.append("    \"tnw_subnormal_m\": ")
            .append(vec(LOFType.TNW.rotationFromInertial(tnw).applyTo(Vector3D.PLUS_J))).append("\n");
        out.append("  }\n");
    }

    private static double sp3Metres(double kilometres) {
        return Double.parseDouble(String.format(Locale.ROOT, "%.6f", kilometres)) * 1000.0;
    }

    private static String score(Sp3Product reference, String sat, int index, Vector3D source,
                                Double clock, Frame itrf, Frame gcrf) {
        Sp3Epoch epoch = reference.epochs.get(index);
        Vector3D position = epoch.positions.get(sat);
        Vector3D delta = source.subtract(position);
        Transform toInertial = itrf.getTransformTo(gcrf, epoch.date);
        PVCoordinates pv = toInertial.transformPVCoordinates(
            new PVCoordinates(position, reference.velocity(sat, index)));
        Vector3D qsw = LOFType.QSW.rotationFromInertial(pv)
            .applyTo(toInertial.transformVector(delta));
        return "      {\"reference_record\": " + index + ", \"qsw_gcrf_m\": " + vec(qsw) +
            ", \"distance_m\": " + num(delta.getNorm()) +
            ", \"clock_m\": " + nullable(clock == null ? Double.NaN : clock) + "}";
    }

    /** States and differences built from Keplerian elements in GCRF. */
    private static void writeSynthetic(StringBuilder out, Frame gcrf, TimeScale gps) {
        AbsoluteDate date = new AbsoluteDate(2026, 5, 13, 0, 0, 0.0, gps);
        double mu = Constants.WGS84_EARTH_MU;
        // name, a (m), e, i (deg), argument of perigee (deg), RAAN (deg), true anomaly (deg)
        Object[][] orbits = {
            {"gps_circular", 26_559_700.0, 0.0, 55.0, 0.0, 30.0, 40.0},
            {"galileo_near_circular", 29_600_000.0, 0.0003, 56.0, 10.0, 120.0, 250.0},
            {"eccentric_ascending", 26_559_700.0, 0.3, 63.4, 270.0, 15.0, 60.0},
            {"eccentric_descending", 26_559_700.0, 0.3, 63.4, 270.0, 15.0, 230.0},
            {"highly_eccentric", 24_000_000.0, 0.7, 28.5, 180.0, 75.0, 100.0},
            {"retrograde", 7_000_000.0, 0.01, 98.0, 90.0, 200.0, 135.0},
            {"polar", 26_559_700.0, 0.02, 90.0, 45.0, 300.0, 315.0},
            {"geostationary", 42_164_000.0, 0.0002, 0.05, 0.0, 0.0, 77.0},
            {"inclined_geosynchronous", 42_164_000.0, 0.075, 43.0, 270.0, 120.0, 10.0},
        };
        double[][] differences = {
            {0.031, -0.084, 0.052},
            {1.25, -2.5, 0.75},
            {-1500.0, 2200.0, -900.0},
        };
        out.append("  \"synthetic\": [\n");
        int count = 0;
        int total = orbits.length * differences.length;
        for (Object[] orbit : orbits) {
            KeplerianOrbit kepler = new KeplerianOrbit(
                (double) orbit[1], (double) orbit[2],
                FastMath.toRadians((double) orbit[3]), FastMath.toRadians((double) orbit[4]),
                FastMath.toRadians((double) orbit[5]), FastMath.toRadians((double) orbit[6]),
                PositionAngleType.TRUE, gcrf, date, mu);
            PVCoordinates pv = kepler.getPVCoordinates();
            for (int k = 0; k < differences.length; k++) {
                Vector3D d = new Vector3D(differences[k][0], differences[k][1], differences[k][2]);
                Vector3D qsw = LOFType.QSW.rotationFromInertial(pv).applyTo(d);
                Vector3D tnw = LOFType.TNW.rotationFromInertial(pv).applyTo(d);
                out.append("    {\"name\": ").append(str(orbit[0] + "_d" + k));
                out.append(", \"r_m\": ").append(vec(pv.getPosition()));
                out.append(", \"v_m_s\": ").append(vec(pv.getVelocity()));
                out.append(", \"d_m\": ").append(vec(d));
                out.append(", \"qsw_m\": ").append(vec(qsw));
                out.append(", \"tnw_m\": ").append(vec(tnw));
                out.append("}");
                count++;
                out.append(count < total ? ",\n" : "\n");
            }
        }
        out.append("  ]");
    }

    private static void writeSp3Source(StringBuilder out, Sp3Product reference, Sp3Product source,
                                       String name, Frame itrf, Frame itrfZero, Frame gcrf) {
        out.append("      {\"file\": ").append(str(name)).append(", \"states\": [\n");
        List<String> lines = new ArrayList<>();
        for (int index : RECORD_INDICES) {
            Sp3Epoch epoch = reference.epochs.get(index);
            Sp3Epoch predicted = source.at(epoch.date);
            if (predicted == null) {
                throw new IllegalStateException(name + " has no record epoch " + epoch.label);
            }
            Transform toGcrf = itrf.getTransformTo(gcrf, epoch.date);
            Transform toGcrfZero = itrfZero.getTransformTo(gcrf, epoch.date);
            for (Map.Entry<String, Vector3D> entry : epoch.positions.entrySet()) {
                String sat = entry.getKey();
                Vector3D predictedPosition = predicted.positions.get(sat);
                if (predictedPosition == null) {
                    continue;
                }
                Vector3D r = entry.getValue();
                Vector3D d = predictedPosition.subtract(r);
                Vector3D v = reference.velocity(sat, index);
                PVCoordinates earthFixed = new PVCoordinates(r, v);
                PVCoordinates inertial = toGcrf.transformPVCoordinates(earthFixed);
                Vector3D dInertial = toGcrf.transformVector(d);
                Rotation qswInertial = LOFType.QSW.rotationFromInertial(inertial);
                Rotation tnwInertial = LOFType.TNW.rotationFromInertial(inertial);
                PVCoordinates inertialZero = toGcrfZero.transformPVCoordinates(earthFixed);
                Vector3D dInertialZero = toGcrfZero.transformVector(d);
                Rotation qswInertialZero = LOFType.QSW.rotationFromInertial(inertialZero);
                Rotation qswEarthFixed = LOFType.QSW.rotationFromInertial(earthFixed);
                Double refClock = epoch.clocks.get(sat);
                Double srcClock = predicted.clocks.get(sat);
                StringBuilder line = new StringBuilder();
                line.append("        {\"satellite\": ").append(str(sat));
                line.append(", \"epoch\": ").append(str(epoch.label));
                line.append(", \"reference_record\": ").append(index);
                line.append(", \"r_itrf_m\": ").append(vec(r));
                line.append(", \"v_itrf_m_s\": ").append(vec(v));
                line.append(", \"d_itrf_m\": ").append(vec(d));
                line.append(", \"distance_m\": ").append(num(d.getNorm()));
                line.append(", \"r_gcrf_m\": ").append(vec(inertial.getPosition()));
                line.append(", \"v_gcrf_m_s\": ").append(vec(inertial.getVelocity()));
                line.append(", \"d_gcrf_m\": ").append(vec(dInertial));
                line.append(", \"qsw_gcrf_m\": ").append(vec(qswInertial.applyTo(dInertial)));
                line.append(", \"qsw_gcrf_zero_eop_m\": ").append(vec(qswInertialZero.applyTo(dInertialZero)));
                line.append(", \"tnw_gcrf_m\": ").append(vec(tnwInertial.applyTo(dInertial)));
                line.append(", \"qsw_itrf_m\": ").append(vec(qswEarthFixed.applyTo(d)));
                line.append(", \"reference_clock_s\": ").append(nullable(refClock == null ? Double.NaN : refClock));
                line.append(", \"source_clock_s\": ").append(nullable(srcClock == null ? Double.NaN : srcClock));
                line.append("}");
                lines.add(line.toString());
            }
        }
        out.append(String.join(",\n", lines)).append("\n      ]}");
    }

    /** The position records of an SP3-c file, in GPS time. */
    private static final class Sp3Product {
        final List<Sp3Epoch> epochs = new ArrayList<>();

        static Sp3Product read(File file, TimeScale gps) throws IOException {
            Sp3Product product = new Sp3Product();
            Sp3Epoch current = null;
            boolean timeSystemSeen = false;
            for (String line : Files.readAllLines(file.toPath(), StandardCharsets.US_ASCII)) {
                if (line.startsWith("%c") && !timeSystemSeen) {
                    timeSystemSeen = true;
                    String system = line.substring(9, 12);
                    if (!system.equals("GPS")) {
                        throw new IllegalStateException(file + ": time system " + system);
                    }
                } else if (line.startsWith("* ")) {
                    int year = Integer.parseInt(line.substring(3, 7).trim());
                    int month = Integer.parseInt(line.substring(8, 10).trim());
                    int day = Integer.parseInt(line.substring(11, 13).trim());
                    int hour = Integer.parseInt(line.substring(14, 16).trim());
                    int minute = Integer.parseInt(line.substring(17, 19).trim());
                    double second = Double.parseDouble(line.substring(20, 31).trim());
                    AbsoluteDate date = new AbsoluteDate(year, month, day, hour, minute, second, gps);
                    String label = String.format("%04d-%02d-%02dT%02d:%02d:%02d",
                        year, month, day, hour, minute, (int) second);
                    current = new Sp3Epoch(date, label);
                    product.epochs.add(current);
                } else if (line.startsWith("P") && current != null) {
                    String sat = line.substring(1, 4);
                    double x = Double.parseDouble(line.substring(4, 18).trim());
                    double y = Double.parseDouble(line.substring(18, 32).trim());
                    double z = Double.parseDouble(line.substring(32, 46).trim());
                    if (x == 0.0 && y == 0.0 && z == 0.0) {
                        continue;
                    }
                    current.positions.put(sat, new Vector3D(x * 1000.0, y * 1000.0, z * 1000.0));
                    if (line.length() >= 60) {
                        String clockField = line.substring(46, 60).trim();
                        if (!clockField.isEmpty()) {
                            double clockUs = Double.parseDouble(clockField);
                            if (Math.abs(clockUs) < 999999.0) {
                                current.clocks.put(sat, clockUs * 1.0e-6);
                            }
                        }
                    }
                }
            }
            if (!timeSystemSeen) {
                throw new IllegalStateException(file + ": no time system line");
            }
            return product;
        }

        Sp3Epoch at(AbsoluteDate date) {
            for (Sp3Epoch epoch : epochs) {
                if (epoch.date.durationFrom(date) == 0.0) {
                    return epoch;
                }
            }
            return null;
        }

        /**
         * Earth-fixed velocity of {@code sat} at record {@code index}: the derivative of the
         * Hermite interpolation, positions only, through the {@link #HERMITE_POINTS} records
         * centred on the record where the product allows, shifted inward at its ends.
         * Only records of the satellite enter the interpolant.
         */
        Vector3D velocity(String sat, int index) {
            Sp3Epoch target = epochs.get(index);
            List<Sp3Epoch> available = epochs.stream().filter(e -> e.positions.containsKey(sat)).toList();
            int count = Math.min(HERMITE_POINTS, available.size());
            int first = Math.max(0, Math.min(available.indexOf(target) - (count - 1) / 2,
                available.size() - count));
            List<TimeStampedPVCoordinates> sample = new ArrayList<>();
            for (Sp3Epoch epoch : available.subList(first, first + count)) {
                sample.add(new TimeStampedPVCoordinates(epoch.date, epoch.positions.get(sat), Vector3D.ZERO));
            }
            TimeStampedPVCoordinatesHermiteInterpolator interpolator =
                new TimeStampedPVCoordinatesHermiteInterpolator(count, CartesianDerivativesFilter.USE_P);
            return interpolator.interpolate(target.date, sample).getVelocity();
        }
    }

    /** QSW and TNW rotations for little-endian difference, position and velocity records. */
    private static void writeCorpus(String[] args) throws IOException {
        String orekit = bundleVersion(LOFType.class);
        String hipparchus = bundleVersion(FastMath.class);
        if (!orekit.equals("13.1.10") || !hipparchus.equals("4.0.3")) {
            throw new IllegalStateException("unexpected Orekit or Hipparchus version");
        }
        System.out.printf("Orekit %s, Hipparchus %s%n", orekit, hipparchus);
        for (int i = 1; i < args.length; ++i) {
            Path path = Path.of(args[i]);
            // Missing bytes at the end of a record are zero.
            ByteBuffer input = ByteBuffer.wrap(Arrays.copyOf(Files.readAllBytes(path), 72))
                .order(ByteOrder.LITTLE_ENDIAN);
            Vector3D difference = new Vector3D(input.getDouble(), input.getDouble(), input.getDouble());
            Vector3D position = new Vector3D(input.getDouble(), input.getDouble(), input.getDouble());
            Vector3D velocity = new Vector3D(input.getDouble(), input.getDouble(), input.getDouble());
            PVCoordinates state = new PVCoordinates(position, velocity);
            System.out.println(path.getFileName());
            for (LOFType frame : new LOFType[] {LOFType.QSW, LOFType.TNW}) {
                try {
                    Rotation rotation = frame.rotationFromInertial(state);
                    if (!(Double.isFinite(rotation.getQ0()) && Double.isFinite(rotation.getQ1())
                          && Double.isFinite(rotation.getQ2()) && Double.isFinite(rotation.getQ3()))) {
                        throw new IllegalStateException("non-finite quaternion");
                    }
                    System.out.printf("  %s %s%n", frame, vec(rotation.applyTo(difference)));
                } catch (MathRuntimeException | IllegalStateException ex) {
                    System.out.printf("  %s %s%n", frame, ex.getMessage());
                }
            }
        }
    }

    /** Gravitational parameter of the Keplerian states, km^3/s^2. */
    private static final double MU_KM = 398600.4418;

    /** Inertial 6x6 state covariance (km^2, km^2/s, km^2/s^2) changed to QSW_INERTIAL. */
    private static final double[][] ECI_COVARIANCE = {
        {4.0, 0.2, 0.1, 1.0e-5, 2.0e-5, 3.0e-5},
        {0.2, 9.0, 0.3, 4.0e-5, 5.0e-5, 6.0e-5},
        {0.1, 0.3, 16.0, 7.0e-5, 8.0e-5, 9.0e-5},
        {1.0e-5, 4.0e-5, 7.0e-5, 1.0e-4, 1.0e-5, 2.0e-5},
        {2.0e-5, 5.0e-5, 8.0e-5, 1.0e-5, 2.0e-4, 3.0e-5},
        {3.0e-5, 6.0e-5, 9.0e-5, 2.0e-5, 3.0e-5, 3.0e-4},
    };

    /** QSW_INERTIAL 6x6 state covariance changed to inertial axes. */
    private static final double[][] QSW_COVARIANCE = {
        {4.0, 0.5, 0.1, 1.0e-3, 2.0e-4, -1.0e-4},
        {0.5, 9.0, 0.2, -3.0e-4, 1.5e-3, 2.0e-4},
        {0.1, 0.2, 16.0, 1.0e-4, -2.0e-4, 2.5e-3},
        {1.0e-3, -3.0e-4, 1.0e-4, 1.0e-6, 1.0e-7, -5.0e-8},
        {2.0e-4, 1.5e-3, -2.0e-4, 1.0e-7, 4.0e-6, 2.0e-7},
        {-1.0e-4, 2.0e-4, 2.5e-3, -5.0e-8, 2.0e-7, 9.0e-6},
    };

    /** A chief state with the deputy and the chief-relative state it is paired with. */
    private static final class QswCase {
        final String name;
        final String base;
        final int positionExponent;
        final int velocityExponent;
        final Vector3D r;
        final Vector3D v;
        final Vector3D deputyR;
        final Vector3D deputyV;
        final Vector3D relativeR;
        final Vector3D relativeV;

        QswCase(String name, String base, int positionExponent, int velocityExponent,
                Vector3D r, Vector3D v, Vector3D deputyR, Vector3D deputyV,
                Vector3D relativeR, Vector3D relativeV) {
            this.name = name;
            this.base = base;
            this.positionExponent = positionExponent;
            this.velocityExponent = velocityExponent;
            this.r = r;
            this.v = v;
            this.deputyR = deputyR;
            this.deputyV = deputyV;
            this.relativeR = relativeR;
            this.relativeV = relativeV;
        }

        /** A chief with a deputy and relative state offset in proportion to its position and velocity. */
        static QswCase of(String name, Vector3D r, Vector3D v) {
            double sp = Math.scalb(1.0, Math.getExponent(maxAbs(r)) - 12);
            double sv = Math.scalb(1.0, Math.getExponent(Math.max(maxAbs(v), Double.MIN_NORMAL)) - 2);
            return new QswCase(name, null, 0, 0, r, v,
                r.add(new Vector3D(0.31 * sp, -0.57 * sp, 0.13 * sp)),
                v.add(new Vector3D(2.1e-4 * sv, -1.3e-4 * sv, 0.7e-4 * sv)),
                new Vector3D(0.5 * sp, -0.3 * sp, 0.1 * sp),
                new Vector3D(1.0e-4 * sv, -2.0e-4 * sv, 5.0e-5 * sv));
        }

        /** This case with positions scaled by 2^a and velocities by 2^b. */
        QswCase scaled(int a, int b) {
            return new QswCase(name + "_p" + a + "_v" + b, name, a, b,
                scalb(r, a), scalb(v, b), scalb(deputyR, a), scalb(deputyV, b),
                scalb(relativeR, a), scalb(relativeV, b));
        }

        /** This case under another name. */
        QswCase named(String other) {
            return new QswCase(other, base, positionExponent, velocityExponent,
                r, v, deputyR, deputyV, relativeR, relativeV);
        }

        private static double maxAbs(Vector3D u) {
            return Math.max(Math.abs(u.getX()), Math.max(Math.abs(u.getY()), Math.abs(u.getZ())));
        }

        private static Vector3D scalb(Vector3D u, int e) {
            return new Vector3D(Math.scalb(u.getX(), e), Math.scalb(u.getY(), e), Math.scalb(u.getZ(), e));
        }
    }

    private static QswCase kepler(String name, double a, double e, double i, double pa, double raan,
                                  double nu, Frame frame, AbsoluteDate date) {
        PVCoordinates pv = new KeplerianOrbit(a, e, FastMath.toRadians(i), FastMath.toRadians(pa),
            FastMath.toRadians(raan), FastMath.toRadians(nu), PositionAngleType.TRUE, frame, date, MU_KM)
            .getPVCoordinates();
        return QswCase.of(name, pv.getPosition(), pv.getVelocity());
    }

    /**
     * Whether every intermediate of {@code LOFType.QSW.transformFromInertial} for a chief
     * with zero acceleration is finite: the momentum, the three squared norms that
     * Hipparchus' two-pair rotation divides by, and the frame rate.
     */
    private static boolean qswIntermediatesFinite(Vector3D p, Vector3D v) {
        Vector3D h = Vector3D.crossProduct(p, v);
        Vector3D u3 = p.crossProduct(h);
        double n3 = u3.getNormSq();
        if (!(n3 > 0.0 && Double.isFinite(n3)) || !finite(h)) {
            return false;
        }
        double n2 = u3.normalize().crossProduct(p).getNormSq();
        double n1 = p.getNormSq();
        return n2 > 0.0 && Double.isFinite(n2) && n1 > 0.0 && Double.isFinite(n1)
            && Double.isFinite(1.0 / n1);
    }

    private static boolean finite(Vector3D u) {
        return Double.isFinite(u.getX()) && Double.isFinite(u.getY()) && Double.isFinite(u.getZ());
    }

    /**
     * {@code LOFType.QSW.rotationFromInertial} matrices, {@code StateCovariance.changeCovarianceFrame}
     * to and from {@code LOFType.QSW_INERTIAL}, and {@code LOFType.QSW.transformFromInertial}
     * applied to a deputy state and, inverted, to a chief-relative state.
     */
    private static void writeQsw() throws IOException {
        Locale.setDefault(Locale.ROOT);
        Frame gcrf = FramesFactory.getGCRF();
        AbsoluteDate date = AbsoluteDate.J2000_EPOCH;

        List<QswCase> cases = new ArrayList<>();
        QswCase leo = kepler("leo", 6778.137, 0.0012, 51.64, 93.2, 212.7, 31.4, gcrf, date);
        cases.add(leo);
        cases.add(kepler("geo", 42164.17, 0.0002, 0.05, 120.0, 275.0, 77.0, gcrf, date));
        cases.add(kepler("molniya_apogee", 26600.0, 0.74, 63.4, 270.0, 40.0, 170.0, gcrf, date));
        cases.add(kepler("molniya_perigee", 26600.0, 0.74, 63.4, 270.0, 40.0, 5.0, gcrf, date));
        cases.add(kepler("hyperbolic", -20000.0, 1.6, 28.0, 30.0, 60.0, 40.0, gcrf, date));
        cases.add(kepler("retrograde_sun_synchronous", 7078.0, 0.001, 98.2, 90.0, 200.0, 135.0, gcrf, date));
        cases.add(kepler("retrograde_steep", 7500.0, 0.02, 171.0, 10.0, 330.0, 250.0, gcrf, date));
        cases.add(kepler("near_polar", 7000.0, 0.001, 89.999, 0.0, 45.0, 300.0, gcrf, date));
        cases.add(kepler("polar", 26560.0, 0.01, 90.0, 45.0, 300.0, 315.0, gcrf, date));
        cases.add(QswCase.of("covariance_reference",
            new Vector3D(7000.123, 1234.5, -250.7), new Vector3D(1.2, 7.4, 0.3)));
        cases.add(QswCase.of("equatorial_prograde", new Vector3D(7000.0, 0.0, 0.0), new Vector3D(0.0, 7.5, 0.0)));
        cases.add(QswCase.of("equatorial_retrograde", new Vector3D(7000.0, 0.0, 0.0), new Vector3D(0.0, -7.5, 0.0)));
        cases.add(QswCase.of("normal_along_minus_x", new Vector3D(0.0, 0.0, 7000.0), new Vector3D(0.0, 7.5, 0.0)));
        cases.add(QswCase.of("negative_radial", new Vector3D(-7000.0, 0.0, 0.0), new Vector3D(0.0, 0.0, -7.5)));
        cases.add(QswCase.of("tiny_radius",
            new Vector3D(1.25e-9, -2.5e-10, 7.5e-10), new Vector3D(3.0e-13, 1.1e-12, -4.0e-13)));
        cases.add(QswCase.of("huge_radius",
            new Vector3D(1.5e12, -2.25e12, 0.75e12), new Vector3D(0.012, 0.004, -0.009)));
        cases.add(QswCase.of("nearly_parallel_1e-8", new Vector3D(7000.0, 1000.0, 0.0), new Vector3D(7.0, 1.0, 7.0e-8)));
        cases.add(QswCase.of("nearly_parallel_1e-15", new Vector3D(7000.0, 1000.0, 0.0), new Vector3D(7.0, 1.0, 7.0e-15)));
        cases.add(QswCase.of("nearly_parallel_1e-150", new Vector3D(7000.0, 1000.0, 0.0), new Vector3D(7.0, 1.0, 7.0e-150)));
        // The angle is about 1.4e-204, so at this scale r x (r x v) underflows. With the velocity
        // scaled by 2^600 every intermediate is normal, and the deputy and relative states, offset
        // in proportion to the velocity, scale with it.
        QswCase fastParallel = QswCase.of("nearly_parallel_fast",
            new Vector3D(7000.0, 1000.0, 0.0), QswCase.scalb(new Vector3D(7.0, 1.0, 1.0e-200), 600));
        cases.add(fastParallel.scaled(0, -600).named("nearly_parallel_underflow"));
        cases.add(QswCase.of("nearly_antiparallel", new Vector3D(7000.0, 1000.0, 0.0), new Vector3D(-7.0, -1.0, 7.0e-10)));
        cases.add(QswCase.of("parallel", new Vector3D(7000.0, 1000.0, -500.0), new Vector3D(7.0, 1.0, -0.5)));
        cases.add(QswCase.of("zero_velocity", new Vector3D(7000.0, 0.0, 0.0), Vector3D.ZERO));
        cases.add(QswCase.of("zero_position", Vector3D.ZERO, new Vector3D(0.0, 7.5, 0.0)));
        QswCase aligned = new QswCase("aligned_pair", null, 0, 0,
            new Vector3D(4.0, 0.0, 0.0), new Vector3D(0.0, 1.0, 0.0),
            new Vector3D(-6.0, 0.0, 0.0), new Vector3D(0.0, 1.0, 0.0),
            new Vector3D(-10.0, 0.0, 0.0), new Vector3D(0.0, 0.5, 0.0));
        cases.add(aligned);
        for (int[] e : new int[][] {{520, 0}, {-540, 0}, {0, 600}, {0, -600}, {300, 300}, {-300, -300}}) {
            cases.add(leo.scaled(e[0], e[1]));
        }
        cases.add(aligned.scaled(1020, 0));
        // The deputy and the chief-relative position lie along the orbit normal, parallel to
        // the frame rate, so the transport term is zero or the chief's own velocity, far below
        // the frame rate times the largest position. Scaled, |r|^2 underflows.
        QswCase normal = new QswCase("normal_offset", null, 0, 0,
            new Vector3D(0x1.0p-100, 0.0, 0.0), new Vector3D(0.0, 1.0, 0.0),
            new Vector3D(0x1.0p-100, 0.0, 0x1.0p1000), new Vector3D(0.0, 1.0, 1.0),
            new Vector3D(0.0, 0.0, 0x1.0p1000), Vector3D.ZERO);
        cases.add(normal);
        cases.add(normal.scaled(-500, -100));
        cases.add(fastParallel);
        // Angles of about 3.7e-160 (2^-530) and 7e-163 (2^-538) between r and v, with every
        // intermediate normal at these scales. Scaled, Orekit's r x v underflows or its |r|^2
        // overflows, and for r and v of unit length the squared norm of r x (r x v), about the
        // squared sine of the angle, is subnormal. The first scaled chief is r = (2^-600, 0, 0) km,
        // v = (1, 1.3 2^-530, 0) km/s, with a deputy 1e-3 km along y moving with it.
        QswCase window = new QswCase("nearly_parallel_4e-160", null, 0, 0,
            new Vector3D(1.0, 0.0, 0.0), new Vector3D(0x1.0p530, 1.3, 0.0),
            new Vector3D(1.0, 1.0e-3 * 0x1.0p600, 0.0), new Vector3D(0x1.0p530, 1.3, 0.0),
            new Vector3D(0.0, 1.0e-3 * 0x1.0p600, 0.0), Vector3D.ZERO);
        cases.add(window);
        cases.add(window.scaled(-600, -530));
        QswCase overflowing = QswCase.of("nearly_parallel_7e-163",
            QswCase.scalb(new Vector3D(-7.0, 1.0055346298014694e163, 1.0), -542),
            QswCase.scalb(new Vector3D(-0.00042724609375, -1.8590735969915865e175, 6.103515625e-5), -145));
        cases.add(overflowing);
        cases.add(overflowing.scaled(542, 145));

        StringBuilder out = new StringBuilder();
        out.append("{\n");
        out.append("  \"_source\": {\n");
        out.append("    \"generator\": \"fixtures-generators/orekit_lof_oracle/generate_qsw.sh\",\n");
        out.append("    \"orekit\": \"").append(bundleVersion(LOFType.class)).append("\",\n");
        out.append("    \"hipparchus\": \"").append(bundleVersion(FastMath.class)).append("\",\n");
        out.append("    \"java_runtime\": ").append(str(System.getProperty("java.runtime.version"))).append(",\n");
        out.append("    \"java_vendor\": ").append(str(System.getProperty("java.vendor"))).append(",\n");
        out.append("    \"rotation\": \"LOFType.QSW.rotationFromInertial(new PVCoordinates(r, v)).getMatrix(), rows Q, S, W\",\n");
        out.append("    \"covariance\": \"new StateCovariance(eci_covariance, J2000, GCRF, CARTESIAN, MEAN).changeCovarianceFrame(orbit, LOFType.QSW_INERTIAL) and new StateCovariance(qsw_covariance, J2000, LOFType.QSW_INERTIAL).changeCovarianceFrame(orbit, GCRF), orbit = new CartesianOrbit(new PVCoordinates(r, v), GCRF, J2000, mu); qsw_position_to_eci changes qsw_covariance with its velocity rows and columns zeroed\",\n");
        out.append("    \"relative\": \"t = LOFType.QSW.transformFromInertial(J2000, new PVCoordinates(r, v)); relative = t.transformPVCoordinates(deputy); absolute = t.getInverse().transformPVCoordinates(relative_in)\",\n");
        out.append("    \"orekit_finite\": \"false where an intermediate of the QSW construction or frame rate is zero or not finite, so Orekit throws or carries a non-finite value; outputs are then null\",\n");
        out.append("    \"scaled_cases\": \"base, position_exponent, velocity_exponent: every input is the base case's with positions scaled by 2^position_exponent and velocities by 2^velocity_exponent\",\n");
        out.append("    \"covariance_edges\": \"inputs within the 6x6 covariance tolerances relative to their own largest diagonal entry, changed as in covariance with orbit built from the edge's r and v: eci_to_qsw from GCRF to LOFType.QSW_INERTIAL, qsw_to_eci from LOFType.QSW_INERTIAL to GCRF\",\n");
        out.append("    \"units\": \"km, km/s, km^3/s^2 for mu\",\n");
        out.append("    \"mu\": ").append(num(MU_KM)).append("\n");
        out.append("  },\n");
        out.append("  \"eci_covariance\": ").append(mat(ECI_COVARIANCE)).append(",\n");
        out.append("  \"qsw_covariance\": ").append(mat(QSW_COVARIANCE)).append(",\n");
        out.append("  \"cases\": [\n");
        double[][] positionOnly = new double[6][6];
        for (int i = 0; i < 3; i++) {
            System.arraycopy(QSW_COVARIANCE[i], 0, positionOnly[i], 0, 3);
        }
        for (int c = 0; c < cases.size(); c++) {
            QswCase k = cases.get(c);
            StringBuilder line = new StringBuilder();
            line.append("    {\"name\": ").append(str(k.name));
            line.append(", \"base\": ").append(k.base == null ? "null" : str(k.base));
            line.append(", \"position_exponent\": ").append(k.positionExponent);
            line.append(", \"velocity_exponent\": ").append(k.velocityExponent);
            line.append(",\n     \"r\": ").append(vec(k.r)).append(", \"v\": ").append(vec(k.v));
            line.append(",\n     \"deputy_r\": ").append(vec(k.deputyR)).append(", \"deputy_v\": ").append(vec(k.deputyV));
            line.append(",\n     \"relative_in_r\": ").append(vec(k.relativeR))
                .append(", \"relative_in_v\": ").append(vec(k.relativeV));
            PVCoordinates chief = new PVCoordinates(k.r, k.v);
            boolean clean = qswIntermediatesFinite(k.r, k.v);
            String error = null;
            String results = null;
            try {
                Rotation rotation = LOFType.QSW.rotationFromInertial(chief);
                if (clean) {
                    CartesianOrbit orbit = new CartesianOrbit(chief, gcrf, date, MU_KM);
                    PVCoordinates used = orbit.getPVCoordinates(gcrf);
                    if (!sameBits(used.getPosition(), k.r) || !sameBits(used.getVelocity(), k.v)) {
                        throw new IllegalStateException(k.name + ": orbit state differs from the input");
                    }
                    RealMatrix toQsw = new StateCovariance(MatrixUtils.createRealMatrix(ECI_COVARIANCE), date, gcrf,
                        OrbitType.CARTESIAN, PositionAngleType.MEAN)
                        .changeCovarianceFrame(orbit, LOFType.QSW_INERTIAL).getMatrix();
                    RealMatrix toEci = new StateCovariance(MatrixUtils.createRealMatrix(QSW_COVARIANCE), date,
                        LOFType.QSW_INERTIAL).changeCovarianceFrame(orbit, gcrf).getMatrix();
                    RealMatrix positionToEci = new StateCovariance(MatrixUtils.createRealMatrix(positionOnly), date,
                        LOFType.QSW_INERTIAL).changeCovarianceFrame(orbit, gcrf).getMatrix();
                    Transform t = LOFType.QSW.transformFromInertial(date, chief);
                    PVCoordinates relative = t.transformPVCoordinates(new PVCoordinates(k.deputyR, k.deputyV));
                    PVCoordinates absolute = t.getInverse()
                        .transformPVCoordinates(new PVCoordinates(k.relativeR, k.relativeV));
                    results = ",\n     \"rotation\": " + mat(rotation.getMatrix())
                        + ",\n     \"eci_to_qsw\": " + mat(toQsw.getData())
                        + ",\n     \"qsw_to_eci\": " + mat(toEci.getData())
                        + ",\n     \"qsw_position_to_eci\": " + mat(positionToEci.getData())
                        + ",\n     \"relative_r\": " + vec(relative.getPosition())
                        + ", \"relative_v\": " + vec(relative.getVelocity())
                        + ",\n     \"absolute_r\": " + vec(absolute.getPosition())
                        + ", \"absolute_v\": " + vec(absolute.getVelocity());
                } else if (finite(new Vector3D(rotation.getQ1(), rotation.getQ2(), rotation.getQ3()))
                           && Double.isFinite(rotation.getQ0())) {
                    error = "non-finite intermediate";
                } else {
                    error = "non-finite rotation";
                }
            } catch (MathRuntimeException ex) {
                if (clean) {
                    throw ex;
                }
                error = ex.getMessage();
            }
            line.append(",\n     \"orekit_finite\": ").append(results != null);
            line.append(", \"orekit_error\": ").append(error == null ? "null" : str(error));
            if (results != null) {
                line.append(results);
            }
            line.append("}");
            out.append(line).append(c + 1 < cases.size() ? ",\n" : "\n");
        }
        out.append("  ],\n");
        writeCovarianceEdges(out, gcrf, date);
        out.append("}\n");
        System.out.print(out);
    }

    /** A covariance changed at the chief state {@code (r, v)}, from GCRF to QSW_INERTIAL or back. */
    private record CovarianceEdge(String name, Vector3D r, Vector3D v, boolean toQsw, double[][] input) { }

    /**
     * Covariances within the 6x6 covariance tolerances relative to their own largest
     * diagonal entry, changed at chief states where the rotation shrinks that entry: an
     * off-diagonal pair 9e-13 apart, an antisymmetric position part whose axial vector
     * lies along the orbit normal, and an eigenvalue of -0.9e-10 shared over axes whose
     * diagonal entries are at most 1/2.
     */
    private static void writeCovarianceEdges(StringBuilder out, Frame gcrf, AbsoluteDate date) {
        double[][] pair = new double[6][6];
        pair[0][0] = 1.0;
        pair[0][1] = 9.0e-13;
        double a = 4.5e-13;
        double[][] axialBlock = {{1.0, -a, a}, {a, 1.0, -a}, {-a, a, 1.0}};
        double[][] axial = new double[6][6];
        for (int i = 0; i < 3; i++) {
            System.arraycopy(axialBlock[i], 0, axial[i], 0, 3);
            axial[i + 3][i + 3] = 1.0e-6;
        }
        double[][] negative = new double[6][6];
        negative[0][0] = 1.0;
        negative[2][2] = -0.9e-10;
        Vector3D pairR = new Vector3D(5000.0, 5000.0, 0.0);
        Vector3D pairV = new Vector3D(-5.0, 5.0, 0.0);
        List<CovarianceEdge> edges = List.of(
            new CovarianceEdge("asymmetric_pair_to_qsw", pairR, pairV, true, pair),
            new CovarianceEdge("asymmetric_pair_to_eci", pairR, pairV, false, pair),
            new CovarianceEdge("axial_asymmetry_to_qsw",
                new Vector3D(5000.0, -5000.0, 0.0), new Vector3D(2.5, 2.5, -5.0), true, axial),
            new CovarianceEdge("negative_eigenvalue_to_qsw",
                new Vector3D(4000.0, 4000.0, 4000.0), new Vector3D(5.0, -5.0, 0.0), true, negative));
        out.append("  \"covariance_edges\": [\n");
        for (int e = 0; e < edges.size(); e++) {
            CovarianceEdge edge = edges.get(e);
            CartesianOrbit orbit = new CartesianOrbit(new PVCoordinates(edge.r(), edge.v()), gcrf, date, MU_KM);
            PVCoordinates used = orbit.getPVCoordinates(gcrf);
            if (!sameBits(used.getPosition(), edge.r()) || !sameBits(used.getVelocity(), edge.v())) {
                throw new IllegalStateException(edge.name() + ": orbit state differs from the input");
            }
            RealMatrix input = MatrixUtils.createRealMatrix(edge.input());
            RealMatrix output = edge.toQsw()
                ? new StateCovariance(input, date, gcrf, OrbitType.CARTESIAN, PositionAngleType.MEAN)
                    .changeCovarianceFrame(orbit, LOFType.QSW_INERTIAL).getMatrix()
                : new StateCovariance(input, date, LOFType.QSW_INERTIAL)
                    .changeCovarianceFrame(orbit, gcrf).getMatrix();
            out.append("    {\"name\": ").append(str(edge.name()))
                .append(", \"direction\": ").append(str(edge.toQsw() ? "eci_to_qsw" : "qsw_to_eci"))
                .append(",\n     \"r\": ").append(vec(edge.r())).append(", \"v\": ").append(vec(edge.v()))
                .append(",\n     \"input\": ").append(mat(edge.input()))
                .append(",\n     \"output\": ").append(mat(output.getData()))
                .append("}").append(e + 1 < edges.size() ? ",\n" : "\n");
        }
        out.append("  ]\n");
    }

    private static boolean sameBits(Vector3D a, Vector3D b) {
        return Double.doubleToRawLongBits(a.getX()) == Double.doubleToRawLongBits(b.getX())
            && Double.doubleToRawLongBits(a.getY()) == Double.doubleToRawLongBits(b.getY())
            && Double.doubleToRawLongBits(a.getZ()) == Double.doubleToRawLongBits(b.getZ());
    }

    private static String mat(double[][] m) {
        StringBuilder s = new StringBuilder("[");
        for (int i = 0; i < m.length; i++) {
            s.append(i == 0 ? "[" : ", [");
            for (int j = 0; j < m[i].length; j++) {
                s.append(j == 0 ? "" : ", ").append(num(m[i][j]));
            }
            s.append("]");
        }
        return s.append("]").toString();
    }

    private static String bundleVersion(Class<?> type) throws IOException {
        String path = type.getProtectionDomain().getCodeSource().getLocation().getPath();
        try (JarFile jar = new JarFile(path)) {
            return jar.getManifest().getMainAttributes().getValue("Bundle-Version");
        }
    }

    private static String num(double value) {
        if (!Double.isFinite(value)) {
            throw new IllegalStateException("non-finite value");
        }
        return String.format(Locale.ROOT, "\"%016x\"", Double.doubleToRawLongBits(value));
    }

    private static String nullable(double value) {
        return Double.isNaN(value) ? "null" : num(value);
    }

    private static String vec(Vector3D v) {
        return "[" + num(v.getX()) + ", " + num(v.getY()) + ", " + num(v.getZ()) + "]";
    }

    private static String str(String s) {
        return "\"" + s + "\"";
    }
}
