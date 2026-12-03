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
import org.hipparchus.util.FastMath;
import org.orekit.data.DataContext;
import org.orekit.data.DirectoryCrawler;
import org.orekit.orbits.KeplerianOrbit;
import org.orekit.orbits.PositionAngleType;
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
