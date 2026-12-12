import java.io.File;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.TreeMap;

import org.hipparchus.geometry.euclidean.threed.Vector3D;
import org.hipparchus.util.FastMath;
import org.orekit.data.DataContext;
import org.orekit.data.DataSource;
import org.orekit.data.DirectoryCrawler;
import org.orekit.files.rinex.navigation.RinexNavigation;
import org.orekit.files.rinex.navigation.RinexNavigationParser;
import org.orekit.propagation.SpacecraftState;
import org.orekit.propagation.analytical.gnss.ClockCorrectionsProvider;
import org.orekit.propagation.analytical.gnss.GNSSPropagator;
import org.orekit.propagation.analytical.gnss.GNSSPropagatorBuilder;
import org.orekit.propagation.analytical.gnss.data.CivilianNavigationMessage;
import org.orekit.time.AbsoluteDate;
import org.orekit.utils.AbsolutePVCoordinates;
import org.orekit.utils.PVCoordinates;

public final class CnavOracle {
    private record Sample(String variant, double offset, double af2) {
    }

    private static String bits(double value) {
        if (!Double.isFinite(value)) {
            throw new IllegalArgumentException("non-finite reference value " + value);
        }
        return String.format(Locale.ROOT, "\"0x%016x\"", Double.doubleToRawLongBits(value));
    }

    private static String bits(Vector3D value) {
        return "[" + bits(value.getX()) + ", " + bits(value.getY()) + ", " + bits(value.getZ()) + "]";
    }

    private static void requireJar(Class<?> type, String jar) {
        String source = type.getProtectionDomain().getCodeSource().getLocation().getPath();
        if (!source.endsWith("/" + jar)) {
            throw new IllegalArgumentException(type.getName() + " requires " + jar);
        }
    }

    public static void main(String[] args) throws Exception {
        requireJar(RinexNavigationParser.class, "orekit-13.1.10.jar");
        requireJar(FastMath.class, "hipparchus-core-4.0.3.jar");
        requireJar(Vector3D.class, "hipparchus-geometry-4.0.3.jar");
        var context = DataContext.getDefault();
        context.getDataProvidersManager().addProvider(new DirectoryCrawler(new File(args[1])));
        RinexNavigation navigation = new RinexNavigationParser().parse(new DataSource(new File(args[0])));
        Map<String, List<? extends CivilianNavigationMessage<?>>> messages = new TreeMap<>();
        messages.putAll(navigation.getGPSCivilianNavigationMessages());
        messages.putAll(navigation.getQZSSCivilianNavigationMessages());
        AbsoluteDate gpsEpoch = context.getTimeScales().getGpsEpoch();
        boolean first = true;
        for (var satellite : messages.entrySet()) {
            for (CivilianNavigationMessage<?> message : satellite.getValue()) {
                double top = message.getTime();
                int weekOp = message.getWeek();
                AbsoluteDate toe = message.getEpochToc();
                int week = (int) Math.floor(toe.durationFrom(gpsEpoch) / 604800);
                double sow = toe.durationFrom(gpsEpoch.shiftedBy(week * 604800.0));
                // RINEX 4.02 tables A10/A11 and A20/A21 give Toe = Toc. The third and final orbit
                // lines give Top and WNop, which Orekit 13.1.10 assigns to the orbit epoch.
                message.setWeek(week);
                message.setTime(sow);
                GNSSPropagator propagator = new GNSSPropagatorBuilder(message).build();
                List<Sample> samples = new ArrayList<>();
                for (int offset : new int[] {0, -2700, 2700, -5400, 5400}) {
                    samples.add(new Sample("broadcast", offset, message.getAf2()));
                }
                if (satellite.getKey().equals("G01")) {
                    // One CNAV af2 step distinguishes the two polynomial orders at this epoch.
                    samples.add(new Sample("nonzero_af2", -2700.125, 0x1.0p-60));
                }
                for (Sample sample : samples) {
                    message.setAf2(sample.af2());
                    ClockCorrectionsProvider clocks = new ClockCorrectionsProvider(message, message.getCycleDuration());
                    AbsoluteDate date = toe.shiftedBy(sample.offset());
                    PVCoordinates pv = propagator.propagateInEcef(date);
                    SpacecraftState state = new SpacecraftState(new AbsolutePVCoordinates(propagator.getECEF(), date, pv));
                    double[] clock = clocks.getAdditionalData(state);
                    double groupDelay = clock[2] - message.getIscL1CA();
                    if (!first) {
                        System.out.println(",");
                    }
                    first = false;
                    System.out.printf(Locale.ROOT,
                            "    {\"satellite\": \"%s\", \"message\": \"%s\", \"variant\": \"%s\", " +
                            "\"toe_week\": %d, \"toe_sow\": %s, \"top_week\": %d, \"top_sow\": %s, " +
                            "\"offset_s\": %s, \"af2\": %s,%n" +
                            "     \"position_m\": %s, \"velocity_m_s\": %s,%n" +
                            "     \"clock_poly_s\": %s, \"clock_rel_s\": %s, \"group_delay_s\": %s, " +
                            "\"clock_s\": %s, \"l1ca_clock_s\": %s}",
                            satellite.getKey(), message.isCnv2() ? "CNV2" : "CNAV", sample.variant(), week,
                            bits(sow), weekOp, bits(top), sample.offset(), bits(message.getAf2()), bits(pv.getPosition()),
                            bits(pv.getVelocity()), bits(clock[0]), bits(clock[1]), bits(groupDelay),
                            bits(clock[0] + clock[1]), bits(clock[0] + clock[1] - groupDelay));
                }
            }
        }
        System.out.println();
    }
}
