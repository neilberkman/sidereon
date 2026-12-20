import java.io.File;
import java.util.Locale;
import java.util.TreeMap;

import org.hipparchus.geometry.euclidean.threed.Vector3D;
import org.hipparchus.util.FastMath;
import org.orekit.data.DataContext;
import org.orekit.data.DataSource;
import org.orekit.data.DirectoryCrawler;
import org.orekit.files.rinex.navigation.RinexNavigationParser;
import org.orekit.propagation.SpacecraftState;
import org.orekit.propagation.analytical.gnss.ClockCorrectionsProvider;
import org.orekit.propagation.analytical.gnss.GNSSPropagatorBuilder;
import org.orekit.propagation.analytical.gnss.data.AbstractNavigationMessage;
import org.orekit.utils.AbsolutePVCoordinates;

public final class ModernNavOracle {
    private static void requireJar(Class<?> type, String name) {
        if (!type.getProtectionDomain().getCodeSource().getLocation().getPath().endsWith("/" + name)) {
            throw new IllegalArgumentException("Expected " + name);
        }
    }

    private static void bits(double value) {
        System.out.printf(Locale.ROOT, " %016x", Double.doubleToRawLongBits(value));
    }

    private static void bits(Vector3D value) {
        bits(value.getX());
        bits(value.getY());
        bits(value.getZ());
    }

    private static void emit(String satellite, String token, AbstractNavigationMessage<?> message) {
        var propagator = new GNSSPropagatorBuilder(message).build();
        var clocks = new ClockCorrectionsProvider(message, message.getCycleDuration());
        for (int offset : new int[] {-600, 0, 600}) {
            var date = message.getDate().shiftedBy(offset);
            var pv = propagator.propagateInEcef(date);
            var state = new SpacecraftState(new AbsolutePVCoordinates(propagator.getECEF(), date, pv));
            var clock = clocks.getAdditionalData(state);
            System.out.printf(Locale.ROOT, "%s %s %d", satellite, token, offset);
            bits(pv.getPosition());
            bits(pv.getVelocity());
            bits(clock[0]);
            bits(clock[1]);
            System.out.println();
        }
    }

    public static void main(String[] args) throws Exception {
        requireJar(RinexNavigationParser.class, "orekit-13.1.10.jar");
        requireJar(FastMath.class, "hipparchus-core-4.0.3.jar");
        requireJar(Vector3D.class, "hipparchus-geometry-4.0.3.jar");
        DataContext.getDefault().getDataProvidersManager().addProvider(new DirectoryCrawler(new File(args[0])));
        var bds = new RinexNavigationParser().parse(new DataSource(new File(args[1])));
        var navic = new RinexNavigationParser().parse(new DataSource(new File(args[2])));
        for (var satellite : new TreeMap<>(bds.getBeidouCivilianNavigationMessages()).entrySet()) {
            int index = 1;
            for (var message : satellite.getValue()) {
                emit(satellite.getKey(), "CNV" + index, message);
                index++;
            }
        }
        for (var satellite : new TreeMap<>(navic.getNavICL1NVNavigationMessages()).entrySet()) {
            for (var message : satellite.getValue()) {
                // Table A31 carries IODEC here. L1 toe comes from the calendar clock epoch.
                var gps = DataContext.getDefault().getTimeScales().getGpsEpoch();
                double toc = message.getEpochToc().durationFrom(gps);
                int week = (int) Math.floor(toc / 604800.0);
                double sow = toc - week * 604800.0;
                System.out.printf(Locale.ROOT, "# %s parsed L1NV time %s, Table A31 Toec %s%n",
                                  satellite.getKey(), message.getTime(), sow);
                message.setWeek(week);
                message.setTime(sow);
                emit(satellite.getKey(), "L1NV", message);
            }
        }
    }
}
