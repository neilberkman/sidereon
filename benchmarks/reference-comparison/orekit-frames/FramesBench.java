// GCRF to ITRF (IERS 2010) position and velocity transforms with Orekit.
//
// prepare <orekit-data> <inputs>
//     Writes the daily EOP within five days of MJD 59025 from orekit-data and
//     10,000 GCRF states over that UTC day, all as binary64 bit patterns.
// run <orekit-data> <inputs> raw|factory <epochs per call> <warm-up> <repetitions> <outputs|->
//     raw: the non-interpolating ITRF built from the written EOP, the frame
//     the committed Orekit frame fixtures use (EarthOrientationOracle).
//     factory: FramesFactory.getITRF(IERS_2010, false), Orekit's default
//     ITRF, whose CIRF transform ShiftingTransformProvider interpolates from
//     cached nodes and whose EOP carry cached tidal corrections.
//     One call transforms the next epoch (or all epochs) in order.

package org.orekit.frames;

import java.io.File;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

import bench.Harness;
import org.hipparchus.geometry.euclidean.threed.Vector3D;
import org.orekit.data.DataContext;
import org.orekit.data.DirectoryCrawler;
import org.orekit.time.AbsoluteDate;
import org.orekit.time.TimeScalesFactory;
import org.orekit.time.UTCScale;
import org.orekit.utils.Constants;
import org.orekit.utils.IERSConventions;
import org.orekit.utils.PVCoordinates;

public final class FramesBench {
    private static final IERSConventions IERS = IERSConventions.IERS_2010;
    private static final double ARCSEC = Constants.ARC_SECONDS_TO_RADIANS;
    private static final int DAY = 59025;
    private static final int EPOCHS = 10_000;
    private static final double SPACING_S = 8.64;

    private FramesBench() {}

    /** EOP entries within five days of DAY, with the poles in arcseconds and back. */
    private static List<EOPEntry> entries(StringBuilder lines) {
        List<EOPEntry> entries = new ArrayList<>();
        for (EOPEntry e : FramesFactory.getEOPHistory(IERS, false).getEntries()) {
            if (Math.abs(e.getMjd() - DAY) > 5) {
                continue;
            }
            double xp = e.getX() / ARCSEC;
            double yp = e.getY() / ARCSEC;
            double dx = e.getDx() / ARCSEC;
            double dy = e.getDy() / ARCSEC;
            lines.append("eop ").append(e.getMjd())
                .append(hex(xp, yp, e.getUT1MinusUTC(), e.getLOD(), dx, dy, e.getXRate(), e.getYRate()))
                .append('\n');
            entries.add(new EOPEntry(e.getMjd(), e.getUT1MinusUTC(), e.getLOD(), ARCSEC * xp, ARCSEC * yp,
                e.getXRate(), e.getYRate(), e.getDdPsi(), e.getDdEps(), ARCSEC * dx, ARCSEC * dy,
                e.getITRFType(), e.getDate(), e.getEopDataType()));
        }
        return entries;
    }

    private static Frame rawFrame(List<EOPEntry> entries) {
        EOPHistory history = new EOPHistory(IERS, 3, entries, false, TimeScalesFactory.getTimeScales())
            .getEOPHistoryWithoutCachedTidalCorrection();
        Frame cirf = new Frame(FramesFactory.getGCRF(), new CIRFProvider(history), "CIRF", true);
        Frame tirf = new Frame(cirf, new TIRFProvider(history, TimeScalesFactory.getUT1(history)), "TIRF");
        return new Frame(tirf, new ITRFProvider(history), "ITRF");
    }

    private static String hex(double... values) {
        StringBuilder out = new StringBuilder();
        for (double value : values) {
            out.append(' ').append(Long.toHexString(Double.doubleToRawLongBits(value)));
        }
        return out.toString();
    }

    /** A circular orbit of GPS radius at 55 degrees inclination, in km and km/s. */
    private static String state(double t) {
        double a = 26_560.0;
        double n = StrictMath.sqrt(398_600.4418 / (a * a * a));
        double u = 0.3 + n * t;
        double inclination = StrictMath.toRadians(55.0);
        double node = StrictMath.toRadians(30.0);
        double cu = StrictMath.cos(u);
        double su = StrictMath.sin(u);
        double ci = StrictMath.cos(inclination);
        double si = StrictMath.sin(inclination);
        double co = StrictMath.cos(node);
        double so = StrictMath.sin(node);
        double v = a * n;
        return hex(a * (co * cu - so * ci * su), a * (so * cu + co * ci * su), a * si * su,
            v * (-co * su - so * ci * cu), v * (-so * su + co * ci * cu), v * si * cu);
    }

    public static void main(String[] args) throws Exception {
        DataContext.getDefault().getDataProvidersManager()
            .addProvider(new DirectoryCrawler(new File(args[1])));
        Path inputs = Path.of(args[2]);
        StringBuilder eop = new StringBuilder();
        List<EOPEntry> entries = entries(eop);
        if (args[0].equals("prepare")) {
            StringBuilder out = new StringBuilder(eop);
            for (int k = 0; k < EPOCHS; k++) {
                double seconds = k * SPACING_S;
                out.append("epoch ").append(DAY).append(hex(seconds)).append(state(seconds)).append('\n');
            }
            Files.writeString(inputs, out);
            return;
        }

        UTCScale utc = TimeScalesFactory.getUTC();
        List<String> lines = Files.readAllLines(inputs);
        String written = String.join("\n", lines.stream().filter(l -> l.startsWith("eop ")).toList());
        if (!written.equals(eop.toString().strip())) {
            throw new IllegalStateException("inputs were written from different EOP data");
        }
        List<AbsoluteDate> dates = new ArrayList<>();
        List<PVCoordinates> states = new ArrayList<>();
        for (String line : lines) {
            String[] f = line.split(" ");
            if (!f[0].equals("epoch")) {
                continue;
            }
            double[] v = new double[7];
            for (int i = 0; i < 7; i++) {
                v[i] = Double.longBitsToDouble(Long.parseUnsignedLong(f[i + 2], 16));
            }
            dates.add(AbsoluteDate.createMJDDate(Integer.parseInt(f[1]), v[0], utc));
            states.add(new PVCoordinates(new Vector3D(v[1], v[2], v[3]), new Vector3D(v[4], v[5], v[6])));
        }

        Frame gcrf = FramesFactory.getGCRF();
        Frame itrf = switch (args[3]) {
            case "raw" -> rawFrame(entries);
            case "factory" -> FramesFactory.getITRF(IERS, false);
            default -> throw new IllegalArgumentException(args[3]);
        };
        int perCall = Integer.parseInt(args[4]);
        PVCoordinates[] result = Harness.series(Integer.parseInt(args[5]), Integer.parseInt(args[6]),
            index -> {
                PVCoordinates[] out = new PVCoordinates[perCall];
                for (int k = 0; k < perCall; k++) {
                    int i = (index * perCall + k) % dates.size();
                    out[k] = gcrf.getTransformTo(itrf, dates.get(i)).transformPVCoordinates(states.get(i));
                }
                return out;
            });
        Harness.Lines out = new Harness.Lines(args[7]);
        for (PVCoordinates pv : result) {
            Vector3D p = pv.getPosition();
            Vector3D v = pv.getVelocity();
            out.add("position_km", p.getX(), p.getY(), p.getZ());
            out.add("velocity_km_s", v.getX(), v.getY(), v.getZ());
        }
        out.write(args[7]);
    }
}
