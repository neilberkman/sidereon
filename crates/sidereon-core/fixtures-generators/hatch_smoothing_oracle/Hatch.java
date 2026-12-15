import java.lang.reflect.Field;
import java.util.List;
import java.util.Scanner;
import org.orekit.estimation.measurements.filtering.SingleFrequencyHatchFilter;
import org.orekit.estimation.measurements.filtering.SingleFrequencySmoother;
import org.orekit.estimation.measurements.filtering.SmoothedObservationDataSet;
import org.orekit.files.rinex.observation.ObservationData;
import org.orekit.files.rinex.observation.ObservationDataSet;
import org.orekit.gnss.MeasurementType;
import org.orekit.gnss.PredefinedObservationType;
import org.orekit.gnss.SatInSystem;
import org.orekit.gnss.SatelliteSystem;
import org.orekit.time.AbsoluteDate;
import org.orekit.utils.Constants;

/**
 * Run Orekit's single-frequency Hatch filter over the series that arcs.py
 * prints and write one record per input row as JSON.
 *
 * Modes:
 *   smoother  Orekit's SingleFrequencySmoother on GPS C1C/L1C data sets,
 *             one data set per call, with Orekit's own counter.
 *   smoother-repeated-first  the same with the first data set given twice.
 *   native    the filter itself with Orekit's own counter, dispatched as the
 *             smoother dispatches it.
 *   aligned   the filter itself with its counter set before each update to
 *             the documented window: 1 at the first sample, after a slip, after
 *             a threshold restart and after an unusable sample, then one more
 *             per update up to the cap. Each update is Orekit's filterData. A
 *             slip is passed as LLI 1; a "threshold" sample is an update with
 *             LLI 0 at which the filter must restart on its threshold test.
 *
 * A record is [sample, counter before the step, counter after it, phase in
 * metres kept for the next step, smoothed code returned, whether the counter
 * was reset, whether the next step will reset], or null for an aligned
 * sample without output.
 */
public class Hatch {
    private static final Field K = field("k");
    private static final Field PHASE = field("previousSmoothingValue");
    private static final Field RESET_NEXT = field("resetNextBoolean");
    private static final SatInSystem SATELLITE = new SatInSystem(SatelliteSystem.GPS, 5);

    private static Field field(String name) {
        try {
            Field f = SingleFrequencyHatchFilter.class.getSuperclass().getDeclaredField(name);
            f.setAccessible(true);
            return f;
        } catch (ReflectiveOperationException e) {
            throw new IllegalStateException(e);
        }
    }

    /** Orekit's filter, noting each call of its counter reset. */
    static final class Recorder extends SingleFrequencyHatchFilter {
        boolean reset;

        Recorder(ObservationData code, ObservationData phase, double wavelength, double threshold, int n) {
            super(code, phase, MeasurementType.CARRIER_PHASE, wavelength, threshold, n, 1.0);
        }

        @Override
        protected void resetK() {
            reset = true;
            super.resetK();
        }
    }

    /** SingleFrequencySmoother whose filters are Recorders. */
    static final class Smoother extends SingleFrequencySmoother {
        private final double threshold;
        private final int n;

        Smoother(double threshold, int n) {
            super(MeasurementType.CARRIER_PHASE, threshold, n, 1.0);
            this.threshold = threshold;
            this.n = n;
        }

        /** As SingleFrequencySmoother.createFilter. */
        @Override
        public SingleFrequencyHatchFilter createFilter(ObservationData code, ObservationData phase,
                                                       SatelliteSystem system) {
            double wavelength = phase.getObservationType().getSignal(system).getWavelength();
            return new Recorder(code, phase, wavelength, threshold, n);
        }
    }

    record Row(int sample, double t, double code, double phase, int lli, String action) {}

    private static double value(String hex) {
        return hex.equals("absent") ? Double.NaN : Double.longBitsToDouble(Long.parseUnsignedLong(hex, 16));
    }

    private static String bits(double v) {
        return String.format("\"%016x\"", Double.doubleToRawLongBits(v));
    }

    private static ObservationData code(double v) {
        return new ObservationData(PredefinedObservationType.C1C, v, 0, 0);
    }

    private static ObservationData phase(double v, int lli) {
        return new ObservationData(PredefinedObservationType.L1C, v, lli, 0);
    }

    private static String record(int sample, Integer before, Recorder filter, Double output)
            throws ReflectiveOperationException {
        return String.format("[%d,%s,%d,%s,%s,%b,%b]",
                             sample, before == null ? "null" : before.toString(), K.getInt(filter),
                             bits(PHASE.getDouble(filter)), output == null ? "null" : bits(output),
                             filter.reset, RESET_NEXT.getBoolean(filter));
    }

    private static void smoother(Row[] rows, double frequency, double threshold, int n, StringBuilder out)
            throws ReflectiveOperationException {
        if (PredefinedObservationType.L1C.getSignal(SatelliteSystem.GPS).getFrequency() != frequency) {
            throw new IllegalStateException("smoother runs use the GPS L1 C/A frequency");
        }
        Smoother smoother = new Smoother(threshold, n);
        for (int i = 0; i < rows.length; ++i) {
            Row row = rows[i];
            Recorder filter = (Recorder) smoother.getMapFilters().get(PredefinedObservationType.C1C);
            Integer before = filter == null ? null : K.getInt(filter);
            if (filter != null) {
                filter.reset = false;
            }
            List<SmoothedObservationDataSet> outputs = smoother.getFilteredDataMap().get(PredefinedObservationType.C1C);
            int count = outputs == null ? 0 : outputs.size();
            ObservationDataSet set = new ObservationDataSet(SATELLITE, AbsoluteDate.J2000_EPOCH.shiftedBy(row.t()),
                                                            0, 0.0, List.of(code(row.code()), phase(row.phase(), row.lli())));
            smoother.filterDataSet(List.of(set), SatelliteSystem.GPS, SATELLITE.getPRN(), PredefinedObservationType.L1C);
            filter = (Recorder) smoother.getMapFilters().get(PredefinedObservationType.C1C);
            outputs = smoother.getFilteredDataMap().get(PredefinedObservationType.C1C);
            Double output = outputs.size() > count ? outputs.get(outputs.size() - 1).getSmoothedData().getValue() : null;
            out.append(i == 0 ? "\n" : ",\n").append(record(row.sample(), before, filter, output));
        }
    }

    private static void filter(Row[] rows, double frequency, double threshold, int n, boolean aligned,
                               StringBuilder out) throws ReflectiveOperationException {
        double wavelength = Constants.SPEED_OF_LIGHT / frequency;
        Recorder filter = null;
        int window = 0;
        for (int i = 0; i < rows.length; ++i) {
            Row row = rows[i];
            String record;
            String action = aligned ? row.action() : filter == null ? "start"
                : Double.isNaN(row.phase()) ? "phase-absent" : "data";
            if (action.equals("absent")) {
                filter = null;
                record = "null";
            } else if (action.equals("start")) {
                filter = new Recorder(code(row.code()), phase(row.phase(), 0), wavelength, threshold, n);
                window = 1;
                record = record(row.sample(), null, filter, filter.getSmoothedCodeHistory().get(0));
            } else if (action.equals("phase-absent")) {
                int before = K.getInt(filter);
                filter.reset = false;
                filter.resetFilterNext(row.code());
                record = record(row.sample(), before, filter, null);
            } else {
                boolean slip = action.equals("slip");
                boolean restart = slip || action.equals("threshold");
                if (action.equals("update") || action.equals("threshold")) {
                    window = Math.min(window + 1, n);
                    K.setInt(filter, window);
                }
                int before = K.getInt(filter);
                filter.reset = false;
                double output = filter.filterData(code(row.code()), phase(row.phase(), slip ? 1 : row.lli())).getValue();
                if (aligned && filter.reset != restart) {
                    throw new IllegalStateException("sample " + row.sample() + ": unexpected reset state");
                }
                if (restart) {
                    window = 1;
                }
                record = record(row.sample(), before, filter, output);
            }
            out.append(i == 0 ? "\n" : ",\n").append(record);
        }
    }

    public static void main(String[] args) throws Exception {
        try (Scanner input = new Scanner(System.in)) {
            if (!input.next().equals("threshold")) {
                throw new IllegalStateException("expected threshold");
            }
            double threshold = value(input.next());
            StringBuilder out = new StringBuilder("{");
            boolean first = true;
            while (input.hasNext()) {
                if (!input.next().equals("series")) {
                    throw new IllegalStateException("expected series");
                }
                String name = input.next(), mode = input.next();
                int n = input.nextInt();
                double frequency = value(input.next());
                Row[] rows = new Row[input.nextInt()];
                for (int i = 0; i < rows.length; ++i) {
                    rows[i] = new Row(input.nextInt(), value(input.next()), value(input.next()),
                                      value(input.next()), input.nextInt(), input.next());
                }
                out.append(first ? "\n" : ",\n").append('"').append(name).append("\":[");
                switch (mode) {
                    case "smoother", "smoother-repeated-first" -> smoother(rows, frequency, threshold, n, out);
                    case "native" -> filter(rows, frequency, threshold, n, false, out);
                    case "aligned" -> filter(rows, frequency, threshold, n, true, out);
                    default -> throw new IllegalStateException("unknown mode " + mode);
                }
                out.append(']');
                first = false;
            }
            System.out.println(out.append("\n}"));
        }
    }
}
