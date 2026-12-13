import java.io.PrintWriter;
import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.nio.file.Path;
import java.util.Scanner;
import org.orekit.estimation.measurements.filtering.SingleFrequencyHatchFilter;
import org.orekit.estimation.measurements.gnss.MeasurementCombinationFactory;
import org.orekit.files.rinex.observation.ObservationData;
import org.orekit.gnss.GnssSignal;
import org.orekit.gnss.MeasurementType;
import org.orekit.gnss.PredefinedObservationType;
import org.orekit.gnss.RadioWave;
import org.orekit.gnss.SatelliteSystem;

public class Carrier {
    private static double phase(String code, double cycles, double wavelength) throws Exception {
        var observation = new ObservationData(PredefinedObservationType.valueOf("L" + code), cycles, 0, 0);
        var filter = new SingleFrequencyHatchFilter(observation, observation, MeasurementType.CARRIER_PHASE,
                                                    wavelength, 1000.0, 10, 1.0);
        Field previous = SingleFrequencyHatchFilter.class.getSuperclass().getDeclaredField("previousSmoothingValue");
        previous.setAccessible(true);
        return previous.getDouble(filter);
    }

    private static RadioWave combinedSignal(Object combination, GnssSignal a, GnssSignal b) throws Exception {
        Method f = combination.getClass().getDeclaredMethod("getCombinedFrequency", GnssSignal.class, GnssSignal.class);
        f.setAccessible(true);
        double frequency = (double) f.invoke(combination, a, b);
        return () -> frequency;
    }

    public static void main(String[] args) throws Exception {
        try (var input = new Scanner(System.in);
             var phases = new PrintWriter(Path.of(args[0]).toFile())) {
            System.out.print("[");
            boolean first = true;
            while (input.hasNext()) {
                SatelliteSystem system = SatelliteSystem.parseSatelliteSystem(input.next());
                String code1 = input.next(), code2 = input.next();
                double l1 = Double.parseDouble(input.next()), l2 = Double.parseDouble(input.next());
                GnssSignal a = PredefinedObservationType.valueOf("L" + code1).getSignal(system);
                GnssSignal b = PredefinedObservationType.valueOf("L" + code2).getSignal(system);
                double phase1 = phase(code1, l1, a.getWavelength());
                double phase2 = phase(code2, l2, b.getWavelength());
                phases.println(Double.toHexString(phase1));
                RadioWave wide = combinedSignal(MeasurementCombinationFactory.getWideLaneCombination(system), a, b);
                RadioWave narrow = combinedSignal(MeasurementCombinationFactory.getNarrowLaneCombination(system), a, b);
                System.out.printf("%s%n[\"%016x\",\"%016x\",\"%016x\",\"%016x\",\"%016x\",\"%016x\"]",
                    first ? "" : ",", Double.doubleToRawLongBits(phase1), Double.doubleToRawLongBits(phase2),
                    Double.doubleToRawLongBits(wide.getFrequency()), Double.doubleToRawLongBits(wide.getWavelength()),
                    Double.doubleToRawLongBits(narrow.getFrequency()), Double.doubleToRawLongBits(narrow.getWavelength()));
                first = false;
            }
            System.out.println("]");
        }
    }
}
