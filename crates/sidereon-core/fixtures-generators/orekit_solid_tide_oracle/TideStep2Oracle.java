import java.lang.reflect.Field;
import java.util.Locale;

import org.orekit.data.BodiesElements;
import org.orekit.data.DataContext;
import org.orekit.data.FundamentalNutationArguments;
import org.orekit.time.AbsoluteDate;
import org.orekit.time.TimeScale;
import org.orekit.time.TimeScales;
import org.orekit.time.TimeVectorFunction;
import org.orekit.utils.IERSConventions;

public class TideStep2Oracle {

    private static String bits(double value) {
        return String.format(Locale.ROOT, "\"%016x\"", Double.doubleToRawLongBits(value));
    }

    public static void main(String[] args) throws ReflectiveOperationException {
        TimeScales scales = DataContext.getDefault().getTimeScales();
        TimeScale tai = scales.getTAI();
        TimeScale tt = scales.getTT();
        IERSConventions conventions = IERSConventions.IERS_2010;
        TimeVectorFunction step2 = conventions.getTideFrequencyDependenceFunction(tai, scales);
        if (args.length == 1 && args[0].equals("--constituents")) {
            Field seriesField = step2.getClass().getDeclaredField("kSeries");
            seriesField.setAccessible(true);
            Object series = seriesField.get(step2);
            Field termsField = series.getClass().getDeclaredField("val$joinedTerms");
            termsField.setAccessible(true);
            for (Object term : (Object[]) termsField.get(series)) {
                String[] names = {"cGamma", "cL", "cLPrime", "cF", "cD", "cOmega"};
                int[] multipliers = new int[names.length];
                for (int i = 0; i < names.length; ++i) {
                    try {
                        Field field = term.getClass().getDeclaredField(names[i]);
                        field.setAccessible(true);
                        multipliers[i] = field.getInt(term);
                    } catch (NoSuchFieldException missing) {
                        if (i != 0) {
                            throw missing;
                        }
                    }
                }
                System.out.printf("%d %d %d %d %d %d%n", multipliers[0], multipliers[1],
                    multipliers[2], multipliers[3], multipliers[4], multipliers[5]);
            }
            return;
        }
        if (args.length != 0) {
            throw new IllegalArgumentException("usage: TideStep2Oracle [--constituents]");
        }
        FundamentalNutationArguments arguments = conventions.getNutationArguments(tai, scales);
        AbsoluteDate j2000 = new AbsoluteDate(2000, 1, 1, 12, 0, 0.0, tt);

        StringBuilder out = new StringBuilder();
        int count = 64;
        for (int k = 0; k < count; k++) {
            // Whole days from J2000.0 TT, from 1975 to 2050, and a day fraction
            // of (k * 389) mod 1024 parts in 1024.
            long days = -9131L + Math.round(k * (27394.0 / (count - 1)));
            int parts = (k * 389) % 1024;
            double fraction = parts / 1024.0;
            AbsoluteDate date = j2000.shiftedBy(days * 86400L).shiftedBy(fraction * 86400.0);
            BodiesElements e = arguments.evaluateAll(date);
            double[] d = step2.value(date);
            if (k > 0) {
                out.append(",\n");
            }
            out.append(String.format(Locale.ROOT,
                "    {\"jd_whole\": %s, \"tt_fraction\": %s, \"gamma\": %s, \"l\": %s, \"l_prime\": %s,"
                    + " \"f\": %s, \"d\": %s, \"omega\": %s,"
                    + " \"c20\": %s, \"c21\": %s, \"s21\": %s, \"c22\": %s, \"s22\": %s}",
                bits(2451545.0 + days), bits(fraction),
                bits(e.getGamma()), bits(e.getL()),
                bits(e.getLPrime()), bits(e.getF()),
                bits(e.getD()), bits(e.getOmega()),
                bits(d[0]), bits(d[1]), bits(d[2]),
                bits(d[3]), bits(d[4])));
        }
        System.out.println(out);
    }
}
