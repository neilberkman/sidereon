import java.io.BufferedReader;
import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.util.jar.JarFile;

import org.hipparchus.util.FastMath;
import org.orekit.data.DataContext;
import org.orekit.data.DataSource;
import org.orekit.data.DirectoryCrawler;
import org.orekit.models.earth.atmosphere.data.CssiSpaceWeatherData;
import org.orekit.models.earth.atmosphere.data.CssiSpaceWeatherDataLoader;
import org.orekit.time.AbsoluteDate;
import org.orekit.time.TimeScale;
import org.orekit.time.TimeScalesFactory;

public final class SpaceWeatherOracle {
    // Orekit's fixed-width loader requires numeric magnetic indices and a
    // flux qualifier. CSV has no qualifier and PRM leaves Kp and Ap blank.
    private static final class CsvLoader extends CssiSpaceWeatherDataLoader {
        private AbsoluteDate lastObserved;
        private AbsoluteDate lastDaily;

        CsvLoader(TimeScale utc) {
            super(utc);
        }

        private static double field(String text) {
            return text.isEmpty() ? Double.NaN : Double.parseDouble(text);
        }

        @Override
        public void loadData(InputStream stream, String name) throws IOException {
            var reader = new BufferedReader(new InputStreamReader(stream, StandardCharsets.UTF_8));
            reader.readLine();
            for (String line; (line = reader.readLine()) != null; ) {
                String[] c = line.split(",", -1);
                AbsoluteDate date = new AbsoluteDate(c[0], getUTC());
                switch (c[26]) {
                    case "OBS" -> lastObserved = date;
                    case "PRD" -> lastDaily = date;
                    case "PRM" -> { }
                    default -> throw new IOException("Unknown data type " + c[26]);
                }
                double[] kp = new double[8];
                double[] ap = new double[8];
                for (int i = 0; i < 8; i++) {
                    kp[i] = 0.1 * field(c[3 + i]);
                    ap[i] = field(c[12 + i]);
                }
                getDataSet().add(new LineParameters(date, kp, 0.1 * field(c[11]), ap,
                    field(c[20]), field(c[25]), -1, field(c[29]), field(c[30]),
                    field(c[24]), field(c[27]), field(c[28])));
            }
            setMinDate(getDataSet().first().getDate());
            setMaxDate(getDataSet().last().getDate());
        }

        @Override
        public AbsoluteDate getLastObservedDate() {
            return lastObserved;
        }

        @Override
        public AbsoluteDate getLastDailyPredictedDate() {
            return lastDaily;
        }
    }

    private static void checkVersion(Class<?> type, String expected) throws Exception {
        var url = type.getProtectionDomain().getCodeSource().getLocation();
        try (var jar = new JarFile(new File(url.toURI()))) {
            String actual = jar.getManifest().getMainAttributes().getValue("Bundle-Version");
            if (!expected.equals(actual)) {
                throw new IllegalStateException(type.getName() + " version " + actual);
            }
        }
    }

    private static void sample(CssiSpaceWeatherData data, String day, double seconds) {
        AbsoluteDate date = new AbsoluteDate(day, data.getUTC()).shiftedBy(seconds);
        StringBuilder row = new StringBuilder(day.replace('-', ' ')).append(' ').append(seconds);
        row.append(' ').append(data.getDailyFlux(date));
        row.append(' ').append(data.getAverageFlux(date));
        for (double ap : data.getAp(date)) {
            row.append(' ').append(ap);
        }
        System.out.println(row);
    }

    public static void main(String[] args) throws Exception {
        checkVersion(CssiSpaceWeatherData.class, "13.1.10");
        checkVersion(FastMath.class, "4.0.3");
        DataContext.getDefault().getDataProvidersManager()
            .addProvider(new DirectoryCrawler(new File(args[0])));
        TimeScale utc = TimeScalesFactory.getUTC();
        var data = new CssiSpaceWeatherData(new DataSource(new File(args[1])), new CsvLoader(utc), utc);

        System.out.println("# Orekit 13.1.10 / Hipparchus 4.0.3 / " + Runtime.version());
        System.out.println("# SW-All-20260702-trim.csv  UTC year month day seconds  getDailyFlux getAverageFlux getAp[0..6]");
        sample(data, "2003-10-29", 86399.5);
        for (int bin = 0; bin < 8; bin++) {
            sample(data, "2003-10-30", 10800 * bin);
            sample(data, "2003-10-30", 10800 * (bin + 1) - 0.5);
        }
        sample(data, "2003-10-31", 0);
        sample(data, "2003-10-31", 46800);
        sample(data, "2026-06-30", 86399.5);
        for (String day : new String[] {"2026-07-01", "2026-07-02", "2026-07-03", "2026-07-04"}) {
            for (double seconds : new double[] {0, 0.5, 10799.5, 10800, 43200, 43200.5, 86399.5}) {
                sample(data, day, seconds);
            }
        }
        sample(data, "2026-09-01", 0);
        sample(data, "2026-09-15", 43200);
        sample(data, "2026-10-01", 0);
    }
}
