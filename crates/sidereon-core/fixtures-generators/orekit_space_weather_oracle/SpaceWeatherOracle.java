import java.io.BufferedReader;
import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.StringReader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.function.UnaryOperator;
import java.util.jar.JarFile;

import org.hipparchus.util.FastMath;
import org.orekit.data.DataContext;
import org.orekit.data.DataSource;
import org.orekit.data.DirectoryCrawler;
import org.orekit.models.earth.atmosphere.data.CssiSpaceWeatherData;
import org.orekit.models.earth.atmosphere.data.CssiSpaceWeatherDataLoader;
import org.orekit.time.AbsoluteDate;
import org.orekit.time.DateComponents;
import org.orekit.time.DateTimeComponents;
import org.orekit.time.TimeComponents;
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
        // UTC clock readings differ from elapsed seconds during the pre-1972 drift.
        var date = new AbsoluteDate(DateComponents.parseDate(day), new TimeComponents(seconds), data.getUTC());
        sample(data, day.replace('-', ' ') + " " + seconds, date);
    }

    private static void sampleEpoch(CssiSpaceWeatherData data, double epoch) {
        // A binary64 offset from noon can resolve more than seconds of day.
        var noon = new DateTimeComponents(2000, 1, 1, 12, 0, 0.0);
        var label = new DateTimeComponents(noon, epoch);
        sample(data, "J2000 " + epoch, new AbsoluteDate(label, data.getUTC()));
    }

    private static void sample(CssiSpaceWeatherData data, String label, AbsoluteDate date) {
        StringBuilder row = new StringBuilder(label);
        row.append(' ').append(data.getDailyFlux(date));
        row.append(' ').append(data.getAverageFlux(date));
        for (double ap : data.getAp(date)) {
            row.append(' ').append(ap);
        }
        System.out.println(row);
    }

    // Keep the measurements and predictions from CSV lines 9..17.
    // The dates identify the input to each block.
    private static CssiSpaceWeatherData redated(String file, TimeScale utc, String... dates)
            throws IOException {
        return redated(file, utc, UnaryOperator.identity(), dates);
    }

    private static CssiSpaceWeatherData redated(String file, TimeScale utc,
            UnaryOperator<String> fields, String... dates) throws IOException {
        var lines = Files.readAllLines(Path.of(file));
        var csv = new StringBuilder(lines.get(0)).append('\n');
        for (int i = 0; i < dates.length; ++i) {
            String line = lines.get(8 + i);
            csv.append(dates[i]).append(fields.apply(line.substring(line.indexOf(',')))).append('\n');
        }
        System.out.println("# dates " + String.join(" ", dates));
        var source = new DataSource("redated.csv", () -> new StringReader(csv.toString()));
        return new CssiSpaceWeatherData(source, new CsvLoader(utc), utc);
    }

    // CSV lines 14..16 with identical maximum centered flux endpoints.
    private static void maximumFlux(String file, TimeScale utc) throws IOException {
        var lines = Files.readAllLines(Path.of(file));
        var csv = new StringBuilder(lines.get(0)).append('\n');
        String[] dates = {"1999-12-31", "2000-01-01", "2000-02-01"};
        for (int i = 0; i < dates.length; ++i) {
            String[] fields = lines.get(13 + i).split(",", -1);
            fields[0] = dates[i];
            if (i > 0) {
                fields[27] = Double.toString(Double.MAX_VALUE);
            }
            csv.append(String.join(",", fields)).append('\n');
        }
        var source = new DataSource("maximum.csv", () -> new StringReader(csv.toString()));
        var data = new CssiSpaceWeatherData(source, new CsvLoader(utc), utc);
        var noon = new AbsoluteDate("2000-01-01T12:00:00", utc);
        System.out.println("# Maximum centered flux endpoints  UTC J2000 seconds  getAverageFlux");
        for (double epoch : new double[] {-43199.2, -43199.3}) {
            System.out.println("# MAX " + epoch + " " + data.getAverageFlux(noon.shiftedBy(epoch)));
        }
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

        // The inserted second is just beyond the last 86400 s of observations.
        var boundary = redated(args[1], utc, "2016-12-28", "2016-12-29", "2016-12-30",
            "2016-12-31", "2017-01-01", "2017-01-02", "2017-01-03", "2017-02-01", "2017-03-01");
        for (String day : new String[] {"2017-01-01", "2017-01-02"}) {
            for (double seconds : new double[] {0, 10798.5, 10799, 10799.5, 10800, 86399.5}) {
                sample(boundary, day, seconds);
            }
        }

        // With observations on both sides, the inserted second uses the eighth bin.
        var observed = redated(args[1], utc, "2016-12-29", "2016-12-30", "2016-12-31",
            "2017-01-01", "2017-01-02", "2017-01-03", "2017-01-04", "2017-02-01", "2017-03-01");
        sample(observed, "2017-01-01", 10799.5);

        var flux = redated(args[1], utc, "2016-12-25", "2016-12-26", "2016-12-27",
            "2016-12-28", "2016-12-29", "2016-12-30", "2016-12-31", "2017-01-01", "2017-02-01");
        for (double seconds : new double[] {0.5, 43200, 86399.5}) {
            sample(flux, "2016-12-31", seconds);
        }

        var shortened = redated(args[1], utc, "1968-01-25", "1968-01-26", "1968-01-27",
            "1968-01-28", "1968-01-29", "1968-01-30", "1968-01-31", "1968-02-01", "1968-03-01");
        sample(shortened, "1968-01-31", 19200); // 05:20 UTC
        sample(shortened, "1968-01-31", 86399.875);

        System.out.println("# J2000 denotes civil UTC seconds since 2000-01-01 12:00:00");
        var drifting = redated(args[1], utc, "1968-06-28", "1968-06-29", "1968-06-30",
            "1968-07-01", "1968-07-02", "1968-07-03", "1968-07-04", "1968-08-01", "1968-09-01");
        sampleEpoch(drifting, -994118400.000648);
        sampleEpoch(drifting, Math.nextUp(-994118400.000648));
        sample(drifting, "1968-07-01", 86399.998046875);

        var nearNoon = redated(args[1], utc, "1999-12-29", "1999-12-30", "1999-12-31",
            "2000-01-01", "2000-01-02", "2000-01-03", "2000-01-04", "2000-02-01", "2000-03-01");
        sampleEpoch(nearNoon, Math.nextDown(10800.0));
        sampleEpoch(nearNoon, Math.nextDown(Math.nextDown(Math.nextDown(10800.0))));

        // AP1 differs from daily Ap on the first predicted day.
        UnaryOperator<String> swapAp = row -> row.replace(
            ",103,5,3,3,3,5,2,12,12,5,", ",103,3,5,3,3,5,2,12,12,5,");
        var february = redated(args[1], utc, swapAp, "1968-01-28", "1968-01-29", "1968-01-30",
            "1968-01-31", "1968-02-01", "1968-02-02", "1968-02-03", "1968-03-01", "1968-04-01");
        for (double seconds : new double[] {0, 0.0625, 0.125, 43200}) {
            sample(february, "1968-02-01", seconds);
        }
        var august = redated(args[1], utc, swapAp, "1961-07-28", "1961-07-29", "1961-07-30",
            "1961-07-31", "1961-08-01", "1961-08-02", "1961-08-03", "1961-09-01", "1961-10-01");
        for (double seconds : new double[] {0, 0.03125, 0.0625, 43200}) {
            sample(august, "1961-08-01", seconds);
        }

        maximumFlux(args[1], utc);
    }
}
