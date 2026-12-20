package bench;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.function.LongSupplier;

/** Timing loop and binary64 output lines shared by the Java harnesses. */
public final class Harness {
    private Harness() {}

    /** One measured call; {@code index} counts calls from zero, warm-up included. */
    public interface Call<T> {
        T run(int index) throws Exception;
    }

    /**
     * Runs {@code warmup} untimed calls, then {@code repetitions} timed calls,
     * and prints one line per timed call: its nanoseconds, then each extra
     * span read after the call. Returns the last result.
     */
    public static <T> T series(int warmup, int repetitions, Call<T> call, LongSupplier... extra)
            throws Exception {
        T result = null;
        for (int i = 0; i < warmup; i++) {
            result = call.run(i);
        }
        long[][] times = new long[repetitions][extra.length + 1];
        for (int r = 0; r < repetitions; r++) {
            long start = System.nanoTime();
            result = call.run(warmup + r);
            times[r][0] = System.nanoTime() - start;
            for (int k = 0; k < extra.length; k++) {
                times[r][k + 1] = extra[k].getAsLong();
            }
        }
        StringBuilder out = new StringBuilder();
        for (long[] row : times) {
            for (int k = 0; k < row.length; k++) {
                out.append(k == 0 ? "" : " ").append(row[k]);
            }
            out.append('\n');
        }
        System.out.print(out);
        return result;
    }

    /** Output lines {@code <field> <hex bits>...}; path "-" keeps only a checksum. */
    public static final class Lines {
        private final StringBuilder out;
        private long checksum;

        public Lines(String path) {
            out = path.equals("-") ? null : new StringBuilder();
        }

        public Lines add(String field, double... values) {
            if (out == null) {
                for (double value : values) {
                    checksum = 31 * checksum + Double.doubleToRawLongBits(value);
                }
                return this;
            }
            out.append(field);
            for (double value : values) {
                out.append(' ').append(Long.toHexString(Double.doubleToRawLongBits(value)));
            }
            out.append('\n');
            return this;
        }

        public void write(String path) throws IOException {
            if (out == null) {
                System.err.println("checksum " + Long.toHexString(checksum));
            } else {
                Files.writeString(Path.of(path), out);
            }
        }
    }
}
