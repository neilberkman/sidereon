import java.io.*;
import org.hipparchus.util.FastMath;
import org.hipparchus.special.Gamma;

/** Hipparchus 4.0.3 split significands for the Gaussian exponential and logarithm. */
class FastMathTables {
    static Object table(String group, String name) throws Exception {
        var field = Class.forName(FastMath.class.getName() + "$" + group).getDeclaredField(name);
        field.setAccessible(true);
        return field.get(null);
    }

    public static void main(String[] args) throws Exception {
        try (var out = new DataOutputStream(new BufferedOutputStream(System.out))) {
            // Gaussian exponents are nonpositive, including the gamma prefactor at a = 1/2.
            for (String group : new String[]{"ExpIntTable", "ExpFracTable"}) {
                boolean integer = group.equals("ExpIntTable");
                String prefix = integer ? "EXP_INT_TABLE_" : "EXP_FRAC_TABLE_";
                var high = (double[])table(group, prefix + "A");
                var low = (double[])table(group, prefix + "B");
                for (int i = integer ? 750 - 709 : 0; i <= (integer ? 750 : 1024); i++) {
                    out.writeDouble(high[i]);
                    out.writeDouble(low[i]);
                }
            }
            for (double[] pair : (double[][])table("lnMant", "LN_MANT"))
                for (double x : pair) out.writeDouble(x);
            out.writeDouble(Gamma.logGamma(.5));
        }
    }
}
