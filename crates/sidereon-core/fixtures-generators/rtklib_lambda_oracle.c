#include "rtklib.h"
#include "rtklib_bits.h"

int main(void)
{
    int n, fields;
    while ((fields = scanf("%d", &n)) == 1) {
        if (n <= 0 || n > 64) return 1;
        double a[64], q[64 * 64], fixed[2 * 64], scores[2] = {NAN, NAN};
        for (int i = 0; i < n; ++i)
            if (scanf("%la", &a[i]) != 1) return 1;
        for (int i = 0; i < n * n; ++i)
            if (scanf("%la", &q[i]) != 1) return 1;
        if (lambda(n, 2, a, q, fixed, scores) || !isfinite(scores[0]) || !isfinite(scores[1]))
            return 1;
        printf("{\"lambda_fixed\":[");
        for (int j = 0; j < 2; ++j) {
            if (j) putchar(',');
            putchar('[');
            for (int i = 0; i < n; ++i)
                printf("%s%.0f", i ? "," : "", round(fixed[i + j * n]) + 0.0);
            putchar(']');
        }
        printf("],\"lambda_residual_bits\":");
        print_bits_vector(scores, 2);
        printf(",\"lambda_ratio_bits\":");
        print_bits(scores[1] / scores[0]);
        puts("}");
    }
    return fields == EOF ? 0 : 1;
}
