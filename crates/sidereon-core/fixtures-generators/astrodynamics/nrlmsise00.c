#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>
#include "nrlmsise-00.h"

static void bits(double value) {
    uint64_t word;
    memcpy(&word, &value, sizeof word);
    printf("%016" PRIx64, word);
}

static struct nrlmsise_output evaluate(struct nrlmsise_input input, int ap_switch,
                                      int metric, int drag, int turbopause) {
    struct nrlmsise_flags flags = {0};
    struct nrlmsise_output output;
    for (int i = 0; i < 24; ++i) flags.switches[i] = 1;
    flags.switches[0] = metric;
    flags.switches[9] = ap_switch;
    flags.switches[15] = turbopause;
    if (drag) {
        gtd7d(&input, &flags, &output);
    } else {
        gtd7(&input, &flags, &output);
    }
    return output;
}

static void emit(struct nrlmsise_input input, int ap_switch, int metric, int drag,
                 struct nrlmsise_output output) {
    printf("%d %d %d %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g",
           metric, drag, input.doy, input.sec, input.alt, input.g_lat, input.g_long,
           input.lst, input.f107A, input.f107, input.ap);
    if (ap_switch == -1) {
        for (int i = 0; i < 7; ++i) printf(" %.17g", input.ap_a->a[i]);
    } else {
        for (int i = 0; i < 7; ++i) printf(" -");
    }
    for (int i = 0; i < 9; ++i) { putchar(' '); bits(output.d[i]); }
    for (int i = 0; i < 2; ++i) { putchar(' '); bits(output.t[i]); }
    putchar('\n');
}

static void emit_without_turbopause(struct nrlmsise_input input, int metric, int drag) {
    fflush(stdout);
    pid_t pid = fork();
    if (pid < 0) exit(EXIT_FAILURE);
    if (pid == 0) {
        struct nrlmsise_output fresh = evaluate(input, 1, metric, drag, 0);
        struct nrlmsise_input other = input;
        other.f107A = 80;
        other.g_lat = -20;
        evaluate(other, 1, metric, drag, 1);
        struct nrlmsise_output stale = evaluate(input, 1, metric, drag, 0);
        evaluate(input, 1, metric, drag, 1);
        struct nrlmsise_output same = evaluate(input, 1, metric, drag, 0);
        if (isfinite(fresh.d[2]) || !isfinite(stale.d[2]) || !isfinite(same.d[2])
            || stale.d[2] == same.d[2]) {
            _exit(EXIT_FAILURE);
        }
        printf("15-off nonfinite ");
        bits(stale.d[2]);
        putchar(' ');
        emit(input, 1, metric, drag, same);
        fflush(stdout);
        _exit(EXIT_SUCCESS);
    }
    int status;
    if (waitpid(pid, &status, 0) != pid || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        exit(EXIT_FAILURE);
    }
}

static int outputs_equal(struct nrlmsise_output a, struct nrlmsise_output b) {
    return memcmp(a.d, b.d, sizeof a.d) == 0 && memcmp(a.t, b.t, sizeof a.t) == 0;
}

static void emit_at_stratosphere_boundary(struct nrlmsise_input input, int metric, int drag) {
    fflush(stdout);
    pid_t pid = fork();
    if (pid < 0) exit(EXIT_FAILURE);
    if (pid == 0) {
        struct nrlmsise_output fresh = evaluate(input, 1, metric, drag, 1);
        struct nrlmsise_input below = input;
        below.alt = 30;
        evaluate(below, 1, metric, drag, 1);
        struct nrlmsise_output primed_a = evaluate(input, 1, metric, drag, 1);
        struct nrlmsise_input other = input;
        other.alt = 10;
        other.f107A = 80;
        other.g_lat = -45;
        evaluate(other, 1, metric, drag, 1);
        struct nrlmsise_output primed_b = evaluate(input, 1, metric, drag, 1);
        if (isfinite(fresh.d[2]) || isfinite(fresh.t[1]) || !isfinite(primed_a.d[2])
            || !isfinite(primed_a.t[1]) || !outputs_equal(primed_a, primed_b)) {
            _exit(EXIT_FAILURE);
        }
        printf("32.5-join nonfinite ");
        emit(input, 1, metric, drag, primed_a);
        fflush(stdout);
        _exit(EXIT_SUCCESS);
    }
    int status;
    if (waitpid(pid, &status, 0) != pid || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        exit(EXIT_FAILURE);
    }
}

void emit_coefficients(void);

int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1], "coefficients") == 0) {
        emit_coefficients();
        return fflush(stdout) == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    if (argc != 1) return EXIT_FAILURE;
    struct ap_array history = {{100, 100, 100, 100, 100, 100, 100}};
    struct ap_array variable_history = {{0, 4, 9, 18, 32, 80, 210}};
    const struct nrlmsise_input base = {
        .doy = 172, .sec = 29000, .alt = 400, .g_lat = 60, .g_long = -70,
        .lst = 16, .f107A = 150, .f107 = 150, .ap = 4
    };
    struct nrlmsise_input cases[24];
    for (int i = 0; i < 24; ++i) cases[i] = base;
    cases[1].doy = 81;
    cases[2].sec = 75000;
    cases[2].alt = 1000;
    cases[3].alt = 100;
    cases[4].g_lat = 0;
    cases[5].g_long = 0;
    cases[6].lst = 4;
    cases[7].f107A = 70;
    cases[8].f107 = 180;
    cases[9].ap = 40;
    cases[10].alt = 0;
    cases[11].alt = 10;
    cases[12].alt = 30;
    cases[13].alt = 50;
    cases[14].alt = 70;
    cases[15].ap_a = &history;
    cases[16].ap_a = &history;
    cases[16].alt = 100;
    cases[17].alt = 62.5;
    cases[18].alt = 72.5;
    cases[19].alt = nextafter(72.5, 0);
    cases[20].alt = 120;
    cases[21].g_long = -1000;
    cases[22].g_lat = -90;
    cases[22].ap = 0;
    cases[23].g_lat = 90;
    cases[23].ap_a = &variable_history;

    puts("# NRLMSISE-00 release 20041227, a5f81be6c8802e9014f94457b41d3484673e0bfb");
    puts("# 15-off: fresh N2, N2 after unrelated priming, case after same-input priming");
    puts("# 32.5-join: fresh call non-finite, history-independent primed boundary");
    for (int i = 0; i < 4; ++i) {
        struct nrlmsise_input input = base;
        const double altitudes[] = {0, 62.5, 70, nextafter(72.5, 0)};
        input.alt = altitudes[i];
        emit_without_turbopause(input, 0, 0);
        emit_without_turbopause(input, 1, 1);
    }
    {
        struct nrlmsise_input input = base;
        input.alt = 32.5;
        emit_at_stratosphere_boundary(input, 0, 0);
        emit_at_stratosphere_boundary(input, 1, 1);
    }
    for (int i = 0; i < 24; ++i) {
        int ap_switch = cases[i].ap_a ? -1 : 1;
        emit(cases[i], ap_switch, 0, 0, evaluate(cases[i], ap_switch, 0, 0, 1));
        emit(cases[i], ap_switch, 0, 1, evaluate(cases[i], ap_switch, 0, 1, 1));
        emit(cases[i], 1, 1, 1, evaluate(cases[i], 1, 1, 1, 1));
    }
}
