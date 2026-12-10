/* Cycle-time benchmark without hardware: runs mlc_cycle (drives enabled, controller on) and, if the config has a
 * pose network, mlc_network_infer alone, on constant Hall values. The values do not matter for the networks. They are
 * not zero: without any field the estimators see no mover and skip the network. The Gauss-Newton fits (template,
 * gauss_newton) depend on the values: without a real mover they never track and run their start iterations, so
 * their numbers are an upper bound; take theirs from a closed loop (simulation: run.py) or the real system.
 * Usage: bench [-n cycles] <config.ini> ...
 * Prints per config: mean, p99 and max (us), and the cycles over the 250 us budget. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "maglevctl.h"

#define WARMUP 5000          /* rest 500 + settle 4000 cycles, soft start: the controller runs fully after this */
#define HALL_VALUE 200       /* increments, every channel */
#define BUDGET_US 250.0

static double now_us(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e6 + t.tv_nsec * 1e-3;
}

static int by_value(const void* a, const void* b)
{
    const double x = *(const double*)a, y = *(const double*)b;
    return (x > y) - (x < y);
}

/* "mean p99 max" of n times (sorts them); over: count above the budget */
static void stats(double* us, int n, char* text, size_t size, int* over)
{
    double sum = 0.0;
    *over = 0;
    for (int i = 0; i < n; ++i) { sum += us[i]; *over += us[i] > BUDGET_US; }
    qsort(us, n, sizeof *us, by_value);
    snprintf(text, size, "%7.1f %7.1f %8.1f", sum / n, us[(int)(0.99 * (n - 1))], us[n - 1]);
}

static const char* base_name(const char* path)
{
    const char* s = strrchr(path, '/');
    return s ? s + 1 : path;
}

static int bench(const char* config, int cycles)
{
    char err[1024];
    MlcHandle* h = mlc_create(config, err, sizeof err);
    if (!h) { fprintf(stderr, "%s: %s\n", config, err); return 1; }
    const int n = mlc_tiles(h);
    int16_t* hall = malloc(150 * n * sizeof *hall);
    int32_t* temps = malloc(6 * n * sizeof *temps);
    int32_t* status = malloc(n * sizeof *status);
    float* psu = malloc(n * sizeof *psu);
    int16_t* d = calloc(24 * n, sizeof *d);
    int16_t* q = calloc(24 * n, sizeof *q);
    uint16_t* phi = calloc(24 * n, sizeof *phi);
    int32_t* ab = calloc(48 * n, sizeof *ab);
    int32_t* cw = calloc(n, sizeof *cw);
    double* us = malloc(cycles * sizeof *us);
    MlcTcInput in = {hall, temps, status, psu};
    MlcTcOutput out = {d, q, phi, ab, cw};
    MlcTcInfo info;
    for (int i = 0; i < 150 * n; ++i) hall[i] = HALL_VALUE;
    for (int i = 0; i < 6 * n; ++i) temps[i] = 300;
    for (int t = 0; t < n; ++t) { status[t] = 4135; psu[t] = 10000.f; }

    int rc = 0;
    for (int k = 0; k < WARMUP + cycles && rc == 0; ++k) {
        const double start = now_us();
        rc = mlc_cycle(h, &in, &out, &info);
        if (k >= WARMUP) us[k - WARMUP] = now_us() - start;
    }
    if (rc != 0) {
        fprintf(stderr, "%s: mlc_cycle: %s\n", config, mlc_last_error(h));
    } else {
        char cycle[64], net[64] = "      -       -        -";
        int over = 0, net_over = 0;
        stats(us, cycles, cycle, sizeof cycle, &over);
        float x[150], y[8];
        for (int i = 0; i < 150; ++i) x[i] = HALL_VALUE;
        if (mlc_network_infer(h, x, y) == 8) {
            for (int k = 0; k < cycles; ++k) {
                const double start = now_us();
                mlc_network_infer(h, x, y);
                us[k] = now_us() - start;
            }
            stats(us, cycles, net, sizeof net, &net_over);
        }
        printf("%-30s %s %6d   %s\n", base_name(config), cycle, over, net);
    }
    free(hall); free(temps); free(status); free(psu); free(d); free(q); free(phi); free(ab); free(cw); free(us);
    mlc_destroy(h);
    return rc != 0;
}

int main(int argc, char** argv)
{
    int cycles = 10000, first = 1, failed = 0;
    if (argc > 2 && strcmp(argv[1], "-n") == 0) { cycles = atoi(argv[2]); first = 3; }
    if (first >= argc || cycles < 100) {
        fprintf(stderr, "usage: bench [-n cycles >= 100] <config.ini> ...\n");
        return 2;
    }
    printf("%d cycles each after %d warm-up cycles; times in us\n", cycles, WARMUP);
    printf("%-30s %7s %7s %8s %6s   %s\n", "", "cycle", "p99", "max", ">250", "network alone: mean, p99, max");
    for (int i = first; i < argc; ++i) failed |= bench(argv[i], cycles);
    return failed;
}
