/* Test without hardware: mlc_cycle with zero Hall data (no mover), for the tile array of the config. Checks the CoE
 * controlword steps, the start-up, the host reference and the overheat shutdown. Usage: smoke <config.ini> */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "maglevctl.h"

#define CHECK(c, msg) do { if (!(c)) { fprintf(stderr, "FAIL: %s\n", msg); return 1; } } while (0)

int main(int argc, char** argv)
{
    char err[1024];
    MlcHandle* h = mlc_create(argc > 1 ? argv[1] : "../configs/apm4330.ini", err, sizeof err);
    if (!h) { fprintf(stderr, "mlc_create failed: %s\n", err); return 1; }
    const int n = mlc_tiles(h), last = n - 1;

    /* the data areas, sized for n tiles */
    int16_t* hall = calloc(150 * n, sizeof *hall);
    int32_t* temps = calloc(6 * n, sizeof *temps);
    int32_t* status = calloc(n, sizeof *status);
    float* psu = calloc(n, sizeof *psu);
    int16_t* d = calloc(24 * n, sizeof *d);
    int16_t* q = calloc(24 * n, sizeof *q);
    uint16_t* phi = calloc(24 * n, sizeof *phi);
    int32_t* ab = calloc(48 * n, sizeof *ab);
    int32_t* cw = calloc(n, sizeof *cw);
    MlcTcInput in = {hall, temps, status, psu};
    MlcTcOutput out = {d, q, phi, ab, cw};
    MlcTcInfo info;
    for (int i = 0; i < 6 * n; ++i) temps[i] = 300;
    for (int t = 0; t < n; ++t) psu[t] = 10000.f;

    /* CoE: status 40 (fault) -> controlword 131 after 2000 cycles; 35 -> 31; an enabled tile stays at 31 */
    for (int t = 0; t < n; ++t) status[t] = 40;
    for (int k = 0; k < 2001; ++k) mlc_cycle(h, &in, &out, &info);
    CHECK(cw[0] == 131 && cw[last] == 131, "CoE 40 -> 131");
    for (int t = 0; t < n; ++t) status[t] = 4135;
    status[last] = 35;
    for (int k = 0; k < 2001; ++k) mlc_cycle(h, &in, &out, &info);
    CHECK(cw[last] == 31 && cw[0] == 31, "CoE 35 -> 31, 4135 -> 31");
    CHECK(d[0] == 0 && q[0] == 0 && q[24 * n - 1] == 0, "zero current, drives off while not every tile is enabled");

    /* all enabled: rest and settle, then soft start and control (no mover: zero current with q = 1) */
    status[last] = 4135;
    mlc_cycle(h, &in, &out, &info);
    CHECK(mlc_state(h) == MLC_STATE_SETTLING, "start-up: settling");
    for (int k = 0; k < 6000; ++k)
        if (mlc_cycle(h, &in, &out, &info) != 0) { fprintf(stderr, "mlc_cycle: %s\n", mlc_last_error(h)); return 1; }
    CHECK(mlc_state(h) == MLC_STATE_READY && d[0] == 0 && q[0] == 1 && q[24 * n - 1] == 1, "start-up: ready, q = 1");

    /* the host's reference, then landing */
    const float pose[6] = {120.f, 120.f, 4.f, 0.f, 0.f, 0.f};
    mlc_set_reference(h, pose, NULL, NULL);
    mlc_cycle(h, &in, &out, &info);
    CHECK(info.setpos[2] == 4.0f && mlc_state(h) == MLC_STATE_READY, "host reference taken");
    mlc_set_reference(h, NULL, NULL, NULL);
    mlc_cycle(h, &in, &out, &info);
    CHECK(mlc_state(h) == MLC_STATE_LANDED && d[0] == 0 && q[0] == 1, "landed: zero current");

    /* overheat on the last tile: zero current, drives off, until every temperature is below 500 */
    temps[6 * last + 3] = 700;
    mlc_cycle(h, &in, &out, &info);
    CHECK(q[0] == 0 && info.m_counter == 0 && mlc_state(h) == MLC_STATE_OVERHEAT, "overheat shutdown");
    temps[6 * last + 3] = 550;
    mlc_cycle(h, &in, &out, &info);
    CHECK(q[0] == 0, "overheat holds above 500");
    temps[6 * last + 3] = 300;
    mlc_cycle(h, &in, &out, &info);
    CHECK(q[0] == 1 && mlc_state(h) == MLC_STATE_SETTLING, "overheat cleared, start-up begins again");
    mlc_destroy(h);
    printf("ok (%d tile%s)\n", n, n > 1 ? "s" : "");
    return 0;
}
