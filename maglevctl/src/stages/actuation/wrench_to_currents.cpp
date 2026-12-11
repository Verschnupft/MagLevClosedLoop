// Wrench -> coil currents: transitional port of HalbachDqActuation (MagLevClosedLoop cpp/src/actuation/halbach_dq.cpp,
// from MagLevWhiteBox). Wrench -> eight Halbach array forces (minimum norm) -> d / q / phi per coil -> alpha / beta.
// Array order X1, Y2, X3, Y4; force order Fy1, Fz1, Fx2, Fz2, Fy3, Fz3, Fx4, Fz4. A coil drives an array when its
// centre lies under that array. The mover rotation (yaw) is ignored for coil selection and commutation.
#include "stages/actuation/wrench_to_currents.hpp"

#include <algorithm>
#include <cmath>

namespace mlc {
namespace {

const double PI = 3.14159265358979323846;
const double TILE_M = 0.24;
const double UNIT_INCR = 19000.0;    // increments per unit of uv
const double COIL_LIMIT = 19000.0;   // increments, |(d, q)| per coil

// HalbachActuationConfig defaults of MagLevClosedLoop (values from MagLevWhiteBox)
const double OFFSET_LARGE_MM = 40.0, OFFSET_SMALL_MM = 20.0;
const double HALBACH_DIMS_MM[2] = {40.0, 80.0};   // width, length
const double COIL_DIMS_MM[2] = {40.0, 120.0};     // width, length
const double POLE_PAIR_MM = 40.0;
const double COIL_REF_OFFSET_MM = 20.0;
const double PHI_OFFSET_RAD[2] = {-2.0 / 3.0 * PI, -5.0 / 3.0 * PI};   // x coils, y coils
const double K_XY = -0.001;                                            // N per q increment
const double K_Z_POLY[3] = {37.0470 / 4, -0.8496 / 4, 0.0067 / 4};     // k_z(z_m) = p0 z^2 + p1 z + p2, N per d increment

// Coil unit centres of one tile (m, tile centre = 0) in command order, and whether the unit drives X1 / X3
// (MagLevSim geometry `_stator_unit_coords`).
struct Unit { double x, y; bool is_x; };
const double S[6] = {-0.10, -0.06, -0.02, 0.02, 0.06, 0.10};
const Unit UNITS[COILS_PER_TILE] = {
    {-0.06, S[0], true}, {-0.06, S[1], true}, {-0.06, S[2], true},
    {S[0], -0.06, false}, {S[1], -0.06, false}, {S[2], -0.06, false},
    {0.06, S[0], true}, {0.06, S[1], true}, {0.06, S[2], true},
    {S[3], -0.06, false}, {S[4], -0.06, false}, {S[5], -0.06, false},
    {-0.06, S[3], true}, {-0.06, S[4], true}, {-0.06, S[5], true},
    {S[0], 0.06, false}, {S[1], 0.06, false}, {S[2], 0.06, false},
    {0.06, S[3], true}, {0.06, S[4], true}, {0.06, S[5], true},
    {S[3], 0.06, false}, {S[4], 0.06, false}, {S[5], 0.06, false},
};

const double ARRAY_OFFSET_MM[4][2] = {
    {-OFFSET_SMALL_MM, OFFSET_LARGE_MM}, {-OFFSET_LARGE_MM, -OFFSET_SMALL_MM},
    {OFFSET_SMALL_MM, -OFFSET_LARGE_MM}, {OFFSET_LARGE_MM, OFFSET_SMALL_MM}};
const bool ARRAY_IS_X[4] = {true, false, true, false};

// 6 x 6 inverse by Gauss-Jordan with partial pivoting; false when singular.
bool invert6(double a[6][6], double inv[6][6])
{
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 6; ++j) inv[i][j] = i == j ? 1.0 : 0.0;
    for (int col = 0; col < 6; ++col) {
        int pivot = col;
        for (int row = col + 1; row < 6; ++row)
            if (std::fabs(a[row][col]) > std::fabs(a[pivot][col])) pivot = row;
        if (a[pivot][col] == 0.0) return false;
        for (int j = 0; j < 6; ++j) { std::swap(a[col][j], a[pivot][j]); std::swap(inv[col][j], inv[pivot][j]); }
        const double scale = 1.0 / a[col][col];
        for (int j = 0; j < 6; ++j) { a[col][j] *= scale; inv[col][j] *= scale; }
        for (int row = 0; row < 6; ++row) {
            if (row == col) continue;
            const double f = a[row][col];
            for (int j = 0; j < 6; ++j) { a[row][j] -= f * a[col][j]; inv[row][j] -= f * inv[col][j]; }
        }
    }
    return true;
}

}  // namespace

bool wrench_to_currents(const WtcInput& in, float* uv)
{
    const int n_tiles = in.rows * in.cols;
    for (int i = 0; i < 2 * COILS_PER_TILE * n_tiles; ++i) uv[i] = 0.0f;

    // array forces -> wrench
    const double h = in.p[2], a = OFFSET_LARGE_MM / 1000.0, b = OFFSET_SMALL_MM / 1000.0;
    const double map[6][8] = {
        {0, 0, 1, 0, 0, 0, 1, 0},
        {1, 0, 0, 0, 1, 0, 0, 0},
        {0, 1, 0, 1, 0, 1, 0, 1},
        {h, a, 0, -b, h, -a, 0, b},
        {0, b, -h, a, 0, -b, -h, -a},
        {-b, 0, b, 0, b, 0, -b, 0}};

    // minimum-norm array forces: A^T (A A^T)^-1 w
    double gram[6][6] = {}, gram_inv[6][6];
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 6; ++j)
            for (int k = 0; k < 8; ++k) gram[i][j] += map[i][k] * map[j][k];
    if (!invert6(gram, gram_inv)) return false;
    double dual[6] = {}, forces[8] = {};
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 6; ++j) dual[i] += gram_inv[i][j] * in.wrench[j];
    for (int k = 0; k < 8; ++k)
        for (int i = 0; i < 6; ++i) forces[k] += map[i][k] * dual[i];

    // all coils under one array carry the same d and q: coil limit per array, lift (d) first
    const double k_z = K_Z_POLY[0] * h * h + K_Z_POLY[1] * h + K_Z_POLY[2];
    if (k_z == 0.0) return false;
    double d_array[4], q_array[4];
    for (int k = 0; k < 4; ++k) {
        d_array[k] = std::min(std::max(forces[2 * k + 1] / k_z, -COIL_LIMIT), COIL_LIMIT);
        const double q_room = std::sqrt(std::max(COIL_LIMIT * COIL_LIMIT - d_array[k] * d_array[k], 0.0));
        q_array[k] = std::max(std::min(forces[2 * k] / K_XY, q_room), -q_room);
    }

    const double along = (COIL_DIMS_MM[1] + HALBACH_DIMS_MM[1]) / 2.0 - 0.01;   // 0.01 mm tolerance
    const double across = (COIL_DIMS_MM[0] + HALBACH_DIMS_MM[0]) / 2.0 - 0.01;
    const double px = in.p[0] * 1000.0, py = in.p[1] * 1000.0;   // mm, array centre = 0
    for (int t = 0; t < n_tiles; ++t) {
        const double cx = ((t % in.cols) + 0.5 - 0.5 * in.cols) * TILE_M, cy = (0.5 * in.rows - (t / in.cols) - 0.5) * TILE_M;
        for (int i = 0; i < COILS_PER_TILE; ++i) {
            const Unit& u = UNITS[i];
            const double ux = (cx + u.x) * 1000.0, uy = (cy + u.y) * 1000.0;
            double d = 0.0, q = 0.0, phi = 0.0;
            for (int k = 0; k < 4; ++k) {
                const double dx = px + ARRAY_OFFSET_MM[k][0] - ux, dy = py + ARRAY_OFFSET_MM[k][1] - uy;
                const double tx = ARRAY_IS_X[k] ? along : across, ty = ARRAY_IS_X[k] ? across : along;
                if (!(std::fabs(dx) < tx && std::fabs(dy) < ty && u.is_x == ARRAY_IS_X[k])) continue;
                d += d_array[k];
                q += q_array[k];
                const double commutation_mm = ARRAY_IS_X[k] ? dy : dx;   // X arrays commutate along y, Y arrays along x
                phi += 2.0 * PI / POLE_PAIR_MM * (commutation_mm - COIL_REF_OFFSET_MM) + PHI_OFFSET_RAD[ARRAY_IS_X[k] ? 0 : 1];
            }
            // (d, q, phi) -> alpha / beta: alpha = d cos - q sin, beta = d sin + q cos
            const double c = std::cos(phi), s = std::sin(phi);
            uv[2 * COILS_PER_TILE * t + i] = (float)((d * c - q * s) / UNIT_INCR);
            uv[2 * COILS_PER_TILE * t + COILS_PER_TILE + i] = (float)((d * s + q * c) / UNIT_INCR);
        }
    }
    return true;
}

}  // namespace mlc
