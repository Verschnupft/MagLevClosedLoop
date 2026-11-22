#pragma once

#include <array>
#include <cstddef>

namespace maglevcontrol {

using Vec2 = std::array<double, 2>;
using Vec3 = std::array<double, 3>;
using Mat3 = std::array<Vec3, 3>;
// Per axis in the order x, y, z, roll, pitch, yaw.
using Axes = std::array<double, 6>;
// Global array frame (origin at the lower-left array corner): [x_mm, y_mm, z_mm, roll_deg, pitch_deg, yaw_deg].
using Pose = Axes;
// [Fx_N, Fy_N, Fz_N, Tx_Nm, Ty_Nm, Tz_Nm].
using Wrench = Axes;

inline constexpr std::size_t kSensorsPerTile = 50;
inline constexpr std::size_t kCoilsPerTile = 24;
// Hall data per tile: 50 sensors x [By, Bx, Bz] in counts. Coil data per tile: 24 coils x 3 values.
inline constexpr std::size_t kHallValuesPerTile = kSensorsPerTile * 3;
inline constexpr std::size_t kCoilValuesPerTile = kCoilsPerTile * 3;

}  // namespace maglevcontrol
