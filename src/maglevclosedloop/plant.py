"""Nominal plant taken from MagLevSim, as plain arrays for the C++ `PlantModel`.

This is the only module that depends on MagLevSim internals (underscore helpers).
All values use the MagLevSim world frame: metres, origin at the centre of the tile array.
On the hardware, the same quantities come from the hardware data instead.
"""

from dataclasses import dataclass

import numpy as np
from maglevsim.config import SimConfig
from maglevsim.geometry import (
  SENSOR_ELEM_OFFSETS,
  _build_sensor_positions,
  _stator_unit_coords,
  _tile_centers,
  build_nominal_halbach_mover,
)


@dataclass(frozen=True)
class PlantArrays:
  grid_rows: int
  grid_cols: int
  tile_size_m: float
  sensor_positions_m: np.ndarray  # (tile_count * 50, 3), MagLevSim tile order (top-left first, row-major)
  sensor_element_offsets_m: np.ndarray  # (3, 3): row c is the Hall element that measures world component c
  coil_centers_m: np.ndarray  # (tile_count * 24, 2)
  coil_is_x: np.ndarray  # (tile_count * 24,): the coil drives X1/X3
  magnet_offsets_m: np.ndarray  # (magnets, 3), mover frame
  magnet_dimensions_m: np.ndarray
  magnet_polarizations_t: np.ndarray
  counts_per_tesla: float
  coil_limit_incr: float
  mover_mass_kg: float
  inertia_kg_m2: tuple[float, float, float]
  linear_damping_N_s_per_m: tuple[float, float, float]
  angular_damping_N_m_s_per_rad: tuple[float, float, float]
  gravity_m_s2: tuple[float, float, float]
  com_offset_local_m: tuple[float, float, float]  # centre of mass relative to the pose reference point, mover frame
  dt_s: float


def plant_arrays(plant: SimConfig) -> PlantArrays:
  grid = plant.grid
  tile_centers = _tile_centers(grid)[0].astype(np.float64)
  local_sensors = _build_sensor_positions(grid.tile_size_m, plant.sensor_z_m)
  units = _stator_unit_coords()
  local_coils = np.array([(x, y) for x, y, _ in units], dtype=np.float64)
  offsets, dims, pols = build_nominal_halbach_mover(plant.magnet_strength_t, plant.magnet_height_m)
  return PlantArrays(
    grid_rows=grid.rows,
    grid_cols=grid.cols,
    tile_size_m=grid.tile_size_m,
    sensor_positions_m=(tile_centers[:, None, :] + local_sensors[None]).reshape(-1, 3),
    sensor_element_offsets_m=np.asarray(SENSOR_ELEM_OFFSETS, dtype=np.float64),
    coil_centers_m=(tile_centers[:, None, :2] + local_coils[None]).reshape(-1, 2),
    coil_is_x=np.tile(np.array([not vertical for _, _, vertical in units]), grid.tile_count),
    magnet_offsets_m=offsets.astype(np.float64),
    magnet_dimensions_m=dims.astype(np.float64),
    magnet_polarizations_t=pols.astype(np.float64),
    counts_per_tesla=plant.scaling_const,
    coil_limit_incr=plant.coil_limit_incr,
    mover_mass_kg=plant.mover_mass,
    inertia_kg_m2=plant.inertia_diag,
    linear_damping_N_s_per_m=plant.linear_damping,
    angular_damping_N_m_s_per_rad=plant.angular_damping,
    gravity_m_s2=plant.gravity_m_s2,
    com_offset_local_m=plant.com_offset_local_m,
    dt_s=plant.dt,
  )
