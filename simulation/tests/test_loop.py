import re

import numpy as np
import pytest
from maglevsim import MagLevSim, ZeroController
from maglevsim.config import SimConfig
from maglevsim.geometry import SENSOR_ELEM_OFFSETS, _build_sensor_positions, build_nominal_halbach_mover

from maglevctlsim.loop import REPOSITORY_ROOT, maglevctl, maglevtraj, pose_error, run

NC = REPOSITORY_ROOT / "maglevctl" / "third_party" / "nc"
CONFIG = REPOSITORY_ROOT / "maglevctl" / "configs" / "apm4330.ini"


def header_array(file: str, name: str) -> np.ndarray:
  text = (NC / file).read_text()
  body = re.search(rf"{name}\[\d*\]\s*=\s*\{{(.*?)\}};", text, re.DOTALL).group(1)
  return np.array([float(v.rstrip("f")) for v in re.findall(r"[-+0-9.e]+f?", body)])


def header_value(file: str, name: str) -> float:
  return float(re.search(rf"{name}\s*=\s*([-+0-9.e]+)f?;", (NC / file).read_text()).group(1))


def test_maglevctl_sensor_geometry_matches_the_simulator():
  plant = SimConfig()
  sensors = _build_sensor_positions(plant.grid.tile_size_m, plant.sensor_z_m)
  np.testing.assert_allclose(header_array("single_tile_sensors.h", "GK_SENSOR_XY").reshape(-1, 2), sensors[:, :2],
                             atol=1e-7)
  assert header_value("mover_field_apm4330.h", "MOVER_SENSOR_Z_M") == plant.sensor_z_m
  assert header_value("mover_field_apm4330.h", "MOVER_FIELD_SCALE") == plant.scaling_const
  np.testing.assert_allclose(header_array("mover_field_apm4330.h", "MOVER_ELEM_OFFSET").reshape(3, 3),
                             SENSOR_ELEM_OFFSETS, atol=1e-9)


def test_maglevctl_magnet_model_matches_the_simulator():
  plant = SimConfig()
  offsets, dims, pols = build_nominal_halbach_mover(plant.magnet_strength_t, plant.magnet_height_m)
  magnets = header_array("mover_field_apm4330.h", "MOVER_MAGNETS").reshape(-1, 8)
  header_pols = np.zeros((len(magnets), 3))
  header_pols[np.arange(len(magnets)), magnets[:, 7].astype(int)] = magnets[:, 6]
  simulator = sorted(map(tuple, np.round(np.hstack([offsets, dims, pols]), 6)))
  header = sorted(map(tuple, np.round(np.hstack([magnets[:, :6], header_pols]), 6)))
  np.testing.assert_allclose(header, simulator, atol=1e-6)


THESIS = REPOSITORY_ROOT / "maglevctl" / "configs" / "thesis"


@pytest.fixture(scope="module")
def sim():
  return MagLevSim(config=SimConfig(sensor_noise_std=4.0, scaling_const_stator=0.0), controller=ZeroController())


def test_closed_loop_tracks_a_lying_mover(sim):
  log = run(sim, CONFIG, 200, (124.0, 117.0, 0.0, 0.0, 0.0, 4.0))
  error = np.abs(pose_error(log)[100:])
  assert error[:, :3].max() < 0.05  # mm
  assert error[:, 3:].max() < 0.1  # deg


@pytest.mark.parametrize("config", sorted(THESIS.glob("*.ini")), ids=lambda path: path.stem)
def test_every_thesis_config_builds(config):
  maglevctl.Controller(config).close()


def test_a_passive_controller_sends_no_current_and_still_estimates(sim):
  log = run(sim, THESIS / "kf_log_mlp.ini", 300, (124.0, 117.0, 0.0, 0.0, 0.0, 4.0))
  passive = maglevctl.Controller(THESIS / "kf_log_mlp.ini", overrides="[compensation]\nname = none\n"
                                 "[control]\nenabled = 0\n")
  for k in range(6000):
    r = passive.cycle(log.hall[k % len(log.hall)])
  assert passive.state() == maglevctl.STATE_PASSIVE
  passive.close()
  assert not r.d.any()  # past rest and settle: an enabled controller would control here
  np.testing.assert_allclose(r.setpos, r.pos)


def test_start_up_holds_the_estimate_then_takes_the_host_reference_and_lands(sim):
  log = run(sim, CONFIG, 300, (124.0, 117.0, 0.0, 0.0, 0.0, 4.0))
  controller = maglevctl.Controller(CONFIG, overrides="[compensation]\nname = none\n")
  states = []
  for k in range(4800):
    r = controller.cycle(log.hall[k % len(log.hall)])
    states.append(controller.state())
  # rest + settle 4500 cycles (the reference follows the estimate), soft start 200, then ready
  assert states[4499] == maglevctl.STATE_SETTLING and states[4500] == maglevctl.STATE_RAMP
  assert states[4700] == maglevctl.STATE_READY
  pose = np.array([120.0, 120.0, 4.0, 0.0, 0.0, 0.0])
  controller.set_reference(pose, np.zeros(6), np.zeros(6))
  r = controller.cycle(log.hall[0])
  np.testing.assert_array_equal(r.setpos, pose.astype(np.float32))
  controller.set_reference(None)
  r = controller.cycle(log.hall[0])
  assert controller.state() == maglevctl.STATE_LANDED and not r.d.any()
  controller.close()


TRAJECTORY = REPOSITORY_ROOT / "maglevctl" / "configs" / "trajectory"
BECKHOFF = ((100, 100, 5, 5, 5, 90), (200, 200, 20, 20, 20, 180), (1000, 1000, 100, 100, 100, 900))


def test_a_move_runs_on_a_straight_line_within_the_limits():
  start, target = np.array([120.0, 120.0, 0.0, 0.0, 0.0, 4.0]), np.array([170.0, 140.0, 4.0, 1.0, -1.0, 0.0])
  trajectory = maglevtraj.Trajectory(TRAJECTORY / "beckhoff_default.ini", overrides="[program]\nfile =\n")
  trajectory.start(start)
  assert trajectory.move_to(target)
  assert not trajectory.move_to(start)  # a move runs
  dt, poses, velocities, accelerations = 0.00025, [], [], []
  while True:
    state, pose, velocity, acceleration = trajectory.step(dt)
    poses.append(pose), velocities.append(velocity), accelerations.append(acceleration)
    if state == maglevtraj.AT_REST:
      break
  poses = np.array(poses, np.float64)
  velocities, accelerations = np.array(velocities, np.float64), np.array(accelerations, np.float64)
  np.testing.assert_allclose(poses[-1], target, atol=1e-5)
  s = (poses - start) / (target - start)  # the same path parameter on every axis: a straight line
  np.testing.assert_allclose(s, s[:, :1].repeat(6, axis=1), atol=1e-5)
  jerks = np.diff(accelerations, axis=0) / dt
  for values, limit in zip((velocities, accelerations, jerks), BECKHOFF, strict=True):
    planar = np.hypot(values[:, 0], values[:, 1])
    assert planar.max() <= limit[0] * (1 + 1e-4)
    assert (np.abs(values[:, 2:]) <= np.array(limit[2:]) * (1 + 1e-4)).all()
  trajectory.close()


@pytest.mark.parametrize("program", sorted((TRAJECTORY / "programs").glob("t*.txt")), ids=lambda path: path.stem)
def test_programs_end_at_the_start_height_and_land(program):
  trajectory = maglevtraj.Trajectory(TRAJECTORY / "beckhoff_default.ini",
                                  overrides=f"[program]\nfile = {program}\n")
  start = np.array([124.0, 117.0, 1.0, 0.0, 0.0, 0.0])  # resting 1 mm high
  trajectory.start(start)
  for _ in range(4_000_000):
    state, pose, _, _ = trajectory.step()
    if state != maglevtraj.MOVING:
      break
  assert state == maglevtraj.LANDED
  np.testing.assert_allclose(pose, [120.0, 120.0, 1.0, 0.0, 0.0, 0.0], atol=1e-5)
  trajectory.close()
