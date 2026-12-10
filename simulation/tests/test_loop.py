import re

import numpy as np
import pytest
from maglevsim import MagLevSim, ZeroController
from maglevsim.config import SimConfig
from maglevsim.geometry import SENSOR_ELEM_OFFSETS, _build_sensor_positions, build_nominal_halbach_mover

from maglevctlsim.loop import REPOSITORY_ROOT, maglevctl, pose_error, run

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


@pytest.mark.parametrize("name", ["log_mlp", "kf_log_mlp", "kf_log_cnn", "gauss_newton", "kf_gauss_newton"])
def test_thesis_estimators_track_a_lying_mover(sim, name):
  log = run(sim, THESIS / f"{name}.ini", 300, (124.0, 117.0, 0.0, 0.0, 0.0, 4.0))
  error = pose_error(log)[100:]
  assert np.abs(error[:, :3]).max() < 0.05  # mm
  assert np.abs(error[:, 3:]).max() < 0.1  # deg
  assert error.std(axis=0).max() < 0.015  # mm, deg (about 2 x the thesis values)


@pytest.mark.parametrize(("extra", "message"), [
  ("[filter]\nname = low_pass\ncutoff_rad_s = 150 150 150 150 150 150\n", "has its own filter"),
  ("[controller]\nname = lqr\n", "unknown controller.name lqr"),
  ("[estimator]\nname = ekf\n", "unknown estimator.name ekf"),
  ("[sequence]\nname = program\nprogram = missing.txt\n", "sequence.program: cannot read"),
  ("[sequence]\nname = program\nprogram = ../maglevctl/trajectories/t1_lift_hold_land.txt\n[motion]\nmax_jerk = 1 2\n",
   "motion.max_jerk: 6 values"),
  ("[controller]\nname = imc\n[control]\nlambda_s = 0 0 0 0 0 0\n", "must be > 0"),
])
def test_bad_stage_configs_are_refused(tmp_path, extra, message):
  config = tmp_path / "bad.ini"
  config.write_text("[tiles]\nrows = 1\ncols = 1\n" + extra)
  with pytest.raises(RuntimeError, match=message):
    maglevctl.Controller(config)


def test_passive_sequence_sends_no_current_and_still_estimates(sim):
  log = run(sim, THESIS / "kf_log_mlp.ini", 300, (124.0, 117.0, 0.0, 0.0, 0.0, 4.0))
  passive = maglevctl.Controller(THESIS / "kf_log_mlp.ini", overrides="[compensation]\nname = none\n"
                                 "[sequence]\nname = passive\n")
  for k in range(6000):
    r = passive.cycle(log.hall[k % len(log.hall)])
  passive.close()
  assert not r.d.any()  # past rest and settle: lift_off would control here
  np.testing.assert_allclose(r.setpos, r.pos)


def test_a_network_refuses_another_sensor_selection_than_its_training_one():
  with pytest.raises(RuntimeError, match="trained on the sensor selection 'tile_window'"):
    maglevctl.Controller(THESIS / "log_mlp.ini", overrides="[sensors]\nname = nearest\ncount = 24\n")


TRAJECTORIES = REPOSITORY_ROOT / "maglevctl" / "trajectories"
BECKHOFF = ((100, 100, 5, 5, 5, 90), (200, 200, 20, 20, 20, 180), (1000, 1000, 100, 100, 100, 900))


def test_motion_profile_moves_on_a_straight_line_within_the_limits():
  start, target = np.array([120.0, 120.0, 0.0, 0.0, 0.0, 4.0]), np.array([170.0, 140.0, 4.0, 1.0, -1.0, 0.0])
  motion = maglevctl.Motion(*BECKHOFF, start)
  assert motion.move_to(target)
  assert not motion.move_to(start)  # a move runs
  dt, poses, velocities, accelerations = 0.00025, [], [], []
  while True:
    moving, pose, velocity, acceleration = motion.step(dt)
    poses.append(pose), velocities.append(velocity), accelerations.append(acceleration)
    if not moving:
      break
  poses, velocities, accelerations = np.array(poses), np.array(velocities), np.array(accelerations)
  np.testing.assert_array_equal(poses[-1], target)
  s = (poses - start) / (target - start)  # the same path parameter on every axis: a straight line
  np.testing.assert_allclose(s, s[:, :1].repeat(6, axis=1), atol=1e-9)
  jerks = np.diff(accelerations, axis=0) / dt
  for values, limit in zip((velocities, accelerations, jerks), BECKHOFF, strict=True):
    planar = np.hypot(values[:, 0], values[:, 1])
    assert planar.max() <= limit[0] * (1 + 1e-9)
    assert (np.abs(values[:, 2:]) <= np.array(limit[2:]) * (1 + 1e-9)).all()
  assert motion.move_to(start)


@pytest.mark.parametrize("program", sorted(TRAJECTORIES.glob("*.txt")), ids=lambda path: path.stem)
@pytest.mark.parametrize("controller", ["pid", "imc"])
def test_trajectory_programs_build(program, controller):
  maglevctl.Controller(THESIS / "kf_gauss_newton.ini",
                       overrides=f"[sequence]\nname = program\nprogram = {program}\n[controller]\nname = {controller}\n"
                       "[control]\nfeedforward = 1\n").close()
