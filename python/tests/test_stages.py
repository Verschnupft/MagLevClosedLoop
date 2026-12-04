import dataclasses
import math

import pytest
import torch
from maglevsim import MagLevSim, ZeroController
from maglevsim.physics import cuboid_field_exact, euler_to_rotation_matrix

from maglevclosedloop.config import (
  ESTIMATORS,
  ClosedLoopConfig,
  ImcTuningConfig,
  KalmanConfig,
  LowPassConfig,
  MotionProfileConfig,
  PlausibilityConfig,
)
from maglevclosedloop.factory import REPOSITORY_ROOT, build_closed_loop
from maglevclosedloop.native import (
  CascadedPidController,
  ConfiguredInitialPose,
  ConfiguredLoop,
  ControlLoop,
  CudaGaussNewtonPoseEstimator,
  GaussNewtonPoseEstimator,
  HalbachDqActuation,
  LinearKalmanFilter,
  LowPassDifferenceFilter,
  NeuralPoseEstimator,
  NoCoilFieldCompensation,
  PiecewiseConstantReference,
  ScheduledMotionProfile,
  TrapezoidalMotionProfile,
  cuda_available,
  imc_cascade_gains,
  kalman_config_for_controller,
  low_pass_cutoff_for_controller,
  process_psd_for_bandwidth,
)
from maglevclosedloop.parameters import network_bytes, parameter_text
from maglevclosedloop.plant import plant_arrays

HOVER = (120.0, 120.0, 4.0, 0.0, 0.0, 0.0)
LOG_MLP = REPOSITORY_ROOT / ESTIMATORS["log_mlp"].checkpoint_path
GN_FIT = ESTIMATORS["kf_gauss_newton_offsets"].fit


def test_kalman_filter_tracks_a_constant_velocity_ramp():
  dt = 250e-6
  velocity = torch.tensor([10.0, -5.0, 1.0, 0.5, -0.5, 20.0], dtype=torch.float64)
  start = torch.tensor(HOVER, dtype=torch.float64)
  motion_filter = LinearKalmanFilter(KalmanConfig().with_fit(GN_FIT), dt)
  motion_filter.reset(start)
  steps = 2000  # 0.5 s; the tuned CA filter smooths strongly and settles slowly in z and tilt
  for k in range(1, steps + 1):
    motion_filter.predict()
    pose, estimated_velocity = motion_filter.update(start + velocity * k * dt)
  assert torch.allclose(estimated_velocity, velocity, rtol=1e-3)
  assert torch.allclose(pose, start + velocity * steps * dt, atol=1e-4)


def test_low_pass_filter_keeps_the_pose_and_differentiates_a_ramp():
  dt = 250e-6
  velocity = torch.tensor([10.0, -5.0, 1.0, 0.5, -0.5, 20.0], dtype=torch.float64)
  start = torch.tensor(HOVER, dtype=torch.float64)
  motion_filter = LowPassDifferenceFilter((1000.0,) * 6, dt)
  motion_filter.reset(start)
  last = start
  for k in range(1, 401):  # 0.1 s = 100 time constants
    assert torch.equal(motion_filter.predict(), last)  # no motion model: the last estimate
    if k == 300:
      assert torch.equal(motion_filter.update(None)[0], last)  # rejected: the next difference spans two cycles
      continue
    last = start + velocity * k * dt
    pose, estimated_velocity = motion_filter.update(last)
    assert torch.equal(pose, last)  # no smoothing
  assert torch.allclose(estimated_velocity, velocity, rtol=1e-9)
  motion_filter.reset(start)
  motion_filter.update(start)
  pose, _ = motion_filter.update(torch.tensor((120.0, 120.0, 4.0, 0.0, 0.0, 90.0), dtype=torch.float64))
  assert abs(pose[5]) < 1e-9  # same mover on the other 90-degree yaw branch


def test_low_pass_cutoff_follows_the_controller_and_sets_the_bandwidth():
  config = ClosedLoopConfig()
  plant = config.plant()
  controller = imc_cascade_gains(config.controller_tuning, plant)
  cutoff = torch.tensor(low_pass_cutoff_for_controller(LowPassConfig(bandwidth_factor=(5.0,) * 6), controller, plant))
  assert torch.allclose(cutoff[:3], 5.0 * torch.tensor(controller.velocity_kp[:3]) * 1000.0 / plant.mover_mass)
  dt, omega = plant.dt, cutoff[0].item()
  motion_filter = LowPassDifferenceFilter(cutoff, dt)
  motion_filter.reset(torch.zeros(6))
  steps = round(20 * 2 * math.pi / omega / dt)
  velocities = []
  for k in range(steps):
    motion_filter.predict()
    velocities.append(motion_filter.update(torch.full((6,), math.sin(omega * k * dt) / omega))[1][0])
  # Unit velocity amplitude through a first-order low-pass at its cutoff: 1 / sqrt(2).
  assert abs(torch.stack(velocities[steps // 2:]).abs().max() - 0.5**0.5) < 0.02


def test_actuation_lift_only_uses_d_current_under_the_arrays():
  config = ClosedLoopConfig()
  actuation = HalbachDqActuation(config.plant(), config.actuation)
  command, achieved = actuation.compute(torch.tensor([0.0, 0.0, 12.0, 0.0, 0.0, 0.0]), torch.tensor(HOVER))
  assert torch.allclose(achieved, torch.tensor([0.0, 0.0, 12.0, 0.0, 0.0, 0.0], dtype=torch.float64), atol=1e-9)
  assert command.shape == (1, 24, 3)
  active = command[..., 0] != 0
  assert 0 < active.sum() < 24
  assert torch.allclose(command[..., 1], torch.zeros(1, 24, dtype=torch.float64), atol=1e-9)  # pinv round-off
  assert torch.all(command[active][:, 0] > 0)


def test_actuation_on_a_grid_matches_the_single_tile_pattern():
  single = ClosedLoopConfig()
  grid = ClosedLoopConfig(grid_rows=2, grid_cols=3)
  wrench = torch.tensor([0.5, -0.3, 12.0, 0.01, -0.02, 0.005])
  reference = HalbachDqActuation(single.plant(), single.actuation).compute(wrench, torch.tensor(HOVER))[0]
  # Tile (row 0, col 1) is the top-middle tile; its centre is at (360, 360) mm.
  command = HalbachDqActuation(grid.plant(), grid.actuation).compute(wrench, torch.tensor((360.0, 360.0, 4.0, 0, 0, 0)))[0]
  assert torch.allclose(command[1], reference[0], atol=1e-9)
  assert torch.all(command[[0, 2, 3, 4, 5], :, :2] == 0)


PRIOR_ERROR = torch.tensor([1.0, -1.0, 0.3, 0.2, 0.2, -1.0], dtype=torch.float64)


def make_estimator(name: str, config: ClosedLoopConfig):
  if name == "gauss_newton":
    # Iterated to convergence: checks the exact model; the loop default is one step per cycle.
    return GaussNewtonPoseEstimator(config.plant(), dataclasses.replace(config.gauss_newton, max_iterations=10))
  return NeuralPoseEstimator.from_checkpoint(config.plant(), LOG_MLP)


def simulated_hall(config: ClosedLoopConfig, pose) -> torch.Tensor:
  """Noise-free mover field from MagLevSim; coils are off at reset."""
  config = dataclasses.replace(config, device="cpu", sensor_noise_std_counts=0.0)
  sim = MagLevSim(config=config.plant(), controller=ZeroController())
  sim.reset(pose)
  return sim.state.hall_measurements


def mover_field(config: ClosedLoopConfig, pose) -> torch.Tensor:
  """Hall counts `(tile_count, 50, 3)` of the exact MagLevSim cuboid model, without the slow simulator set-up of a grid."""
  plant, arrays = config.plant(), plant_arrays(config.plant())
  pose = torch.tensor(pose, dtype=torch.float64)
  center = torch.stack([pose[0] / 1000 - plant.grid.array_width_m / 2, pose[1] / 1000 - plant.grid.array_height_m / 2, pose[2] / 1000])
  rotation = euler_to_rotation_matrix(pose[3:])
  elements = torch.from_numpy(arrays.sensor_positions_m)[:, None, :] + torch.from_numpy(arrays.sensor_element_offsets_m)[None]
  local = (elements - center) @ rotation
  magnets = [torch.from_numpy(a) for a in (arrays.magnet_offsets_m, arrays.magnet_dimensions_m, arrays.magnet_polarizations_t)]
  field = (cuboid_field_exact(local[..., None, :] - magnets[0], magnets[1], magnets[2]).sum(-2) @ rotation.T).diagonal(dim1=-2, dim2=-1)
  return (torch.stack([field[:, 1], field[:, 0], field[:, 2]], -1) * plant.scaling_const).reshape(-1, 50, 3)


TOLERANCE = {"gauss_newton": 1e-3, "neural": 0.1}  # mm and deg; the network is trained, not exact


@pytest.mark.parametrize("name", ["gauss_newton", "neural"])
def test_estimators_work_on_a_grid(name):
  pose = (300.0, 250.0, 3.5, -0.4, 0.2, 5.0)
  config = ClosedLoopConfig(grid_rows=2, grid_cols=3)
  hall = mover_field(config, pose)
  prior = torch.tensor(pose, dtype=torch.float64) + PRIOR_ERROR
  error = make_estimator(name, config).estimate(hall, prior, prior) - torch.tensor(pose, dtype=torch.float64)
  assert error.abs().max() < TOLERANCE[name]


def test_field_model_matches_the_simulator():
  pose = (121.3, 118.7, 4.2, 0.3, -0.2, 1.5)
  config = ClosedLoopConfig()
  assert (simulated_hall(config, pose) - mover_field(config, pose)).abs().max() < 1e-2


def test_kalman_filter_has_the_requested_bandwidth():
  dt, bandwidth = 250e-6, 200.0  # rad/s; bandwidth * dt << 1, where the rule holds
  config = KalmanConfig(bandwidth_factor=None).with_fit(GN_FIT)
  config = dataclasses.replace(config, process_psd=process_psd_for_bandwidth(torch.full((6,), bandwidth), config, dt))
  kalman = LinearKalmanFilter(config, dt)
  kalman.reset(torch.zeros(6))
  steps = round(20 * 2 * math.pi / bandwidth / dt)  # 20 periods
  outputs = []
  for k in range(steps):
    kalman.predict()
    outputs.append(kalman.update(torch.full((6,), math.sin(bandwidth * k * dt)))[0][0])
  gain = torch.stack(outputs[steps // 2:]).abs().max()
  # Butterworth poles at the natural frequency plus the filter zeros: |H| = sqrt(5/2) there (CA model).
  assert abs(gain - 2.5**0.5) < 0.05


def test_imc_reproduces_the_whitebox_velocity_gains():
  lambdas = (4.761e-3, 4.761e-3, 4.761e-3, 0.8875e-3, 0.8875e-3, 0.1940e-3)  # back-calculated from MagLevWhiteBox kp
  gains = imc_cascade_gains(ImcTuningConfig(lambda_velocity_s=lambdas), ClosedLoopConfig().plant())
  whitebox = (0.2598, 0.2598, 0.6049, 0.0380, 0.0380, 0.3458)  # MagLevWhiteBox velocity kp
  for axis in (0, 1, 3, 4, 5):  # MagLevWhiteBox tuned z separately as a PID
    assert abs(gains.velocity_kp[axis] - whitebox[axis]) < 0.01 * whitebox[axis]


def test_imc_integral_time_is_limited_to_a_multiple_of_lambda():
  plant = ClosedLoopConfig().plant()
  lambdas = (5e-3, 5e-3, 2e-3, 5e-3, 5e-3, 5e-3)
  imc = imc_cascade_gains(ImcTuningConfig(lambda_velocity_s=lambdas, integral_time_to_lambda_ratio=math.inf), plant)
  simc = imc_cascade_gains(ImcTuningConfig(lambda_velocity_s=lambdas, integral_time_to_lambda_ratio=6.0), plant)
  for axis in range(6):
    damping = (plant.linear_damping + plant.angular_damping)[axis] * (1e-3 if axis < 3 else math.pi / 180)
    assert abs(imc.velocity_ki[axis] - damping / lambdas[axis]) < 1e-12  # pure IMC: ki = c / lambda
    assert abs(simc.velocity_ki[axis] - simc.velocity_kp[axis] / (6.0 * lambdas[axis])) < 1e-12
  assert simc.velocity_kp == imc.velocity_kp and simc.position_kp_per_s == imc.position_kp_per_s


def _sample_profile(profile, start_s, end_s, dt=1e-4):
  """Setpoint poses and their velocity (central difference)."""
  times = [start_s + k * dt for k in range(round((end_s - start_s) / dt) + 1)]
  pose = torch.stack([profile.pose_mmdeg(t) for t in times])
  return pose, (pose[2:] - pose[:-2]) / (2 * dt), dt


def test_motion_profile_reaches_the_target_within_the_limits():
  limits = MotionProfileConfig()
  profile = TrapezoidalMotionProfile(limits, HOVER)
  target = (135.0, 119.9, 4.5, 0.2, -0.3, 10.0)  # x cruises (needs more than v^2 / a = 10 mm), y is a triangle
  profile.move_to(target, 0.1)
  assert not profile.done(0.1)
  pose, velocity, dt = _sample_profile(profile, 0.1, 0.7)  # yaw is the longest: 10 / 30 + 30 / 300 = 0.43 s
  assert profile.done(0.7)
  assert torch.equal(pose[-1], torch.tensor(target, dtype=torch.float64)) and torch.equal(velocity[-1], torch.zeros(6, dtype=torch.float64))
  assert (velocity.abs() <= torch.tensor(limits.max_velocity_mmdeg_per_s, dtype=torch.float64) + 1e-6).all()
  acceleration = velocity.diff(dim=0) / dt
  assert (acceleration.abs() <= torch.tensor(limits.acceleration_mmdeg_per_s2, dtype=torch.float64) * 1.001).all()
  assert abs(velocity[:, 0].abs().max() - limits.max_velocity_mmdeg_per_s[0]) < 1e-6  # x cruises at the limit


def test_motion_profile_replans_a_running_move_continuously():
  profile = TrapezoidalMotionProfile(MotionProfileConfig(), HOVER)
  profile.move_to((125.0, 125.0, 4.0, 0.0, 0.0, 0.0), 0.0)
  dt = 1e-5
  before, at = profile.pose_mmdeg(0.05 - dt), profile.pose_mmdeg(0.05)
  profile.move_to((118.0, 125.0, 4.0, 0.0, 0.0, 0.0), 0.05)  # x reverses while it accelerates
  assert torch.allclose(profile.pose_mmdeg(0.05), at)
  velocity_jump = (profile.pose_mmdeg(0.05 + dt) - at) / dt - (at - before) / dt
  assert (velocity_jump.abs() <= 1000.0 * dt * 1.01).all()  # only the acceleration acts across the replanning
  pose, velocity, dt = _sample_profile(profile, 0.05, 0.4)
  assert (velocity.diff(dim=0).abs() / dt <= 1000.0 * 1.001).all()
  assert profile.done(0.4) and abs(pose[-1, 0] - 118.0) < 1e-12


def test_scheduled_motion_profile_lifts_and_lands_as_move_to_and_matches_the_parameter_file():
  landed = (120.0, 120.0, 0.0, 0.0, 0.0, 0.0)
  config = ClosedLoopConfig(initial_pose_mmdeg=landed, reference_schedule=((1.0, landed), (0.0, HOVER)),
                            motion_profile=MotionProfileConfig())
  scheduled = ScheduledMotionProfile(config.motion_profile, landed, config.reference_schedule)  # sorts the targets
  manual = TrapezoidalMotionProfile(config.motion_profile, landed)
  configured = ConfiguredLoop(parameter_text(config), None, NoCoilFieldCompensation(), landed)
  shift = torch.tensor((-20.0, 15.0, 1.0, 0.0, 0.0, 30.0), dtype=torch.float64)  # the host's start pose differs
  shifted = ConfiguredLoop(parameter_text(config), None, NoCoilFieldCompensation(), torch.tensor(landed) + shift)
  assert torch.equal(scheduled.pose_mmdeg(-0.1), torch.tensor(landed, dtype=torch.float64))
  manual.move_to(HOVER, 0.0)
  for time_s in (0.0, 0.2, 0.5, 0.99):
    assert torch.equal(scheduled.pose_mmdeg(time_s), manual.pose_mmdeg(time_s))
  assert scheduled.pose_mmdeg(0.99)[2] == 4.0  # 4 mm at 10 mm/s and 200 mm/s^2: 0.45 s
  manual.move_to(landed, 1.0)
  for time_s in (1.0, 1.2, 2.0):
    assert torch.equal(scheduled.pose_mmdeg(time_s), manual.pose_mmdeg(time_s))
    assert torch.equal(configured.reference_pose(time_s), manual.pose_mmdeg(time_s))
    assert torch.allclose(shifted.reference_pose(time_s), manual.pose_mmdeg(time_s) + shift)  # targets are offsets
  assert scheduled.pose_mmdeg(2.0)[2] == 0.0


def test_actuation_limits_coil_commands_with_lift_priority():
  config = ClosedLoopConfig()
  actuation = HalbachDqActuation(config.plant(), config.actuation)
  wrench = torch.tensor([200.0, 0.0, 12.0, 0.0, 0.0, 0.0])  # far more lateral force than the coils can give
  command, achieved = actuation.compute(wrench, torch.tensor(HOVER))
  assert command[..., :2].norm(dim=-1).max() <= config.plant().coil_limit_incr + 1e-6
  assert abs(achieved[2] - 12.0) < 1e-6  # lift kept
  assert 0 < achieved[0] < 200.0  # lateral force limited


def test_anti_windup_stops_the_integral_while_saturated():
  config = ClosedLoopConfig()
  gains = imc_cascade_gains(config.controller_tuning, config.plant())
  pose, reference = torch.tensor(HOVER, dtype=torch.float64), torch.tensor(HOVER, dtype=torch.float64)
  reference[0] += 5.0
  integrals = {}
  for saturated in (False, True):
    controller = CascadedPidController(gains, dt_s=250e-6)
    achieved = None
    for _ in range(4000):
      wrench = controller.compute(pose, torch.zeros(6), reference, achieved)
      achieved = torch.tensor(gains.wrench_offset, dtype=torch.float64) if saturated else wrench
    # No D part and no x offset: the wrench is the P part plus the integral.
    integrals[saturated] = wrench[0].item() - gains.velocity_kp[0] * gains.position_kp_per_s[0] * 5.0
  assert abs(integrals[True]) < 0.5 * abs(integrals[False])


def test_one_gauss_newton_step_from_a_close_prior():
  pose = torch.tensor((121.3, 118.7, 4.2, 0.3, -0.2, 1.5), dtype=torch.float64)
  config = ClosedLoopConfig()
  estimator = GaussNewtonPoseEstimator(config.plant(), config.gauss_newton)  # default: one step, as cpp_parallel_taylor_1
  prior = pose + 0.01 * PRIOR_ERROR  # one control cycle of motion is far below this
  assert (estimator.estimate(mover_field(config, pose.tolist()), prior, prior) - pose).abs().max() < 1e-4


def test_kalman_filter_with_input_follows_a_known_acceleration():
  dt, steps = 250e-6, 400
  plant = ClosedLoopConfig().plant()
  arrays = plant_arrays(plant)
  m, inertia, c_z = arrays.mover_mass_kg, arrays.inertia_kg_m2, arrays.com_offset_local_m[2]
  acceleration = torch.tensor([0.5, -0.3, 0.2, 2.0, -1.0, 4.0], dtype=torch.float64)  # m/s^2 and rad/s^2
  force = m * (acceleration[:3] - torch.tensor(arrays.gravity_m_s2, dtype=torch.float64))
  # The wrench torque refers to the pose reference point; the centre of mass is c_z above it.
  torque = torch.tensor(inertia, dtype=torch.float64) * acceleration[3:] - c_z * torch.stack([force[1], -force[0], torch.tensor(0.0)])
  wrench = torch.cat([force, torque])
  si = torch.tensor([1e-3] * 3 + [math.pi / 180] * 3, dtype=torch.float64)
  start = torch.tensor(HOVER, dtype=torch.float64)
  config = KalmanConfig(bandwidth_factor=None, process_psd=(1e-12,) * 6).with_fit(GN_FIT)  # almost no unknown acceleration
  # Without a plant the input is ignored: same output as with no input.
  filters = {"input": LinearKalmanFilter(config, dt, plant), "ignored": LinearKalmanFilter(config, dt),
             "none": LinearKalmanFilter(config, dt)}
  velocities = {}
  for name, kalman in filters.items():
    kalman.reset(start)
    for k in range(steps):
      kalman.predict(None if name == "none" else wrench)
      _, velocities[name] = kalman.update(start + 0.5 * acceleration * (k * dt) ** 2 / si)
  expected = acceleration * (steps - 1) * dt
  assert ((velocities["input"] * si - expected) / expected).abs().max() < 1e-6
  assert torch.equal(velocities["ignored"], velocities["none"])


def test_kalman_filter_aligns_the_yaw_branch():
  kalman = LinearKalmanFilter(KalmanConfig().with_fit(GN_FIT), 250e-6)
  kalman.reset(torch.tensor(HOVER, dtype=torch.float64))
  kalman.predict()
  kalman.update(torch.tensor(HOVER, dtype=torch.float64))
  kalman.predict()
  pose, _ = kalman.update(torch.tensor((120.0, 120.0, 4.0, 0.0, 0.0, 90.0), dtype=torch.float64))  # same mover, other branch
  assert abs(pose[5]) < 1e-6


def test_reference_holds_each_setpoint_until_the_next():
  reference = PiecewiseConstantReference(((0.05, (2.0,) * 6), (0.0, (1.0,) * 6)))
  assert reference.pose_mmdeg(-1.0)[0] == 1.0
  assert reference.pose_mmdeg(0.049)[0] == 1.0
  assert reference.pose_mmdeg(0.05)[0] == 2.0


def test_closed_loop_hovers_with_the_oracle():
  config = ClosedLoopConfig(estimator="oracle", reference_schedule=((0.0, HOVER),))
  log = build_closed_loop(config).run(80, config.initial_pose_mmdeg)
  assert (log.measured_pose[-1] - torch.tensor(HOVER, dtype=torch.float64)).abs().max() < 0.05


def test_control_loop_needs_init():
  with pytest.raises(RuntimeError, match="init was not called"):
    ControlLoop().reset(HOVER)


def test_only_the_estimators_of_the_list_exist():
  with pytest.raises(ValueError, match="Unknown estimator 'gauss_newton'"):
    ClosedLoopConfig(estimator="gauss_newton")
  for name, parts in ESTIMATORS.items():  # single-frame estimators never get a Kalman filter
    assert parts.motion_filter == ("kalman" if name.startswith("kf_") or name == "oracle" else "low_pass")


def test_a_failed_constructor_check_is_reported():
  config = ClosedLoopConfig()
  with pytest.raises(RuntimeError, match="max_iterations must be at least 1"):
    GaussNewtonPoseEstimator(config.plant(), dataclasses.replace(config.gauss_newton, max_iterations=0))


def gauss_newton_loop(config: ClosedLoopConfig, plausibility: PlausibilityConfig) -> ControlLoop:
  plant = config.plant()
  controller = imc_cascade_gains(config.controller_tuning, plant)
  kalman = kalman_config_for_controller(config.kalman(), controller, plant)
  loop = ControlLoop()
  loop.init(
    NoCoilFieldCompensation(), GaussNewtonPoseEstimator(plant, config.gauss_newton), LinearKalmanFilter(kalman, plant.dt),
    CascadedPidController(controller, plant.dt), HalbachDqActuation(plant, config.actuation), HOVER, plausibility,
  )
  return loop


def test_control_loop_runs_on_the_prediction_and_stops_after_rejected_estimates():
  config = ClosedLoopConfig()
  loop = gauss_newton_loop(config, PlausibilityConfig(max_rejected_cycles=3))
  hall, currents = mover_field(config, HOVER), torch.zeros(1, 24, 3)
  for _ in range(5):
    command, cycle = loop.step(hall, currents, HOVER)
  assert (cycle.status, cycle.rejection) == ("ok", "none")
  broken = hall.clone()
  broken[0, 7, 1] = float("nan")
  for rejected in (1, 2):
    command, cycle = loop.step(broken, currents, HOVER)
    assert (cycle.status, cycle.rejection, cycle.rejected_cycles) == ("ok", "hall_data", rejected)
    assert command.abs().max() > 0  # still lifts, on the filter prediction
  for measured in (broken, hall):  # stopped until reset, also with good data
    command, cycle = loop.step(measured, currents, HOVER)
    assert cycle.status == "estimator_lost"
    assert torch.all(command == 0)
  loop.reset(HOVER)
  command, cycle = loop.step(hall, currents, HOVER)
  assert (cycle.status, cycle.rejection) == ("ok", "none")


def test_control_loop_rejects_an_estimate_far_from_the_prediction():
  config = ClosedLoopConfig()
  loop = gauss_newton_loop(config, PlausibilityConfig())
  _, cycle = loop.step(mover_field(config, (126.0, 120.0, 4.0, 0.0, 0.0, 0.0)), torch.zeros(1, 24, 3), HOVER)
  assert (cycle.status, cycle.rejection, cycle.rejected_cycles) == ("ok", "innovation", 1)


@pytest.mark.parametrize("estimator", ["kf_gauss_newton_offsets", "kf_log_mlp", "gauss_newton_offsets", "log_mlp"])
def test_configured_loop_matches_the_python_wiring(estimator):
  config = ClosedLoopConfig(estimator=estimator)
  stages = build_closed_loop(config)
  wired = ControlLoop()
  wired.init(stages.compensation, stages.estimator, stages.motion_filter, stages.controller, stages.actuation,
             config.initial_pose_mmdeg, config.plausibility)
  network = network_bytes(LOG_MLP) if config.parts.pose_estimator == "neural" else None
  configured = ConfiguredLoop(parameter_text(config), network, NoCoilFieldCompensation(), config.initial_pose_mmdeg)
  currents, reference = torch.zeros(1, 24, 3), (121.0, 120.0, 4.0, 0.0, 0.0, 0.0)
  for k in range(20):
    pose = torch.tensor(HOVER, dtype=torch.float64) + 0.05 * math.sin(0.3 * k) * torch.tensor([1.0, -0.5, 0.2, 0.3, 0.2, 1.0])
    hall = mover_field(config, pose.tolist())
    (command_a, cycle_a), (command_b, cycle_b) = wired.step(hall, currents, reference), configured.step(hall, currents, reference)
    assert torch.equal(command_a, command_b)
    assert all(torch.equal(a, b) for a, b in zip(cycle_a[:5], cycle_b[:5], strict=True))
    assert cycle_a[5:] == cycle_b[5:] == ("ok", "none", 0)


def test_parameter_file_errors_name_the_key():
  text = parameter_text(ClosedLoopConfig())
  for broken, message in (
    (text + "kalman.typo = 1\n", "unknown key: kalman.typo"),
    (text.replace("plausibility.max_tilt_deg =", "#"), "missing key: plausibility.max_tilt_deg"),
    (text.replace("plant.dt_s = ", "plant.dt_s = x"), "not a finite number in key plant.dt_s"),
  ):
    with pytest.raises(RuntimeError, match=message):
      ConfiguredLoop(broken, None, NoCoilFieldCompensation(), HOVER)


@pytest.mark.parametrize("grid_cols, pose", [
  (1, (131.0, 104.0, 1.0, 0.0, 0.0, -30.0)),  # yaw -30 deg is the mover at 60 deg (tilt would swap roll and pitch)
  (2, (300.0, 125.0, 1.5, -0.2, 0.1, 12.0)),  # second tile: the first window comes from the field centroid
])
def test_initial_pose_needs_no_prior_and_takes_the_yaw_branch_in_0_to_90(grid_cols, pose):
  config = ClosedLoopConfig(grid_cols=grid_cols, initial_pose_frames=3)
  initial = ConfiguredInitialPose(parameter_text(config), network_bytes(LOG_MLP))
  hall = mover_field(config, pose)
  assert [initial.add(hall) for _ in range(3)] == [False, False, True]
  expected = torch.tensor(pose, dtype=torch.float64)
  expected[5] %= 90.0
  error = initial.pose_mmdeg() - expected
  assert (error[:3].abs() < 0.1).all() and (error[3:].abs() < 0.2).all()  # log MLP accuracy, mm and deg


needs_cuda = pytest.mark.skipif(not cuda_available(), reason="CPU build (set TENSORRT_ROOT for the CUDA build)")


@needs_cuda
@pytest.mark.parametrize("iterations", [1, 10])
def test_cuda_gauss_newton_matches_the_cpu_estimator_on_a_grid(iterations):
  pose = (300.0, 250.0, 3.5, -0.4, 0.2, 5.0)
  config = ClosedLoopConfig(grid_rows=2, grid_cols=3)
  gauss_newton = dataclasses.replace(config.gauss_newton, max_iterations=iterations)
  hall = mover_field(config, pose) + 4.0 * torch.randn(6, 50, 3, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
  prior = torch.tensor(pose, dtype=torch.float64) + 0.1 * PRIOR_ERROR
  cpu = GaussNewtonPoseEstimator(config.plant(), gauss_newton).estimate(hall, prior, prior)
  cuda = CudaGaussNewtonPoseEstimator(config.plant(), gauss_newton).estimate(hall, prior, prior)
  assert (cuda - cpu).abs().max() < 1e-9  # same model in double precision; only the summation order differs


@needs_cuda
def test_fast_field_stays_close_to_the_exact_model():
  pose = (121.3, 118.7, 4.2, 0.3, -0.2, 1.5)
  config = ClosedLoopConfig()
  fast = dataclasses.replace(config.gauss_newton, max_iterations=10, fast_field=True)
  prior = torch.tensor(pose, dtype=torch.float64) + PRIOR_ERROR
  error = CudaGaussNewtonPoseEstimator(config.plant(), fast).estimate(mover_field(config, pose), prior, prior) - prior + PRIOR_ERROR
  assert error.abs().max() < 1e-3  # noise-free model error of the linear shift (measured 0.16 um in z)


@needs_cuda
@pytest.mark.parametrize("network", ["mlp", "gnn", "transformer_s", "cnn"])
def test_tensorrt_networks_estimate_the_pose(network):
  pose = (121.3, 118.7, 4.2, 0.3, -0.2, 1.5)
  config = ClosedLoopConfig()
  estimator = NeuralPoseEstimator.from_checkpoint(config.plant(), REPOSITORY_ROOT / f"checkpoints/log{network}_seed42.pt", "tensorrt")
  prior = torch.tensor(pose, dtype=torch.float64) + PRIOR_ERROR
  error = estimator.estimate(mover_field(config, pose), prior, prior) - torch.tensor(pose, dtype=torch.float64)
  assert error.abs().max() < TOLERANCE["neural"]


@needs_cuda
def test_tensorrt_mlp_matches_the_cpu_mlp():
  pose = (300.0, 250.0, 3.5, -0.4, 0.2, 5.0)
  config = ClosedLoopConfig(grid_rows=2, grid_cols=3)
  path = LOG_MLP
  hall, prior = mover_field(config, pose), torch.tensor(pose, dtype=torch.float64) + PRIOR_ERROR
  cpu = NeuralPoseEstimator.from_checkpoint(config.plant(), path).estimate(hall, prior, prior)
  tensorrt = NeuralPoseEstimator.from_checkpoint(config.plant(), path, "tensorrt").estimate(hall, prior, prior)
  assert (tensorrt - cpu).abs().max() < 1e-3  # float32 networks; only the summation order differs
