import torch
from maglevsim import MagLevSim, ZeroController

from .config import ClosedLoopConfig
from .loop import ClosedLoop
from .native import (
  REPOSITORY_ROOT,
  CascadedPidController,
  CudaGaussNewtonPoseEstimator,
  GaussNewtonPoseEstimator,
  HalbachDqActuation,
  LinearKalmanFilter,
  LowPassDifferenceFilter,
  NeuralPoseEstimator,
  NoCoilFieldCompensation,
  OracleEstimator,
  PiecewiseConstantReference,
  ScheduledMotionProfile,
  imc_cascade_gains,
  kalman_config_for_controller,
  low_pass_cutoff_for_controller,
)

__all__ = ["REPOSITORY_ROOT", "build_closed_loop"]


def build_closed_loop(config: ClosedLoopConfig) -> ClosedLoop:
  """Default wiring. To exchange a stage, pass another stage of `native.py` to `ClosedLoop`."""
  torch.manual_seed(config.seed)
  plant = config.plant()
  sim = MagLevSim(config=plant, controller=ZeroController())
  controller = imc_cascade_gains(config.controller_tuning, plant)

  parts = config.parts
  if parts.pose_estimator == "gauss_newton":
    devices = {"cpu": GaussNewtonPoseEstimator, "cuda": CudaGaussNewtonPoseEstimator}
    if config.gauss_newton.device not in devices:
      raise ValueError(f"Unknown Gauss-Newton device {config.gauss_newton.device!r}")
    estimator = devices[config.gauss_newton.device](plant, config.gauss_newton)
  elif parts.pose_estimator == "neural":
    estimator = NeuralPoseEstimator.from_checkpoint(
      plant, REPOSITORY_ROOT / parts.checkpoint_path, runtime=config.neural.runtime,
    )
  else:
    estimator = OracleEstimator()

  if parts.motion_filter == "kalman":
    kalman = kalman_config_for_controller(config.kalman(), controller, plant)  # Q may follow the controller
    motion_filter = LinearKalmanFilter(kalman, dt_s=plant.dt, plant=plant if kalman.control_input else None)
  else:
    motion_filter = LowPassDifferenceFilter(low_pass_cutoff_for_controller(config.low_pass, controller, plant), plant.dt)

  if config.motion_profile is None:
    reference = PiecewiseConstantReference(config.reference_schedule)
  else:
    reference = ScheduledMotionProfile(config.motion_profile, config.initial_pose_mmdeg, config.reference_schedule)
  return ClosedLoop(
    sim=sim,
    reference=reference,
    compensation=NoCoilFieldCompensation(),
    estimator=estimator,
    motion_filter=motion_filter,
    controller=CascadedPidController(controller, dt_s=plant.dt),
    actuation=HalbachDqActuation(plant, config.actuation),
    plausibility=config.plausibility,
  )
