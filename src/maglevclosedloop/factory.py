import torch
from maglevsim import MagLevSim, ZeroController

from .config import ClosedLoopConfig
from .loop import ClosedLoop
from .native import (
  REPOSITORY_ROOT,
  CascadedPidController,
  CudaGaussNewtonPoseEstimator,
  FiniteDifferenceFilter,
  GaussNewtonPoseEstimator,
  HalbachDqActuation,
  LinearKalmanFilter,
  LowPassDifferenceFilter,
  NeuralPoseEstimator,
  NoCoilFieldCompensation,
  OracleEstimator,
  PiecewiseConstantReference,
  imc_cascade_gains,
  kalman_config_for_controller,
)

__all__ = ["REPOSITORY_ROOT", "build_closed_loop"]


def build_closed_loop(config: ClosedLoopConfig) -> ClosedLoop:
  """Default wiring. To exchange a stage, pass another stage of `native.py` to `ClosedLoop`."""
  torch.manual_seed(config.seed)
  plant = config.plant()
  sim = MagLevSim(config=plant, controller=ZeroController())
  controller = config.controller if config.controller_tuning is None else imc_cascade_gains(config.controller_tuning, plant)

  if config.estimator == "gauss_newton":
    devices = {"cpu": GaussNewtonPoseEstimator, "cuda": CudaGaussNewtonPoseEstimator}
    if config.gauss_newton.device not in devices:
      raise ValueError(f"Unknown Gauss-Newton device {config.gauss_newton.device!r}")
    estimator = devices[config.gauss_newton.device](plant, config.gauss_newton)
  elif config.estimator == "neural":
    estimator = NeuralPoseEstimator.from_checkpoint(
      plant, REPOSITORY_ROOT / config.neural.checkpoint_path, runtime=config.neural.runtime,
    )
  elif config.estimator == "oracle":
    estimator = OracleEstimator()
  else:
    raise ValueError(f"Unknown estimator {config.estimator!r}")

  if config.motion_filter == "kalman":
    # R belongs to the estimator (the oracle uses the Gauss-Newton values); Q may follow the controller.
    kalman = config.neural.kalman if config.estimator == "neural" else config.gauss_newton.kalman
    kalman = kalman_config_for_controller(kalman, controller, plant)
    motion_filter = LinearKalmanFilter(kalman, dt_s=plant.dt, plant=plant if kalman.control_input else None)
  elif config.motion_filter == "lowpass":
    motion_filter = LowPassDifferenceFilter(config.lowpass, dt_s=plant.dt)
  elif config.motion_filter == "difference":
    motion_filter = FiniteDifferenceFilter(dt_s=plant.dt)
  else:
    raise ValueError(f"Unknown motion filter {config.motion_filter!r}")

  return ClosedLoop(
    sim=sim,
    reference=PiecewiseConstantReference(config.reference_schedule),
    compensation=NoCoilFieldCompensation(),
    estimator=estimator,
    motion_filter=motion_filter,
    controller=CascadedPidController(controller, dt_s=plant.dt),
    actuation=HalbachDqActuation(plant, config.actuation),
  )
