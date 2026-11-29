from dataclasses import dataclass

import torch
from maglevsim import MagLevSim

from .config import PlausibilityConfig
from .native import REJECTIONS, ControlLoop, OracleEstimator


@dataclass
class LoopLog:
  """Per-cycle signals, each `(cycles, ...)`. `measured_pose` is the true pose at Hall sampling time."""

  time_s: torch.Tensor
  reference: torch.Tensor
  measured_pose: torch.Tensor
  estimated_pose: torch.Tensor
  filtered_pose: torch.Tensor
  velocity: torch.Tensor
  wrench: torch.Tensor
  achieved_wrench: torch.Tensor
  command: torch.Tensor
  rejection: torch.Tensor  # index into `native.REJECTIONS`; 0: the estimate was used
  stopped: torch.Tensor  # the loop has stopped (zero command), e.g. after too many rejected estimates


class ClosedLoop:
  """Adapter between MagLevSim and the C++ control loop. This is the only class that calls MagLevSim.

  The stages are the C++ stages of `native.py`; they can be exchanged until `run` injects them into the loop.
  `targets`: `(time_s, pose)` moves that `run` starts with `reference.move_to` (a motion profile), as a host program would.
  """

  def __init__(self, sim: MagLevSim, reference, compensation, estimator, motion_filter, controller, actuation,
               targets=(), plausibility: PlausibilityConfig | None = None) -> None:
    self.sim = sim
    self.targets = sorted(targets, key=lambda target: target[0])
    self.reference = reference
    self.compensation = compensation
    self.estimator = estimator
    self.motion_filter = motion_filter
    self.controller = controller
    self.actuation = actuation
    self.plausibility = plausibility or PlausibilityConfig()

  def run(self, cycles: int, initial_pose_mmdeg) -> LoopLog:
    initial_pose = torch.as_tensor(initial_pose_mmdeg, dtype=torch.float64)
    loop = ControlLoop()
    loop.init(self.compensation, self.estimator, self.motion_filter, self.controller, self.actuation, initial_pose,
              self.plausibility)
    self.sim.reset(initial_pose)

    command = torch.zeros((self.sim.tile_count, 24, 3), dtype=torch.float64)
    rows = {name: [] for name in LoopLog.__dataclass_fields__}
    pending = list(self.targets)
    for cycle in range(cycles):
      time_s = cycle * self.sim.config.dt
      while pending and pending[0][0] <= time_s:
        self.reference.move_to(pending.pop(0)[1], time_s)
      reference = self.reference.pose_mmdeg(time_s)
      # The simulator samples Hall data at the pose before integrating this cycle.
      measured_pose = self.sim.actual_pose_global_mmdeg().detach().cpu().double()
      result = self.sim.step(reference, command_dqphi=command)
      if isinstance(self.estimator, OracleEstimator):  # ground truth only for the oracle
        self.estimator.set_true_pose(self.sim.actual_pose_global_mmdeg())
      # The command of this cycle acts in the next one: one sample of transport delay, as on the hardware.
      command, cycle_result = loop.step(result.hall_sensor_measurements, result.currents_abc, reference)

      values = (
        torch.tensor(time_s), reference, measured_pose, cycle_result.estimated_pose, cycle_result.filtered_pose,
        cycle_result.velocity, cycle_result.wrench, cycle_result.achieved_wrench, command,
        torch.tensor(REJECTIONS.index(cycle_result.rejection)), torch.tensor(cycle_result.status != "ok"),
      )
      for name, value in zip(rows, values, strict=True):
        rows[name].append(value)
    return LoopLog(**{name: torch.stack(values) for name, values in rows.items()})
