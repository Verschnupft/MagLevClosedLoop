"""Minimal closed loop: MagLevSim + maglevctl (the template's config) + maglevtraj (lift-off to 4 mm and hover).
Run in `simulation/` (WSL): `python demo.py`. The same coupling as the TwinCAT module; `run.py` compares estimators.
"""

import numpy as np
from maglevsim import MagLevSim, ZeroController
from maglevsim.config import SimConfig

from maglevctlsim.loop import DT_S, REPOSITORY_ROOT, maglevctl, maglevtraj, sim_overrides, to_command

CONTROLLER_CONFIG = REPOSITORY_ROOT / "maglevctl" / "configs" / "apm4330.ini"
TRAJECTORY_CONFIG = REPOSITORY_ROOT / "maglevctl" / "configs" / "trajectory" / "beckhoff_default.ini"
PROGRAM = TRAJECTORY_CONFIG.parent / "programs" / "hover.txt"
START_POSE = (124.0, 117.0, 0.0, 0.0, 0.0, 4.0)  # mm, deg: lying a few mm / deg off the tile centre
HOVER_CYCLES = 2000  # after the lift-off

# The simulated plant (Hall data without the coil field, so the controller runs without compensation).
sim = MagLevSim(config=SimConfig(scaling_const_stator=0.0), controller=ZeroController())
sim.reset(np.asarray(START_POSE, dtype=np.float32))
controller = maglevctl.Controller(CONTROLLER_CONFIG, overrides=sim_overrides(sim))
trajectory = maglevtraj.Trajectory(TRAJECTORY_CONFIG, overrides=f"[program]\nfile = {PROGRAM}\n")

command, started, remaining = np.zeros((sim.tile_count, 24, 3)), False, None
while remaining is None or remaining > 0:
  hall = sim.step(sim.config.default_hover_pose_mmdeg, command_dqphi=command).hall_sensor_measurements
  output = controller.cycle(hall.detach().cpu().double().numpy().reshape(-1),
                            psu_time_to_shutdown_ms=sim.config.pc_time_to_shutdown_ms)
  command = to_command(output, sim.tile_count)  # applied in the next cycle
  if not started and controller.state() == maglevctl.STATE_READY:  # the controller holds the pose: start the program
    trajectory.start(output.pos)
    started = True
  if started:
    state, pose, velocity, acceleration = trajectory.step(DT_S)
    controller.set_reference(None if state == maglevtraj.LANDED else pose, velocity, acceleration)
    if remaining is None and state != maglevtraj.MOVING:
      remaining = HOVER_CYCLES
  if remaining is not None:
    remaining -= 1

truth = sim.actual_pose_global_mmdeg().detach().cpu().double().numpy()
np.set_printoptions(precision=3, suppress=True)
print("reference  ", output.setpos)
print("estimate   ", output.pos)
print("true pose  ", truth)
controller.close()
trajectory.close()
