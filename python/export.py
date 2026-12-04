"""Write the parameter files for a hardware host: edit `CONFIG`, then run `python export.py`.

The host (e.g. a TwinCAT C++ module) reads `outputs/hardware/parameters.txt` and `outputs/hardware/network.bin` into
memory, finds the start pose with `maglevcontrol::ConfiguredInitialPose` (coils off) and passes the files and that pose
to `maglevcontrol::ConfiguredLoop::init`.
"""

from maglevclosedloop.config import ClosedLoopConfig, MotionProfileConfig
from maglevclosedloop.factory import REPOSITORY_ROOT
from maglevclosedloop.parameters import write_parameter_files

CONFIG = ClosedLoopConfig(
  grid_rows=1,
  grid_cols=1,
  # The host measures the start pose (`ConfiguredInitialPose`); this one only defines the motion offsets. A lying mover
  # reads z 1.0 mm in the model (real recordings 2026-11-18).
  initial_pose_mmdeg=(120.0, 120.0, 1.0, 0.0, 0.0, 0.0),
  # Motion sequence (`motion.*`, relative to the start pose): lift by 3 mm to 4 mm, hover, land on the start height.
  # More (time, pose) entries extend it.
  reference_schedule=(
    (0.0, (120.0, 120.0, 4.0, 0.0, 0.0, 0.0)),
    (3.0, (120.0, 120.0, 1.0, 0.0, 0.0, 0.0)),
  ),
  motion_profile=MotionProfileConfig(),
  estimator="kf_gauss_newton_offsets",  # a key of config.ESTIMATORS except "oracle"; networks: only the CPU MLP
)
OUTPUT = REPOSITORY_ROOT / "outputs" / "hardware"


def main() -> None:
  write_parameter_files(CONFIG, OUTPUT)
  print(f"Wrote the parameter files to {OUTPUT}")


if __name__ == "__main__":
  main()
