"""Write the parameter files for a hardware host: edit `CONFIG`, then run `python export.py`.

The host (e.g. a TwinCAT C++ module) reads `outputs/hardware/parameters.txt` and, for `estimator = neural`,
`outputs/hardware/network.bin` into memory and passes them to `maglevcontrol::ConfiguredLoop::init`.
"""

from maglevclosedloop.config import ClosedLoopConfig
from maglevclosedloop.factory import REPOSITORY_ROOT
from maglevclosedloop.parameters import write_parameter_files

CONFIG = ClosedLoopConfig(
  grid_rows=1,
  grid_cols=1,
  initial_pose_mmdeg=(120.0, 120.0, 0.0, 0.0, 0.0, 0.0),  # mover lies in the tile centre, yaw 0
  estimator="gauss_newton",  # or "neural" (CPU MLP of NeuralConfig.checkpoint_path)
)
OUTPUT = REPOSITORY_ROOT / "outputs" / "hardware"


def main() -> None:
  write_parameter_files(CONFIG, OUTPUT, REPOSITORY_ROOT / CONFIG.neural.checkpoint_path)
  print(f"Wrote {OUTPUT / 'parameters.txt'} and {OUTPUT / 'network.bin'}")


if __name__ == "__main__":
  main()
