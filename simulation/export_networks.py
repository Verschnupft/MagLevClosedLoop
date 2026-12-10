"""Thesis checkpoints (`checkpoints/log*_seed42.pt`) -> ONNX files for maglevctl (`maglevctl/data/thesis/`).

Run in `simulation/` (WSL): `python export_networks.py`. The model code comes from the sibling repository
MagLevPoseEstimation (read only, imported from its `src`). Each file follows the maglevctl contract
(`maglevctl/tools/export_onnx.py`): Hall counts of one 50-sensor window (1, 150), order [By, Bx, Bz], coil field
removed -> (1, 8) [x, y, z (m, window centre = 0), uz (3), cos 4 tau, sin 4 tau]. Standardization, de-standardization,
uz from the tilt and the unit change are inside the model. Metadata `sensor_selection`: the sensor selection the
network was trained on (maglevctl refuses another one).
"""

import sys
import types

import numpy as np
import onnx
import onnxruntime
import torch

from maglevctlsim.loop import REPOSITORY_ROOT

# Package stub: its `__init__` imports the whole package (sklearn, pandas, ...); the model code needs only torch.
_package = types.ModuleType("maglevposeestimation")
_package.__path__ = [str(REPOSITORY_ROOT.parent / "MagLevPoseEstimation" / "src" / "maglevposeestimation")]
sys.modules["maglevposeestimation"] = _package
from maglevposeestimation.neural.models.models import build_model
from maglevposeestimation.neural.training.config import ModelConfig

NETWORKS = ("logmlp", "loggnn", "logcnn", "logtransformer_s")
OUTPUT = REPOSITORY_ROOT / "maglevctl" / "data" / "thesis"
WINDOW_CENTRE_MM = 120.0  # training positions are window-local, 0..240 mm
SENSOR_SELECTION = "tile_window"  # maglevctl [sensors] name: the 50-sensor tile window in single-tile order


class ContractModel(torch.nn.Module):
  def __init__(self, checkpoint: dict) -> None:
    super().__init__()
    model = checkpoint["model"]
    self.network = build_model(ModelConfig(**model), model["input_dim"], model["output_dim"])
    self.network.load_state_dict(checkpoint["state_dict"])
    self.uz_from_tilt = bool(checkpoint["data"]["uz_from_tilt"])
    self.register_buffer("window_centre_mm", torch.tensor([[WINDOW_CENTRE_MM, WINDOW_CENTRE_MM, 0.0]]))
    for name, value in checkpoint["normalization"].items():
      self.register_buffer(name, torch.as_tensor(value, dtype=torch.float32).reshape(1, -1))

  def forward(self, hall: torch.Tensor) -> torch.Tensor:
    encoded = self.network((hall - self.input_mean) / self.input_std) * self.output_std + self.output_mean
    position = (encoded[:, 0:3] - self.window_centre_mm) / 1000.0
    u = encoded[:, 3:6]
    if self.uz_from_tilt:  # the uz output is ignored (tilt below 90 deg), as `PoseUnitVectorTransform`
      uxy = u[:, 0:2]
      u = torch.cat([uxy, (1.0 - uxy.square().sum(dim=1, keepdim=True)).clamp_min(0.0).sqrt()], dim=1)
    return torch.cat([position, u, encoded[:, 6:8]], dim=1)


def export(name: str) -> None:
  checkpoint = torch.load(REPOSITORY_ROOT / "checkpoints" / f"{name}_seed42.pt", map_location="cpu", weights_only=False)
  model = ContractModel(checkpoint).float().eval()
  path = OUTPUT / f"{name}.onnx"
  example = torch.zeros(1, 150)
  with torch.no_grad():
    torch.onnx.export(model, (example,), str(path), input_names=["hall"], output_names=["pose"], opset_version=17,
                      do_constant_folding=True, dynamo=False)
  exported = onnx.load(str(path))
  onnx.helper.set_model_props(exported, {"sensor_selection": SENSOR_SELECTION})
  onnx.save(exported, str(path))
  plan = path.with_suffix(".onnx.plan")  # maglevctl caches the TensorRT engine; it is stale now
  plan.unlink(missing_ok=True)

  # Check: ONNX Runtime (float32) may differ from a float64 PyTorch run only by float32 rounding, i.e. about as much
  # as the float32 PyTorch run does (realistic Hall values: window mean +- a few std).
  session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
  exact = ContractModel(checkpoint).double().eval()
  rng = np.random.default_rng(0)
  mean, std = model.input_mean.numpy(), model.input_std.numpy()
  onnx_error, torch_error = np.zeros(8), np.zeros(8)
  for _ in range(32):
    hall = (mean + std * rng.normal(0.0, 1.0, (1, 150))).astype(np.float32)
    with torch.no_grad():
      reference = exact(torch.from_numpy(hall).double()).numpy()[0]
      torch_error = np.maximum(torch_error, np.abs(model(torch.from_numpy(hall)).numpy()[0] - reference))
    onnx_error = np.maximum(onnx_error, np.abs(session.run(None, {"hall": hall})[0][0] - reference))
  print(f"{path.name}: {path.stat().st_size / 1e6:.1f} MB; max error to float64 PyTorch, ONNX Runtime / float32 PyTorch:"
        f" position {onnx_error[:3].max() * 1e6:.3f} / {torch_error[:3].max() * 1e6:.3f} um,"
        f" unit vector and twist {onnx_error[3:].max():.1e} / {torch_error[3:].max():.1e}")
  if np.any(onnx_error > 4.0 * torch_error + 1e-8):
    raise RuntimeError(f"{path.name}: ONNX output differs from PyTorch by more than float32 rounding")


def main() -> None:
  torch.backends.mha.set_fastpath_enabled(False)  # the fused encoder-layer kernel has no ONNX export; same math
  OUTPUT.mkdir(parents=True, exist_ok=True)
  for name in NETWORKS:
    export(name)


if __name__ == "__main__":
  main()
