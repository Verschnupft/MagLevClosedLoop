"""PyTorch pose network -> ONNX file that maglevctl loads (TensorRT on the GPU or ONNX Runtime on the CPU).

The contract:
  input   one float32 tensor (1, 150): Hall increments, chip order [By, Bx, Bz] per sensor, sensor-major, with the
          coils' own field subtracted (the library does that before the network). Put any normalisation INSIDE the model.
  output  one float32 tensor (1, 8): [x, y, z (m, tile centre = 0, bottom-face centre), uz_x, uz_y, uz_z,
          cos(4 yaw), sin(4 yaw)]. Put any output scaling INSIDE the model.

    import sys; sys.path.insert(0, "<maglevctl>/tools")
    from export_onnx import export_pose_onnx
    export_pose_onnx(my_model, "my_pose.onnx")      # checks the ONNX file against torch with ONNX Runtime

Then in configs/apm4330.ini: [network] file = my_pose.onnx. Examples: data/apm4330/pose_init.onnx (small MLP),
data/apm4330/pose_settf.onnx (set transformer).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch


class _Batch1(torch.nn.Module):
    """(1, 150) -> (1, n): adds / removes nothing, only fixes the signature for models that take (150,)."""

    def __init__(self, m, flat):
        super().__init__()
        self.m, self.flat = m, flat

    def forward(self, x):
        return self.m(x[0])[None] if self.flat else self.m(x)


def export_pose_onnx(model: torch.nn.Module, path: str | Path, takes_flat: bool = False, opset: int = 17,
                     check: bool = True) -> Path:
    """Export `model` (Hall (1, 150) -> pose (1, 8)) as fp32 ONNX with input "hall" and output "pose".
    takes_flat: the model takes a (150,) vector instead of a (1, 150) batch. Returns the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    m = _Batch1(model.float().eval().cpu(), takes_flat).eval()
    x = torch.zeros(1, 150)
    with torch.no_grad():
        y = m(x)
    if tuple(y.shape) != (1, 8):
        raise ValueError(f"model output shape {tuple(y.shape)}: expected (1, 8)")
    with torch.no_grad():
        torch.onnx.export(m, (x,), str(path), input_names=["hall"], output_names=["pose"], opset_version=opset,
                          do_constant_folding=True, dynamo=False)
    if check:
        import onnxruntime as ort
        s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        rng = np.random.default_rng(0)
        worst = 0.0
        for _ in range(8):
            h = (rng.normal(0, 300, (1, 150))).astype(np.float32)
            with torch.no_grad():
                ref = m(torch.from_numpy(h)).numpy()
            out = s.run(None, {"hall": h})[0]
            worst = max(worst, float(np.abs(out - ref).max() / (np.abs(ref).max() + 1e-12)))
        if worst > 1e-4:
            raise RuntimeError("ONNX output differs from torch: check unsupported ops / dtype")
    return path
