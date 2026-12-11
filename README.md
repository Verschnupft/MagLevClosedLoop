# MagLevClosedLoop

Closed-loop control of the APM4330 magnetic-levitation planar motor with the thesis pose estimators.

- `maglevctl/`: the controller for the real system (`libmaglevctl.so`, called by the TwinCAT module
  `twincat/NeuralControl.cpp`). Based on the supervisor's template; see [maglevctl/README.md](maglevctl/README.md).
- `trajectory/`: the trajectory planner (`libmlctraj.so`, `include/mlctraj.h`): reference pose, velocity and
  acceleration from a program of targets (`programs/`), limits in `configs/`. Independent of `maglevctl`; the host
  passes its output on with `mlc_set_reference`.
- `simulation/`: runs `maglevctl` (and the trajectory planner) in [MagLevSim](https://github.com/PhilippH18/MagLevSim) (`external/MagLevSim`).
- `checkpoints/`: the thesis networks; `simulation/export_networks.py` turns them into the ONNX files in
  `maglevctl/data/thesis/`.

## Setup and run (Linux or WSL)

```bash
git clone --recurse-submodules https://github.com/Verschnupft/MagLevClosedLoop.git
cd MagLevClosedLoop
export UV_PROJECT_ENVIRONMENT=~/.venvs/maglevctlsim PY=~/.venvs/maglevctlsim/bin/python
(cd simulation && uv sync)
tar -xzf ../maglevctl_student.tar.gz maglevctl/third_party/onnxruntime/lib   # not committed
(cd maglevctl && sh tools/fetch_cuda_headers.sh && make PY=$PY && make PY=$PY test)
(cd trajectory && make)
(cd simulation && $PY export_networks.py)   # checkpoints/ -> maglevctl/data/thesis/*.onnx (needs ../MagLevPoseEstimation)
(cd simulation && $PY run.py && $PY -m pytest)
(cd simulation && $PY run.py --program ../trajectory/programs/t1_lift_hold_land.txt kf_gauss_newton)
(cd maglevctl && make PY=$PY bench)          # cycle times
```

MagLevSim is a private repository; cloning the submodule needs read access.
