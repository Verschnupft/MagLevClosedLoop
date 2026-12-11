# MagLevClosedLoop

Closed-loop control of the APM4330 magnetic-levitation planar motor with the thesis pose estimators.

- `maglevctl/`: `libmaglevctl.so` for the real system, called by the TwinCAT module `twincat/NeuralControl.cpp`. Two
  independent parts: the controller (`include/maglevctl.h`, based on the supervisor's template) and the trajectory
  planner (`include/maglevtraj.h`: reference from a program of targets in `configs/trajectory/`); the host couples
  them with `mlc_set_reference`. See [maglevctl/README.md](maglevctl/README.md).
- `simulation/`: runs `maglevctl` with the trajectory planner in [MagLevSim](https://github.com/PhilippH18/MagLevSim)
  (`external/MagLevSim`): `demo.py` shows the minimal setup; `src/maglevctlsim/loop.py` is the host.
- Thesis networks: the ONNX files in `maglevctl/data/thesis/` (exported in MagLevPoseEstimation,
  `scripts/export_maglevctl_onnx.py`).

## Setup and run (Linux or WSL)

```bash
git clone --recurse-submodules https://github.com/Verschnupft/MagLevClosedLoop.git
cd MagLevClosedLoop
export UV_PROJECT_ENVIRONMENT=~/.venvs/maglevctlsim PY=~/.venvs/maglevctlsim/bin/python
(cd simulation && uv sync)
tar -xzf ../maglevctl_student.tar.gz maglevctl/third_party/onnxruntime/lib   # not committed
(cd maglevctl && sh tools/fetch_cuda_headers.sh && make PY=$PY && make PY=$PY test)
(cd simulation && $PY demo.py && $PY -m pytest)
(cd maglevctl && make PY=$PY bench)          # cycle times
```

MagLevSim is a private repository; cloning the submodule needs read access.
