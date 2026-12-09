# MagLevClosedLoop

Minimal closed-loop control of the [MagLevSim](https://github.com/PhilippH18/MagLevSim) magnetic-levitation planar motor.

The control logic is C++ in [cpp/](cpp/) (library `maglevcontrol`), so that the same code can run on the real system.
The loop is built from exchangeable stages: coil-field compensation, pose estimation, motion filter, controller,
and actuation (wrench to coil currents). A small Python adapter connects the C++ loop to the simulator.
See [docs/architecture.md](docs/architecture.md); the estimators of the thesis and their status are in
[docs/estimators.md](docs/estimators.md).

## Setup

```bash
git clone --recurse-submodules https://github.com/Verschnupft/MagLevClosedLoop.git
cd MagLevClosedLoop/python
uv sync
```

MagLevSim is a private repository; cloning the submodule needs read access.
The C++ library needs a C++20 compiler on `PATH` (tested: MinGW-w64 GCC 15.1). CMake and Ninja come with `uv sync`.
The Python adapter builds `cpp/build/` on first use and rebuilds changed sources.

## Run

Edit `CONFIG` in [python/run.py](python/run.py) (grid size, initial pose, setpoints, duration, estimator from [docs/estimators.md](docs/estimators.md)), then, in `python/`:

```bash
.venv/Scripts/python run.py
```

## Tests

In `python/`:

```bash
.venv/Scripts/python -m pytest
```

## maglevctl in the simulation (WSL)

`maglevctl/` is the supervisor's controller for the hardware (`libmaglevctl.so`, called by the TwinCAT module
`twincat/NeuralControl.cpp`), copied unchanged except `src/wrench_to_currents.cpp` (port of `HalbachDqActuation`,
ignores yaw). `simulation/` runs it in MagLevSim. Both are Linux code: build and run them in WSL, from the repository
root:

```bash
export UV_PROJECT_ENVIRONMENT=~/.venvs/maglevctlsim PY=~/.venvs/maglevctlsim/bin/python
(cd simulation && uv sync)
tar -xzf ../maglevctl_student.tar.gz maglevctl/third_party/onnxruntime/lib   # not committed
(cd maglevctl && sh tools/fetch_cuda_headers.sh && make PY=$PY && make PY=$PY test)
(cd simulation && $PY run.py && $PY -m pytest)
```

## C++ library without Python

```bash
cmake -S cpp -B cpp/build -G Ninja
cmake --build cpp/build
```

`libmaglevcontrol.a` holds the stage classes (headers in `cpp/include/maglevcontrol/`).
`maglevcontrol.dll` (or `.so`) exposes the C interface `c_api.h`.
