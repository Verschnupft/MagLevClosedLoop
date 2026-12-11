"""Python bindings for the trajectory planner in libmaglevctl.so (include/maglevtraj.h, src/trajectory/).

    import maglevtraj
    t = maglevtraj.Trajectory("configs/trajectory/beckhoff_default.ini")
    t.start(pose)                            # the mover at rest, e.g. the estimate when the controller has taken over
    state, pose, vel, acc = t.step(0.00025)  # every cycle; state: AT_REST, MOVING, LANDED

The library is found at ../../build/libmaglevctl.so (relative to this file) or at $MAGLEVCTL_LIB.
"""
import ctypes as C
import os
from pathlib import Path

import numpy as np

AT_REST, MOVING, LANDED = 0, 1, 2
_F6 = C.POINTER(C.c_float)


class Trajectory:
    def __init__(self, config, overrides=None, lib=None):
        """overrides: config text read after the file (e.g. "[program]\nfile = t1.txt\n")."""
        path = lib or os.environ.get("MAGLEVCTL_LIB") or Path(__file__).resolve().parents[2] / "build" / "libmaglevctl.so"
        self._lib = C.CDLL(str(path))
        self._lib.mlt_create_with.restype = C.c_void_p
        self._lib.mlt_create_with.argtypes = [C.c_char_p, C.c_char_p, C.c_char_p, C.c_int]
        self._lib.mlt_destroy.argtypes = [C.c_void_p]
        self._lib.mlt_start.argtypes = [C.c_void_p, _F6]
        self._lib.mlt_step.argtypes = [C.c_void_p, C.c_double, _F6, _F6, _F6]
        self._lib.mlt_move_to.argtypes = [C.c_void_p, _F6]
        err = C.create_string_buffer(1024)
        self._h = self._lib.mlt_create_with(str(config).encode(), overrides.encode() if overrides else None, err,
                                            len(err))
        if not self._h:
            raise RuntimeError(f"maglevtraj: {err.value.decode()}")
        self._out = [np.zeros(6, np.float32) for _ in range(3)]

    def start(self, pose):
        p = np.ascontiguousarray(pose, np.float32)
        self._lib.mlt_start(self._h, p.ctypes.data_as(_F6))

    def step(self, dt=0.00025):
        """Returns (state, pose, velocity, acceleration)."""
        state = self._lib.mlt_step(self._h, dt, *(a.ctypes.data_as(_F6) for a in self._out))
        if state < 0:
            raise RuntimeError("maglevtraj: step before start")
        return state, *(a.copy() for a in self._out)

    def move_to(self, target):
        """False while a move or the program runs."""
        t = np.ascontiguousarray(target, np.float32)
        return self._lib.mlt_move_to(self._h, t.ctypes.data_as(_F6)) == 0

    def close(self):
        if getattr(self, "_h", None):
            self._lib.mlt_destroy(self._h)
            self._h = None

    def __del__(self):
        self.close()
