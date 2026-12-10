"""Python bindings for libmaglevctl.so: run the controller in a simulation.

    import maglevctl
    ctl = maglevctl.Controller("configs/apm4330.ini")
    r = ctl.cycle(hall)                   # one 4 kHz cycle; hall: 150 raw Hall increments per tile (ctl.tiles)
    hall = my_sim.step(r.d, r.q, r.phi)   # the coil command -> the next Hall frame
    ctl.network_infer(x)                  # the configured pose network once (150 of one tile -> 8)
    ctl.sequence_done()                   # [sequence] name = program has ended
    m = maglevctl.Motion(v, a, j, pose)   # the motion profile alone: m.move_to(target), m.step(dt)

The library is found at ../../build/libmaglevctl.so (relative to this file) or at $MAGLEVCTL_LIB.
"""
import ctypes as C
import os
from pathlib import Path

import numpy as np

STATUS_ENABLED = 4135
_P = C.POINTER


def _library(lib=None):
    path = lib or os.environ.get("MAGLEVCTL_LIB") or Path(__file__).resolve().parents[2] / "build" / "libmaglevctl.so"
    return C.CDLL(str(path))


class _TcInput(C.Structure):
    _fields_ = [("hall_sens", _P(C.c_int16)), ("temps", _P(C.c_int32)), ("statusflag", _P(C.c_int32)),
                ("psu_input_time_to_shutdown_ms", _P(C.c_float))]


class _TcOutput(C.Structure):
    _fields_ = [("d", _P(C.c_int16)), ("q", _P(C.c_int16)), ("phi", _P(C.c_uint16)), ("alphabeta", _P(C.c_int32)),
                ("controlword", _P(C.c_int32))]


class _TcInfo(C.Structure):
    _fields_ = [("pos", C.c_float * 6), ("setpos", C.c_float * 6), ("m_counter", C.c_uint64)]


class Result:
    """One cycle: the output data area (d, q, phi: 24 per tile; alphabeta: 48 per tile; controlword: 1 per tile) and
    the info data area (pos, setpos, m_counter)."""

    def __init__(self, o, info):
        self.d, self.q, self.phi, self.alphabeta, self.controlword = (a.copy() for a in o)
        self.pos = np.frombuffer(info.pos, np.float32).copy()
        self.setpos = np.frombuffer(info.setpos, np.float32).copy()
        self.m_counter = info.m_counter


class Controller:
    def __init__(self, config, lib=None, overrides=None):
        """overrides: config text read after the file (e.g. "[compensation]\nname = none\n")."""
        self._lib = _library(lib)
        self._lib.mlc_create.restype = C.c_void_p
        self._lib.mlc_create.argtypes = [C.c_char_p, C.c_char_p, C.c_int]
        self._lib.mlc_create_with.restype = C.c_void_p
        self._lib.mlc_create_with.argtypes = [C.c_char_p, C.c_char_p, C.c_char_p, C.c_int]
        self._lib.mlc_destroy.argtypes = [C.c_void_p]
        self._lib.mlc_cycle.argtypes = [C.c_void_p, C.POINTER(_TcInput), C.POINTER(_TcOutput), C.POINTER(_TcInfo)]
        self._lib.mlc_network_infer.argtypes = [C.c_void_p, C.POINTER(C.c_float), C.POINTER(C.c_float)]
        self._lib.mlc_last_error.restype = C.c_char_p
        self._lib.mlc_last_error.argtypes = [C.c_void_p]
        self._lib.mlc_tiles.argtypes = [C.c_void_p]
        self._lib.mlc_sequence_done.argtypes = [C.c_void_p]
        err = C.create_string_buffer(1024)
        if overrides:
            self._h = self._lib.mlc_create_with(str(config).encode(), overrides.encode(), err, len(err))
        else:
            self._h = self._lib.mlc_create(str(config).encode(), err, len(err))
        if not self._h:
            raise RuntimeError(f"maglevctl: {err.value.decode()}")
        self.tiles = n = self._lib.mlc_tiles(self._h)
        # the data areas, n tiles; _o (the output) is also an input: the command applied now
        self._i = [np.zeros(150 * n, np.int16), np.zeros(6 * n, np.int32), np.zeros(n, np.int32), np.zeros(n, np.float32)]
        self._o = [np.zeros(24 * n, np.int16), np.zeros(24 * n, np.int16), np.zeros(24 * n, np.uint16),
                   np.zeros(48 * n, np.int32), np.zeros(n, np.int32)]
        self._in = _TcInput(*(a.ctypes.data_as(t) for a, (_, t) in zip(self._i, _TcInput._fields_)))
        self._out = _TcOutput(*(a.ctypes.data_as(t) for a, (_, t) in zip(self._o, _TcOutput._fields_)))
        self._info = _TcInfo()

    def cycle(self, hall, statusflag=STATUS_ENABLED, temps=300, psu_time_to_shutdown_ms=10000.0):
        """One cycle. hall: 150 raw Hall increments per tile, tile after tile. statusflag / psu_time_to_shutdown_ms:
        one value or one per tile; temps: one value or 6 per tile. Defaults: drives enabled, cool, 240 W limit."""
        self._i[0][:] = np.asarray(hall).round()
        self._i[1][:] = temps
        self._i[2][:] = statusflag
        self._i[3][:] = psu_time_to_shutdown_ms
        if self._lib.mlc_cycle(self._h, C.byref(self._in), C.byref(self._out), C.byref(self._info)) != 0:
            raise RuntimeError(f"maglevctl: {self._lib.mlc_last_error(self._h).decode()}")
        return Result(self._o, self._info)

    def network_infer(self, x):
        """The configured pose network on 150 Hall values -> 8 outputs, through the configured backend."""
        a = np.ascontiguousarray(x, np.float32).reshape(150)
        out = np.zeros(8, np.float32)
        f = C.POINTER(C.c_float)
        if self._lib.mlc_network_infer(self._h, a.ctypes.data_as(f), out.ctypes.data_as(f)) < 0:
            raise RuntimeError(f"maglevctl: {self._lib.mlc_last_error(self._h).decode()}")
        return out

    def sequence_done(self):
        """True once a finite sequence ([sequence] name = program) has ended."""
        return self._lib.mlc_sequence_done(self._h) == 1

    def close(self):
        if getattr(self, "_h", None):
            self._lib.mlc_destroy(self._h)
            self._h = None

    def __del__(self):
        self.close()


class Motion:
    """The motion profile alone (mlc_motion_*): 6 limits each (mm, deg per s, s^2, s^3), start pose (mm, deg)."""

    def __init__(self, max_velocity, max_acceleration, max_jerk, pose, lib=None):
        self._lib = _library(lib)
        d6 = C.POINTER(C.c_double)
        self._lib.mlc_motion_create.restype = C.c_void_p
        self._lib.mlc_motion_create.argtypes = [d6, d6, d6, d6, C.c_char_p, C.c_int]
        self._lib.mlc_motion_destroy.argtypes = [C.c_void_p]
        self._lib.mlc_motion_move_to.argtypes = [C.c_void_p, d6]
        self._lib.mlc_motion_step.argtypes = [C.c_void_p, C.c_double, d6, d6, d6]
        args = [np.ascontiguousarray(a, np.float64) for a in (max_velocity, max_acceleration, max_jerk, pose)]
        err = C.create_string_buffer(256)
        self._h = self._lib.mlc_motion_create(*(a.ctypes.data_as(d6) for a in args), err, len(err))
        if not self._h:
            raise RuntimeError(f"maglevctl: {err.value.decode()}")
        self._out = [np.zeros(6) for _ in range(3)]

    def move_to(self, target):
        """False while a move still runs."""
        t = np.ascontiguousarray(target, np.float64)
        return self._lib.mlc_motion_move_to(self._h, t.ctypes.data_as(C.POINTER(C.c_double))) == 0

    def step(self, dt):
        """Advances by dt (s). Returns (moving, pose, velocity, acceleration)."""
        d6 = C.POINTER(C.c_double)
        moving = self._lib.mlc_motion_step(self._h, dt, *(a.ctypes.data_as(d6) for a in self._out))
        return moving == 1, *(a.copy() for a in self._out)

    def __del__(self):
        if getattr(self, "_h", None):
            self._lib.mlc_motion_destroy(self._h)
            self._h = None
