"""Reads the cycle logs of libmaglevctl (*.mlclog, mlc_log_start): one record per 4 kHz cycle.

    import maglevlog
    header, log = maglevlog.load("maglevctl/logs/20261216_140000_apm4330.mlclog")
    log["cycle_us"], log["pos"][:, 2], log["hall_raw"]     # NumPy arrays, one row per cycle
    header["active"], header["program"]                    # estimator, filter, controller ...; trajectory program
    header["config_text"], header["program_text"]          # the files as they were at the start

Command line (from maglevctl/python): python -m maglevlog <file> [--csv out.csv] [--every N]

Fields per cycle (per-tile fields: tile after tile):
  cycle           cycles since the log started (a gap: dropped records)
  t_ns            start of the cycle, CLOCK_MONOTONIC; its differences are the real cycle period
  cycle_us        duration of mlc_cycle; comp_us, est_us, ctrl_us: its parts stator-field compensation, pose estimation,
                  controller + coil currents (0: part not run, e.g. overheat)
  dropped         records dropped so far (the disk was too slow)
  rc, state       return value of mlc_cycle, mlc_state (STATES)
  m_counter, enabled_cycles    cycle counters of the CoE state machine and of the start-up
  hall_raw        150 per tile, raw Hall increments [By, Bx, Bz] per sensor; hall: minus the coils' field
  temps, statusflag, psu_ms    the other inputs
  pose_raw        pose before the filter (x, y, z mm, roll, pitch, yaw deg); NaN: none (always for the template estimator)
  pos, vel, omega estimate for the controller: pose (mm, deg), velocity (m/s), angular velocity (rad/s)
  setpos, setvel, setacc       reference (mm, deg; per s, s^2)
  wrench          commanded wrench (N, N m; world frame, about the centre of mass), soft start included
  integral        the controller's integrators (m/s^2, rad/s^2): x, y, z, roll, pitch, yaw, PID about the mover's z axis
  d, q, phi       coil command after slew, coil and power limit: magnitude (575.44 increments per A), enable bit, angle
                  (65536 = 2 pi); alphabeta: the same as [alpha_0, beta_0, ...]; controlword
"""
import json
import struct
from pathlib import Path

import numpy as np

STATES = ("DISABLED", "SETTLING", "RAMP", "READY", "LANDED", "PASSIVE", "OVERHEAT", "ERROR")


def load(path):
    """(header, records). The records are read from disk as they are used; a file still being written can be read."""
    path = Path(path)
    with open(path, "rb") as f:
        if f.read(8) != b"MLCLOG1\n":
            raise ValueError(f"{path} is not a maglevctl log")
        n, = struct.unpack("<I", f.read(4))
        header = json.loads(f.read(n))
    fields = header["fields"]
    dtype = np.dtype({"names": [f[0] for f in fields], "offsets": [f[3] for f in fields],
                      "formats": [f[1] if f[2] == 1 else (f[1], (f[2],)) for f in fields],
                      "itemsize": header["record_bytes"]})
    count = (path.stat().st_size - 12 - n) // dtype.itemsize
    if count == 0:
        return header, np.zeros(0, dtype)
    return header, np.memmap(path, dtype, "r", offset=12 + n, shape=(count,))


def to_csv(records, out, every=1):
    """One row per cycle (every N-th), one column per value: pos_0, pos_1, ..."""
    names = []
    for name in records.dtype.names:
        shape = records.dtype[name].shape
        names += [f"{name}_{i}" for i in range(shape[0])] if shape else [name]
    with open(out, "x") as f:   # never overwrites
        f.write(",".join(names) + "\n")
        for r in records[::every]:
            f.write(",".join(f"{v:.8g}" if isinstance(v, np.floating) else str(v)
                             for name in records.dtype.names for v in np.atleast_1d(r[name])) + "\n")
