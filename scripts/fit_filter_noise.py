"""Fit the Kalman noise covariances Q (process) and R (measurement) offline on `data/filter_fit` and compare them.

Usage: python scripts/fit_filter_noise.py [estimator]   (default: neural)

R is the residual standard deviation of the raw estimator output (hover data). Q is the PSD of the white jerk of the
constant-acceleration model, fitted per axis by grid search over rollouts of the filter on the recorded estimates.
The cost is the normalized squared error of position and velocity against the true pose (`pv`), or of position only (`p`).
Everything runs on recorded data; no simulator is needed. Axes are independent, so they are fitted in one batch.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

from maglevclosedloop.config import KalmanConfig

DATA = Path(__file__).resolve().parents[1] / "data" / "filter_fit"
SI = np.array([1e-3] * 3 + [math.pi / 180.0] * 3)
AXES = ("x", "y", "z", "roll", "pitch", "yaw")
SETTLE = 200  # samples ignored in the cost after the start
LOG10_GRID = np.arange(-6.0, 12.01, 0.5)


def load(estimator: str, group: str) -> list[dict]:
  """`group`: 'open' or 'seed<k>' (closed loop)."""
  runs = []
  for path in sorted(DATA.glob(f"{estimator}_*.npz")):
    d = np.load(path)
    is_open = "openloop" in path.stem
    if (group == "open") != is_open or (group.startswith("seed") and not path.stem.endswith(group)):
      continue
    truth = d["true_pose"].astype(np.float64) * SI
    z = d["estimated_pose"].astype(np.float64) * SI
    runs.append({"name": path.stem, "z": z, "truth": truth, "dt": float(d["dt_s"])})
  return runs


def central_velocity(x: np.ndarray, dt: float) -> np.ndarray:
  v = np.zeros_like(x)
  v[1:-1] = (x[2:] - x[:-2]) / (2 * dt)
  return v


def rollout(z: np.ndarray, q: np.ndarray, r: np.ndarray, dt: float, base: KalmanConfig):
  """CA filter, one filter per candidate and axis. z `(N, 6)`, q `(C, 6)`, r `(6,)` variances. Returns pos, vel `(N, C, 6)`."""
  t = dt
  f = np.array([[1, t, t * t / 2], [0, 1, t], [0, 0, 1]])
  q0 = np.array([[t**5 / 20, t**4 / 8, t**3 / 6], [t**4 / 8, t**3 / 3, t**2 / 2], [t**3 / 6, t**2 / 2, t]])
  qm = q[..., None, None] * q0
  c = len(q)
  x = np.zeros((c, 6, 3))
  x[..., 0] = z[0]
  p = np.zeros((c, 6, 3, 3))
  p[..., 0, 0] = r
  p[..., 1, 1] = np.array(base.initial_rate_std) ** 2
  p[..., 2, 2] = np.array(base.initial_acceleration_std) ** 2
  pos, vel = np.empty((len(z), c, 6)), np.empty((len(z), c, 6))
  pos[0], vel[0] = x[..., 0], x[..., 1]
  eye = np.eye(3)
  for k in range(1, len(z)):
    x = x @ f.T
    p = f @ p @ f.T + qm
    gain = p[..., 0] / (p[..., 0, 0] + r)[..., None]
    x = x + gain * (z[k] - x[..., 0])[..., None]
    a = eye - gain[..., None] * eye[0]
    p = a @ p @ a.swapaxes(-1, -2) + r[..., None, None] * gain[..., None] * gain[..., None, :]
    pos[k], vel[k] = x[..., 0], x[..., 1]
  return pos, vel


def errors(runs: list[dict], q: np.ndarray, r: np.ndarray, base: KalmanConfig):
  """Squared position and velocity error summed over samples, `(C, 6)` each, and the sample count."""
  sse_p, sse_v, n = 0.0, 0.0, 0
  for run in runs:
    pos, vel = rollout(run["z"], q, r, run["dt"], base)
    truth, truth_v = run["truth"], central_velocity(run["truth"], run["dt"])
    sl = slice(SETTLE, -1)
    sse_p = sse_p + ((pos[sl] - truth[sl, None]) ** 2).sum(0)
    sse_v = sse_v + ((vel[sl] - truth_v[sl, None]) ** 2).sum(0)
    n += len(truth[sl])
  return sse_p, sse_v, n


def cost(runs, q, r, dt, base, kind):
  sse_p, sse_v, n = errors(runs, q, r, base)
  j = sse_p / n / r  # (position error / sigma)^2
  if kind == "pv":
    j = j + sse_v / n / (2 * r / dt**2)  # (velocity error / sigma of a finite difference)^2
  return j


def fit_q(runs, r, base, kind="pv", dt=1 / 4000) -> np.ndarray:
  """Per-axis Q by a coarse and a fine log10 grid search."""
  coarse = cost(runs, 10.0 ** LOG10_GRID[:, None] * np.ones(6), r, dt, base, kind)
  best = LOG10_GRID[coarse.argmin(0)]
  fine_offsets = np.arange(-0.5, 0.501, 0.1)
  fine = cost(runs, 10.0 ** (best[None] + fine_offsets[:, None]), r, dt, base, kind)
  return 10.0 ** (best + fine_offsets[fine.argmin(0)])


def moment_q(runs: list[dict]) -> np.ndarray:
  """White-jerk PSD from the true motion: var(third difference) / dt^5 (no filter rollout)."""
  d3 = np.concatenate([np.diff(run["truth"], 3, axis=0)[SETTLE:] for run in runs])
  return (d3**2).mean(0) / runs[0]["dt"] ** 5


def residual_std(runs: list[dict]) -> np.ndarray:
  res = np.concatenate([(run["z"] - run["truth"])[SETTLE:] for run in runs])
  return res.std(0)


def evaluate(runs, q, r, base) -> dict:
  sse_p, sse_v, n = errors(runs, q[None], r, base)
  return {"pos": np.sqrt(sse_p[0] / n), "vel": np.sqrt(sse_v[0] / n)}


def main(estimator: str = "neural") -> None:
  base = KalmanConfig()
  open_runs = load(estimator, "open")
  train = load(estimator, "seed0")
  test = load(estimator, "seed1")
  assert open_runs and train, "run the generate_* scripts first"
  dt = open_runs[0]["dt"]

  hover = [r for r in train if "hover" in r["name"]]
  sigma = {"config": np.array(base.measurement_std), "hover (closed loop)": residual_std(hover),
           "open loop": residual_std(open_runs)}
  moving = [r for r in train if "hover" not in r["name"]]
  sigma["moving (closed loop)"] = residual_std(moving)
  print("R: measurement std per axis (mm or deg)")
  unit = 1 / SI
  for name, s in sigma.items():
    print(f"  {name:22s}", " ".join(f"{v * u:8.4f}" for v, u in zip(s, unit)))
  lag1 = np.mean([(np.corrcoef((r["z"] - r["truth"])[SETTLE:-1, i], (r["z"] - r["truth"])[SETTLE + 1:, i])[0, 1])
                  for r in hover for i in range(6)])
  print(f"  lag-1 autocorrelation of the hover residual (white = 0): {lag1:.3f}")

  r_var = sigma["hover (closed loop)"] ** 2
  candidates = {
    "default psd (open-loop tuned)": np.array(base.process_psd),
    "fit on open loop (pv)": fit_q(open_runs, r_var, base, "pv", dt),
    "fit on open loop (p only)": fit_q(open_runs, r_var, base, "p", dt),
    "fit on closed loop (pv)": fit_q(train, r_var, base, "pv", dt),
    "fit on closed loop (p only)": fit_q(train, r_var, base, "p", dt),
    "moment of true jerk (closed)": moment_q(moving),
    "moment of true jerk (open)": moment_q(open_runs),
  }
  print("\nQ: jerk PSD per axis (log10, SI units)")
  for name, q in candidates.items():
    print(f"  {name:32s}", " ".join(f"{v:7.2f}" for v in np.log10(q)))

  print("\nHeld-out evaluation: position RMSE (mm/deg) | velocity RMSE (mm/s, deg/s) per axis")
  for label, runs in (("closed loop seed 1", test or train), ("open loop", open_runs)):
    print(f" data: {label}")
    raw = np.sqrt(np.mean(np.concatenate([(r["z"] - r["truth"])[SETTLE:] ** 2 for r in runs]), 0))
    print(f"  {'raw estimator':32s} pos", " ".join(f"{v * u:7.4f}" for v, u in zip(raw, unit)))
    for name, q in candidates.items():
      m = evaluate(runs, q, r_var, base)
      print(f"  {name:32s} pos", " ".join(f"{v * u:7.4f}" for v, u in zip(m["pos"], unit)), "| vel",
            " ".join(f"{v * u:8.2f}" for v, u in zip(m["vel"], unit)))

  print("\nLeave one scenario out (closed loop, pv fit): velocity RMSE on the held-out scenario vs. fit on all")
  names = sorted({r["name"].split("_", 1)[1].rsplit("_seed", 1)[0] for r in train} - {"hover"})
  for scenario in names:
    held = [r for r in train if r["name"].split("_", 1)[1].rsplit("_seed", 1)[0] == scenario]
    rest = [r for r in train if r not in held and "hover" not in r["name"]]
    q_loo = fit_q(rest, r_var, base, "pv", dt)
    q_all = candidates["fit on closed loop (pv)"]
    v_loo = evaluate(held, q_loo, r_var, base)["vel"] * unit
    v_all = evaluate(held, q_all, r_var, base)["vel"] * unit
    print(f"  {scenario:10s} loo", " ".join(f"{v:8.2f}" for v in v_loo), "| all", " ".join(f"{v:8.2f}" for v in v_all))

  out = {name: q.tolist() for name, q in candidates.items()}
  out["measurement_std_hover_m_rad"] = sigma["hover (closed loop)"].tolist()
  (DATA / f"fit_{estimator}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
  main(*sys.argv[1:2])
