# Architecture overview

This page shows only the central parts: the loop and the stage interfaces.
Concrete implementations, configuration, and details are in [architecture.md](architecture.md).

## The loop

```mermaid
flowchart LR
  SIM[("Plant<br/>MagLevSim or hardware")]
  REF[Reference]
  CMP[CoilFieldCompensation]
  EST[PoseEstimator]
  MOT[MotionFilter]
  CTL[Controller]
  ACT[Actuation]

  SIM -- "Hall counts, coil currents" --> CMP
  CMP -- "mover-only Hall counts" --> EST
  EST -- "pose estimate" --> MOT
  MOT -- "pose, velocity" --> CTL
  REF -- "reference pose" --> CTL
  CTL -- "wrench" --> ACT
  MOT -- "pose" --> ACT
  ACT -- "coil command" --> SIM
```

The stages are C++ classes (`cpp/`). `ControlLoop` (`control_loop.hpp`) is the API for the host:
`init` takes the five stages once (dependency injection, two-phase set-up), then `step` runs one cycle from Hall data to coil command.
Each stage derives from one abstract class in `interfaces.hpp`. No stage knows another concrete stage.
In the simulation, the Python class `ClosedLoop` (`loop.py`) steps MagLevSim and the C++ loop; it is the only class that calls the simulator.

## Interfaces

```mermaid
classDiagram
  class Reference {
    <<abstract>>
    pose_mmdeg(time_s) Pose
    velocity_mmdeg_per_s(time_s) Axes
  }
  class CoilFieldCompensation {
    <<abstract>>
    compensate(hall_counts, coil_currents_abc, compensated)
  }
  class PoseEstimator {
    <<abstract>>
    estimate(hall_counts, prior_mmdeg, initial_mmdeg) Pose
  }
  class MotionFilter {
    <<abstract>>
    reset(initial_pose_mmdeg)
    predict() Pose
    update(pose_mmdeg) pose, velocity
  }
  class Controller {
    <<abstract>>
    reset()
    compute(pose_mmdeg, velocity, reference_mmdeg, reference_velocity, achieved_wrench) Wrench
  }
  class Actuation {
    <<abstract>>
    compute(wrench, pose_mmdeg, command) achieved Wrench
  }
  class ControlLoop {
    init(compensation, estimator, motion_filter, controller, actuation, hall_value_count, initial_pose_mmdeg)
    reset(initial_pose_mmdeg)
    step(hall_counts, coil_currents_abc, reference_mmdeg, reference_velocity, command) CycleResult
  }

  ControlLoop o-- CoilFieldCompensation
  ControlLoop o-- PoseEstimator
  ControlLoop o-- MotionFilter
  ControlLoop o-- Controller
  ControlLoop o-- Actuation
```

| Interface | Task | Input | Output |
|---|---|---|---|
| `Reference` | Give the desired pose | time `s` | pose `(6,)` |
| `CoilFieldCompensation` | Remove the stator coil field from the Hall data | Hall counts `(T,50,3)`, coil currents `(T,24,3)` | Hall counts `(T,50,3)` |
| `PoseEstimator` | Compute the mover pose from Hall data | Hall counts `(T,50,3)`, prior pose, prediction | pose `(6,)` |
| `MotionFilter` | Smooth the pose and give the velocity | pose `(6,)` | pose `(6,)`, velocity `(6,)` |
| `Controller` | Compute the wrench that follows the reference | pose, velocity, reference pose, achieved wrench | wrench `(6,)` |
| `Actuation` | Convert the wrench to coil commands | wrench `(6,)`, pose `(6,)` | command `(T,24,3)`, achieved wrench `(6,)` |

`T` is the tile count. Poses are `[x_mm, y_mm, z_mm, roll_deg, pitch_deg, yaw_deg]`.
Wrench is `[Fx, Fy, Fz, Tx, Ty, Tz]`. Command is `[d_incr, q_incr, electrical_angle_rad]` per coil.

## Exchange a stage

1. Write a C++ class that derives from the interface.
2. Expose it in `c_api.h` and `native.py`.
   On the hardware, create it in the host and pass it to `ControlLoop::init`.
3. Construct `ClosedLoop` with it, or change the wiring in `factory.build_closed_loop`.
