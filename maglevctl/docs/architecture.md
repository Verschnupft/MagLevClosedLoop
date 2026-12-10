# maglevctl architecture

`mlc_cycle` runs one 250 µs cycle. Drive safety is fixed code: overheat check and CoE state machine before, slew
limit, coil cap and power limit after. Everything in between is a stage: an abstract class in `src/stages.hpp`.
`mlc_create` builds the implementation named in the config (`[<stage>] name = ...`, `src/factory.cpp`).
A new method is a new implementation of a stage plus its name in the factory.

## Control loop

```mermaid
block-beta
    columns 9
    SEQ["Sequence"] space SUM(("Σ")) space CTL["Controller"] space ACT["Actuation"] space PM["Planar motor"]
    space:9
    space space space space FIL["Pose filter"] space EST["Pose estimator"] space CMP["Compensation"]
    SEQ -- "p_ref" --> SUM
    SUM --> CTL
    CTL -- "W" --> ACT
    ACT -- "i_dq" --> PM
    PM -- "y" --> CMP
    CMP -- "y_c" --> EST
    EST -- "z" --> FIL
    FIL -- "− p̂, v̂" --> SUM
```

`y`: Hall values; `y_c`: Hall values without the coil field; `z`: pose estimate of one frame; `p̂, v̂`: filtered
pose and velocity; `W`: wrench; `i_dq`: coil currents. The Kalman filter also gets the commanded wrench, the
compensation the command that drives the coils.

## One cycle

```mermaid
flowchart TD
    IN([Hall values, drive status, last command]) --> SAFE{"Overheat? Drives enabled?<br/>(fixed)"}
    SAFE -- overheat --> ZERO[zero current, restart the stages] --> OUT
    SAFE -- ok --> CMP[Compensation] --> POSE[Pose estimation] --> SEQ[Sequence]
    SEQ -- no control --> ZERO2[zero current] --> OUT
    SEQ -- control --> CTL[Controller] --> ACT[Actuation] --> LIM["Drive limits (fixed)"] --> OUT([coil command, pose, reference])
```

## Stages

```mermaid
classDiagram
    direction LR
    class Stages
    class Compensation {
        <<interface>>
    }
    class PoseEstimation {
        <<interface>>
    }
    class Sequence {
        <<interface>>
    }
    class Controller {
        <<interface>>
    }
    class Actuation {
        <<interface>>
    }
    class SensorSelection {
        <<interface>>
    }
    class PoseEstimator {
        <<interface>>
    }
    class PoseFilter {
        <<interface>>
    }
    Stages *-- Compensation
    Stages *-- PoseEstimation
    Stages *-- Sequence
    Stages *-- Controller
    Stages *-- Actuation
    PoseEstimation ..> PoseEstimator
    PoseEstimation ..> PoseFilter
    PoseEstimator o-- SensorSelection
```

A pose estimation is either self-contained (the template's Gauss-Newton fit with its own filter) or a pose estimator
with a pose filter. A pose estimator gets its sensor selection; networks need the one they were trained on.
The sequence gives the reference; a trajectory program plans it with a motion profile, which the host can also use
alone (`mlc_motion_*`).
