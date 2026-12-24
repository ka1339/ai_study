# LibTorch vehicle learning and Rust GUI

The C++ library uses LibTorch to train vehicle-control models. The Rust desktop
GUI provides separate **Speed Learning** and **Vehicle Driving Learning**
tabs. Speed learning trains throttle and brake controllers for a compact car,
a truck, and a sports car. Driving learning trains a PPO policy to reach a
destination while avoiding seeded random obstacles.

The Rust GUI is split by responsibility under `gui/src`: `app.rs` owns the
application tabs and speed-learning state, `driving_ui.rs` owns driving
configuration and map visualization, `trainer.rs` handles the C ABI, `data.rs`
loads speed-learning results, and `charts.rs`, `config.rs`, `inference.rs`, and
`font.rs` hold shared UI support.

## Run

```powershell
cargo run --manifest-path gui/Cargo.toml
```

Cargo runs `gui/build.rs`, which configures CMake and builds the C++ shared
library before starting the GUI. The speed-learning tab retains the existing
300-episode workflow, checkpoints (75, 150, 225, and 300), and vehicle charts.
Complete stage data is loaded on startup without retraining. If training data
already exists but stage checkpoints are missing, start training explicitly
with the button. The window provides horizontal and vertical scrolling to
navigate the charts and training history.

The vehicle-driving tab uses a 100m × 100m map, a fixed start at (8m, 8m), and
user-configurable destination coordinates, maximum obstacle count, episode count,
vehicle mass, maximum steering angle, and map seed. Obstacles are regenerated
from a different derived seed in each training episode and kept clear of the
start and goal. The metrics CSV records each episode's map seed and vehicle
properties; reusing a simulation seed reproduces the same map.
The PPO policy observes goal-relative position, speed, longitudinal/lateral
acceleration, yaw rate, vehicle properties, and eight obstacle-distance
sensors. It outputs a signed forward/reverse drive command, brake, and steering.
Episodes advance at 0.1 seconds and end at arrival, collision, or 500 steps.
The selected vehicle mass
and maximum steering angle stay fixed for every episode. Steering has actuator
lag; a dynamic bicycle model accounts for front/rear tire slip, tire grip,
rolling resistance, and aerodynamic drag. Physics advances in 0.01-second
substeps to detect collisions more reliably. Policies trained with the older
vehicle model should be retrained for best results.
Use `새 단계별 학습 시작` to create a fresh policy and `단계별 학습 이어가기`
to resume its saved stage, optimizer, and validation progress. Resuming requires
the same destination, obstacle maximum, vehicle mass, and steering angle as the
original run. Episode metrics retain every actual result, including failures.
The improved v2 curriculum starts a new run; existing v1 policies and metrics
remain untouched because they were produced by the stagnating training method.

Training progresses automatically through three stages:

1. **Fixed-task mastery:** begin with a short goal and no obstacles, then adapt
   difficulty after 50 non-challenge episodes: raise it at 50% success and lower
   it below 35%. One in ten episodes remains a full configured-task challenge.
   Advance after reaching at least **180/200 (90%)** on fixed-task validation
   maps in **two consecutive evaluations**.
2. **Nearby-map generalization:** train on goals around the configured
   destination and obstacle counts near the configured maximum, while retaining
   some fixed-task episodes. Advance after reaching at least **170/200 (85%)**
   on nearby maps and **170/200 (85%)** on fixed-task maps in **two consecutive
   evaluations**.
3. **Broad-map generalization:** train on destinations across the map and varied
   obstacle counts, retaining fixed-task and long-distance, high-obstacle
   episodes. Complete after reaching at least **180/200 (90%)** on broad maps,
   **40/50 (80%)** on the hard-map subset, and **170/200 (85%)** on fixed-task
   maps in **two consecutive evaluations**.

PPO now gathers eight episodes before each policy update and respects episode
boundaries when calculating advantages. Each rollout also receives A* route
demonstrations; behavior cloning teaches the policy the route-following
controller, and deployed actions combine that controller with a 15% learned
policy residual. Validation therefore measures the actual hybrid driving
system, not an unsupported neural policy by itself. Stage gates are evaluated
every 100 stage episodes and at the end of a requested batch; a failed
evaluation resets the consecutive-pass count. A separate best policy is
evaluated every 24 episodes on 32 fixed maps and kept for simulation, while the
latest policy and optimizer continue training even when a checkpoint score
temporarily drops. This avoids repeatedly undoing learning progress. The
current stage, adaptive difficulty, and its 50-episode success window persist
across resume and cancellation.
The episode request limit is 5,000. Press `학습 중지` to stop either speed or
driving training; driving training saves the policy and completed episodes,
while speed training keeps its completed checkpoints.

The policy can command forward drive or reverse drive, in addition to braking
and steering. Reverse is selected by a negative drive command; the vehicle
slows through zero before its signed longitudinal velocity changes direction.
The GUI labels its start button according to model availability. When a v2
policy exists, starting training initializes a separate v3 policy from the
best/latest v2 weights and starts a fresh optimizer, preserving all v2 files.
Without v2 weights, it clearly starts the forward-and-reverse curriculum from
random initialization; it does not train a separate v2 model first. Each
training episode includes a reverse-start expert demonstration:
the vehicle begins facing away from the route, backs up while steering to
reorient, then brakes to a stop before continuing forward. Reverse demonstrations
are included in behavior-cloning updates. Promotion now also requires at least
80% success on 50 fixed reverse-start map evaluations; checkpoint selection
tracks ordinary and reverse-start maps separately to guard against forgetting.
Use **전진·후진 학습 이어가기** to resume v3.
An action-level safety shield predicts the vehicle's swept path and stopping
distance, limits speed, and brakes before the predicted path reaches an
obstacle or map edge. The click-to-drive simulation detects a stalled vehicle,
tries a short maneuver toward the clearer direction, and replans; recoverable
impacts use the same routine while keeping the simulation active. Training
episodes still terminate on collision and retain their collision penalty.

Driving state is stored under `generated/driving/` as
`driving_policy_stage_v3.pt` (latest training policy),
`driving_best_policy_stage_v3.pt` (policy used for simulation),
`driving_optimizer_stage_v3.pt`, `driving_curriculum_state_v3.csv`, and
`driving_curriculum_metrics_v3.csv`. The metrics CSV includes standard and
reverse-demo success and the number of reverse steps. The previous v2 files
remain available as the warm-start model and are not overwritten. The live map
displays the route, obstacles,
destination, speed, acceleration,
gyroscope rate, and control outputs. Collision reporting separates the sum of
per-impact average forces over a physics substep in newtons (N) from
accumulated impulse in newton-seconds (N·s); impulse is the more physically
meaningful cumulative impact measure.

The third tab, **목표 클릭 주행 예제**, uses the saved PPO policy from the
vehicle-driving tab. Start a simulation, then click anywhere inside the map to
set or change the destination; the car continues from its current position
toward the new goal in real time. Selecting a new goal after an episode ends
restarts the policy from the vehicle's current position.

The speed simulations advance every 0.1 seconds. Their charts use a 3-row ×
4-column layout with one graph for each vehicle and checkpoint. All speed axes
and the target-speed control share a 0–240 km/h range, while slower vehicles
remain limited by their configured maximum speed.
The C++ build currently expects LibTorch at
`C:/libtorch`; update `CMAKE_PREFIX_PATH` in `CMakeLists.txt` if needed. CMake
and a compatible C++ compiler must be installed. The GUI loads Windows'
`malgun.ttf` font for Korean text. Both `build/`, `generated/`, and Rust's
`gui/target/` are excluded from Git.
