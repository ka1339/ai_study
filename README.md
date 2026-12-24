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
user-configurable destination coordinates, obstacle count, episode count,
vehicle mass, maximum steering angle, and map seed. Obstacles are regenerated
from a different derived seed in each training episode and kept clear of the
start and goal. The metrics CSV records each episode's map seed and vehicle
properties; reusing a simulation seed reproduces the same map.
The PPO policy observes goal-relative position, speed, longitudinal/lateral
acceleration, yaw rate, vehicle properties, and eight obstacle-distance
sensors. It outputs throttle, brake, and steering. Episodes advance at 0.1
seconds and end at arrival, collision, or 500 steps. Vehicle properties are
varied by ±20% during training to improve policy robustness.
`새 학습 시작` creates a fresh policy. `기존 결과에 추가 학습` loads the
saved policy and optimizer state when available, appends episode metrics with
continuous episode numbers, and updates the saved state. Older policies
without an optimizer checkpoint continue from their weights with a fresh
optimizer.

Driving models and metrics are stored under `generated/driving/` as
`driving_policy.pt`, `driving_optimizer.pt`, and `driving_metrics.csv`. The
live map displays the route, obstacles, destination, speed, acceleration,
gyroscope rate, and control outputs. Collision reporting separates the sum of
per-impact average forces over a simulation step in newtons (N) from
accumulated impulse in newton-seconds (N·s); impulse is the more physically
meaningful cumulative impact measure.

The speed simulations advance every 0.1 seconds. Their charts use a 3-row ×
4-column layout with one graph for each vehicle and checkpoint. All speed axes
and the target-speed control share a 0–240 km/h range, while slower vehicles
remain limited by their configured maximum speed.
The C++ build currently expects LibTorch at
`C:/libtorch`; update `CMAKE_PREFIX_PATH` in `CMakeLists.txt` if needed. CMake
and a compatible C++ compiler must be installed. The GUI loads Windows'
`malgun.ttf` font for Korean text. Both `build/`, `generated/`, and Rust's
`gui/target/` are excluded from Git.
