# LibTorch speed-control training and Rust GUI

The C++ library uses LibTorch to train separate speed-control neural networks
for a compact car, a truck, and a sports car. Each vehicle has different
maximum-speed, engine, and resistance characteristics. Rust calls the library
through its C ABI, and the desktop GUI compares four training checkpoints for
each vehicle in live charts and displays the final training episode.

## Run

```powershell
cargo run --manifest-path gui/Cargo.toml
```

Cargo runs `gui/build.rs`, which configures CMake and builds the C++ shared
library before starting the GUI. The GUI trains each vehicle for 300 episodes
and saves checkpoints after episodes 75, 150, 225, and 300, plus the final
episode CSV under `generated/`. The fixed-size charts use a 4-row × 3-column
layout: one separate graph for each checkpoint (75, 150, 225, and 300 episodes)
and vehicle. Each graph includes target speed, current speed, and acceleration
input; all speed axes and the target-speed control use a shared 0–240 km/h
range. Slower vehicles remain limited by their configured maximum speed. The
simulations advance every 0.1 seconds.
Complete stage data is loaded on startup without retraining. If training data
already exists but stage checkpoints are missing, start training explicitly
with the button. The window provides horizontal and vertical scrolling to
navigate the charts and training history.
The C++ build currently expects LibTorch at
`C:/libtorch`; update `CMAKE_PREFIX_PATH` in `CMakeLists.txt` if needed. CMake
and a compatible C++ compiler must be installed. The GUI loads Windows'
`malgun.ttf` font for Korean text. Both `build/`, `generated/`, and Rust's
`gui/target/` are excluded from Git.
