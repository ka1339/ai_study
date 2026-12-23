# LibTorch speed-control training and Rust GUI

The C++ library uses LibTorch to train separate speed-control neural networks
for a compact car, a truck, and a sports car. Each vehicle has different
maximum-speed, engine, braking, and resistance characteristics. Rust calls the
library through its C ABI, and the desktop GUI compares four training
checkpoints for each vehicle in live charts and displays the final training
episode.

The Rust GUI is split by responsibility under `gui/src`: `app.rs` owns the
application state and UI, `trainer.rs` handles the C ABI, `data.rs` loads
training results, `charts.rs` renders graphs, and `config.rs`, `inference.rs`,
and `font.rs` hold shared configuration, live inference state, and font setup.

## Run

```powershell
cargo run --manifest-path gui/Cargo.toml
```

Cargo runs `gui/build.rs`, which configures CMake and builds the C++ shared
library before starting the GUI. The GUI trains each vehicle for 300 episodes
and saves checkpoints after episodes 75, 150, 225, and 300, plus the final
episode CSV under `generated/`. Each vehicle learns throttle and brake controls;
training changes the target speed midway through episodes so the model learns
to slow down as well as accelerate. The fixed-size charts use a 3-row ×
4-column layout with one graph for each vehicle and checkpoint (75, 150, 225,
and 300 episodes). Each graph includes target speed, current speed, throttle,
and brake inputs. All speed axes and the target-speed control share a 0–240
km/h range, while slower vehicles remain limited by their configured maximum
speed. The simulations advance every 0.1 seconds.
Complete stage data is loaded on startup without retraining. If training data
already exists but stage checkpoints are missing, start training explicitly
with the button. The window provides horizontal and vertical scrolling to
navigate the charts and training history.
The C++ build currently expects LibTorch at
`C:/libtorch`; update `CMAKE_PREFIX_PATH` in `CMakeLists.txt` if needed. CMake
and a compatible C++ compiler must be installed. The GUI loads Windows'
`malgun.ttf` font for Korean text. Both `build/`, `generated/`, and Rust's
`gui/target/` are excluded from Git.
