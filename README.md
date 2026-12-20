# LibTorch speed-control training and Rust GUI

The C++ library uses LibTorch to train a small neural network that controls a
simulated vehicle's speed. Rust calls its C ABI directly, and the library writes
CSV data for the first and last training episodes. The Rust desktop GUI displays
those results.

## Run

```powershell
cargo run --manifest-path gui/Cargo.toml
```

Cargo runs `gui/build.rs`, which configures CMake and builds the C++ shared
library before starting the GUI. When the GUI opens, Rust calls the C++ training
function through FFI; training progress and errors are reported in the window.
The trainer runs 300 episodes and saves model weights after episodes 25, 75,
150, and 300 as `generated/model_episode25.pt`, `generated/model_episode75.pt`,
`generated/model_episode150.pt`, and `generated/model_episode300.pt`. The GUI
compares all four models against the same target speed. Each graph advances the
vehicle simulation every 0.1 seconds and shows the latest 300 samples. Changing
the target speed preserves the current vehicle speed and history, then
continues control toward the new target. Training records for episodes 25 and
300 are saved as `generated/episode25.csv` and `generated/episode300.csv`. The
C++ build currently expects LibTorch at
`C:/libtorch`; update `CMAKE_PREFIX_PATH` in `CMakeLists.txt` if needed. CMake
and a compatible C++ compiler must be installed. The GUI loads Windows'
`malgun.ttf` font for Korean text. Both `build/`, `generated/`, and Rust's
`gui/target/` are excluded from Git.
