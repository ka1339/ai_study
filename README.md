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
The first and last episode graphs are loaded from `generated/episode1.csv` and
`generated/episode150.csv`. The C++ build currently expects LibTorch at
`C:/libtorch`; update `CMAKE_PREFIX_PATH` in `CMakeLists.txt` if needed. CMake
and a compatible C++ compiler must be installed. The GUI loads Windows'
`malgun.ttf` font for Korean text. Both `build/`, `generated/`, and Rust's
`gui/target/` are excluded from Git.
