# LibTorch speed-control example

This C++ program trains a small neural network to control a simulated vehicle's
speed. It uses LibTorch and the `Plotter` utility to save plots and CSV data for
the first and last training episodes.

## Build

Set the LibTorch installation path in `CMakeLists.txt` if it differs from
`C:/libtorch`, then configure and build:

```powershell
cmake -S . -B build
cmake --build build --config Release
```

Run the executable from the project root so its output is written to
`generated/`:

```powershell
.\build\Release\libtorch_test.exe
```

The generated folder contains `episode1.svg`, `episode150.svg`, and their CSV
data files. Both `build/` and `generated/` are excluded from Git.
