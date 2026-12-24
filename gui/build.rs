use std::path::PathBuf;
use std::process::Command;

fn main() {
    let project_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("GUI directory must be inside the project")
        .to_path_buf();
    let build_dir = project_dir.join("build");
    let project_dir_arg = project_dir.to_string_lossy().into_owned();
    let build_dir_arg = build_dir.to_string_lossy().into_owned();

    let configure = Command::new("cmake")
        .args(["-S", &project_dir_arg, "-B", &build_dir_arg])
        .status()
        .unwrap_or_else(|error| panic!("Could not start CMake: {error}"));
    if !configure.success() {
        panic!("CMake configuration failed for the C++ LibTorch trainer.");
    }

    let build = Command::new("cmake")
        .args([
            "--build",
            &build_dir_arg,
            "--config",
            "Release",
            "--target",
            "speed_trainer",
        ])
        .status()
        .unwrap_or_else(|error| panic!("Could not start CMake: {error}"));
    if !build.success() {
        panic!("Could not build the C++ LibTorch trainer.");
    }

    println!(
        "cargo:rerun-if-changed={}",
        project_dir.join("CMakeLists.txt").display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        project_dir.join("trainer.cpp").display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        project_dir.join("driving.cpp").display()
    );
}
