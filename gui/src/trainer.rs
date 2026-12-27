use crate::config::MODEL_COUNT;
#[cfg(not(windows))]
use libloading::Library;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_void};
use std::path::{Path, PathBuf};
use std::sync::mpsc::Sender;
use std::sync::{Mutex, MutexGuard, OnceLock};

pub(super) enum TrainingEvent {
    Progress(String),
    Finished(Result<TrainingOutcome, String>),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TrainingOutcome {
    Completed,
    Cancelled,
}
pub(super) const SPEED_TRAINING_KIND: i32 = 0;
pub(super) const DRIVING_TRAINING_KIND: i32 = 1;
type TrainingLogCallback = extern "C" fn(*const c_char, *mut c_void);
type SetTrainingCancel = unsafe extern "C" fn(i32, i32) -> i32;
type RunTraining = unsafe extern "C" fn(
    *const c_char,
    TrainingLogCallback,
    *mut c_void,
    *mut c_char,
    usize,
) -> i32;
type LoadSavedModels = unsafe extern "C" fn(*const *const c_char, usize, *mut c_char, usize) -> i32;
type RunSavedModelsStep =
    unsafe extern "C" fn(f32, *mut f32, *mut f32, *mut f32, usize, *mut c_char, usize) -> i32;
#[cfg(test)]
type RunDrivingTraining = unsafe extern "C" fn(
    *const c_char,
    i32,
    i32,
    u32,
    f32,
    f32,
    f32,
    f32,
    i32,
    TrainingLogCallback,
    *mut c_void,
    *mut c_char,
    usize,
) -> i32;
type RunDrivingTrainingWithPhysics = unsafe extern "C" fn(
    *const c_char,
    i32,
    i32,
    u32,
    f32,
    f32,
    *const VehiclePhysics,
    i32,
    TrainingLogCallback,
    *mut c_void,
    *mut c_char,
    usize,
) -> i32;
type LoadDrivingPolicy = unsafe extern "C" fn(*const c_char, *mut c_char, usize) -> i32;
#[cfg(test)]
type StartDrivingSimulation = unsafe extern "C" fn(
    u32,
    i32,
    f32,
    f32,
    f32,
    f32,
    *mut DrivingSnapshot,
    *mut c_char,
    usize,
) -> i32;
type StartDrivingSimulationWithPhysics = unsafe extern "C" fn(
    u32,
    i32,
    f32,
    f32,
    *const VehiclePhysics,
    *mut DrivingSnapshot,
    *mut c_char,
    usize,
) -> i32;
type StepDrivingSimulation = unsafe extern "C" fn(*mut DrivingSnapshot, *mut c_char, usize) -> i32;
type SetDrivingSimulationGoal =
    unsafe extern "C" fn(f32, f32, *mut DrivingSnapshot, *mut c_char, usize) -> i32;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct VehiclePhysics {
    pub(super) mass_kg: f32,
    pub(super) max_steering_degrees: f32,
    pub(super) vehicle_radius_m: f32,
    pub(super) front_axle_distance_m: f32,
    pub(super) rear_axle_distance_m: f32,
    pub(super) steering_time_constant_s: f32,
    pub(super) tire_friction_coefficient: f32,
    pub(super) front_cornering_stiffness_n_rad: f32,
    pub(super) rear_cornering_stiffness_n_rad: f32,
    pub(super) rolling_resistance_coeff: f32,
    pub(super) aero_drag_coeff: f32,
    pub(super) max_drive_force_n: f32,
    pub(super) max_reverse_force_n: f32,
    pub(super) max_brake_force_n: f32,
    pub(super) max_forward_speed_mps: f32,
    pub(super) max_reverse_speed_mps: f32,
}

impl Default for VehiclePhysics {
    fn default() -> Self {
        Self {
            mass_kg: 1500.0,
            max_steering_degrees: 35.0,
            vehicle_radius_m: 1.3,
            front_axle_distance_m: 1.2,
            rear_axle_distance_m: 1.5,
            steering_time_constant_s: 0.18,
            tire_friction_coefficient: 0.9,
            front_cornering_stiffness_n_rad: 65000.0,
            rear_cornering_stiffness_n_rad: 70000.0,
            rolling_resistance_coeff: 0.015,
            aero_drag_coeff: 0.42,
            max_drive_force_n: 6000.0,
            max_reverse_force_n: 3500.0,
            max_brake_force_n: 12000.0,
            max_forward_speed_mps: 30.0,
            max_reverse_speed_mps: 8.0,
        }
    }
}

impl VehiclePhysics {
    pub(super) fn profile_key(&self) -> String {
        let mut hash: u64 = 0xcbf29ce484222325;
        let fields = [
            self.mass_kg,
            self.max_steering_degrees,
            self.vehicle_radius_m,
            self.front_axle_distance_m,
            self.rear_axle_distance_m,
            self.steering_time_constant_s,
            self.tire_friction_coefficient,
            self.front_cornering_stiffness_n_rad,
            self.rear_cornering_stiffness_n_rad,
            self.rolling_resistance_coeff,
            self.aero_drag_coeff,
            self.max_drive_force_n,
            self.max_reverse_force_n,
            self.max_brake_force_n,
            self.max_forward_speed_mps,
            self.max_reverse_speed_mps,
        ];
        for value in fields {
            let quantized = (value * 1000.0).round() as i32;
            for byte in quantized.to_le_bytes() {
                hash ^= u64::from(byte);
                hash = hash.wrapping_mul(0x100000001b3);
            }
        }
        format!(
            "m{:.0}_s{:.0}_r{:.1}_mu{:.2}_{:08x}",
            self.mass_kg,
            self.max_steering_degrees,
            self.vehicle_radius_m,
            self.tire_friction_coefficient,
            (hash & 0xffff_ffff) as u32
        )
        .replace('.', "p")
    }

    pub(super) fn load_from_file(path: &Path) -> Result<Self, String> {
        let contents = std::fs::read_to_string(path)
            .map_err(|error| format!("차량 물성 설정 파일을 읽지 못했습니다: {error}"))?;
        let mut physics = Self::default();
        for line in contents.lines() {
            let Some((key, value)) = line.split_once('=') else {
                continue;
            };
            let parsed = value
                .trim()
                .parse::<f32>()
                .map_err(|error| format!("차량 물성 값 파싱 실패 ({key}): {error}"))?;
            match key.trim() {
                "mass_kg" => physics.mass_kg = parsed,
                "max_steering_degrees" => physics.max_steering_degrees = parsed,
                "vehicle_radius_m" => physics.vehicle_radius_m = parsed,
                "front_axle_distance_m" => physics.front_axle_distance_m = parsed,
                "rear_axle_distance_m" => physics.rear_axle_distance_m = parsed,
                "steering_time_constant_s" => physics.steering_time_constant_s = parsed,
                "tire_friction_coefficient" => physics.tire_friction_coefficient = parsed,
                "front_cornering_stiffness_n_rad" => {
                    physics.front_cornering_stiffness_n_rad = parsed
                }
                "rear_cornering_stiffness_n_rad" => {
                    physics.rear_cornering_stiffness_n_rad = parsed
                }
                "rolling_resistance_coeff" => physics.rolling_resistance_coeff = parsed,
                "aero_drag_coeff" => physics.aero_drag_coeff = parsed,
                "max_drive_force_n" => physics.max_drive_force_n = parsed,
                "max_reverse_force_n" => physics.max_reverse_force_n = parsed,
                "max_brake_force_n" => physics.max_brake_force_n = parsed,
                "max_forward_speed_mps" => physics.max_forward_speed_mps = parsed,
                "max_reverse_speed_mps" => physics.max_reverse_speed_mps = parsed,
                _ => {}
            }
        }
        Ok(physics)
    }

    pub(super) fn summary(&self) -> String {
        format!(
            "질량 {:.0}kg · 조향 {:.1}° · 반경 {:.2}m · 축거 {:.2}m · 마찰 {:.2}",
            self.mass_kg,
            self.max_steering_degrees,
            self.vehicle_radius_m,
            self.front_axle_distance_m + self.rear_axle_distance_m,
            self.tire_friction_coefficient
        )
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct DrivingSnapshot {
    pub(super) x: f32,
    pub(super) y: f32,
    pub(super) heading_rad: f32,
    pub(super) speed_mps: f32,
    pub(super) longitudinal_acceleration_mps2: f32,
    pub(super) lateral_acceleration_mps2: f32,
    pub(super) yaw_rate_rad_s: f32,
    pub(super) goal_x: f32,
    pub(super) goal_y: f32,
    pub(super) throttle: f32,
    pub(super) reverse: f32,
    pub(super) brake: f32,
    pub(super) steering: f32,
    pub(super) collision_force_n: f32,
    pub(super) cumulative_force_n: f32,
    pub(super) cumulative_impulse_ns: f32,
    pub(super) obstacle_count: u32,
    pub(super) steps: u32,
    pub(super) collisions: u32,
    pub(super) done: u32,
    pub(super) success: u32,
    pub(super) obstacle_x: [f32; 64],
    pub(super) obstacle_y: [f32; 64],
    pub(super) obstacle_radius: [f32; 64],
}

impl Default for DrivingSnapshot {
    fn default() -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            heading_rad: 0.0,
            speed_mps: 0.0,
            longitudinal_acceleration_mps2: 0.0,
            lateral_acceleration_mps2: 0.0,
            yaw_rate_rad_s: 0.0,
            goal_x: 0.0,
            goal_y: 0.0,
            throttle: 0.0,
            reverse: 0.0,
            brake: 0.0,
            steering: 0.0,
            collision_force_n: 0.0,
            cumulative_force_n: 0.0,
            cumulative_impulse_ns: 0.0,
            obstacle_count: 0,
            steps: 0,
            collisions: 0,
            done: 0,
            success: 0,
            obstacle_x: [0.0; 64],
            obstacle_y: [0.0; 64],
            obstacle_radius: [0.0; 64],
        }
    }
}

#[cfg(windows)]
type TrainerLibrary = libloading::os::windows::Library;
#[cfg(not(windows))]
type TrainerLibrary = Library;

// Keep LibTorch loaded for the GUI lifetime; unloading its runtime crashes on Windows.
static TRAINER_LIBRARY: OnceLock<Mutex<Option<TrainerLibrary>>> = OnceLock::new();

fn load_trainer_library(
    path: &Path,
) -> Result<MutexGuard<'static, Option<TrainerLibrary>>, String> {
    let library_mutex = TRAINER_LIBRARY.get_or_init(|| Mutex::new(None));
    let mut library = library_mutex
        .lock()
        .map_err(|error| format!("C++ 학습 라이브러리 잠금 실패: {error}"))?;
    if library.is_none() {
        *library = Some(open_trainer_library(path)?);
    }
    Ok(library)
}

fn open_trainer_library(path: &Path) -> Result<TrainerLibrary, String> {
    #[cfg(windows)]
    {
        let flags = libloading::os::windows::LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR
            | libloading::os::windows::LOAD_LIBRARY_SEARCH_DEFAULT_DIRS;
        unsafe { libloading::os::windows::Library::load_with_flags(path, flags) }
            .map_err(|error| format!("C++ 학습 DLL 로드 실패: {error}"))
    }
    #[cfg(not(windows))]
    {
        unsafe { Library::new(path) }
            .map_err(|error| format!("C++ 학습 라이브러리 로드 실패: {error}"))
    }
}

pub(super) fn run_cpp_training(
    library_path: &Path,
    output_dir: &Path,
    sender: &Sender<TrainingEvent>,
) -> Result<TrainingOutcome, String> {
    let run_training = {
        let library = load_trainer_library(library_path)?;
        unsafe {
            library
                .as_ref()
                .expect("trainer library initialized")
                .get::<RunTraining>(b"run_training\0")
                .map(|symbol| *symbol)
        }
        .map_err(|error| format!("C++ 학습 함수 연결 실패: {error}"))?
    };

    let output_path = CString::new(output_dir.to_string_lossy().as_bytes())
        .map_err(|error| format!("결과 경로를 C++에 전달할 수 없습니다: {error}"))?;
    let mut error_buffer = vec![0_i8; 2048];
    let sender_ptr = sender as *const Sender<TrainingEvent> as *mut c_void;
    let result = unsafe {
        run_training(
            output_path.as_ptr(),
            on_training_log,
            sender_ptr,
            error_buffer.as_mut_ptr(),
            error_buffer.len(),
        )
    };
    match result {
        0 => Ok(TrainingOutcome::Completed),
        2 => Ok(TrainingOutcome::Cancelled),
        _ => {
            let error = unsafe { CStr::from_ptr(error_buffer.as_ptr()) }.to_string_lossy();
            if error.is_empty() {
                Err(format!(
                    "C++ 학습 함수가 오류 코드 {result}를 반환했습니다."
                ))
            } else {
                Err(error.into_owned())
            }
        }
    }
}

pub(super) fn set_training_cancel(
    library_path: &Path,
    training_kind: i32,
    cancelled: bool,
) -> Result<(), String> {
    let set_cancel = {
        let library = load_trainer_library(library_path)?;
        unsafe {
            library
                .as_ref()
                .expect("trainer library initialized")
                .get::<SetTrainingCancel>(b"set_training_cancel\0")
                .map(|symbol| *symbol)
        }
        .map_err(|error| format!("학습 중지 함수 연결 실패: {error}"))?
    };
    let result = unsafe { set_cancel(training_kind, i32::from(cancelled)) };
    if result == 0 {
        Ok(())
    } else {
        Err(format!("학습 중지 상태 설정에 실패했습니다: {result}"))
    }
}

#[cfg(test)]
pub(super) fn run_driving_training(
    library_path: &Path,
    output_dir: &Path,
    episodes: i32,
    obstacle_count: i32,
    seed: u32,
    goal_x: f32,
    goal_y: f32,
    mass_kg: f32,
    steering_degrees: f32,
    resume: bool,
    sender: &Sender<TrainingEvent>,
) -> Result<TrainingOutcome, String> {
    let run_training = {
        let library = load_trainer_library(library_path)?;
        unsafe {
            library
                .as_ref()
                .expect("trainer library initialized")
                .get::<RunDrivingTraining>(b"run_driving_training\0")
                .map(|symbol| *symbol)
        }
        .map_err(|error| format!("주행 학습 함수 연결 실패: {error}"))?
    };

    let output_path = path_to_c_string(output_dir)?;
    let mut error_buffer = vec![0_i8; 2048];
    let sender_ptr = sender as *const Sender<TrainingEvent> as *mut c_void;
    let result = unsafe {
        run_training(
            output_path.as_ptr(),
            episodes,
            obstacle_count,
            seed,
            goal_x,
            goal_y,
            mass_kg,
            steering_degrees,
            i32::from(resume),
            on_training_log,
            sender_ptr,
            error_buffer.as_mut_ptr(),
            error_buffer.len(),
        )
    };
    match result {
        0 => Ok(TrainingOutcome::Completed),
        2 => Ok(TrainingOutcome::Cancelled),
        _ => Err(read_ffi_error(&error_buffer, result)),
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_driving_training_with_physics(
    library_path: &Path,
    output_dir: &Path,
    episodes: i32,
    obstacle_count: i32,
    seed: u32,
    goal_x: f32,
    goal_y: f32,
    physics: &VehiclePhysics,
    resume: bool,
    sender: &Sender<TrainingEvent>,
) -> Result<TrainingOutcome, String> {
    let run_training = {
        let library = load_trainer_library(library_path)?;
        unsafe {
            library
                .as_ref()
                .expect("trainer library initialized")
                .get::<RunDrivingTrainingWithPhysics>(b"run_driving_training_with_physics\0")
                .map(|symbol| *symbol)
        }
        .map_err(|error| format!("물성별 주행 학습 함수 연결 실패: {error}"))?
    };

    let output_path = path_to_c_string(output_dir)?;
    let mut error_buffer = vec![0_i8; 2048];
    let sender_ptr = sender as *const Sender<TrainingEvent> as *mut c_void;
    let result = unsafe {
        run_training(
            output_path.as_ptr(),
            episodes,
            obstacle_count,
            seed,
            goal_x,
            goal_y,
            physics,
            i32::from(resume),
            on_training_log,
            sender_ptr,
            error_buffer.as_mut_ptr(),
            error_buffer.len(),
        )
    };
    match result {
        0 => Ok(TrainingOutcome::Completed),
        2 => Ok(TrainingOutcome::Cancelled),
        _ => Err(read_ffi_error(&error_buffer, result)),
    }
}

pub(super) fn load_driving_policy(library_path: &Path, model_path: &Path) -> Result<(), String> {
    if !model_path.is_file() {
        return Err(format!(
            "주행 모델 파일을 찾을 수 없습니다: {}",
            model_path.display()
        ));
    }
    let load_policy = {
        let library = load_trainer_library(library_path)?;
        unsafe {
            library
                .as_ref()
                .expect("trainer library initialized")
                .get::<LoadDrivingPolicy>(b"load_driving_policy\0")
                .map(|symbol| *symbol)
        }
        .map_err(|error| format!("주행 모델 로드 함수 연결 실패: {error}"))?
    };
    let model_path = path_to_c_string(model_path)?;
    let mut error_buffer = vec![0_i8; 2048];
    let result = unsafe {
        load_policy(
            model_path.as_ptr(),
            error_buffer.as_mut_ptr(),
            error_buffer.len(),
        )
    };
    if result == 0 {
        Ok(())
    } else {
        Err(read_ffi_error(&error_buffer, result))
    }
}

pub(super) fn start_driving_simulation_with_physics(
    library_path: &Path,
    seed: u32,
    obstacle_count: i32,
    goal_x: f32,
    goal_y: f32,
    physics: &VehiclePhysics,
) -> Result<DrivingSnapshot, String> {
    let start_simulation = {
        let library = load_trainer_library(library_path)?;
        unsafe {
            library
                .as_ref()
                .expect("trainer library initialized")
                .get::<StartDrivingSimulationWithPhysics>(b"start_driving_simulation_with_physics\0")
                .map(|symbol| *symbol)
        }
        .map_err(|error| format!("물성별 주행 시뮬레이션 초기화 함수 연결 실패: {error}"))?
    };
    let mut snapshot = DrivingSnapshot::default();
    let mut error_buffer = vec![0_i8; 2048];
    let result = unsafe {
        start_simulation(
            seed,
            obstacle_count,
            goal_x,
            goal_y,
            physics,
            &mut snapshot,
            error_buffer.as_mut_ptr(),
            error_buffer.len(),
        )
    };
    if result == 0 {
        Ok(snapshot)
    } else {
        Err(read_ffi_error(&error_buffer, result))
    }
}

#[cfg(test)]
pub(super) fn start_driving_simulation(
    library_path: &Path,
    seed: u32,
    obstacle_count: i32,
    goal_x: f32,
    goal_y: f32,
    mass_kg: f32,
    steering_degrees: f32,
) -> Result<DrivingSnapshot, String> {
    let start_simulation = {
        let library = load_trainer_library(library_path)?;
        unsafe {
            library
                .as_ref()
                .expect("trainer library initialized")
                .get::<StartDrivingSimulation>(b"start_driving_simulation\0")
                .map(|symbol| *symbol)
        }
        .map_err(|error| format!("주행 시뮬레이션 초기화 함수 연결 실패: {error}"))?
    };
    let mut snapshot = DrivingSnapshot::default();
    let mut error_buffer = vec![0_i8; 2048];
    let result = unsafe {
        start_simulation(
            seed,
            obstacle_count,
            goal_x,
            goal_y,
            mass_kg,
            steering_degrees,
            &mut snapshot,
            error_buffer.as_mut_ptr(),
            error_buffer.len(),
        )
    };
    if result == 0 {
        Ok(snapshot)
    } else {
        Err(read_ffi_error(&error_buffer, result))
    }
}

pub(super) fn step_driving_simulation(
    library_path: &Path,
    mut snapshot: DrivingSnapshot,
) -> Result<DrivingSnapshot, String> {
    let step_simulation = {
        let library = load_trainer_library(library_path)?;
        unsafe {
            library
                .as_ref()
                .expect("trainer library initialized")
                .get::<StepDrivingSimulation>(b"step_driving_simulation\0")
                .map(|symbol| *symbol)
        }
        .map_err(|error| format!("주행 시뮬레이션 단계 함수 연결 실패: {error}"))?
    };
    let mut error_buffer = vec![0_i8; 2048];
    let result =
        unsafe { step_simulation(&mut snapshot, error_buffer.as_mut_ptr(), error_buffer.len()) };
    if result == 0 {
        Ok(snapshot)
    } else {
        Err(read_ffi_error(&error_buffer, result))
    }
}

pub(super) fn set_driving_simulation_goal(
    library_path: &Path,
    mut snapshot: DrivingSnapshot,
    goal_x: f32,
    goal_y: f32,
) -> Result<DrivingSnapshot, String> {
    let set_goal = {
        let library = load_trainer_library(library_path)?;
        unsafe {
            library
                .as_ref()
                .expect("trainer library initialized")
                .get::<SetDrivingSimulationGoal>(b"set_driving_simulation_goal\0")
                .map(|symbol| *symbol)
        }
        .map_err(|error| format!("목적지 변경 함수 연결 실패: {error}"))?
    };
    let mut error_buffer = vec![0_i8; 2048];
    let result = unsafe {
        set_goal(
            goal_x,
            goal_y,
            &mut snapshot,
            error_buffer.as_mut_ptr(),
            error_buffer.len(),
        )
    };
    if result == 0 {
        Ok(snapshot)
    } else {
        Err(read_ffi_error(&error_buffer, result))
    }
}

fn path_to_c_string(path: &Path) -> Result<CString, String> {
    CString::new(path.to_string_lossy().as_bytes())
        .map_err(|error| format!("파일 경로를 C++에 전달할 수 없습니다: {error}"))
}

pub(super) fn load_saved_models(
    library_path: &Path,
    model_paths: &[PathBuf; MODEL_COUNT],
) -> Result<(), String> {
    if model_paths.iter().any(|path| !path.is_file()) {
        return Err("저장된 모델이 없습니다.".to_owned());
    }

    let load_models = {
        let library = load_trainer_library(library_path)?;
        unsafe {
            library
                .as_ref()
                .expect("trainer library initialized")
                .get::<LoadSavedModels>(b"load_saved_models\0")
                .map(|symbol| *symbol)
        }
        .map_err(|error| format!("모델 로드 함수 연결 실패: {error}"))?
    };

    let path_strings = model_paths
        .iter()
        .map(|path| path_to_c_string(path))
        .collect::<Result<Vec<_>, _>>()?;
    let paths: Vec<_> = path_strings.iter().map(|path| path.as_ptr()).collect();
    let mut error_buffer = vec![0_i8; 2048];
    let result = unsafe {
        load_models(
            paths.as_ptr(),
            paths.len(),
            error_buffer.as_mut_ptr(),
            error_buffer.len(),
        )
    };
    if result != 0 {
        return Err(read_ffi_error(&error_buffer, result));
    }
    Ok(())
}

fn read_ffi_error(error_buffer: &[i8], result: i32) -> String {
    let error = unsafe { CStr::from_ptr(error_buffer.as_ptr()) }.to_string_lossy();
    if error.is_empty() {
        format!("C++ 함수가 오류 코드 {result}를 반환했습니다.")
    } else {
        error.into_owned()
    }
}

pub(super) fn run_saved_models_step_from_speeds(
    library_path: &Path,
    target_speed: f32,
    mut current_speeds: [f32; MODEL_COUNT],
) -> Result<([f32; MODEL_COUNT], [f32; MODEL_COUNT], [f32; MODEL_COUNT]), String> {
    let step = {
        let library = load_trainer_library(library_path)?;
        unsafe {
            library
                .as_ref()
                .expect("trainer library initialized")
                .get::<RunSavedModelsStep>(b"run_saved_models_step\0")
                .map(|symbol| *symbol)
        }
        .map_err(|error| format!("실시간 추론 함수 연결 실패: {error}"))?
    };

    let mut throttle_inputs = [0.0; MODEL_COUNT];
    let mut brake_inputs = [0.0; MODEL_COUNT];
    let mut error_buffer = vec![0_i8; 2048];
    let result = unsafe {
        step(
            target_speed,
            current_speeds.as_mut_ptr(),
            throttle_inputs.as_mut_ptr(),
            brake_inputs.as_mut_ptr(),
            current_speeds.len(),
            error_buffer.as_mut_ptr(),
            error_buffer.len(),
        )
    };
    if result != 0 {
        return Err(read_ffi_error(&error_buffer, result));
    }
    Ok((current_speeds, throttle_inputs, brake_inputs))
}

extern "C" fn on_training_log(message: *const c_char, user_data: *mut c_void) {
    if message.is_null() || user_data.is_null() {
        return;
    }
    unsafe {
        let sender = &*(user_data as *const Sender<TrainingEvent>);
        let message = CStr::from_ptr(message).to_string_lossy().into_owned();
        let _ = sender.send(TrainingEvent::Progress(message));
    }
}
