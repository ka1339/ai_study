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
    Finished(Result<(), String>),
}
type TrainingLogCallback = extern "C" fn(*const c_char, *mut c_void);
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
) -> Result<(), String> {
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
    if result == 0 {
        Ok(())
    } else {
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
