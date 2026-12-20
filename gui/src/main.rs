use eframe::egui;
#[cfg(not(windows))]
use libloading::Library;
use std::ffi::{CStr, CString};
use std::fs;
use std::os::raw::{c_char, c_void};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

const EPISODES: [(usize, &str); 2] = [(25, "episode25.csv"), (300, "episode300.csv")];
const MODEL_EPISODES: [usize; 4] = [25, 75, 150, 300];
const LIVE_UPDATE_INTERVAL: Duration = Duration::from_millis(100);
const MAX_LIVE_SAMPLES: usize = 300;

#[derive(Clone)]
struct Sample {
    time: f32,
    target_speed: f32,
    current_speed: f32,
    acceleration: f32,
}

struct Episode {
    number: usize,
    samples: Vec<Sample>,
}

struct ModelResponse {
    current_speeds: Vec<f32>,
    accelerations: Vec<f32>,
    steps_elapsed: usize,
}

impl ModelResponse {
    fn reset() -> Self {
        Self {
            current_speeds: vec![0.0],
            accelerations: vec![0.0],
            steps_elapsed: 0,
        }
    }

    fn append(&mut self, current_speed: f32, acceleration: f32) {
        self.current_speeds.push(current_speed);
        self.accelerations.push(acceleration);
        self.steps_elapsed += 1;
        if self.current_speeds.len() > MAX_LIVE_SAMPLES {
            self.current_speeds.remove(0);
            self.accelerations.remove(0);
        }
    }

    fn current_speed(&self) -> f32 {
        self.current_speeds.last().copied().unwrap_or(0.0)
    }
}

enum TrainingEvent {
    Progress(String),
    Finished(Result<(), String>),
}

struct TrainingApp {
    project_dir: PathBuf,
    episodes: Vec<Episode>,
    selected_episode: usize,
    status: String,
    training: bool,
    receiver: Option<Receiver<TrainingEvent>>,
    log: String,
    font_warning: Option<String>,
    target_speed: f32,
    models_loaded: bool,
    model_responses: Vec<(usize, ModelResponse)>,
    last_live_update: Instant,
}

impl TrainingApp {
    fn new() -> Self {
        let project_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("GUI directory must be inside the project")
            .to_path_buf();

        let mut app = Self {
            project_dir,
            episodes: Vec::new(),
            selected_episode: 0,
            status: String::new(),
            training: false,
            receiver: None,
            log: String::new(),
            font_warning: None,
            target_speed: 80.0,
            models_loaded: false,
            model_responses: Vec::new(),
            last_live_update: Instant::now(),
        };
        app.reload_results();
        if app.load_saved_models().is_ok() {
            app.reset_model_responses();
        }
        app.start_training();
        app
    }

    fn library_path(&self) -> PathBuf {
        self.project_dir
            .join("build")
            .join("Release")
            .join(format!("speed_trainer.{}", std::env::consts::DLL_EXTENSION))
    }

    fn model_path(&self, episode: usize) -> PathBuf {
        self.project_dir
            .join("generated")
            .join(format!("model_episode{episode}.pt"))
    }

    fn load_saved_models(&mut self) -> Result<(), String> {
        let library_path = self.library_path();
        let model_paths = MODEL_EPISODES.map(|episode| self.model_path(episode));
        load_saved_models(&library_path, &model_paths)?;
        self.models_loaded = true;
        Ok(())
    }

    fn reset_model_responses(&mut self) {
        if !self.models_loaded {
            return;
        }
        self.model_responses = MODEL_EPISODES
            .iter()
            .map(|episode| (*episode, ModelResponse::reset()))
            .collect();
        self.last_live_update = Instant::now();
    }

    fn advance_model_responses(&mut self) -> Result<(), String> {
        if !self.models_loaded {
            return Ok(());
        }
        let library_path = self.library_path();
        let current_speeds =
            std::array::from_fn(|index| self.model_responses[index].1.current_speed());
        let (next_speeds, accelerations) =
            run_saved_models_step_from_speeds(&library_path, self.target_speed, current_speeds)?;
        for (index, (_, response)) in self.model_responses.iter_mut().enumerate() {
            response.append(next_speeds[index], accelerations[index]);
        }
        self.last_live_update = Instant::now();
        Ok(())
    }

    fn reload_results(&mut self) {
        self.episodes.clear();
        let mut errors = Vec::new();

        for (number, filename) in EPISODES {
            let path = self.project_dir.join("generated").join(filename);
            if !path.exists() {
                continue;
            }
            match load_episode(&path, number) {
                Ok(episode) => self.episodes.push(episode),
                Err(error) => errors.push(error),
            }
        }

        self.selected_episode = self
            .selected_episode
            .min(self.episodes.len().saturating_sub(1));
        self.status = if !errors.is_empty() {
            errors.join(" | ")
        } else if self.episodes.is_empty() {
            "학습 결과가 없습니다. C++ 학습을 시작합니다.".to_owned()
        } else {
            format!("{}개 에피소드 결과를 불러왔습니다.", self.episodes.len())
        };
    }

    fn start_training(&mut self) {
        let library_path = self
            .project_dir
            .join("build")
            .join("Release")
            .join(format!("speed_trainer.{}", std::env::consts::DLL_EXTENSION));
        if !library_path.is_file() {
            self.status = format!(
                "C++ 학습 라이브러리를 찾을 수 없습니다: {}",
                library_path.display()
            );
            return;
        }

        let (sender, receiver) = mpsc::channel();
        let output_dir = self.project_dir.join("generated");
        thread::spawn(move || {
            let result = run_cpp_training(&library_path, &output_dir, &sender);
            let _ = sender.send(TrainingEvent::Finished(result));
        });

        self.receiver = Some(receiver);
        self.training = true;
        self.log.clear();
        self.status = "Rust에서 C++ LibTorch 학습 함수를 호출했습니다.".to_owned();
    }

    fn poll_training(&mut self) {
        let events: Vec<_> = self
            .receiver
            .as_ref()
            .map(|receiver| receiver.try_iter().collect())
            .unwrap_or_default();

        for event in events {
            match event {
                TrainingEvent::Progress(message) => {
                    self.log.push_str(&message);
                    self.log.push('\n');
                }
                TrainingEvent::Finished(result) => {
                    self.receiver = None;
                    self.training = false;
                    match result {
                        Ok(()) => {
                            self.reload_results();
                            match self.load_saved_models() {
                                Ok(()) => {
                                    self.reset_model_responses();
                                    self.status = "300회 학습 완료: 25·75·150·300회차 모델을 저장하고 그래프를 갱신했습니다.".to_owned();
                                }
                                Err(error) => {
                                    self.status = format!("학습은 완료했지만 저장된 모델을 불러오지 못했습니다: {error}");
                                }
                            }
                        }
                        Err(error) => {
                            self.status = format!("C++ 학습 실패: {error}");
                            if !self.log.is_empty() {
                                self.log.push('\n');
                            }
                            self.log.push_str(&error);
                        }
                    }
                }
            }
        }
    }
}

type TrainingLogCallback = extern "C" fn(*const c_char, *mut c_void);
type RunTraining = unsafe extern "C" fn(
    *const c_char,
    TrainingLogCallback,
    *mut c_void,
    *mut c_char,
    usize,
) -> i32;
type LoadSavedModels = unsafe extern "C" fn(
    *const c_char,
    *const c_char,
    *const c_char,
    *const c_char,
    *mut c_char,
    usize,
) -> i32;
type RunSavedModelsStep =
    unsafe extern "C" fn(f32, *mut f32, *mut f32, usize, *mut c_char, usize) -> i32;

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

fn run_cpp_training(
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

fn load_saved_models(library_path: &Path, model_paths: &[PathBuf; 4]) -> Result<(), String> {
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

    let paths = model_paths
        .iter()
        .map(|path| path_to_c_string(path))
        .collect::<Result<Vec<_>, _>>()?;
    let mut error_buffer = vec![0_i8; 2048];
    let result = unsafe {
        load_models(
            paths[0].as_ptr(),
            paths[1].as_ptr(),
            paths[2].as_ptr(),
            paths[3].as_ptr(),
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

fn run_saved_models_step_from_speeds(
    library_path: &Path,
    target_speed: f32,
    mut current_speeds: [f32; 4],
) -> Result<([f32; 4], [f32; 4]), String> {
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

    let mut accelerations = [0.0; 4];
    let mut error_buffer = vec![0_i8; 2048];
    let result = unsafe {
        step(
            target_speed,
            current_speeds.as_mut_ptr(),
            accelerations.as_mut_ptr(),
            current_speeds.len(),
            error_buffer.as_mut_ptr(),
            error_buffer.len(),
        )
    };
    if result != 0 {
        return Err(read_ffi_error(&error_buffer, result));
    }
    Ok((current_speeds, accelerations))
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

impl eframe::App for TrainingApp {
    fn update(&mut self, context: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_training();
        if self.models_loaded && self.last_live_update.elapsed() >= LIVE_UPDATE_INTERVAL {
            if let Err(error) = self.advance_model_responses() {
                self.status = format!("실시간 모델 추론 실패: {error}");
                self.last_live_update = Instant::now();
            }
        }
        if self.training || self.models_loaded {
            context.request_repaint_after(Duration::from_millis(16));
        }

        egui::CentralPanel::default().show(context, |ui| {
            ui.heading("차량 속도 제어 학습 결과");
            ui.label("C++ / LibTorch 학습 데이터를 Rust GUI에서 확인합니다.");
            ui.add_space(8.0);

            ui.horizontal(|ui| {
                ui.label("C++ 연동: C ABI FFI");
                if ui
                    .add_enabled(!self.training, egui::Button::new("다시 학습"))
                    .clicked()
                {
                    self.start_training();
                }
            });
            ui.label(&self.status);
            if let Some(warning) = &self.font_warning {
                ui.colored_label(egui::Color32::DARK_RED, warning);
            }

            ui.add_space(8.0);
            let target_changed = ui
                .add(
                    egui::Slider::new(&mut self.target_speed, 0.0..=180.0)
                        .text("목표 속도 (km/h)")
                        .step_by(1.0),
                )
                .changed();
            if target_changed {
                self.status = format!(
                    "목표 속도를 {:.0} km/h로 변경했습니다. 현재 상태에서 제어를 이어갑니다.",
                    self.target_speed
                );
            }

            if !self.model_responses.is_empty() {
                ui.columns(self.model_responses.len(), |columns| {
                    for (index, (episode, response)) in self.model_responses.iter().enumerate() {
                        draw_inference_chart(
                            &mut columns[index],
                            &format!("{episode}회차 학습 모델"),
                            response,
                            self.target_speed,
                        );
                    }
                });
            } else if !self.training {
                ui.label("모델을 준비하는 중입니다. 학습 완료 후 목표 속도에 따른 그래프가 표시됩니다.");
            }

            if !self.episodes.is_empty() {
                ui.collapsing("학습 당시 에피소드 기록", |ui| {
                    ui.horizontal(|ui| {
                        for (index, episode) in self.episodes.iter().enumerate() {
                            let label = format!("Episode {}", episode.number);
                            if ui
                                .selectable_label(self.selected_episode == index, label)
                                .clicked()
                            {
                                self.selected_episode = index;
                            }
                        }
                    });

                    let episode = &self.episodes[self.selected_episode];
                    if let Some(first) = episode.samples.first() {
                        ui.label(format!(
                            "목표 속도: {:.1} km/h  |  마지막 측정 속도: {:.1} km/h  |  가속 출력: {:.1}%",
                            first.target_speed,
                            episode.samples.last().unwrap().current_speed,
                            episode.samples.last().unwrap().acceleration
                        ));
                    }
                    draw_chart(ui, episode);
                });
            }

            if !self.log.is_empty() {
                ui.add_space(8.0);
                ui.collapsing("학습 프로그램 출력", |ui| {
                    ui.code(&self.log);
                });
            }
        });
    }
}

fn load_episode(path: &Path, number: usize) -> Result<Episode, String> {
    let contents = fs::read_to_string(path)
        .map_err(|error| format!("{} 읽기 실패: {error}", path.display()))?;
    let mut lines = contents.lines();
    if lines.next() != Some("time,target_speed,current_speed,accel") {
        return Err(format!("{} CSV 헤더가 올바르지 않습니다.", path.display()));
    }

    let mut samples = Vec::new();
    for (index, line) in lines.enumerate() {
        let values = line
            .split(',')
            .map(str::parse::<f32>)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|error| {
                format!("{}:{} 숫자 데이터 오류: {error}", path.display(), index + 2)
            })?;
        if values.len() != 4 {
            return Err(format!(
                "{}:{} 열 개수가 올바르지 않습니다.",
                path.display(),
                index + 2
            ));
        }
        samples.push(Sample {
            time: values[0],
            target_speed: values[1],
            current_speed: values[2],
            acceleration: values[3],
        });
    }
    if samples.is_empty() {
        return Err(format!("{} 데이터가 비어 있습니다.", path.display()));
    }

    Ok(Episode { number, samples })
}

fn draw_inference_chart(
    ui: &mut egui::Ui,
    title: &str,
    response: &ModelResponse,
    target_speed: f32,
) {
    ui.heading(title);
    let desired_size = egui::vec2(ui.available_width(), 300.0);
    let (response_area, painter) = ui.allocate_painter(desired_size, egui::Sense::hover());
    let outer = response_area.rect;
    painter.rect_filled(outer, 4.0, egui::Color32::from_rgb(250, 250, 252));

    let plot = egui::Rect::from_min_max(
        outer.min + egui::vec2(44.0, 20.0),
        outer.max - egui::vec2(40.0, 38.0),
    );
    let x_max = response.current_speeds.len().saturating_sub(1).max(1) as f32;
    let x_at = |step: usize| plot.left() + step as f32 / x_max * plot.width();
    let speed_y = |value: f32| plot.bottom() - value / 180.0 * plot.height();
    let acceleration_y = |value: f32| plot.bottom() - value / 100.0 * plot.height();

    for speed in (0..=180).step_by(45) {
        let y = speed_y(speed as f32);
        painter.line_segment(
            [egui::pos2(plot.left(), y), egui::pos2(plot.right(), y)],
            egui::Stroke::new(1.0_f32, egui::Color32::LIGHT_GRAY),
        );
        painter.text(
            egui::pos2(plot.left() - 6.0, y),
            egui::Align2::RIGHT_CENTER,
            speed.to_string(),
            egui::FontId::default(),
            egui::Color32::DARK_GRAY,
        );
    }

    for fraction in 0..=5 {
        let step = (x_max * fraction as f32 / 5.0).round() as usize;
        let x = x_at(step.min(response.current_speeds.len().saturating_sub(1)));
        painter.line_segment(
            [egui::pos2(x, plot.top()), egui::pos2(x, plot.bottom())],
            egui::Stroke::new(1.0_f32, egui::Color32::from_gray(235)),
        );
        painter.text(
            egui::pos2(x, plot.bottom() + 6.0),
            egui::Align2::CENTER_TOP,
            step.to_string(),
            egui::FontId::default(),
            egui::Color32::DARK_GRAY,
        );
    }

    let target_y = speed_y(target_speed);
    painter.line_segment(
        [
            egui::pos2(plot.left(), target_y),
            egui::pos2(plot.right(), target_y),
        ],
        egui::Stroke::new(2.0_f32, egui::Color32::from_rgb(214, 39, 40)),
    );
    let speed_points = response
        .current_speeds
        .iter()
        .enumerate()
        .map(|(step, speed)| egui::pos2(x_at(step), speed_y(*speed)))
        .collect();
    painter.add(egui::Shape::line(
        speed_points,
        egui::Stroke::new(2.0_f32, egui::Color32::from_rgb(31, 119, 180)),
    ));
    let acceleration_points = response
        .accelerations
        .iter()
        .enumerate()
        .map(|(step, acceleration)| egui::pos2(x_at(step), acceleration_y(*acceleration)))
        .collect();
    painter.add(egui::Shape::line(
        acceleration_points,
        egui::Stroke::new(2.0_f32, egui::Color32::from_rgb(44, 160, 44)),
    ));

    let legend_y = outer.top() + 5.0;
    for (index, (label, color)) in [
        ("목표 속도", egui::Color32::from_rgb(214, 39, 40)),
        ("출력 속도", egui::Color32::from_rgb(31, 119, 180)),
        ("가속 출력", egui::Color32::from_rgb(44, 160, 44)),
    ]
    .iter()
    .enumerate()
    {
        let x = plot.left() + index as f32 * 94.0;
        painter.line_segment(
            [
                egui::pos2(x, legend_y + 7.0),
                egui::pos2(x + 14.0, legend_y + 7.0),
            ],
            egui::Stroke::new(2.0_f32, *color),
        );
        painter.text(
            egui::pos2(x + 17.0, legend_y + 7.0),
            egui::Align2::LEFT_CENTER,
            *label,
            egui::FontId::default(),
            egui::Color32::DARK_GRAY,
        );
    }

    if let Some(final_speed) = response.current_speeds.last() {
        ui.label(format!(
            "현재 출력 속도: {final_speed:.1} km/h  |  진행: {:.1}초",
            response.steps_elapsed as f32 * LIVE_UPDATE_INTERVAL.as_secs_f32()
        ));
    }
}

fn draw_chart(ui: &mut egui::Ui, episode: &Episode) {
    let desired_size = egui::vec2(ui.available_width(), 360.0);
    let (response, painter) = ui.allocate_painter(desired_size, egui::Sense::hover());
    let outer = response.rect;
    painter.rect_filled(outer, 4.0, egui::Color32::from_rgb(250, 250, 252));

    let plot = egui::Rect::from_min_max(
        outer.min + egui::vec2(56.0, 20.0),
        outer.max - egui::vec2(56.0, 42.0),
    );
    let x_max = episode
        .samples
        .last()
        .map(|sample| sample.time.max(1.0))
        .unwrap_or(1.0);
    let x_at = |time: f32| plot.left() + time / x_max * plot.width();
    let speed_y = |value: f32| plot.bottom() - value / 180.0 * plot.height();
    let acceleration_y = |value: f32| plot.bottom() - value / 100.0 * plot.height();

    for value in (0..=180).step_by(45) {
        let y = speed_y(value as f32);
        painter.line_segment(
            [egui::pos2(plot.left(), y), egui::pos2(plot.right(), y)],
            egui::Stroke::new(1.0_f32, egui::Color32::LIGHT_GRAY),
        );
        painter.text(
            egui::pos2(plot.left() - 8.0, y),
            egui::Align2::RIGHT_CENTER,
            value.to_string(),
            egui::FontId::default(),
            egui::Color32::DARK_GRAY,
        );
    }

    for fraction in 0..=5 {
        let time = x_max * fraction as f32 / 5.0;
        let x = x_at(time);
        painter.line_segment(
            [egui::pos2(x, plot.top()), egui::pos2(x, plot.bottom())],
            egui::Stroke::new(1.0_f32, egui::Color32::from_gray(235)),
        );
        painter.text(
            egui::pos2(x, plot.bottom() + 8.0),
            egui::Align2::CENTER_TOP,
            format!("{time:.0}"),
            egui::FontId::default(),
            egui::Color32::DARK_GRAY,
        );
    }

    painter.line_segment(
        [plot.left_top(), plot.left_bottom()],
        egui::Stroke::new(1.0_f32, egui::Color32::DARK_GRAY),
    );
    painter.line_segment(
        [plot.left_bottom(), plot.right_bottom()],
        egui::Stroke::new(1.0_f32, egui::Color32::DARK_GRAY),
    );
    painter.text(
        egui::pos2(outer.left() + 4.0, plot.center().y),
        egui::Align2::LEFT_CENTER,
        "km/h",
        egui::FontId::default(),
        egui::Color32::DARK_GRAY,
    );
    painter.text(
        egui::pos2(outer.right() - 4.0, plot.center().y),
        egui::Align2::RIGHT_CENTER,
        "%",
        egui::FontId::default(),
        egui::Color32::DARK_GRAY,
    );
    painter.text(
        egui::pos2(plot.center().x, outer.bottom() - 4.0),
        egui::Align2::CENTER_BOTTOM,
        "시간 단계",
        egui::FontId::default(),
        egui::Color32::DARK_GRAY,
    );

    let target: Vec<_> = episode
        .samples
        .iter()
        .map(|sample| egui::pos2(x_at(sample.time), speed_y(sample.target_speed)))
        .collect();
    let current: Vec<_> = episode
        .samples
        .iter()
        .map(|sample| egui::pos2(x_at(sample.time), speed_y(sample.current_speed)))
        .collect();
    let acceleration: Vec<_> = episode
        .samples
        .iter()
        .map(|sample| egui::pos2(x_at(sample.time), acceleration_y(sample.acceleration)))
        .collect();
    painter.add(egui::Shape::line(
        target,
        egui::Stroke::new(2.0_f32, egui::Color32::from_rgb(214, 39, 40)),
    ));
    painter.add(egui::Shape::line(
        current,
        egui::Stroke::new(2.0_f32, egui::Color32::from_rgb(31, 119, 180)),
    ));
    painter.add(egui::Shape::line(
        acceleration,
        egui::Stroke::new(2.0_f32, egui::Color32::from_rgb(44, 160, 44)),
    ));

    let legend_y = outer.top() + 4.0;
    for (index, (label, color)) in [
        ("목표 속도", egui::Color32::from_rgb(214, 39, 40)),
        ("현재 속도", egui::Color32::from_rgb(31, 119, 180)),
        ("가속 출력", egui::Color32::from_rgb(44, 160, 44)),
    ]
    .iter()
    .enumerate()
    {
        let x = plot.left() + index as f32 * 112.0;
        painter.line_segment(
            [
                egui::pos2(x, legend_y + 7.0),
                egui::pos2(x + 18.0, legend_y + 7.0),
            ],
            egui::Stroke::new(2.0_f32, *color),
        );
        painter.text(
            egui::pos2(x + 23.0, legend_y + 7.0),
            egui::Align2::LEFT_CENTER,
            *label,
            egui::FontId::default(),
            egui::Color32::DARK_GRAY,
        );
    }
}

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions::default();
    eframe::run_native(
        "학습 결과 GUI",
        options,
        Box::new(|creation_context| {
            let mut app = TrainingApp::new();
            if let Err(error) = install_korean_font(&creation_context.egui_ctx) {
                app.font_warning = Some(error);
            }
            Ok(Box::new(app))
        }),
    )
}

fn install_korean_font(context: &egui::Context) -> Result<(), String> {
    let windows_dir = std::env::var_os("WINDIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(r"C:\Windows"));
    let font_path = windows_dir.join("Fonts").join("malgun.ttf");
    let font_bytes = fs::read(&font_path)
        .map_err(|error| format!("한글 폰트 로드 실패 ({}): {error}", font_path.display()))?;

    let mut fonts = egui::FontDefinitions::default();
    fonts.font_data.insert(
        "malgun".to_owned(),
        egui::FontData::from_owned(font_bytes).into(),
    );
    for family in [egui::FontFamily::Proportional, egui::FontFamily::Monospace] {
        fonts
            .families
            .entry(family)
            .or_default()
            .insert(0, "malgun".to_owned());
    }
    context.set_fonts(fonts);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn write_temp_csv(contents: &str) -> PathBuf {
        let timestamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "training-results-gui-{}-{timestamp}.csv",
            std::process::id()
        ));
        fs::write(&path, contents).unwrap();
        path
    }

    #[test]
    fn loads_episode_samples_from_csv() {
        let path =
            write_temp_csv("time,target_speed,current_speed,accel\n0,80,0,50.5\n1,80,1,51\n");
        let result = load_episode(&path, 1);
        fs::remove_file(path).unwrap();

        let episode = result.unwrap();
        assert_eq!(episode.number, 1);
        assert_eq!(episode.samples.len(), 2);
        assert_eq!(episode.samples[1].current_speed, 1.0);
        assert_eq!(episode.samples[1].acceleration, 51.0);
    }

    #[test]
    fn rejects_rows_with_missing_columns() {
        let path = write_temp_csv("time,target_speed,current_speed,accel\n0,80,0\n");
        let result = load_episode(&path, 1);
        fs::remove_file(path).unwrap();

        assert!(matches!(result, Err(error) if error.contains("열 개수")));
    }

    #[test]
    fn invokes_cpp_training_through_ffi() {
        let output_dir =
            std::env::temp_dir().join(format!("training-results-ffi-{}", std::process::id()));
        let library_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .join("build")
            .join("Release")
            .join(format!("speed_trainer.{}", std::env::consts::DLL_EXTENSION));
        let (sender, receiver) = mpsc::channel();

        let result = run_cpp_training(&library_path, &output_dir, &sender);
        assert!(result.is_ok(), "{result:?}");
        assert!(receiver.try_iter().any(|event| matches!(
            event,
            TrainingEvent::Progress(message) if message.contains("Training Finished")
        )));
        assert_eq!(
            fs::read_to_string(output_dir.join("episode25.csv"))
                .unwrap()
                .lines()
                .count(),
            301
        );
        assert_eq!(
            fs::read_to_string(output_dir.join("episode300.csv"))
                .unwrap()
                .lines()
                .count(),
            301
        );
        assert!(output_dir.join("model_episode25.pt").is_file());
        assert!(output_dir.join("model_episode75.pt").is_file());
        assert!(output_dir.join("model_episode150.pt").is_file());
        assert!(output_dir.join("model_episode300.pt").is_file());
        let model_paths =
            MODEL_EPISODES.map(|episode| output_dir.join(format!("model_episode{episode}.pt")));
        load_saved_models(&library_path, &model_paths).unwrap();
        let mut current_speeds = [0.0; 4];
        for _ in 0..5 {
            let (next_speeds, accelerations) =
                run_saved_models_step_from_speeds(&library_path, 80.0, current_speeds).unwrap();
            assert!(next_speeds
                .iter()
                .all(|speed| { speed.is_finite() && (0.0..=180.0).contains(speed) }));
            assert!(accelerations
                .iter()
                .all(|acceleration| acceleration.is_finite()));
            current_speeds = next_speeds;
        }
        fs::remove_dir_all(output_dir).unwrap();
    }

    #[test]
    fn keeps_only_the_latest_live_samples() {
        let mut response = ModelResponse::reset();
        for step in 0..=MAX_LIVE_SAMPLES {
            response.append(step as f32, step as f32);
        }

        assert_eq!(response.steps_elapsed, MAX_LIVE_SAMPLES + 1);
        assert_eq!(response.current_speeds.len(), MAX_LIVE_SAMPLES);
        assert_eq!(response.current_speed(), MAX_LIVE_SAMPLES as f32);
    }

    #[test]
    #[cfg(windows)]
    fn installs_korean_font() {
        install_korean_font(&egui::Context::default()).unwrap();
    }
}
