use crate::driving_store::{
    db_path, load_last_driving_state, save_last_driving_state, SavedDrivingState,
};
use crate::trainer::{
    load_driving_policy, run_driving_training_with_physics, set_driving_simulation_goal,
    set_training_cancel, start_driving_simulation_with_physics, step_driving_simulation,
    DrivingSnapshot, TrainingEvent, TrainingOutcome, VehiclePhysics, DRIVING_TRAINING_KIND,
};
use eframe::egui;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver};
use std::thread;
use std::time::{Duration, Instant};

const MAP_SIZE: f32 = 100.0;
const MAP_DISPLAY_SIZE: f32 = 600.0;
const SIMULATION_INTERVAL: Duration = Duration::from_millis(100);
const DEFAULT_BEST_MODEL_FILE: &str = "driving_best_policy_stage_v3.pt";
const DEFAULT_LATEST_MODEL_FILE: &str = "driving_policy_stage_v3.pt";
const PHYSICS_CONFIG_FILE: &str = "vehicle_physics.cfg";

#[derive(Clone)]
struct SavedModelEntry {
    label: String,
    dir: PathBuf,
    filename: String,
    has_physics: bool,
}

impl SavedModelEntry {
    fn full_path(&self) -> PathBuf {
        self.dir.join(&self.filename)
    }
}

pub(super) struct DrivingLearning {
    project_dir: PathBuf,
    episodes: i32,
    obstacle_count: i32,
    seed: u32,
    goal_x: f32,
    goal_y: f32,
    physics: VehiclePhysics,
    model_filename: String,
    custom_model_path: Option<PathBuf>,
    saved_models: Vec<SavedModelEntry>,
    loaded_model_path: Option<PathBuf>,
    snapshot: Option<DrivingSnapshot>,
    trajectory: Vec<egui::Pos2>,
    simulation_running: bool,
    training: bool,
    stop_requested: bool,
    receiver: Option<Receiver<TrainingEvent>>,
    log: String,
    status: String,
    model_loaded: bool,
    last_update: Instant,
}

impl DrivingLearning {
    pub(super) fn new(project_dir: PathBuf) -> Self {
        let mut app = Self {
            project_dir,
            episodes: 300,
            obstacle_count: 16,
            seed: 1,
            goal_x: 90.0,
            goal_y: 90.0,
            physics: VehiclePhysics::default(),
            model_filename: DEFAULT_BEST_MODEL_FILE.to_owned(),
            custom_model_path: None,
            saved_models: Vec::new(),
            loaded_model_path: None,
            snapshot: None,
            trajectory: Vec::new(),
            simulation_running: false,
            training: false,
            stop_requested: false,
            receiver: None,
            log: String::new(),
            status: "주행 정책이 없습니다. 물성을 설정하고 학습을 시작하세요.".to_owned(),
            model_loaded: false,
            last_update: Instant::now(),
        };
        app.refresh_saved_models();
        let state_db = db_path(&app.project_dir);
        let mut restored_from_db = false;
        match load_last_driving_state(&state_db) {
            Ok(Some(saved)) => {
                app.episodes = saved.episodes;
                app.obstacle_count = saved.obstacle_count;
                app.seed = saved.seed;
                app.goal_x = saved.goal_x;
                app.goal_y = saved.goal_y;
                app.physics = saved.physics;
                app.model_filename = saved.model_filename;
                app.custom_model_path = saved.custom_model_path;
                restored_from_db = true;
                if let Some(loaded_path) = saved.loaded_model_path.filter(|p| p.is_file()) {
                    app.try_load_policy(&loaded_path);
                }
            }
            Ok(None) => {}
            Err(error) => {
                app.status = format!("마지막 주행 설정 불러오기 실패: {error}");
            }
        }
        if !app.model_loaded {
            let initial_path = app.active_model_path();
            if initial_path.is_file() {
                app.try_load_policy(&initial_path);
            } else if !restored_from_db {
                if let Some(first) = app.saved_models.first().cloned() {
                    app.select_saved_model(&first);
                } else if app.legacy_model_path().is_file()
                    || app.previous_model_path().is_file()
                    || app.previous_stage_model_path().is_file()
                {
                    app.status =
                        "이전 주행 모델은 현재 정책과 호환되지 않습니다. 새 물성 모델로 학습하세요."
                            .to_owned();
                }
            }
        }
        app
    }

    fn persist_state(&self) {
        let state = SavedDrivingState {
            episodes: self.episodes,
            obstacle_count: self.obstacle_count,
            seed: self.seed,
            goal_x: self.goal_x,
            goal_y: self.goal_y,
            physics: self.physics,
            model_filename: self.model_filename.clone(),
            custom_model_path: self.custom_model_path.clone(),
            loaded_model_path: self.loaded_model_path.clone(),
        };
        let _ = save_last_driving_state(&db_path(&self.project_dir), &state);
    }

    fn library_path(&self) -> PathBuf {
        self.project_dir
            .join("build")
            .join("Release")
            .join(format!("speed_trainer.{}", std::env::consts::DLL_EXTENSION))
    }

    fn base_output_dir(&self) -> PathBuf {
        self.project_dir.join("generated").join("driving")
    }

    fn models_root_dir(&self) -> PathBuf {
        self.base_output_dir().join("models")
    }

    fn profile_output_dir(&self) -> PathBuf {
        self.models_root_dir().join(self.physics.profile_key())
    }

    fn active_output_dir(&self) -> PathBuf {
        self.profile_output_dir()
    }

    fn resolve_model_path(&self, dir: &Path, filename: &str) -> PathBuf {
        let trimmed = filename.trim();
        let candidate = if trimmed.is_empty() {
            dir.join(DEFAULT_BEST_MODEL_FILE)
        } else {
            let path = PathBuf::from(trimmed);
            if path.is_absolute() {
                path
            } else {
                dir.join(path)
            }
        };
        candidate
    }

    fn active_model_path(&self) -> PathBuf {
        if let Some(custom) = &self.custom_model_path {
            let trimmed = self.model_filename.trim();
            if trimmed.is_empty() {
                return custom.clone();
            }
            if let Some(parent) = custom.parent() {
                return self.resolve_model_path(parent, trimmed);
            }
            return self.resolve_model_path(&self.base_output_dir(), trimmed);
        }
        let profile_dir = self.profile_output_dir();
        let profile_candidate = self.resolve_model_path(&profile_dir, &self.model_filename);
        if profile_candidate.is_file() {
            return profile_candidate;
        }
        let base_candidate = self.resolve_model_path(&self.base_output_dir(), &self.model_filename);
        if base_candidate.is_file() {
            return base_candidate;
        }
        profile_candidate
    }

    fn training_model_path(&self) -> PathBuf {
        self.active_output_dir().join(DEFAULT_LATEST_MODEL_FILE)
    }

    fn legacy_model_path(&self) -> PathBuf {
        self.base_output_dir().join("driving_policy.pt")
    }

    fn previous_model_path(&self) -> PathBuf {
        self.active_output_dir()
            .join("driving_best_policy_stage_v2.pt")
    }

    fn previous_stage_model_path(&self) -> PathBuf {
        self.active_output_dir().join("driving_policy_stage_v2.pt")
    }

    fn metrics_path(&self) -> PathBuf {
        self.active_output_dir()
            .join("driving_curriculum_metrics_v3.csv")
    }

    fn curriculum_path(&self) -> PathBuf {
        self.active_output_dir()
            .join("driving_curriculum_state_v3.csv")
    }

    fn refresh_saved_models(&mut self) {
        let mut entries = Vec::new();
        let models_root = self.models_root_dir();
        if let Ok(read_dir) = fs::read_dir(&models_root) {
            let mut dirs: Vec<_> = read_dir
                .filter_map(|entry| entry.ok())
                .map(|entry| entry.path())
                .filter(|path| path.is_dir())
                .collect();
            dirs.sort();
            for dir in dirs {
                let key = dir
                    .file_name()
                    .and_then(|name| name.to_str())
                    .unwrap_or("unknown")
                    .to_owned();
                let has_physics = dir.join(PHYSICS_CONFIG_FILE).is_file();
                for filename in [DEFAULT_BEST_MODEL_FILE, DEFAULT_LATEST_MODEL_FILE] {
                    if dir.join(filename).is_file() {
                        entries.push(SavedModelEntry {
                            label: format!("[물성] {key} / {filename}"),
                            dir: dir.clone(),
                            filename: filename.to_owned(),
                            has_physics,
                        });
                    }
                }
                if let Ok(files) = fs::read_dir(&dir) {
                    let mut extra: Vec<_> = files
                        .filter_map(|entry| entry.ok())
                        .map(|entry| entry.path())
                        .filter(|path| {
                            path.is_file()
                                && path.extension().and_then(|ext| ext.to_str()) == Some("pt")
                        })
                        .collect();
                    extra.sort();
                    for path in extra {
                        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                            continue;
                        };
                        if name == DEFAULT_BEST_MODEL_FILE || name == DEFAULT_LATEST_MODEL_FILE {
                            continue;
                        }
                        entries.push(SavedModelEntry {
                            label: format!("[물성] {key} / {name}"),
                            dir: dir.clone(),
                            filename: name.to_owned(),
                            has_physics,
                        });
                    }
                }
            }
        }

        let base_dir = self.base_output_dir();
        for filename in [
            DEFAULT_BEST_MODEL_FILE,
            DEFAULT_LATEST_MODEL_FILE,
            "driving_best_policy_stage_v2.pt",
            "driving_policy_stage_v2.pt",
        ] {
            if base_dir.join(filename).is_file() {
                entries.push(SavedModelEntry {
                    label: format!("[기본] {filename}"),
                    dir: base_dir.clone(),
                    filename: filename.to_owned(),
                    has_physics: base_dir.join(PHYSICS_CONFIG_FILE).is_file(),
                });
            }
        }
        self.saved_models = entries;
    }

    fn select_saved_model(&mut self, entry: &SavedModelEntry) {
        self.model_filename = entry.filename.clone();
        self.custom_model_path = Some(entry.full_path());
        if entry.has_physics {
            let physics_path = entry.dir.join(PHYSICS_CONFIG_FILE);
            match VehiclePhysics::load_from_file(&physics_path) {
                Ok(loaded) => {
                    self.physics = loaded;
                    self.custom_model_path = Some(entry.full_path());
                }
                Err(error) => {
                    self.status = format!("모델 물성 불러오기 실패: {error}");
                }
            }
        }
        let target = entry.full_path();
        self.try_load_policy(&target);
        self.persist_state();
    }

    fn try_load_policy(&mut self, path: &Path) -> bool {
        match load_driving_policy(&self.library_path(), path) {
            Ok(()) => {
                self.model_loaded = true;
                self.loaded_model_path = Some(path.to_path_buf());
                self.status = format!("모델을 불러왔습니다: {}", path.display());
                true
            }
            Err(error) => {
                self.model_loaded = false;
                self.loaded_model_path = None;
                self.status = format!("저장된 주행 정책을 불러오지 못했습니다: {error}");
                false
            }
        }
    }

    fn on_physics_changed(&mut self) {
        self.custom_model_path = None;
        let path = self.active_model_path();
        if self.loaded_model_path.as_deref() != Some(path.as_path()) {
            self.model_loaded = path.is_file() && self.loaded_model_path.as_deref() == Some(path.as_path());
            if path.is_file() {
                self.status = format!(
                    "물성 프로필 {}의 기존 모델이 있습니다.",
                    self.physics.profile_key()
                );
            } else {
                self.status = format!(
                    "물성 프로필 {}의 모델이 없습니다. 학습을 시작해 새 모델을 생성하세요.",
                    self.physics.profile_key()
                );
            }
        }
    }

    fn start_training(&mut self, resume: bool) {
        let library_path = self.library_path();
        if !library_path.is_file() {
            self.status = format!(
                "C++ 학습 라이브러리를 찾을 수 없습니다: {}",
                library_path.display()
            );
            return;
        }
        let output_dir = self.profile_output_dir();
        if resume
            && (!output_dir.join(DEFAULT_LATEST_MODEL_FILE).is_file()
                || !output_dir.join("driving_curriculum_metrics_v3.csv").is_file()
                || !output_dir.join("driving_curriculum_state_v3.csv").is_file())
        {
            self.status =
                "현재 물성 모델에 이어 학습할 정책, 학습 이력, 단계 상태 파일이 모두 필요합니다."
                    .to_owned();
            return;
        }
        if let Err(error) = set_training_cancel(&library_path, DRIVING_TRAINING_KIND, false) {
            self.status = format!("학습 중지 상태 초기화 실패: {error}");
            return;
        }

        let (sender, receiver) = mpsc::channel();
        let episodes = self.episodes;
        let obstacle_count = self.obstacle_count;
        let seed = self.seed;
        let goal_x = self.goal_x;
        let goal_y = self.goal_y;
        let physics = self.physics;
        let profile_key = physics.profile_key();
        self.custom_model_path = None;
        self.model_filename = DEFAULT_BEST_MODEL_FILE.to_owned();
        self.persist_state();
        let worker_output_dir = output_dir.clone();
        thread::spawn(move || {
            let result = run_driving_training_with_physics(
                &library_path,
                &worker_output_dir,
                episodes,
                obstacle_count,
                seed,
                goal_x,
                goal_y,
                &physics,
                resume,
                &sender,
            );
            let _ = sender.send(TrainingEvent::Finished(result));
        });

        self.receiver = Some(receiver);
        self.training = true;
        self.stop_requested = false;
        self.simulation_running = false;
        self.snapshot = None;
        self.log.clear();
        self.status = if resume {
            format!("물성 프로필 {profile_key} 학습을 이어갑니다.")
        } else {
            format!("물성 프로필 {profile_key} 전용 모델 학습을 시작했습니다.")
        };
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
                    self.stop_requested = false;
                    self.refresh_saved_models();
                    let active_path = self.active_model_path();
                    match result {
                        Ok(TrainingOutcome::Completed) => {
                            if self.try_load_policy(&active_path) {
                                self.status = format!(
                                    "학습 완료 ({}). 현재 모델로 주행 시뮬레이션을 실행할 수 있습니다.",
                                    self.physics.profile_key()
                                );
                            }
                            self.persist_state();
                        }
                        Ok(TrainingOutcome::Cancelled) => {
                            if active_path.is_file() && self.try_load_policy(&active_path) {
                                self.status = "학습을 중지했습니다. 완료한 에피소드까지 저장했고 이어서 학습할 수 있습니다."
                                    .to_owned();
                            } else {
                                self.status = "학습을 중지했습니다.".to_owned();
                            }
                            self.persist_state();
                        }
                        Err(error) => {
                            self.status = format!("주행 학습 실패: {error}");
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

    fn start_simulation(&mut self) {
        let model_path = self.active_model_path();
        if !model_path.is_file() {
            self.model_loaded = false;
            self.loaded_model_path = None;
            self.status = format!(
                "설정된 모델 파일을 찾을 수 없습니다: {}",
                model_path.display()
            );
            return;
        }
        if self.loaded_model_path.as_deref() != Some(model_path.as_path()) || !self.model_loaded {
            if !self.try_load_policy(&model_path) {
                return;
            }
        }
        match start_driving_simulation_with_physics(
            &self.library_path(),
            self.seed,
            self.obstacle_count,
            self.goal_x,
            self.goal_y,
            &self.physics,
        ) {
            Ok(snapshot) => {
                self.trajectory.clear();
                self.trajectory.push(egui::pos2(snapshot.x, snapshot.y));
                self.snapshot = Some(snapshot);
                self.simulation_running = snapshot.done == 0;
                self.last_update = Instant::now();
                self.status = if snapshot.success != 0 {
                    "차량이 이미 목적지 안에 있습니다. 도착으로 판정했습니다.".to_owned()
                } else {
                    format!(
                        "시드 {} · 모델 {}로 주행 시뮬레이션을 시작했습니다.",
                        self.seed,
                        model_path
                            .file_name()
                            .and_then(|n| n.to_str())
                            .unwrap_or("unknown")
                    )
                };
            }
            Err(error) => self.status = format!("주행 시뮬레이션 시작 실패: {error}"),
        }
    }

    fn advance_simulation(&mut self) {
        let Some(snapshot) = self.snapshot else {
            self.simulation_running = false;
            return;
        };
        match step_driving_simulation(&self.library_path(), snapshot) {
            Ok(next) => {
                self.trajectory.push(egui::pos2(next.x, next.y));
                self.snapshot = Some(next);
                if next.collisions > snapshot.collisions && next.done == 0 {
                    self.status = format!(
                        "충돌 {}회 감지 · 안전 복구 후 경로를 다시 계산하며 주행을 계속합니다.",
                        next.collisions
                    );
                }
                if next.done != 0 {
                    self.simulation_running = false;
                    self.status = if next.success != 0 {
                        format!(
                            "목적지 도착 · {}단계 · 누적 충격량 {:.1} N·s",
                            next.steps, next.cumulative_impulse_ns
                        )
                    } else {
                        format!(
                            "에피소드 종료 · 충돌 {}회 · 누적 충격량 {:.1} N·s",
                            next.collisions, next.cumulative_impulse_ns
                        )
                    };
                }
            }
            Err(error) => {
                self.simulation_running = false;
                self.status = format!("주행 시뮬레이션 오류: {error}");
            }
        }
        self.last_update = Instant::now();
    }

    fn draw_physics_editor(&mut self, ui: &mut egui::Ui) -> bool {
        let mut changed = false;
        let p = &mut self.physics;

        egui::CollapsingHeader::new("차체 · 조향 물성")
            .default_open(true)
            .show(ui, |ui| {
                changed |= ui
                    .add(egui::Slider::new(&mut p.mass_kg, 500.0..=8000.0).text("차량 질량 (kg)"))
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut p.max_steering_degrees, 10.0..=45.0)
                            .text("최대 조향각 (도)"),
                    )
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut p.vehicle_radius_m, 0.5..=4.0)
                            .text("차량 반경 (m)"),
                    )
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut p.front_axle_distance_m, 0.4..=4.0)
                            .text("전축 거리 (m)"),
                    )
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut p.rear_axle_distance_m, 0.4..=4.0)
                            .text("후축 거리 (m)"),
                    )
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut p.steering_time_constant_s, 0.05..=1.0)
                            .text("조향 시정수 (s)"),
                    )
                    .changed();
            });

        egui::CollapsingHeader::new("타이어 · 주행 저항")
            .default_open(false)
            .show(ui, |ui| {
                changed |= ui
                    .add(
                        egui::Slider::new(&mut p.tire_friction_coefficient, 0.2..=2.0)
                            .text("타이어 마찰계수 (μ)"),
                    )
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut p.front_cornering_stiffness_n_rad, 10000.0..=200000.0)
                            .text("전륜 코너링 강성 (N/rad)"),
                    )
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut p.rear_cornering_stiffness_n_rad, 10000.0..=200000.0)
                            .text("후륜 코너링 강성 (N/rad)"),
                    )
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut p.rolling_resistance_coeff, 0.001..=0.1)
                            .text("구름 저항 계수"),
                    )
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut p.aero_drag_coeff, 0.05..=3.0)
                            .text("공기 저항 계수"),
                    )
                    .changed();
            });

        egui::CollapsingHeader::new("구동 · 제동 · 속도 한계")
            .default_open(false)
            .show(ui, |ui| {
                changed |= ui
                    .add(
                        egui::Slider::new(&mut p.max_drive_force_n, 1000.0..=30000.0)
                            .text("최대 전진 구동력 (N)"),
                    )
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut p.max_reverse_force_n, 500.0..=15000.0)
                            .text("최대 후진 구동력 (N)"),
                    )
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut p.max_brake_force_n, 2000.0..=50000.0)
                            .text("최대 제동력 (N)"),
                    )
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut p.max_forward_speed_mps, 5.0..=60.0)
                            .text("최대 전진 속도 (m/s)"),
                    )
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut p.max_reverse_speed_mps, 2.0..=20.0)
                            .text("최대 후진 속도 (m/s)"),
                    )
                    .changed();
            });

        if ui.button("기본 물성값으로 복원").clicked() {
            self.physics = VehiclePhysics::default();
            changed = true;
        }
        changed
    }

    fn draw_model_selector(&mut self, ui: &mut egui::Ui, inputs_enabled: bool) {
        ui.separator();
        ui.strong("모델 및 파일명 설정");
        let profile_key = self.physics.profile_key();
        ui.label(format!("현재 물성 키: {profile_key}"));

        ui.add_enabled_ui(inputs_enabled, |ui| {
            ui.horizontal(|ui| {
                ui.label("모델 파일명");
                if ui
                    .add(
                        egui::TextEdit::singleline(&mut self.model_filename)
                            .desired_width(210.0)
                            .hint_text(DEFAULT_BEST_MODEL_FILE),
                    )
                    .changed()
                {
                    let active_path = self.active_model_path();
                    self.model_loaded = self.loaded_model_path.as_deref()
                        == Some(active_path.as_path())
                        && active_path.is_file();
                    self.persist_state();
                }
            });

            if ui.button("저장된 모델 목록 새로고침").clicked() {
                self.refresh_saved_models();
            }

            let active_path = self.active_model_path();
            let current_label = self
                .saved_models
                .iter()
                .find(|entry| entry.full_path() == active_path)
                .map(|entry| entry.label.clone())
                .unwrap_or_else(|| "저장된 모델 선택...".to_owned());

            let mut selected: Option<SavedModelEntry> = None;
            egui::ComboBox::from_id_salt("saved_driving_models")
                .selected_text(current_label)
                .width(280.0)
                .show_ui(ui, |ui| {
                    for entry in &self.saved_models {
                        let is_selected = entry.full_path() == active_path;
                        if ui.selectable_label(is_selected, &entry.label).clicked() {
                            selected = Some(entry.clone());
                        }
                    }
                });
            if let Some(entry) = selected {
                self.select_saved_model(&entry);
            }
        });

        let active_path = self.active_model_path();
        let display_name = active_path
            .strip_prefix(&self.project_dir)
            .map(|rel| rel.display().to_string())
            .unwrap_or_else(|_| active_path.display().to_string());
        ui.label(format!("사용 경로: {display_name}"));
        if active_path.is_file() {
            ui.colored_label(
                egui::Color32::from_rgb(30, 120, 50),
                "모델 파일 확인됨 (시뮬레이션 가능)",
            );
        } else {
            ui.colored_label(
                egui::Color32::from_rgb(170, 90, 20),
                "해당 물성/파일명의 모델 파일이 없습니다.",
            );
        }
    }

    pub(super) fn update(&mut self, context: &egui::Context, click_to_drive: bool) {
        self.poll_training();
        if self.simulation_running && self.last_update.elapsed() >= SIMULATION_INTERVAL {
            self.advance_simulation();
        }
        if self.training || self.simulation_running {
            context.request_repaint_after(Duration::from_millis(16));
        }

        egui::SidePanel::left("driving_controls")
            .default_width(340.0)
            .resizable(true)
            .show(context, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    if click_to_drive {
                        ui.heading("학습된 정책으로 목적지 주행");
                        ui.label("맵을 클릭하면 선택된 모델과 현재 차량 물성으로 해당 위치를 향해 주행합니다.");
                    } else {
                        ui.heading("차량 주행 학습");
                        ui.label("물성별로 독립된 주행 정책 모델을 생성·저장하며, 현재 선택된 모델과 파일명으로 시뮬레이션합니다.");
                        ui.label("승급 기준: 기본 90%, 주변 맵 85%+기본 85%, 전체 맵 90%+어려운 맵 80%+기본 85%; 각 기준 2회 연속 통과.");
                    }
                    ui.separator();
                    let inputs_enabled = !self.training && !self.simulation_running;
                    if !click_to_drive {
                        let mut params_changed = false;
                        ui.add_enabled_ui(inputs_enabled, |ui| {
                            params_changed |= ui
                                .add(
                                    egui::Slider::new(&mut self.episodes, 1..=5000)
                                        .text("학습 에피소드"),
                                )
                                .changed();
                            params_changed |= ui
                                .add(
                                    egui::Slider::new(&mut self.obstacle_count, 0..=64)
                                        .text("최대 랜덤 장애물 수"),
                                )
                                .changed();
                            ui.horizontal(|ui| {
                                ui.label("맵 시드");
                                params_changed |=
                                    ui.add(egui::DragValue::new(&mut self.seed).speed(1.0)).changed();
                            });
                            params_changed |= ui
                                .add(
                                    egui::Slider::new(&mut self.goal_x, 10.0..=95.0)
                                        .text("목적지 X (m)"),
                                )
                                .changed();
                            params_changed |= ui
                                .add(
                                    egui::Slider::new(&mut self.goal_y, 10.0..=95.0)
                                        .text("목적지 Y (m)"),
                                )
                                .changed();
                            if self.draw_physics_editor(ui) {
                                self.on_physics_changed();
                                params_changed = true;
                            }
                        });
                        if params_changed {
                            self.persist_state();
                        }
                    }
                    self.draw_model_selector(ui, inputs_enabled);
                    ui.separator();
                    let active_model_exists = self.active_model_path().is_file();
                    ui.vertical(|ui| {
                        if self.training {
                            if ui
                                .add_enabled(
                                    !self.stop_requested,
                                    egui::Button::new(if self.stop_requested {
                                        "중지 요청 중..."
                                    } else {
                                        "학습 중지"
                                    }),
                                )
                                .clicked()
                            {
                                match set_training_cancel(
                                    &self.library_path(),
                                    DRIVING_TRAINING_KIND,
                                    true,
                                ) {
                                    Ok(()) => {
                                        self.stop_requested = true;
                                        self.status =
                                            "학습 중지를 요청했습니다. 현재 에피소드를 안전하게 정리합니다."
                                                .to_owned();
                                    }
                                    Err(error) => {
                                        self.status =
                                            format!("학습 중지 요청 실패: {error}");
                                    }
                                }
                            }
                        }
                        if !click_to_drive {
                            if ui
                                .add_enabled(
                                    !self.training && !self.simulation_running,
                                    egui::Button::new("현재 물성으로 새 모델 학습 시작"),
                                )
                                .clicked()
                            {
                                self.start_training(false);
                            }
                            if ui
                                .add_enabled(
                                    self.training_model_path().is_file()
                                        && self.metrics_path().is_file()
                                        && self.curriculum_path().is_file()
                                        && !self.training
                                        && !self.simulation_running,
                                    egui::Button::new("현재 물성 모델 학습 이어가기"),
                                )
                                .clicked()
                            {
                                self.start_training(true);
                            }
                        }
                        if ui
                            .add_enabled(
                                active_model_exists
                                    && !self.training
                                    && (click_to_drive || !self.simulation_running),
                                egui::Button::new(if click_to_drive {
                                    if self.snapshot.is_some() {
                                        "시뮬레이션 다시 시작"
                                    } else {
                                        "시뮬레이션 시작"
                                    }
                                } else {
                                    "현재 모델로 주행 시뮬레이션 시작"
                                }),
                            )
                            .clicked()
                        {
                            self.start_simulation();
                        }
                    });
                    ui.label(&self.status);
                    if self.training {
                        ui.spinner();
                    }
                    if let Some(snapshot) = self.snapshot {
                        ui.separator();
                        ui.label(format!("고정 물성: {}", self.physics.summary()));
                        ui.label(format!(
                            "위치 ({:.1}, {:.1})m · 속도 {:.1} km/h",
                            snapshot.x,
                            snapshot.y,
                            snapshot.speed_mps * 3.6
                        ));
                        ui.label(format!(
                            "가속도 {:.2} m/s² · 횡가속도 {:.2} m/s² · 자이로 {:.3} rad/s",
                            snapshot.longitudinal_acceleration_mps2,
                            snapshot.lateral_acceleration_mps2,
                            snapshot.yaw_rate_rad_s
                        ));
                        ui.label(format!(
                            "전진 {:.0}% · 후진 {:.0}% · 브레이크 {:.0}% · 조향 {:.2}",
                            snapshot.throttle * 100.0,
                            snapshot.reverse * 100.0,
                            snapshot.brake * 100.0,
                            snapshot.steering
                        ));
                        ui.label(format!(
                            "현재 충격력 {:.0} N · 누적 충격력 {:.0} N · 누적 충격량 {:.1} N·s",
                            snapshot.collision_force_n,
                            snapshot.cumulative_force_n,
                            snapshot.cumulative_impulse_ns
                        ));
                    }
                });
            });

        if !click_to_drive && (self.training || !self.log.is_empty()) {
            egui::SidePanel::right("driving_training_log")
                .default_width(360.0)
                .min_width(260.0)
                .resizable(true)
                .show(context, |ui| {
                    ui.heading("학습 로그");
                    ui.separator();
                    if self.log.is_empty() {
                        ui.label("학습을 시작하면 진행 상황이 여기에 표시됩니다.");
                    } else {
                        egui::ScrollArea::vertical()
                            .stick_to_bottom(true)
                            .auto_shrink([false, false])
                            .show(ui, |ui| {
                                ui.code(&self.log);
                                ui.scroll_to_cursor(Some(egui::Align::BOTTOM));
                            });
                    }
                });
        }

        egui::CentralPanel::default().show(context, |ui| {
            ui.heading(if click_to_drive {
                "목표 클릭 주행 맵"
            } else {
                "주행 맵"
            });
            ui.label(if click_to_drive {
                "맵 안의 원하는 지점을 클릭해 목적지를 변경하세요."
            } else {
                "차량 물성(질량·조향·반경·축거·타이어·저항·구동·제동·속도)별 독립 모델 지원"
            });
            if let Some(snapshot) = self.snapshot {
                if let Some((goal_x, goal_y)) = draw_map(
                    ui,
                    &snapshot,
                    &self.trajectory,
                    self.physics.vehicle_radius_m,
                    click_to_drive,
                ) {
                    match set_driving_simulation_goal(
                        &self.library_path(),
                        snapshot,
                        goal_x,
                        goal_y,
                    ) {
                        Ok(updated) => {
                            self.simulation_running = updated.done == 0;
                            self.snapshot = Some(updated);
                            self.last_update = Instant::now();
                            self.status = format!(
                                "목적지를 ({goal_x:.1}, {goal_y:.1})m로 변경했습니다. 차량이 이동합니다."
                            );
                        }
                        Err(error) => {
                            self.status = format!("목적지 변경 실패: {error}");
                        }
                    }
                }
            } else {
                ui.label(if click_to_drive {
                    "저장된 모델을 선택하거나 2번 탭에서 학습한 뒤 시뮬레이션을 시작하세요."
                } else {
                    "물성을 설정하고 학습을 완료한 뒤, 선택된 모델로 주행 시뮬레이션을 시작하세요."
                });
            }
        });
    }
}

fn draw_map(
    ui: &mut egui::Ui,
    snapshot: &DrivingSnapshot,
    trajectory: &[egui::Pos2],
    vehicle_radius_m: f32,
    clickable: bool,
) -> Option<(f32, f32)> {
    let available_size = ui.available_size();
    let display_size = MAP_DISPLAY_SIZE.min(available_size.x).min(available_size.y);
    let (response, painter) = ui.allocate_painter(
        egui::vec2(display_size, display_size),
        if clickable {
            egui::Sense::click()
        } else {
            egui::Sense::hover()
        },
    );
    let map = response.rect.shrink(12.0);
    let point = |x: f32, y: f32| {
        egui::pos2(
            map.left() + x / MAP_SIZE * map.width(),
            map.bottom() - y / MAP_SIZE * map.height(),
        )
    };
    painter.rect_filled(map, 0.0, egui::Color32::from_rgb(245, 247, 242));
    painter.rect_stroke(
        map,
        0.0,
        egui::Stroke::new(1.5_f32, egui::Color32::DARK_GRAY),
    );
    for line in 1..10 {
        let offset = line as f32 / 10.0;
        let x = map.left() + offset * map.width();
        let y = map.top() + offset * map.height();
        painter.line_segment(
            [egui::pos2(x, map.top()), egui::pos2(x, map.bottom())],
            egui::Stroke::new(0.5_f32, egui::Color32::from_gray(220)),
        );
        painter.line_segment(
            [egui::pos2(map.left(), y), egui::pos2(map.right(), y)],
            egui::Stroke::new(0.5_f32, egui::Color32::from_gray(220)),
        );
    }
    for pair in trajectory.windows(2) {
        painter.line_segment(
            [point(pair[0].x, pair[0].y), point(pair[1].x, pair[1].y)],
            egui::Stroke::new(2.0_f32, egui::Color32::from_rgb(40, 115, 210)),
        );
    }

    for index in 0..(snapshot.obstacle_count as usize).min(snapshot.obstacle_x.len()) {
        let center = point(snapshot.obstacle_x[index], snapshot.obstacle_y[index]);
        let radius = snapshot.obstacle_radius[index] / MAP_SIZE * map.width();
        painter.circle_filled(center, radius, egui::Color32::from_rgb(110, 110, 110));
        painter.circle_stroke(
            center,
            radius,
            egui::Stroke::new(1.0_f32, egui::Color32::BLACK),
        );
    }

    let goal = point(snapshot.goal_x, snapshot.goal_y);
    painter.circle_filled(goal, 8.0, egui::Color32::from_rgb(40, 180, 80));
    painter.circle_stroke(
        goal,
        12.0,
        egui::Stroke::new(2.0_f32, egui::Color32::DARK_GREEN),
    );
    let car = point(snapshot.x, snapshot.y);
    let size = map.width() / MAP_SIZE * (vehicle_radius_m * 1.7).max(1.5);
    let forward = egui::vec2(snapshot.heading_rad.cos(), -snapshot.heading_rad.sin());
    let side = egui::vec2(-forward.y, forward.x);
    painter.add(egui::Shape::convex_polygon(
        vec![
            car + forward * size,
            car - forward * size * 0.7 + side * size * 0.65,
            car - forward * size * 0.7 - side * size * 0.65,
        ],
        egui::Color32::from_rgb(220, 55, 45),
        egui::Stroke::new(1.0_f32, egui::Color32::BLACK),
    ));
    if clickable && response.clicked() {
        if let Some(pointer) = response.interact_pointer_pos() {
            let x = ((pointer.x - map.left()) / map.width() * MAP_SIZE).clamp(0.0, MAP_SIZE);
            let y = ((map.bottom() - pointer.y) / map.height() * MAP_SIZE).clamp(0.0, MAP_SIZE);
            return Some((x, y));
        }
    }
    None
}
