use crate::charts::{draw_chart, draw_inference_chart};
use crate::config::{
    VehicleInfo, BRAKE_MODEL_SUFFIX, MODEL_COUNT, SPEED_AXIS_MAX, TRAINING_EPISODES,
    TRAINING_STAGES, VEHICLES,
};
use crate::data::{has_complete_training_data, has_existing_training_data, load_episode, Episode};
use crate::driving_ui::DrivingLearning;
use crate::inference::INFERENCE_CHART_SIZE;
use crate::inference::{ModelResponse, LIVE_UPDATE_INTERVAL};
use crate::trainer::{
    load_saved_models, run_cpp_training, run_saved_models_step_from_speeds, set_training_cancel,
    TrainingEvent, TrainingOutcome, SPEED_TRAINING_KIND,
};
use eframe::egui;
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver};
use std::thread;
use std::time::{Duration, Instant};

pub(super) struct TrainingApp {
    project_dir: PathBuf,
    active_tab: AppTab,
    driving: DrivingLearning,
    episodes: Vec<Episode>,
    selected_episode: usize,
    status: String,
    training: bool,
    stop_requested: bool,
    receiver: Option<Receiver<TrainingEvent>>,
    log: String,
    font_warning: Option<String>,
    target_speed: f32,
    models_loaded: bool,
    model_responses: Vec<Vec<ModelResponse>>,
    last_live_update: Instant,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AppTab {
    Speed,
    Driving,
    DrivingDemo,
}

impl TrainingApp {
    pub(super) fn set_font_warning(&mut self, warning: String) {
        self.font_warning = Some(warning);
    }

    pub(super) fn new() -> Self {
        let project_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("GUI directory must be inside the project")
            .to_path_buf();

        let mut app = Self {
            project_dir: project_dir.clone(),
            active_tab: AppTab::Speed,
            driving: DrivingLearning::new(project_dir),
            episodes: Vec::new(),
            selected_episode: 0,
            status: String::new(),
            training: false,
            stop_requested: false,
            receiver: None,
            log: String::new(),
            font_warning: None,
            target_speed: 80.0,
            models_loaded: false,
            model_responses: Vec::new(),
            last_live_update: Instant::now(),
        };
        app.reload_results();
        let generated_dir = app.project_dir.join("generated");
        if has_complete_training_data(&generated_dir) {
            match app.load_saved_models() {
                Ok(()) => app.reset_model_responses(),
                Err(error) => {
                    app.status = format!("저장된 학습 데이터를 불러오지 못했습니다: {error}");
                }
            }
        } else if has_existing_training_data(&generated_dir) {
            app.status =
                "기존 학습 데이터가 있습니다. 단계별 체크포인트를 만들려면 학습 버튼을 눌러주세요."
                    .to_owned();
        } else {
            app.start_training();
        }
        app
    }

    fn library_path(&self) -> PathBuf {
        self.project_dir
            .join("build")
            .join("Release")
            .join(format!("speed_trainer.{}", std::env::consts::DLL_EXTENSION))
    }

    fn model_path(&self, vehicle: &VehicleInfo, episode: usize) -> PathBuf {
        self.project_dir.join("generated").join(format!(
            "model_{}{BRAKE_MODEL_SUFFIX}_episode{episode}.pt",
            vehicle.model_key
        ))
    }

    fn result_path(&self, vehicle: &VehicleInfo) -> PathBuf {
        self.project_dir.join("generated").join(vehicle.result_file)
    }

    fn load_saved_models(&mut self) -> Result<(), String> {
        let library_path = self.library_path();
        let model_paths = std::array::from_fn(|index| {
            self.model_path(
                &VEHICLES[index / TRAINING_STAGES.len()],
                TRAINING_STAGES[index % TRAINING_STAGES.len()],
            )
        });
        load_saved_models(&library_path, &model_paths)?;
        self.models_loaded = true;
        Ok(())
    }

    fn reset_model_responses(&mut self) {
        if !self.models_loaded {
            return;
        }
        self.model_responses = VEHICLES
            .iter()
            .map(|_| {
                TRAINING_STAGES
                    .iter()
                    .map(|_| ModelResponse::reset())
                    .collect()
            })
            .collect();
        self.last_live_update = Instant::now();
    }

    fn advance_model_responses(&mut self) -> Result<(), String> {
        if !self.models_loaded {
            return Ok(());
        }
        let library_path = self.library_path();
        let current_speeds = std::array::from_fn(|index| {
            self.model_responses[index / TRAINING_STAGES.len()][index % TRAINING_STAGES.len()]
                .current_speed()
        });
        let (next_speeds, throttle_inputs, brake_inputs) =
            run_saved_models_step_from_speeds(&library_path, self.target_speed, current_speeds)?;
        for index in 0..MODEL_COUNT {
            self.model_responses[index / TRAINING_STAGES.len()][index % TRAINING_STAGES.len()]
                .append(
                    next_speeds[index],
                    throttle_inputs[index],
                    brake_inputs[index],
                );
        }
        self.last_live_update = Instant::now();
        Ok(())
    }

    fn reload_results(&mut self) {
        self.episodes.clear();
        let mut errors = Vec::new();

        for vehicle in VEHICLES {
            let path = self.result_path(&vehicle);
            if !path.exists() {
                continue;
            }
            match load_episode(&path, vehicle.name, TRAINING_EPISODES, vehicle.max_speed) {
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
            "차량별 학습 결과가 없습니다.".to_owned()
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
        if let Err(error) = set_training_cancel(&library_path, SPEED_TRAINING_KIND, false) {
            self.status = format!("학습 중지 상태 초기화 실패: {error}");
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
        self.stop_requested = false;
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
                    self.stop_requested = false;
                    match result {
                        Ok(TrainingOutcome::Completed) => {
                            self.reload_results();
                            match self.load_saved_models() {
                                Ok(()) => {
                                    self.reset_model_responses();
                                    self.status = "경차·트럭·스포츠카 3종 모델의 300회 학습을 완료하고 그래프를 갱신했습니다.".to_owned();
                                }
                                Err(error) => {
                                    self.status = format!("학습은 완료했지만 저장된 모델을 불러오지 못했습니다: {error}");
                                }
                            }
                        }
                        Ok(TrainingOutcome::Cancelled) => {
                            self.status =
                                "학습을 중지했습니다. 이미 저장된 체크포인트는 유지됩니다."
                                    .to_owned();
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

        egui::TopBottomPanel::top("main_tabs").show(context, |ui| {
            ui.horizontal(|ui| {
                ui.selectable_value(&mut self.active_tab, AppTab::Speed, "속도 학습");
                ui.selectable_value(&mut self.active_tab, AppTab::Driving, "차량 주행 학습");
                ui.selectable_value(
                    &mut self.active_tab,
                    AppTab::DrivingDemo,
                    "목표 클릭 주행 예제",
                );
            });
        });

        if matches!(self.active_tab, AppTab::Driving | AppTab::DrivingDemo) {
            self.driving
                .update(context, self.active_tab == AppTab::DrivingDemo);
            return;
        }

        egui::SidePanel::left("training_controls")
            .default_width(320.0)
            .resizable(true)
            .show(context, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.heading("차량 속도 제어 학습 결과");
                    ui.label("차량별 학습 단계 제어 결과를 3행 × 4열 그래프로 비교합니다.");
                    ui.add_space(8.0);

                    ui.horizontal(|ui| {
                        ui.label("C++ 연동: C ABI FFI");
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
                                    SPEED_TRAINING_KIND,
                                    true,
                                ) {
                                    Ok(()) => {
                                        self.stop_requested = true;
                                        self.status =
                                            "학습 중지를 요청했습니다. 현재 연산을 마친 뒤 중지합니다."
                                                .to_owned();
                                    }
                                    Err(error) => {
                                        self.status =
                                            format!("학습 중지 요청 실패: {error}");
                                    }
                                }
                            }
                        } else if ui
                            .add_enabled(true, egui::Button::new("학습 시작 / 다시 학습"))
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
                            egui::Slider::new(&mut self.target_speed, 0.0..=SPEED_AXIS_MAX)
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

                    if self.model_responses.is_empty() && !self.training {
                        ui.label(
                            "모델을 준비하는 중입니다. 학습 완료 후 차량별·단계별 그래프가 표시됩니다.",
                        );
                    }

                    if !self.episodes.is_empty() {
                        ui.separator();
                        ui.heading("학습 당시 에피소드");
                        for (index, episode) in self.episodes.iter().enumerate() {
                            let label =
                                format!("{} · Episode {}", episode.vehicle_name, episode.number);
                            if ui
                                .selectable_label(self.selected_episode == index, label)
                                .clicked()
                            {
                                self.selected_episode = index;
                            }
                        }

                        let episode = &self.episodes[self.selected_episode];
                        ui.label(format!(
                            "{} 학습 차량: {} km/h",
                            episode.vehicle_name, episode.max_speed as u32
                        ));
                        if let (Some(first), Some(last)) =
                            (episode.samples.first(), episode.samples.last())
                        {
                            ui.label(format!(
                                "목표: {:.1} km/h | 현재: {:.1} km/h\n스로틀: {:.1}% | 브레이크: {:.1}%",
                                first.target_speed, last.current_speed, last.throttle, last.brake
                            ));
                        }
                    }

                    if !self.log.is_empty() {
                        ui.separator();
                        ui.collapsing("학습 프로그램 출력", |ui| {
                            ui.code(&self.log);
                        });
                    }
                });
            });

        egui::CentralPanel::default().show(context, |ui| {
            egui::ScrollArea::both()
                .auto_shrink([false, false])
                .scroll_bar_visibility(egui::scroll_area::ScrollBarVisibility::AlwaysVisible)
                .show(ui, |ui| {
                    if !self.model_responses.is_empty() {
                        for (vehicle_index, vehicle) in VEHICLES.iter().enumerate() {
                            ui.heading(vehicle.name);
                            ui.horizontal(|ui| {
                                for (stage_index, stage) in TRAINING_STAGES.iter().enumerate() {
                                    ui.vertical(|ui| {
                                        ui.set_min_width(INFERENCE_CHART_SIZE[0]);
                                        draw_inference_chart(
                                            ui,
                                            *stage,
                                            &self.model_responses[vehicle_index][stage_index],
                                            self.target_speed,
                                        );
                                    });
                                }
                            });
                        }
                    }

                    if let Some(episode) = self.episodes.get(self.selected_episode) {
                        ui.collapsing(
                            format!(
                                "학습 당시 에피소드 그래프 · {} Episode {}",
                                episode.vehicle_name, episode.number
                            ),
                            |ui| draw_chart(ui, episode),
                        );
                    }
                });
        });
    }
}
