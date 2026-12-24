use crate::trainer::{
    load_driving_policy, run_driving_training, set_driving_simulation_goal, set_training_cancel,
    start_driving_simulation, step_driving_simulation, DrivingSnapshot, TrainingEvent,
    TrainingOutcome, DRIVING_TRAINING_KIND,
};
use eframe::egui;
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver};
use std::thread;
use std::time::{Duration, Instant};

const MAP_SIZE: f32 = 100.0;
const MAP_DISPLAY_SIZE: f32 = 600.0;
const SIMULATION_INTERVAL: Duration = Duration::from_millis(100);

pub(super) struct DrivingLearning {
    project_dir: PathBuf,
    episodes: i32,
    obstacle_count: i32,
    seed: u32,
    goal_x: f32,
    goal_y: f32,
    mass_kg: f32,
    steering_degrees: f32,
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
            mass_kg: 1500.0,
            steering_degrees: 35.0,
            snapshot: None,
            trajectory: Vec::new(),
            simulation_running: false,
            training: false,
            stop_requested: false,
            receiver: None,
            log: String::new(),
            status: "주행 정책이 없습니다. 설정 후 학습을 시작하세요.".to_owned(),
            model_loaded: false,
            last_update: Instant::now(),
        };
        if app.model_path().is_file() {
            match load_driving_policy(&app.library_path(), &app.model_path()) {
                Ok(()) => {
                    app.model_loaded = true;
                    app.status = if app
                        .output_dir()
                        .join("driving_best_policy_stage_v3.pt")
                        .is_file()
                    {
                        "후진 기동까지 미세 조정된 주행 정책을 불러왔습니다.".to_owned()
                    } else {
                        "완료된 v2 주행 정책을 불러왔습니다. 후진 미세 조정을 시작할 수 있습니다."
                            .to_owned()
                    };
                }
                Err(error) => {
                    app.status = format!("저장된 주행 정책을 불러오지 못했습니다: {error}");
                }
            }
        } else if app.legacy_model_path().is_file()
            || app.previous_model_path().is_file()
            || app.previous_stage_model_path().is_file()
        {
            app.status =
                "이전 주행 모델은 현재 정책과 호환되지 않습니다. v2 학습 정책으로 미세 조정하세요."
                    .to_owned();
        }
        app
    }

    fn library_path(&self) -> PathBuf {
        self.project_dir
            .join("build")
            .join("Release")
            .join(format!("speed_trainer.{}", std::env::consts::DLL_EXTENSION))
    }

    fn output_dir(&self) -> PathBuf {
        self.project_dir.join("generated").join("driving")
    }

    fn model_path(&self) -> PathBuf {
        let reverse_tuned = self.output_dir().join("driving_best_policy_stage_v3.pt");
        if reverse_tuned.is_file() {
            reverse_tuned
        } else {
            let best_v2 = self.output_dir().join("driving_best_policy_stage_v2.pt");
            if best_v2.is_file() {
                best_v2
            } else {
                self.output_dir().join("driving_policy_stage_v2.pt")
            }
        }
    }

    fn training_model_path(&self) -> PathBuf {
        self.output_dir().join("driving_policy_stage_v3.pt")
    }

    fn legacy_model_path(&self) -> PathBuf {
        self.output_dir().join("driving_policy.pt")
    }

    fn previous_model_path(&self) -> PathBuf {
        self.output_dir().join("driving_best_policy_stage_v2.pt")
    }

    fn previous_stage_model_path(&self) -> PathBuf {
        self.output_dir().join("driving_policy_stage_v2.pt")
    }

    fn has_v2_model(&self) -> bool {
        self.previous_model_path().is_file() || self.previous_stage_model_path().is_file()
    }

    fn metrics_path(&self) -> PathBuf {
        self.output_dir().join("driving_curriculum_metrics_v3.csv")
    }

    fn curriculum_path(&self) -> PathBuf {
        self.output_dir().join("driving_curriculum_state_v3.csv")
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
        if resume
            && (!self.training_model_path().is_file()
                || !self.metrics_path().is_file()
                || !self.curriculum_path().is_file())
        {
            self.status =
                "이어 학습할 최신 정책, 학습 이력, 단계 상태 파일이 모두 필요합니다.".to_owned();
            return;
        }
        let initialized_from_v2 = self.has_v2_model();
        if let Err(error) = set_training_cancel(&library_path, DRIVING_TRAINING_KIND, false) {
            self.status = format!("학습 중지 상태 초기화 실패: {error}");
            return;
        }

        let (sender, receiver) = mpsc::channel();
        let output_dir = self.output_dir();
        let episodes = self.episodes;
        let obstacle_count = self.obstacle_count;
        let seed = self.seed;
        let goal_x = self.goal_x;
        let goal_y = self.goal_y;
        let mass_kg = self.mass_kg;
        let steering_degrees = self.steering_degrees;
        thread::spawn(move || {
            let result = run_driving_training(
                &library_path,
                &output_dir,
                episodes,
                obstacle_count,
                seed,
                goal_x,
                goal_y,
                mass_kg,
                steering_degrees,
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
            "저장된 전진·후진 학습을 이어갑니다.".to_owned()
        } else if initialized_from_v2 {
            "기존 v2 모델을 기반으로 전진·후진 미세 조정을 시작했습니다.".to_owned()
        } else {
            "기존 모델이 없어 무작위 초기화로 전진·후진 기본 학습을 시작했습니다.".to_owned()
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
                    match result {
                        Ok(TrainingOutcome::Completed) => {
                            match load_driving_policy(&self.library_path(), &self.model_path()) {
                                Ok(()) => {
                                    self.model_loaded = true;
                                    self.status =
                                    "학습 완료. 저장된 정책으로 주행 시뮬레이션을 실행할 수 있습니다."
                                        .to_owned();
                                }
                                Err(error) => {
                                    self.model_loaded = false;
                                    self.status = format!(
                                    "학습은 완료했지만 주행 정책을 불러오지 못했습니다: {error}"
                                );
                                }
                            }
                        }
                        Ok(TrainingOutcome::Cancelled) => {
                            match load_driving_policy(&self.library_path(), &self.model_path()) {
                                Ok(()) => {
                                    self.model_loaded = true;
                                    self.status = "학습을 중지했습니다. 완료한 에피소드까지 저장했고 이어서 학습할 수 있습니다."
                                        .to_owned();
                                }
                                Err(error) => {
                                    self.model_loaded = false;
                                    self.status = format!(
                                        "학습은 중지했지만 저장된 정책을 불러오지 못했습니다: {error}"
                                    );
                                }
                            }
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
        if !self.model_loaded {
            match load_driving_policy(&self.library_path(), &self.model_path()) {
                Ok(()) => self.model_loaded = true,
                Err(error) => {
                    self.status = format!("주행 정책 로드 실패: {error}");
                    return;
                }
            }
        }
        match start_driving_simulation(
            &self.library_path(),
            self.seed,
            self.obstacle_count,
            self.goal_x,
            self.goal_y,
            self.mass_kg,
            self.steering_degrees,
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
                    format!("시드 {}로 새 주행 에피소드를 시작했습니다.", self.seed)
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

    pub(super) fn update(&mut self, context: &egui::Context, click_to_drive: bool) {
        self.poll_training();
        if self.simulation_running && self.last_update.elapsed() >= SIMULATION_INTERVAL {
            self.advance_simulation();
        }
        if self.training || self.simulation_running {
            context.request_repaint_after(Duration::from_millis(16));
        }

        egui::SidePanel::left("driving_controls")
            .default_width(320.0)
            .resizable(true)
            .show(context, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    if click_to_drive {
                        ui.heading("학습된 정책으로 목적지 주행");
                        ui.label("맵을 클릭하면 학습된 PPO 차량이 해당 위치를 향해 실시간으로 주행합니다.");
                        ui.label(if self.model_loaded {
                            "2번 탭에서 학습된 주행 정책을 사용합니다."
                        } else {
                            "2번 탭에서 먼저 주행 정책을 학습하거나 저장된 정책을 준비하세요."
                        });
                    } else {
                        ui.heading("차량 주행 학습");
                        ui.label("전진·후진 전문가 시범과 PPO 학습을 결합하고, 성공률에 따라 난이도를 조절합니다.");
                        ui.label(if self.has_v2_model() {
                            "시작 시 기존 v2 모델의 가중치를 이어받습니다."
                        } else {
                            "기존 v2 모델이 없어 처음부터 전진·후진 기본 학습을 진행합니다."
                        });
                        ui.label("기본 목적지 숙달 후 주변 맵, 전체 맵 순서로 진행합니다.");
                        ui.label("승급 기준: 기본 90%, 주변 맵 85%+기본 85%, 전체 맵 90%+어려운 맵 80%+기본 85%; 각 기준 2회 연속 통과.");
                    }
                    ui.separator();
                    let inputs_enabled = !self.training && !self.simulation_running;
                    if !click_to_drive {
                        ui.add_enabled_ui(inputs_enabled, |ui| {
                            ui.add(egui::Slider::new(&mut self.episodes, 1..=5000).text("학습 에피소드"));
                            ui.add(
                                egui::Slider::new(&mut self.obstacle_count, 0..=64)
                                    .text("최대 랜덤 장애물 수"),
                            );
                            ui.horizontal(|ui| {
                                ui.label("맵 시드");
                                ui.add(egui::DragValue::new(&mut self.seed).speed(1.0));
                            });
                            ui.add(
                                egui::Slider::new(&mut self.goal_x, 10.0..=95.0)
                                    .text("목적지 X (m)"),
                            );
                            ui.add(
                                egui::Slider::new(&mut self.goal_y, 10.0..=95.0)
                                    .text("목적지 Y (m)"),
                            );
                            ui.add(
                                egui::Slider::new(&mut self.mass_kg, 500.0..=8000.0)
                                    .text("차량 질량 (kg)"),
                            );
                            ui.add(
                                egui::Slider::new(&mut self.steering_degrees, 10.0..=45.0)
                                    .text("최대 조향각 (도)"),
                            );
                        });
                        ui.label("차량 질량과 최대 조향각은 이 학습 전체에서 고정됩니다.");
                    }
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
                            let start_label = if self.has_v2_model() {
                                "기존 v2 기반 전진·후진 미세 조정 시작"
                            } else {
                                "처음부터 전진·후진 기본 학습 시작"
                            };
                            if ui
                                .add_enabled(
                                    !self.training && !self.simulation_running,
                                    egui::Button::new(start_label),
                                )
                                .clicked()
                            {
                                self.start_training(false);
                            }
                            if ui
                                .add_enabled(
                                    self.model_loaded
                                        && self.metrics_path().is_file()
                                        && self.curriculum_path().is_file()
                                        && !self.training
                                        && !self.simulation_running,
                                    egui::Button::new("전진·후진 학습 이어가기"),
                                )
                                .clicked()
                            {
                                self.start_training(true);
                            }
                        }
                        if ui
                            .add_enabled(
                                self.model_loaded
                                    && !self.training
                                    && (click_to_drive || !self.simulation_running),
                                egui::Button::new(if click_to_drive {
                                    if self.snapshot.is_some() {
                                        "시뮬레이션 다시 시작"
                                    } else {
                                        "시뮬레이션 시작"
                                    }
                                } else {
                                    "주행 시뮬레이션 시작"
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
                        ui.label(format!(
                            "고정 사양: 질량 {:.0}kg · 최대 조향각 {:.1}°",
                            self.mass_kg, self.steering_degrees
                        ));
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
                "차량 입력: 질량·조향 한계 | 센서: 가속도·자이로·장애물 거리"
            });
            if let Some(snapshot) = self.snapshot {
                if let Some((goal_x, goal_y)) =
                    draw_map(ui, &snapshot, &self.trajectory, click_to_drive)
                {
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
                    "2번 탭에서 학습된 정책을 불러온 뒤 시뮬레이션을 시작하세요."
                } else {
                    "학습을 완료한 뒤 주행 시뮬레이션을 시작하세요."
                });
            }
        });
    }
}

fn draw_map(
    ui: &mut egui::Ui,
    snapshot: &DrivingSnapshot,
    trajectory: &[egui::Pos2],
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
    let size = map.width() / MAP_SIZE * 2.2;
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
