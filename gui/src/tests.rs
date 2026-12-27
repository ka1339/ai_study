use crate::config::{BRAKE_MODEL_SUFFIX, MODEL_COUNT, SPEED_AXIS_MAX, TRAINING_STAGES, VEHICLES};
use crate::data::{has_complete_training_data, has_existing_training_data, load_episode};
use crate::font::install_korean_font;
use crate::inference::{ModelResponse, MAX_LIVE_SAMPLES};
use crate::trainer::{
    load_driving_policy, load_saved_models, run_cpp_training, run_driving_training,
    run_driving_training_with_physics, run_saved_models_step_from_speeds,
    set_driving_simulation_goal, set_training_cancel, start_driving_simulation,
    start_driving_simulation_with_physics, step_driving_simulation, TrainingEvent,
    TrainingOutcome, VehiclePhysics, DRIVING_TRAINING_KIND, SPEED_TRAINING_KIND,
};
use eframe::egui;
use std::fs;
use std::path::PathBuf;
use std::sync::mpsc;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

static SPEED_TRAINING_TEST_LOCK: Mutex<()> = Mutex::new(());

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

fn trainer_library_path() -> PathBuf {
    std::env::var_os("SPEED_TRAINER_DLL")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .parent()
                .unwrap()
                .join("build")
                .join("Release")
                .join(format!("speed_trainer.{}", std::env::consts::DLL_EXTENSION))
        })
}

#[test]
fn loads_episode_samples_from_csv() {
    let path = write_temp_csv(
        "time,target_speed,current_speed,throttle,brake\n0,80,0,50.5,0\n1,80,1,45,3.5\n",
    );
    let result = load_episode(&path, "경차", 300, 150.0);
    fs::remove_file(path).unwrap();

    let episode = result.unwrap();
    assert_eq!(episode.number, 300);
    assert_eq!(episode.vehicle_name, "경차");
    assert_eq!(episode.samples.len(), 2);
    assert_eq!(episode.samples[1].current_speed, 1.0);
    assert_eq!(episode.samples[1].throttle, 45.0);
    assert_eq!(episode.samples[1].brake, 3.5);
}

#[test]
fn rejects_rows_with_missing_columns() {
    let path = write_temp_csv("time,target_speed,current_speed,throttle,brake\n0,80,0\n");
    let result = load_episode(&path, "경차", 300, 150.0);
    fs::remove_file(path).unwrap();

    assert!(matches!(result, Err(error) if error.contains("열 개수")));
}

#[test]
fn invokes_cpp_training_through_ffi() {
    let _training_guard = SPEED_TRAINING_TEST_LOCK.lock().unwrap();
    let output_dir =
        std::env::temp_dir().join(format!("training-results-ffi-{}", std::process::id()));
    let library_path = trainer_library_path();
    let (sender, receiver) = mpsc::channel();

    let result = run_cpp_training(&library_path, &output_dir, &sender);
    assert!(result.is_ok(), "{result:?}");
    assert!(receiver.try_iter().any(|event| matches!(
        event,
        TrainingEvent::Progress(message) if message.contains("All three vehicle models trained")
    )));
    for vehicle in VEHICLES {
        let csv = fs::read_to_string(output_dir.join(vehicle.result_file)).unwrap();
        assert_eq!(
            csv.lines().next(),
            Some("time,target_speed,current_speed,throttle,brake")
        );
        assert_eq!(csv.lines().count(), 301);
        for episode in TRAINING_STAGES {
            assert!(output_dir
                .join(format!(
                    "model_{}{BRAKE_MODEL_SUFFIX}_episode{episode}.pt",
                    vehicle.model_key
                ))
                .is_file());
        }
    }
    let model_paths = std::array::from_fn(|index| {
        let vehicle = VEHICLES[index / TRAINING_STAGES.len()];
        let episode = TRAINING_STAGES[index % TRAINING_STAGES.len()];
        output_dir.join(format!(
            "model_{}{BRAKE_MODEL_SUFFIX}_episode{episode}.pt",
            vehicle.model_key
        ))
    });
    load_saved_models(&library_path, &model_paths).unwrap();
    let mut current_speeds = [0.0; MODEL_COUNT];
    for step_index in 0..5 {
        let (next_speeds, throttles, brakes) =
            run_saved_models_step_from_speeds(&library_path, 80.0, current_speeds).unwrap();
        assert!(next_speeds.iter().enumerate().all(|(index, speed)| {
            let vehicle = VEHICLES[index / TRAINING_STAGES.len()];
            speed.is_finite() && (0.0..=vehicle.max_speed).contains(speed)
        }));
        if step_index == 0 {
            assert!(
                next_speeds.iter().all(|speed| *speed > 0.0),
                "every checkpoint should accelerate a stopped vehicle toward an 80 km/h target"
            );
        }
        assert!(throttles
            .iter()
            .all(|throttle| (0.0..=100.0).contains(throttle)));
        assert!(brakes.iter().all(|brake| (0.0..=100.0).contains(brake)));
        current_speeds = next_speeds;
    }
    let (next_speeds, throttles, brakes) =
        run_saved_models_step_from_speeds(&library_path, SPEED_AXIS_MAX, current_speeds).unwrap();
    assert!(next_speeds.iter().enumerate().all(|(index, speed)| {
        let vehicle = VEHICLES[index / TRAINING_STAGES.len()];
        speed.is_finite() && (0.0..=vehicle.max_speed).contains(speed)
    }));
    assert!(throttles
        .iter()
        .all(|throttle| (0.0..=100.0).contains(throttle)));
    assert!(brakes.iter().all(|brake| (0.0..=100.0).contains(brake)));
    let braking_speeds = [100.0; MODEL_COUNT];
    let (_, _, braking_inputs) =
        run_saved_models_step_from_speeds(&library_path, 40.0, braking_speeds).unwrap();
    assert!(
        braking_inputs.iter().any(|brake| *brake > 1.0),
        "models should learn to apply the brake after a downward target change"
    );
    fs::remove_dir_all(output_dir).unwrap();
}

#[test]
fn keeps_only_the_latest_live_samples() {
    let mut response = ModelResponse::reset();
    for step in 0..=MAX_LIVE_SAMPLES {
        response.append(step as f32, step as f32, 100.0 - step as f32);
    }

    assert_eq!(response.steps_elapsed, MAX_LIVE_SAMPLES + 1);
    assert_eq!(response.current_speeds.len(), MAX_LIVE_SAMPLES);
    assert_eq!(response.current_speed(), MAX_LIVE_SAMPLES as f32);
}

#[test]
fn recognizes_complete_vehicle_stage_training_data() {
    let generated_dir =
        std::env::temp_dir().join(format!("training-results-data-{}", std::process::id()));
    fs::create_dir_all(&generated_dir).unwrap();
    assert!(!has_complete_training_data(&generated_dir));
    assert!(!has_existing_training_data(&generated_dir));

    for vehicle in VEHICLES {
        fs::write(generated_dir.join(vehicle.result_file), "").unwrap();
        assert!(has_existing_training_data(&generated_dir));
        for episode in TRAINING_STAGES {
            fs::write(
                generated_dir.join(format!(
                    "model_{}{BRAKE_MODEL_SUFFIX}_episode{episode}.pt",
                    vehicle.model_key
                )),
                "",
            )
            .unwrap();
        }
    }
    assert!(has_complete_training_data(&generated_dir));
    fs::remove_dir_all(generated_dir).unwrap();
}

#[test]
fn stops_speed_training_when_requested() {
    let _training_guard = SPEED_TRAINING_TEST_LOCK.lock().unwrap();
    let output_dir = std::env::temp_dir().join(format!(
        "training-results-stop-speed-{}",
        std::process::id()
    ));
    let library_path = trainer_library_path();
    set_training_cancel(&library_path, SPEED_TRAINING_KIND, false).unwrap();
    set_training_cancel(&library_path, SPEED_TRAINING_KIND, true).unwrap();
    let (sender, _receiver) = mpsc::channel();

    let outcome = run_cpp_training(&library_path, &output_dir, &sender).unwrap();
    assert_eq!(outcome, TrainingOutcome::Cancelled);
    set_training_cancel(&library_path, SPEED_TRAINING_KIND, false).unwrap();
    fs::remove_dir_all(output_dir).unwrap();
}

#[test]
fn trains_and_runs_seeded_driving_simulation() {
    let _training_guard = SPEED_TRAINING_TEST_LOCK.lock().unwrap();
    let output_dir = std::env::temp_dir().join(format!(
        "training-results-driving-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let library_path = trainer_library_path();
    let (sender, receiver) = mpsc::channel();

    run_driving_training(
        &library_path,
        &output_dir,
        4,
        4,
        1234,
        30.0,
        30.0,
        1500.0,
        35.0,
        false,
        &sender,
    )
    .unwrap();
    assert!(output_dir.join("driving_policy_stage_v3.pt").is_file());
    assert!(output_dir.join("driving_best_policy_stage_v3.pt").is_file());
    assert!(output_dir.join("driving_optimizer_stage_v3.pt").is_file());
    assert!(output_dir.join("driving_curriculum_state_v3.csv").is_file());
    let metrics = fs::read_to_string(output_dir.join("driving_curriculum_metrics_v3.csv")).unwrap();
    assert_eq!(
        metrics.lines().next(),
        Some("episode,seed,obstacle_count,goal_x_m,goal_y_m,mass_kg,steering_degrees,success,steps,collisions,cumulative_force_n,cumulative_impulse_ns,stage,expert_success,reverse_demo_success,reverse_steps")
    );
    assert_eq!(metrics.lines().count(), 5);
    let first_episode_obstacles = metrics
        .lines()
        .nth(1)
        .unwrap()
        .split(',')
        .nth(2)
        .unwrap()
        .parse::<usize>()
        .unwrap();
    let second_episode_obstacles = metrics
        .lines()
        .nth(2)
        .unwrap()
        .split(',')
        .nth(2)
        .unwrap()
        .parse::<usize>()
        .unwrap();
    assert!(first_episode_obstacles < 4);
    assert!(second_episode_obstacles <= 4);
    let first_episode_fields: Vec<_> = metrics.lines().nth(1).unwrap().split(',').collect();
    let first_goal_x = first_episode_fields[3].parse::<f32>().unwrap();
    let first_goal_y = first_episode_fields[4].parse::<f32>().unwrap();
    assert!(f32::hypot(first_goal_x - 8.0, first_goal_y - 8.0) < f32::hypot(22.0, 22.0));
    for row in metrics.lines().skip(1) {
        let fields: Vec<_> = row.split(',').collect();
        assert_eq!(fields[5].parse::<f32>().unwrap(), 1500.0);
        assert_eq!(fields[6].parse::<f32>().unwrap(), 35.0);
    }

    run_driving_training(
        &library_path,
        &output_dir,
        2,
        4,
        1234,
        30.0,
        30.0,
        1500.0,
        35.0,
        true,
        &sender,
    )
    .unwrap();
    let mismatched_resume = run_driving_training(
        &library_path,
        &output_dir,
        1,
        4,
        1234,
        31.0,
        30.0,
        1500.0,
        35.0,
        true,
        &sender,
    );
    assert!(matches!(
        mismatched_resume,
        Err(error) if error.contains("같은 목적지")
    ));
    let accumulated_metrics =
        fs::read_to_string(output_dir.join("driving_curriculum_metrics_v3.csv")).unwrap();
    assert_eq!(accumulated_metrics.lines().count(), 7);
    for (expected_episode, row) in accumulated_metrics.lines().skip(1).enumerate() {
        assert_eq!(
            row.split(',').next().unwrap().parse::<usize>().unwrap(),
            expected_episode + 1
        );
    }
    let progress_messages: Vec<_> = receiver
        .try_iter()
        .filter_map(|event| match event {
            TrainingEvent::Progress(message) => Some(message),
            TrainingEvent::Finished(_) => None,
        })
        .collect();
    assert!(progress_messages
        .iter()
        .any(|message| message.contains("저장했습니다")));
    assert!(progress_messages
        .iter()
        .any(|message| message.contains("최근") && !message.contains("NaN")));
    assert!(progress_messages
        .iter()
        .any(|message| message.contains("고정 평가")));
    assert!(progress_messages
        .iter()
        .any(|message| message.contains("후진 ") && message.contains("80% 기준")));

    load_driving_policy(
        &library_path,
        &output_dir.join("driving_best_policy_stage_v3.pt"),
    )
    .unwrap();
    let first = start_driving_simulation(&library_path, 1234, 4, 30.0, 30.0, 1500.0, 35.0).unwrap();
    let second =
        start_driving_simulation(&library_path, 1234, 4, 30.0, 30.0, 1500.0, 35.0).unwrap();
    assert_eq!(first.obstacle_count, 4);
    assert_eq!(first.obstacle_x, second.obstacle_x);
    assert_eq!(first.obstacle_y, second.obstacle_y);
    assert_eq!(first.x, 8.0);
    assert_eq!(first.y, 8.0);

    let next = step_driving_simulation(&library_path, second).unwrap();
    start_driving_simulation(&library_path, 1234, 4, 30.0, 30.0, 1500.0, 35.0).unwrap();
    let repeated = step_driving_simulation(&library_path, first).unwrap();
    assert_eq!(next.x, repeated.x);
    assert_eq!(next.y, repeated.y);
    assert!(next.x.is_finite() && next.y.is_finite());
    assert!(next.speed_mps.is_finite() && next.speed_mps > 0.0);
    assert!(next.longitudinal_acceleration_mps2.is_finite());
    assert!(next.yaw_rate_rad_s.is_finite());
    assert!(next.cumulative_force_n >= 0.0);
    assert!(next.cumulative_impulse_ns >= 0.0);
    assert!((0.0..=1.0).contains(&next.throttle));
    assert!((0.0..=1.0).contains(&next.reverse));
    assert!((0.0..=1.0).contains(&next.brake));
    assert!(next.throttle == 0.0 || next.reverse == 0.0);

    let redirected = set_driving_simulation_goal(&library_path, repeated, 45.0, 40.0).unwrap();
    assert_eq!(redirected.goal_x, 45.0);
    assert_eq!(redirected.goal_y, 40.0);
    assert_eq!(redirected.steps, repeated.steps);
    let redirected_next = step_driving_simulation(&library_path, redirected).unwrap();
    assert_eq!(redirected_next.goal_x, 45.0);
    assert_eq!(redirected_next.goal_y, 40.0);
    let mut stable_snapshot = redirected_next;
    for _ in 0..50 {
        if stable_snapshot.done != 0 {
            break;
        }
        stable_snapshot = step_driving_simulation(&library_path, stable_snapshot).unwrap();
        assert!(stable_snapshot.x.is_finite() && stable_snapshot.y.is_finite());
        assert!(stable_snapshot.speed_mps.is_finite());
        assert!(stable_snapshot.lateral_acceleration_mps2.is_finite());
        assert!(stable_snapshot.yaw_rate_rad_s.is_finite());
    }

    let reverse_test =
        start_driving_simulation(&library_path, 1234, 0, 30.0, 30.0, 1500.0, 35.0).unwrap();
    let reverse_goal = set_driving_simulation_goal(&library_path, reverse_test, 4.0, 8.0).unwrap();
    let mut reverse_step = step_driving_simulation(&library_path, reverse_goal).unwrap();
    assert!(reverse_step.reverse > 0.0);
    for _ in 0..20 {
        assert_eq!(reverse_step.collisions, 0);
        if reverse_step.done != 0 {
            break;
        }
        reverse_step = step_driving_simulation(&library_path, reverse_step).unwrap();
    }
    assert_eq!(reverse_step.collisions, 0);

    let mut stop_snapshot =
        start_driving_simulation(&library_path, 1234, 0, 30.0, 30.0, 1500.0, 35.0).unwrap();
    for _ in 0..500 {
        if stop_snapshot.done != 0 {
            break;
        }
        stop_snapshot = step_driving_simulation(&library_path, stop_snapshot).unwrap();
    }
    assert_eq!(stop_snapshot.success, 1);
    assert_eq!(stop_snapshot.speed_mps, 0.0);

    run_driving_training(
        &library_path,
        &output_dir,
        8,
        4,
        5678,
        30.0,
        30.0,
        1500.0,
        35.0,
        true,
        &sender,
    )
    .unwrap();
    let curriculum_metrics =
        fs::read_to_string(output_dir.join("driving_curriculum_metrics_v3.csv")).unwrap();
    let stage_rows: Vec<_> = curriculum_metrics.lines().skip(7).collect();
    assert_eq!(stage_rows.len(), 8);
    assert!(stage_rows.iter().all(|row| {
        let fields: Vec<_> = row.split(',').collect();
        let obstacles = fields[2].parse::<usize>().unwrap();
        let stage = fields[12].parse::<usize>().unwrap();
        obstacles <= 4 && stage <= 2
    }));
    assert!(stage_rows.iter().all(|row| {
        let fields: Vec<_> = row.split(',').collect();
        fields[5].parse::<f32>().unwrap() == 1500.0 && fields[6].parse::<f32>().unwrap() == 35.0
    }));
    let curriculum_state =
        fs::read_to_string(output_dir.join("driving_curriculum_state_v3.csv")).unwrap();
    let state_fields: Vec<_> = curriculum_state.trim().split(',').collect();
    assert_eq!(state_fields[0], "3");
    let saved_stage = state_fields[1].parse::<usize>().unwrap();
    assert!(saved_stage <= 3);
    assert_eq!(state_fields.len(), 12);
    let difficulty = state_fields[4].parse::<f32>().unwrap();
    assert!((0.05..=1.0).contains(&difficulty));
    let curriculum_window_episodes = state_fields[5].parse::<usize>().unwrap();
    let curriculum_window_successes = state_fields[6].parse::<usize>().unwrap();
    assert!(curriculum_window_episodes < 50);
    assert!(curriculum_window_successes <= curriculum_window_episodes);
    let last_metrics_stage = curriculum_metrics
        .lines()
        .last()
        .unwrap()
        .split(',')
        .nth(12)
        .unwrap()
        .parse::<usize>()
        .unwrap();
    assert!(saved_stage == last_metrics_stage || saved_stage == last_metrics_stage + 1);
    if saved_stage == last_metrics_stage {
        let stage_episode_count = curriculum_metrics
            .lines()
            .skip(1)
            .filter(|row| row.split(',').nth(12).unwrap().parse::<usize>().unwrap() == saved_stage)
            .count();
        assert_eq!(
            state_fields[2].parse::<usize>().unwrap(),
            stage_episode_count
        );
    } else {
        assert_eq!(state_fields[2], "0");
    }

    let cancelled_output = output_dir.join("cancelled");
    set_training_cancel(&library_path, DRIVING_TRAINING_KIND, false).unwrap();
    let worker_library_path = library_path.clone();
    let worker_sender = sender.clone();
    let worker_output = cancelled_output.clone();
    let worker = std::thread::spawn(move || {
        run_driving_training(
            &worker_library_path,
            &worker_output,
            5000,
            4,
            9876,
            30.0,
            30.0,
            1500.0,
            35.0,
            false,
            &worker_sender,
        )
    });
    set_training_cancel(&library_path, DRIVING_TRAINING_KIND, true).unwrap();
    assert_eq!(worker.join().unwrap().unwrap(), TrainingOutcome::Cancelled);
    assert!(cancelled_output
        .join("driving_policy_stage_v3.pt")
        .is_file());
    assert!(cancelled_output
        .join("driving_best_policy_stage_v3.pt")
        .is_file());
    assert!(cancelled_output
        .join("driving_optimizer_stage_v3.pt")
        .is_file());
    assert!(cancelled_output
        .join("driving_curriculum_state_v3.csv")
        .is_file());

    set_training_cancel(&library_path, DRIVING_TRAINING_KIND, false).unwrap();
    let v2_model = output_dir.join("driving_best_policy_stage_v2.pt");
    fs::copy(
        output_dir.join("driving_best_policy_stage_v3.pt"),
        &v2_model,
    )
    .unwrap();
    set_training_cancel(&library_path, DRIVING_TRAINING_KIND, true).unwrap();
    let warm_start_result = run_driving_training(
        &library_path,
        &output_dir,
        1,
        4,
        6789,
        30.0,
        30.0,
        1500.0,
        35.0,
        false,
        &sender,
    );
    set_training_cancel(&library_path, DRIVING_TRAINING_KIND, false).unwrap();
    assert_eq!(warm_start_result.unwrap(), TrainingOutcome::Cancelled);
    assert!(v2_model.is_file());
    let warm_start_messages: Vec<_> = receiver
        .try_iter()
        .filter_map(|event| match event {
            TrainingEvent::Progress(message) => Some(message),
            TrainingEvent::Finished(_) => None,
        })
        .collect();
    assert!(warm_start_messages
        .iter()
        .any(|message| message.contains("완료된 v2 정책을 불러와")));

    fs::remove_dir_all(output_dir).unwrap();
}

#[test]
fn adapts_fixed_task_difficulty_after_a_success_window() {
    let _training_guard = SPEED_TRAINING_TEST_LOCK.lock().unwrap();
    let output_dir = std::env::temp_dir().join(format!(
        "training-results-adaptive-driving-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let library_path = trainer_library_path();
    let (sender, receiver) = mpsc::channel();
    run_driving_training(
        &library_path,
        &output_dir,
        55,
        16,
        2468,
        90.0,
        90.0,
        1500.0,
        35.0,
        false,
        &sender,
    )
    .unwrap();

    let metrics = fs::read_to_string(output_dir.join("driving_curriculum_metrics_v3.csv")).unwrap();
    let rows: Vec<_> = metrics.lines().skip(1).collect();
    assert_eq!(rows.len(), 55);
    let easy_successes = rows
        .iter()
        .filter(|row| {
            row.split(',').next().unwrap().parse::<usize>().unwrap() % 10 != 0
                && row.split(',').nth(7) == Some("1")
        })
        .count();
    assert!(easy_successes >= 45);
    let expert_successes = rows
        .iter()
        .filter(|row| row.split(',').nth(13) == Some("1"))
        .count();
    assert!(expert_successes >= 50);
    let reverse_steps = rows
        .iter()
        .map(|row| row.split(',').nth(15).unwrap().parse::<u32>().unwrap())
        .sum::<u32>();
    assert!(reverse_steps > 0);
    let reverse_demo_successes = rows
        .iter()
        .filter(|row| row.split(',').nth(14) == Some("1"))
        .count();
    assert!(reverse_demo_successes > 0);
    let first: Vec<_> = rows[0].split(',').collect();
    assert_eq!(first[2], "0");
    assert!(
        f32::hypot(
            first[3].parse::<f32>().unwrap() - 8.0,
            first[4].parse::<f32>().unwrap() - 8.0
        ) < 20.0
    );
    for row in rows
        .iter()
        .filter(|row| row.split(',').next().unwrap().parse::<usize>().unwrap() % 10 == 0)
    {
        let fields: Vec<_> = row.split(',').collect();
        assert_eq!(fields[2], "16");
        assert_eq!(fields[3].parse::<f32>().unwrap(), 90.0);
        assert_eq!(fields[4].parse::<f32>().unwrap(), 90.0);
    }

    let state = fs::read_to_string(output_dir.join("driving_curriculum_state_v3.csv")).unwrap();
    let state_fields: Vec<_> = state.trim().split(',').collect();
    assert_eq!(state_fields[0], "3");
    assert_eq!(state_fields[1], "0");
    assert_eq!(state_fields[5], "0");
    assert!((state_fields[4].parse::<f32>().unwrap() - 0.15).abs() < 0.001);
    let progress_messages: Vec<_> = receiver
        .try_iter()
        .filter_map(|event| match event {
            TrainingEvent::Progress(message) => Some(message),
            TrainingEvent::Finished(_) => None,
        })
        .collect();
    assert!(progress_messages
        .iter()
        .any(|message| message.contains("적응형 난이도")));
    assert!(progress_messages.iter().any(|message| {
        message.contains("기본 목적지 숙달 평가:")
            && message.contains("| 후진 ")
            && message.contains("80% 기준")
    }));
    fs::remove_dir_all(output_dir).unwrap();
}

#[test]
fn trains_separate_models_per_vehicle_physics_profile() {
    let _training_guard = SPEED_TRAINING_TEST_LOCK.lock().unwrap();
    let default_physics = VehiclePhysics::default();
    let mut heavy_physics = VehiclePhysics::default();
    heavy_physics.mass_kg = 4200.0;
    heavy_physics.vehicle_radius_m = 2.0;
    heavy_physics.tire_friction_coefficient = 0.7;
    heavy_physics.max_drive_force_n = 11000.0;
    heavy_physics.max_brake_force_n = 22000.0;
    heavy_physics.max_forward_speed_mps = 22.0;
    assert_ne!(default_physics.profile_key(), heavy_physics.profile_key());

    let root = std::env::temp_dir().join(format!(
        "training-results-physics-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let model_dir = root.join(heavy_physics.profile_key());
    let library_path = trainer_library_path();
    let (sender, _receiver) = mpsc::channel();

    run_driving_training_with_physics(
        &library_path,
        &model_dir,
        2,
        2,
        77,
        30.0,
        30.0,
        &heavy_physics,
        false,
        &sender,
    )
    .unwrap();
    let physics_path = model_dir.join("vehicle_physics.cfg");
    assert!(physics_path.is_file());
    let loaded = VehiclePhysics::load_from_file(&physics_path).unwrap();
    assert_eq!(loaded, heavy_physics);

    let mismatched_resume = run_driving_training_with_physics(
        &library_path,
        &model_dir,
        1,
        2,
        77,
        30.0,
        30.0,
        &default_physics,
        true,
        &sender,
    );
    assert!(matches!(
        mismatched_resume,
        Err(error) if error.contains("동일한 차량 물성")
    ));

    load_driving_policy(
        &library_path,
        &model_dir.join("driving_best_policy_stage_v3.pt"),
    )
    .unwrap();
    let snapshot =
        start_driving_simulation_with_physics(&library_path, 77, 2, 30.0, 30.0, &heavy_physics)
            .unwrap();
    let next = step_driving_simulation(&library_path, snapshot).unwrap();
    assert!(next.x.is_finite() && next.y.is_finite());
    fs::remove_dir_all(root).unwrap();
}

#[test]
#[cfg(windows)]
fn installs_korean_font() {
    install_korean_font(&egui::Context::default()).unwrap();
}
