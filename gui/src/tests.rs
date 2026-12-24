use crate::config::{BRAKE_MODEL_SUFFIX, MODEL_COUNT, SPEED_AXIS_MAX, TRAINING_STAGES, VEHICLES};
use crate::data::{has_complete_training_data, has_existing_training_data, load_episode};
use crate::font::install_korean_font;
use crate::inference::{ModelResponse, MAX_LIVE_SAMPLES};
use crate::trainer::{
    load_driving_policy, load_saved_models, run_cpp_training, run_driving_training,
    run_saved_models_step_from_speeds, set_driving_simulation_goal, set_training_cancel,
    start_driving_simulation, step_driving_simulation, TrainingEvent, TrainingOutcome,
    DRIVING_TRAINING_KIND, SPEED_TRAINING_KIND,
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
    let library_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join("build")
        .join("Release")
        .join(format!("speed_trainer.{}", std::env::consts::DLL_EXTENSION));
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
    let output_dir = std::env::temp_dir().join(format!(
        "training-results-driving-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let library_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join("build")
        .join("Release")
        .join(format!("speed_trainer.{}", std::env::consts::DLL_EXTENSION));
    let (sender, receiver) = mpsc::channel();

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
        false,
        false,
        &sender,
    )
    .unwrap();
    assert!(output_dir.join("driving_policy_v2.pt").is_file());
    assert!(output_dir.join("driving_optimizer_v2.pt").is_file());
    let metrics = fs::read_to_string(output_dir.join("driving_metrics.csv")).unwrap();
    assert_eq!(
        metrics.lines().next(),
        Some("episode,seed,obstacle_count,goal_x_m,goal_y_m,mass_kg,steering_degrees,success,steps,collisions,cumulative_force_n,cumulative_impulse_ns")
    );
    assert_eq!(metrics.lines().count(), 3);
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
        false,
        &sender,
    )
    .unwrap();
    let accumulated_metrics = fs::read_to_string(output_dir.join("driving_metrics.csv")).unwrap();
    assert_eq!(accumulated_metrics.lines().count(), 5);
    for (expected_episode, row) in accumulated_metrics.lines().skip(1).enumerate() {
        assert_eq!(
            row.split(',').next().unwrap().parse::<usize>().unwrap(),
            expected_episode + 1
        );
    }
    assert!(receiver
        .try_iter()
        .any(|event| matches!(event, TrainingEvent::Progress(message) if message.contains("저장했습니다"))));

    load_driving_policy(&library_path, &output_dir.join("driving_policy_v2.pt")).unwrap();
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
    assert!(next.speed_mps.is_finite() && next.speed_mps >= 0.0);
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
        true,
        &sender,
    )
    .unwrap();
    let varied_metrics = fs::read_to_string(output_dir.join("driving_metrics.csv")).unwrap();
    let varied_rows: Vec<_> = varied_metrics.lines().skip(5).collect();
    assert_eq!(varied_rows.len(), 8);
    assert!(varied_rows.iter().all(|row| {
        let fields: Vec<_> = row.split(',').collect();
        let obstacles = fields[2].parse::<usize>().unwrap();
        let goal_x = fields[3].parse::<f32>().unwrap();
        let goal_y = fields[4].parse::<f32>().unwrap();
        obstacles <= 4 && (10.0..=95.0).contains(&goal_x) && (10.0..=95.0).contains(&goal_y)
    }));
    assert!(varied_rows.iter().all(|row| {
        let fields: Vec<_> = row.split(',').collect();
        fields[5].parse::<f32>().unwrap() == 1500.0 && fields[6].parse::<f32>().unwrap() == 35.0
    }));
    assert!(varied_rows
        .iter()
        .any(|row| row.split(',').nth(2).unwrap() != "4"));
    assert!(varied_rows
        .iter()
        .any(|row| row.split(',').nth(3).unwrap() != "30"));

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
            true,
            &worker_sender,
        )
    });
    set_training_cancel(&library_path, DRIVING_TRAINING_KIND, true).unwrap();
    assert_eq!(worker.join().unwrap().unwrap(), TrainingOutcome::Cancelled);
    assert!(cancelled_output.join("driving_policy_v2.pt").is_file());
    assert!(cancelled_output.join("driving_optimizer_v2.pt").is_file());
    fs::remove_dir_all(output_dir).unwrap();
}

#[test]
#[cfg(windows)]
fn installs_korean_font() {
    install_korean_font(&egui::Context::default()).unwrap();
}
