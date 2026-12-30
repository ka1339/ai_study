use crate::trainer::VehiclePhysics;
use rusqlite::{params, Connection, OptionalExtension};
use std::fs;
use std::path::{Path, PathBuf};

const DB_FILENAME: &str = "driving_state.sqlite3";

#[derive(Clone, Debug)]
pub(super) struct SavedDrivingState {
    pub(super) episodes: i32,
    pub(super) obstacle_count: i32,
    pub(super) seed: u32,
    pub(super) goal_x: f32,
    pub(super) goal_y: f32,
    pub(super) physics: VehiclePhysics,
    pub(super) model_filename: String,
    pub(super) custom_model_path: Option<PathBuf>,
    pub(super) loaded_model_path: Option<PathBuf>,
}

pub(super) fn db_path(project_dir: &Path) -> PathBuf {
    project_dir
        .join("generated")
        .join("driving")
        .join(DB_FILENAME)
}

fn open_connection(path: &Path) -> Result<Connection, String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|error| format!("SQLite 디렉터리 생성 실패 ({}): {error}", parent.display()))?;
    }
    let conn = Connection::open(path)
        .map_err(|error| format!("SQLite 열기 실패 ({}): {error}", path.display()))?;
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS driving_last_state (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            episodes INTEGER NOT NULL,
            obstacle_count INTEGER NOT NULL,
            seed INTEGER NOT NULL,
            goal_x REAL NOT NULL,
            goal_y REAL NOT NULL,
            mass_kg REAL NOT NULL,
            max_steering_degrees REAL NOT NULL,
            vehicle_radius_m REAL NOT NULL,
            front_axle_distance_m REAL NOT NULL,
            rear_axle_distance_m REAL NOT NULL,
            steering_time_constant_s REAL NOT NULL,
            tire_friction_coefficient REAL NOT NULL,
            front_cornering_stiffness_n_rad REAL NOT NULL,
            rear_cornering_stiffness_n_rad REAL NOT NULL,
            rolling_resistance_coeff REAL NOT NULL,
            aero_drag_coeff REAL NOT NULL,
            max_drive_force_n REAL NOT NULL,
            max_reverse_force_n REAL NOT NULL,
            max_brake_force_n REAL NOT NULL,
            max_forward_speed_mps REAL NOT NULL,
            max_reverse_speed_mps REAL NOT NULL,
            model_filename TEXT NOT NULL,
            custom_model_path TEXT,
            loaded_model_path TEXT,
            updated_at TEXT NOT NULL DEFAULT (datetime('now'))
        );",
    )
    .map_err(|error| format!("SQLite 테이블 초기화 실패: {error}"))?;
    Ok(conn)
}

pub(super) fn save_last_driving_state(
    path: &Path,
    state: &SavedDrivingState,
) -> Result<(), String> {
    let conn = open_connection(path)?;
    let custom_model_path = state
        .custom_model_path
        .as_ref()
        .map(|p| p.to_string_lossy().into_owned());
    let loaded_model_path = state
        .loaded_model_path
        .as_ref()
        .map(|p| p.to_string_lossy().into_owned());
    let p = &state.physics;

    conn.execute(
        "INSERT INTO driving_last_state (
            id,
            episodes, obstacle_count, seed, goal_x, goal_y,
            mass_kg, max_steering_degrees, vehicle_radius_m,
            front_axle_distance_m, rear_axle_distance_m, steering_time_constant_s,
            tire_friction_coefficient, front_cornering_stiffness_n_rad,
            rear_cornering_stiffness_n_rad, rolling_resistance_coeff, aero_drag_coeff,
            max_drive_force_n, max_reverse_force_n, max_brake_force_n,
            max_forward_speed_mps, max_reverse_speed_mps,
            model_filename, custom_model_path, loaded_model_path, updated_at
        ) VALUES (
            1,
            ?1, ?2, ?3, ?4, ?5,
            ?6, ?7, ?8,
            ?9, ?10, ?11,
            ?12, ?13,
            ?14, ?15, ?16,
            ?17, ?18, ?19,
            ?20, ?21,
            ?22, ?23, ?24, datetime('now')
        )
        ON CONFLICT(id) DO UPDATE SET
            episodes = excluded.episodes,
            obstacle_count = excluded.obstacle_count,
            seed = excluded.seed,
            goal_x = excluded.goal_x,
            goal_y = excluded.goal_y,
            mass_kg = excluded.mass_kg,
            max_steering_degrees = excluded.max_steering_degrees,
            vehicle_radius_m = excluded.vehicle_radius_m,
            front_axle_distance_m = excluded.front_axle_distance_m,
            rear_axle_distance_m = excluded.rear_axle_distance_m,
            steering_time_constant_s = excluded.steering_time_constant_s,
            tire_friction_coefficient = excluded.tire_friction_coefficient,
            front_cornering_stiffness_n_rad = excluded.front_cornering_stiffness_n_rad,
            rear_cornering_stiffness_n_rad = excluded.rear_cornering_stiffness_n_rad,
            rolling_resistance_coeff = excluded.rolling_resistance_coeff,
            aero_drag_coeff = excluded.aero_drag_coeff,
            max_drive_force_n = excluded.max_drive_force_n,
            max_reverse_force_n = excluded.max_reverse_force_n,
            max_brake_force_n = excluded.max_brake_force_n,
            max_forward_speed_mps = excluded.max_forward_speed_mps,
            max_reverse_speed_mps = excluded.max_reverse_speed_mps,
            model_filename = excluded.model_filename,
            custom_model_path = excluded.custom_model_path,
            loaded_model_path = excluded.loaded_model_path,
            updated_at = datetime('now')",
        params![
            state.episodes,
            state.obstacle_count,
            state.seed as i64,
            state.goal_x as f64,
            state.goal_y as f64,
            p.mass_kg as f64,
            p.max_steering_degrees as f64,
            p.vehicle_radius_m as f64,
            p.front_axle_distance_m as f64,
            p.rear_axle_distance_m as f64,
            p.steering_time_constant_s as f64,
            p.tire_friction_coefficient as f64,
            p.front_cornering_stiffness_n_rad as f64,
            p.rear_cornering_stiffness_n_rad as f64,
            p.rolling_resistance_coeff as f64,
            p.aero_drag_coeff as f64,
            p.max_drive_force_n as f64,
            p.max_reverse_force_n as f64,
            p.max_brake_force_n as f64,
            p.max_forward_speed_mps as f64,
            p.max_reverse_speed_mps as f64,
            state.model_filename,
            custom_model_path,
            loaded_model_path,
        ],
    )
    .map_err(|error| format!("SQLite 상태 저장 실패: {error}"))?;

    Ok(())
}

pub(super) fn load_last_driving_state(path: &Path) -> Result<Option<SavedDrivingState>, String> {
    if !path.is_file() {
        return Ok(None);
    }
    let conn = open_connection(path)?;
    let row = conn
        .query_row(
            "SELECT
                episodes, obstacle_count, seed, goal_x, goal_y,
                mass_kg, max_steering_degrees, vehicle_radius_m,
                front_axle_distance_m, rear_axle_distance_m, steering_time_constant_s,
                tire_friction_coefficient, front_cornering_stiffness_n_rad,
                rear_cornering_stiffness_n_rad, rolling_resistance_coeff, aero_drag_coeff,
                max_drive_force_n, max_reverse_force_n, max_brake_force_n,
                max_forward_speed_mps, max_reverse_speed_mps,
                model_filename, custom_model_path, loaded_model_path
             FROM driving_last_state
             WHERE id = 1",
            [],
            |row| {
                let seed: i64 = row.get(2)?;
                let custom_model_path: Option<String> = row.get(22)?;
                let loaded_model_path: Option<String> = row.get(23)?;
                Ok(SavedDrivingState {
                    episodes: row.get(0)?,
                    obstacle_count: row.get(1)?,
                    seed: seed.max(0) as u32,
                    goal_x: row.get::<_, f64>(3)? as f32,
                    goal_y: row.get::<_, f64>(4)? as f32,
                    physics: VehiclePhysics {
                        mass_kg: row.get::<_, f64>(5)? as f32,
                        max_steering_degrees: row.get::<_, f64>(6)? as f32,
                        vehicle_radius_m: row.get::<_, f64>(7)? as f32,
                        front_axle_distance_m: row.get::<_, f64>(8)? as f32,
                        rear_axle_distance_m: row.get::<_, f64>(9)? as f32,
                        steering_time_constant_s: row.get::<_, f64>(10)? as f32,
                        tire_friction_coefficient: row.get::<_, f64>(11)? as f32,
                        front_cornering_stiffness_n_rad: row.get::<_, f64>(12)? as f32,
                        rear_cornering_stiffness_n_rad: row.get::<_, f64>(13)? as f32,
                        rolling_resistance_coeff: row.get::<_, f64>(14)? as f32,
                        aero_drag_coeff: row.get::<_, f64>(15)? as f32,
                        max_drive_force_n: row.get::<_, f64>(16)? as f32,
                        max_reverse_force_n: row.get::<_, f64>(17)? as f32,
                        max_brake_force_n: row.get::<_, f64>(18)? as f32,
                        max_forward_speed_mps: row.get::<_, f64>(19)? as f32,
                        max_reverse_speed_mps: row.get::<_, f64>(20)? as f32,
                    },
                    model_filename: row.get(21)?,
                    custom_model_path: custom_model_path.map(PathBuf::from),
                    loaded_model_path: loaded_model_path.map(PathBuf::from),
                })
            },
        )
        .optional()
        .map_err(|error| format!("SQLite 상태 불러오기 실패: {error}"))?;

    Ok(row)
}
