pub(super) const TRAINING_EPISODES: usize = 300;
pub(super) const TRAINING_STAGES: [usize; 4] = [75, 150, 225, 300];
pub(super) const SPEED_AXIS_MAX: f32 = 240.0;
pub(super) const BRAKE_MODEL_SUFFIX: &str = "_brake_v2";
pub(super) const VEHICLES: [VehicleInfo; 3] = [
    VehicleInfo {
        name: "경차",
        model_key: "compact",
        result_file: "compact_episode300.csv",
        max_speed: 150.0,
    },
    VehicleInfo {
        name: "트럭",
        model_key: "truck",
        result_file: "truck_episode300.csv",
        max_speed: 130.0,
    },
    VehicleInfo {
        name: "스포츠카",
        model_key: "sports",
        result_file: "sports_episode300.csv",
        max_speed: 240.0,
    },
];
pub(super) const MODEL_COUNT: usize = VEHICLES.len() * TRAINING_STAGES.len();
#[derive(Clone, Copy)]
pub(super) struct VehicleInfo {
    pub(super) name: &'static str,
    pub(super) model_key: &'static str,
    pub(super) result_file: &'static str,
    pub(super) max_speed: f32,
}
