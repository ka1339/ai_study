use crate::config::{BRAKE_MODEL_SUFFIX, TRAINING_STAGES, VEHICLES};
use std::fs;
use std::path::Path;

#[derive(Clone)]
pub(super) struct Sample {
    pub(super) time: f32,
    pub(super) target_speed: f32,
    pub(super) current_speed: f32,
    pub(super) throttle: f32,
    pub(super) brake: f32,
}

pub(super) struct Episode {
    pub(super) vehicle_name: &'static str,
    pub(super) number: usize,
    pub(super) max_speed: f32,
    pub(super) samples: Vec<Sample>,
}

pub(super) fn load_episode(
    path: &Path,
    vehicle_name: &'static str,
    number: usize,
    max_speed: f32,
) -> Result<Episode, String> {
    let contents = fs::read_to_string(path)
        .map_err(|error| format!("{} 읽기 실패: {error}", path.display()))?;
    let mut lines = contents.lines();
    if lines.next() != Some("time,target_speed,current_speed,throttle,brake") {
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
        if values.len() != 5 {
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
            throttle: values[3],
            brake: values[4],
        });
    }
    if samples.is_empty() {
        return Err(format!("{} 데이터가 비어 있습니다.", path.display()));
    }

    Ok(Episode {
        vehicle_name,
        number,
        max_speed,
        samples,
    })
}

pub(super) fn has_complete_training_data(generated_dir: &Path) -> bool {
    VEHICLES.iter().all(|vehicle| {
        generated_dir.join(vehicle.result_file).is_file()
            && TRAINING_STAGES.iter().all(|episode| {
                generated_dir
                    .join(format!(
                        "model_{}{BRAKE_MODEL_SUFFIX}_episode{episode}.pt",
                        vehicle.model_key
                    ))
                    .is_file()
            })
    })
}

pub(super) fn has_existing_training_data(generated_dir: &Path) -> bool {
    VEHICLES.iter().any(|vehicle| {
        generated_dir.join(vehicle.result_file).is_file()
            || TRAINING_STAGES.iter().any(|episode| {
                generated_dir
                    .join(format!(
                        "model_{}{BRAKE_MODEL_SUFFIX}_episode{episode}.pt",
                        vehicle.model_key
                    ))
                    .is_file()
                    || generated_dir
                        .join(format!("model_{}_episode{episode}.pt", vehicle.model_key))
                        .is_file()
                    || generated_dir
                        .join(format!(
                            "model_{}_brake_episode{episode}.pt",
                            vehicle.model_key
                        ))
                        .is_file()
            })
            || generated_dir
                .join(format!("model_{}.pt", vehicle.model_key))
                .is_file()
    }) || [
        "episode1.csv",
        "episode25.csv",
        "episode150.csv",
        "episode300.csv",
        "model_episode1.pt",
        "model_episode25.pt",
        "model_episode75.pt",
        "model_episode150.pt",
        "model_episode300.pt",
    ]
    .iter()
    .any(|filename| generated_dir.join(filename).is_file())
}
