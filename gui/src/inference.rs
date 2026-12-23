use std::time::Duration;

pub(super) const LIVE_UPDATE_INTERVAL: Duration = Duration::from_millis(100);
pub(super) const MAX_LIVE_SAMPLES: usize = 300;
pub(super) const INFERENCE_CHART_SIZE: [f32; 2] = [400.0, 300.0];

pub(super) struct ModelResponse {
    pub(super) current_speeds: Vec<f32>,
    pub(super) throttle_inputs: Vec<f32>,
    pub(super) brake_inputs: Vec<f32>,
    pub(super) steps_elapsed: usize,
}

impl ModelResponse {
    pub(super) fn reset() -> Self {
        Self {
            current_speeds: vec![0.0],
            throttle_inputs: vec![0.0],
            brake_inputs: vec![0.0],
            steps_elapsed: 0,
        }
    }

    pub(super) fn append(&mut self, current_speed: f32, throttle: f32, brake: f32) {
        self.current_speeds.push(current_speed);
        self.throttle_inputs.push(throttle);
        self.brake_inputs.push(brake);
        self.steps_elapsed += 1;
        if self.current_speeds.len() > MAX_LIVE_SAMPLES {
            self.current_speeds.remove(0);
            self.throttle_inputs.remove(0);
            self.brake_inputs.remove(0);
        }
    }

    pub(super) fn current_speed(&self) -> f32 {
        self.current_speeds.last().copied().unwrap_or(0.0)
    }
}
