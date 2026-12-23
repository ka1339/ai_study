use crate::config::SPEED_AXIS_MAX;
use crate::data::Episode;
use crate::inference::{ModelResponse, INFERENCE_CHART_SIZE, LIVE_UPDATE_INTERVAL};
use eframe::egui;

pub(super) fn draw_inference_chart(
    ui: &mut egui::Ui,
    stage: usize,
    response: &ModelResponse,
    target_speed: f32,
) {
    ui.heading(format!("{stage}회차"));
    let (response_area, painter) = ui.allocate_painter(
        egui::vec2(INFERENCE_CHART_SIZE[0], INFERENCE_CHART_SIZE[1]),
        egui::Sense::hover(),
    );
    let outer = response_area.rect;
    painter.rect_filled(outer, 4.0, egui::Color32::from_rgb(250, 250, 252));

    let plot = egui::Rect::from_min_max(
        outer.min + egui::vec2(44.0, 20.0),
        outer.max - egui::vec2(40.0, 38.0),
    );
    let x_max = response.current_speeds.len().saturating_sub(1).max(1) as f32;
    let x_at = |step: usize| plot.left() + step as f32 / x_max * plot.width();
    let speed_y = |value: f32| plot.bottom() - value / SPEED_AXIS_MAX * plot.height();
    let acceleration_y = |value: f32| plot.bottom() - value / 100.0 * plot.height();

    for tick in 0..=4 {
        let speed = SPEED_AXIS_MAX * tick as f32 / 4.0;
        let y = speed_y(speed);
        painter.line_segment(
            [egui::pos2(plot.left(), y), egui::pos2(plot.right(), y)],
            egui::Stroke::new(1.0_f32, egui::Color32::LIGHT_GRAY),
        );
        painter.text(
            egui::pos2(plot.left() - 6.0, y),
            egui::Align2::RIGHT_CENTER,
            format!("{speed:.0}"),
            egui::FontId::default(),
            egui::Color32::DARK_GRAY,
        );
    }
    for tick in 0..=2 {
        let acceleration = tick as f32 * 50.0;
        painter.text(
            egui::pos2(plot.right() + 5.0, acceleration_y(acceleration)),
            egui::Align2::LEFT_CENTER,
            format!("{acceleration:.0}"),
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
    let throttle_points = response
        .throttle_inputs
        .iter()
        .enumerate()
        .map(|(step, throttle)| egui::pos2(x_at(step), acceleration_y(*throttle)))
        .collect();
    painter.add(egui::Shape::line(
        throttle_points,
        egui::Stroke::new(2.0_f32, egui::Color32::from_rgb(44, 160, 44)),
    ));
    let brake_points = response
        .brake_inputs
        .iter()
        .enumerate()
        .map(|(step, brake)| egui::pos2(x_at(step), acceleration_y(*brake)))
        .collect();
    painter.add(egui::Shape::line(
        brake_points,
        egui::Stroke::new(2.0_f32, egui::Color32::from_rgb(255, 127, 14)),
    ));

    for (index, (label, color)) in [
        ("목표 속도", egui::Color32::from_rgb(214, 39, 40)),
        ("현재 속도", egui::Color32::from_rgb(31, 119, 180)),
        ("스로틀", egui::Color32::from_rgb(44, 160, 44)),
        ("브레이크", egui::Color32::from_rgb(255, 127, 14)),
    ]
    .iter()
    .enumerate()
    {
        let x = plot.left() + index as f32 * 68.0;
        let y = outer.top() + 8.0;
        painter.line_segment(
            [egui::pos2(x, y), egui::pos2(x + 12.0, y)],
            egui::Stroke::new(2.0_f32, *color),
        );
        painter.text(
            egui::pos2(x + 15.0, y),
            egui::Align2::LEFT_CENTER,
            *label,
            egui::FontId::default(),
            egui::Color32::DARK_GRAY,
        );
    }
    ui.label(format!(
        "현재 속도: {:.1} km/h · 스로틀: {:.1}% · 브레이크: {:.1}% · 경과: {:.1}초",
        response.current_speed(),
        response.throttle_inputs.last().copied().unwrap_or(0.0),
        response.brake_inputs.last().copied().unwrap_or(0.0),
        response.steps_elapsed as f32 * LIVE_UPDATE_INTERVAL.as_secs_f32()
    ));
}

pub(super) fn draw_chart(ui: &mut egui::Ui, episode: &Episode) {
    let desired_size = egui::vec2(ui.available_width().max(600.0), 360.0);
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
    let speed_y = |value: f32| plot.bottom() - value / SPEED_AXIS_MAX * plot.height();
    let acceleration_y = |value: f32| plot.bottom() - value / 100.0 * plot.height();

    for tick in 0..=4 {
        let value = SPEED_AXIS_MAX * tick as f32 / 4.0;
        let y = speed_y(value);
        painter.line_segment(
            [egui::pos2(plot.left(), y), egui::pos2(plot.right(), y)],
            egui::Stroke::new(1.0_f32, egui::Color32::LIGHT_GRAY),
        );
        painter.text(
            egui::pos2(plot.left() - 8.0, y),
            egui::Align2::RIGHT_CENTER,
            format!("{value:.0}"),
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
    let throttle: Vec<_> = episode
        .samples
        .iter()
        .map(|sample| egui::pos2(x_at(sample.time), acceleration_y(sample.throttle)))
        .collect();
    let brake: Vec<_> = episode
        .samples
        .iter()
        .map(|sample| egui::pos2(x_at(sample.time), acceleration_y(sample.brake)))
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
        throttle,
        egui::Stroke::new(2.0_f32, egui::Color32::from_rgb(44, 160, 44)),
    ));
    painter.add(egui::Shape::line(
        brake,
        egui::Stroke::new(2.0_f32, egui::Color32::from_rgb(255, 127, 14)),
    ));

    let legend_y = outer.top() + 4.0;
    for (index, (label, color)) in [
        ("목표 속도", egui::Color32::from_rgb(214, 39, 40)),
        ("현재 속도", egui::Color32::from_rgb(31, 119, 180)),
        ("스로틀", egui::Color32::from_rgb(44, 160, 44)),
        ("브레이크", egui::Color32::from_rgb(255, 127, 14)),
    ]
    .iter()
    .enumerate()
    {
        let x = plot.left() + index as f32 * 100.0;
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
