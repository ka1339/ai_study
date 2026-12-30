mod app;
mod charts;
mod config;
mod data;
mod driving_store;
mod driving_ui;
mod font;
mod inference;
mod trainer;

#[cfg(test)]
mod tests;

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions::default();
    eframe::run_native(
        "\u{D559}\u{C2B5} \u{ACB0}\u{ACFC} GUI",
        options,
        Box::new(|creation_context| {
            let mut app = app::TrainingApp::new();
            if let Err(error) = font::install_korean_font(&creation_context.egui_ctx) {
                app.set_font_warning(error);
            }
            Ok(Box::new(app))
        }),
    )
}
