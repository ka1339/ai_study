use eframe::egui;
use std::fs;
use std::path::PathBuf;

pub(super) fn install_korean_font(context: &egui::Context) -> Result<(), String> {
    let windows_dir = std::env::var_os("WINDIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(r"C:\Windows"));
    let font_path = windows_dir.join("Fonts").join("malgun.ttf");
    let font_bytes = fs::read(&font_path)
        .map_err(|error| format!("한글 폰트 로드 실패 ({}): {error}", font_path.display()))?;

    let mut fonts = egui::FontDefinitions::default();
    fonts.font_data.insert(
        "malgun".to_owned(),
        egui::FontData::from_owned(font_bytes).into(),
    );
    for family in [egui::FontFamily::Proportional, egui::FontFamily::Monospace] {
        fonts
            .families
            .entry(family)
            .or_default()
            .insert(0, "malgun".to_owned());
    }
    context.set_fonts(fonts);
    Ok(())
}
