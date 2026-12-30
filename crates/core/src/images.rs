//! Pictures: SVG rendering, image type detection, base64 for the model.

use std::path::Path;
use std::sync::{Arc, LazyLock};

use anyhow::{Result, anyhow};
use base64::Engine as _;
use resvg::usvg::fontdb::Database;
use resvg::{tiny_skia, usvg};

use crate::mcp::Image;

/// A rendered SVG gets at least this long side (sharp in Telegram) and at most the larger one.
const SVG_MIN_SIDE: f32 = 1280.0;
const SVG_MAX_SIDE: f32 = 4096.0;
/// Pictures larger than this (base64) are not shown to the model.
const MODEL_LIMIT: usize = 6_000_000;

/// System fonts, loaded once, and the sans-serif family used for text without a font.
static FONTS: LazyLock<(Arc<Database>, String)> = LazyLock::new(|| {
    let mut db = Database::new();
    db.load_system_fonts();
    let pick = |db: &Database, names: &[&str]| {
        names.iter().find(|n| db.faces().any(|f| f.families.iter().any(|(name, _)| name == *n))).map(|n| n.to_string())
    };
    let sans = pick(&db, &["Liberation Sans", "DejaVu Sans", "Noto Sans", "Arial", "Helvetica"]).unwrap_or_else(|| "sans-serif".into());
    if let Some(f) = pick(&db, &["Liberation Serif", "DejaVu Serif", "Noto Serif", "Times New Roman", "Times"]) { db.set_serif_family(f); }
    if let Some(f) = pick(&db, &["Liberation Mono", "DejaVu Sans Mono", "Noto Sans Mono", "Courier New", "Menlo"]) { db.set_monospace_family(f); }
    db.set_sans_serif_family(sans.clone());
    (Arc::new(db), sans)
});

/// Renders an SVG to PNG on a white background. `dir` resolves relative image links inside the SVG.
pub fn svg_to_png(svg: &[u8], dir: Option<&Path>) -> Result<Vec<u8>> {
    let (db, sans) = &*FONTS;
    let db = db.clone();
    let fonts = usvg::FontdbResolver::new(move || db);
    let opt = usvg::Options { resources_dir: dir.map(Path::to_path_buf), font_family: sans.clone(), ..usvg::Options::default() };
    let resolvers = usvg::Resolvers { font: &fonts, ..usvg::Resolvers::default() };
    let tree = usvg::Tree::from_data(svg, &opt, &resolvers).map_err(|e| anyhow!("SVG is not valid: {e}"))?;
    let (w, h) = (tree.size().width(), tree.size().height());
    let long = w.max(h);
    let scale = if long < SVG_MIN_SIDE { SVG_MIN_SIDE / long } else if long > SVG_MAX_SIDE { SVG_MAX_SIDE / long } else { 1.0 };
    let (pw, ph) = (((w * scale).ceil() as u32).max(1), ((h * scale).ceil() as u32).max(1));
    let mut pixmap = tiny_skia::Pixmap::new(pw, ph).ok_or_else(|| anyhow!("SVG size {w}x{h} cannot be rendered"))?;
    pixmap.fill(tiny_skia::Color::WHITE);
    resvg::render(&tree, tiny_skia::Transform::from_scale(scale, scale), &mut pixmap.as_mut());
    pixmap.encode_png().map_err(|e| anyhow!("PNG encoding failed: {e}"))
}

/// MIME type and file extension of a bitmap picture, by its first bytes.
pub fn sniff(bytes: &[u8]) -> Option<(&'static str, &'static str)> {
    if bytes.starts_with(b"\x89PNG") { return Some(("image/png", "png")); }
    if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) { return Some(("image/jpeg", "jpg")); }
    if bytes.len() > 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" { return Some(("image/webp", "webp")); }
    if bytes.starts_with(b"GIF8") { return Some(("image/gif", "gif")); }
    None
}

/// A picture file ready to upload: (bytes, file name, MIME type). SVG files are rendered to PNG.
pub fn load(path: &Path) -> Result<(Vec<u8>, String, String)> {
    let bytes = std::fs::read(path).map_err(|e| anyhow!("cannot read {}: {e}", path.display()))?;
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("image").to_string();
    let is_svg = name.to_ascii_lowercase().ends_with(".svg") || name.to_ascii_lowercase().ends_with(".svgz");
    if is_svg {
        let png = svg_to_png(&bytes, path.parent())?;
        let stem = name.rsplit_once('.').map(|(s, _)| s).unwrap_or(&name);
        return Ok((png, format!("{stem}.png"), "image/png".into()));
    }
    let (mime, _) = sniff(&bytes).ok_or_else(|| anyhow!("{name} is not a PNG, JPEG, WebP, GIF or SVG picture"))?;
    Ok((bytes, name, mime.into()))
}

/// A picture for the screen of a device: PNG on white that fits into `w` x `h` pixels. Done by ImageMagick (installed in the image).
pub async fn for_screen(bytes: Vec<u8>, (w, h): (u32, u32)) -> Result<Vec<u8>> {
    use tokio::io::AsyncWriteExt;
    let (_, ext) = sniff(&bytes).ok_or_else(|| anyhow!("unknown picture type"))?;
    // The explicit format keeps ImageMagick from guessing; [0] = the first frame of an animation.
    let mut child = tokio::process::Command::new("convert")
        .args(["-limit", "memory", "256MiB", "-limit", "map", "512MiB", &format!("{ext}:-[0]"), "-auto-orient", "-background", "white", "-flatten",
            "-resize", &format!("{w}x{h}>"), "-strip", "png:-"])
        .env_clear().env("PATH", "/usr/local/bin:/usr/bin:/bin")
        .stdin(std::process::Stdio::piped()).stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::piped())
        .kill_on_drop(true).spawn()?;
    let mut input = child.stdin.take().ok_or_else(|| anyhow!("no input pipe"))?;
    let feed = tokio::spawn(async move { let _ = input.write_all(&bytes).await; });
    let out = tokio::time::timeout(std::time::Duration::from_secs(20), child.wait_with_output()).await.map_err(|_| anyhow!("resizing took too long"))??;
    feed.abort();
    if !out.status.success() || out.stdout.is_empty() {
        return Err(anyhow!("resizing failed: {}", String::from_utf8_lossy(&out.stderr).chars().take(200).collect::<String>()));
    }
    Ok(out.stdout)
}

/// The picture as the model sees it; `None` when it is too large.
pub fn for_model(bytes: &[u8], mime: &str) -> Option<Image> {
    let data = base64::engine::general_purpose::STANDARD.encode(bytes);
    (data.len() <= MODEL_LIMIT).then(|| Image { mime: mime.to_string(), data })
}

pub fn encode_base64(bytes: &[u8]) -> String {
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

pub fn decode_base64(text: &str) -> Result<Vec<u8>> {
    base64::engine::general_purpose::STANDARD.decode(text.trim()).map_err(|e| anyhow!("bad base64 image data: {e}"))
}
