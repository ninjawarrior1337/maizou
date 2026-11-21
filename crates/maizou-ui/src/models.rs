//! Model discovery, the checkpoint catalog and the download pipeline.
//!
//! Checkpoints are registered from three places, in precedence order: `./models`
//! in the working directory, `./models` next to the executable, and the
//! platform's app-data directory (`dirs::data_dir()/maizou/models`). Duplicates
//! (the same canonical file reachable through two roots) collapse into one row.
//!
//! The built-in catalog is what the *Download* dropdown offers; downloads land
//! in the app-data directory atomically (`.part` file + rename).

use std::collections::HashSet;
use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context as _, Result};
use gpui_kit::component::searchable_list::{SearchableListItem, SearchableVec};
use gpui_kit::component::select::SelectState;
use gpui_kit::component::tag::Tag;
use gpui_kit::component::{ActiveTheme as _, h_flex, v_flex};
use gpui_kit::{AnyElement, App, IntoElement, SharedString, Window, div, prelude::*};

use crate::app::{DownloadProgress, MaizouApp};
use crate::inference::Job;

/// Where a discovered checkpoint lives. The enum order is the discovery
/// precedence: the first origin wins when two roots reach the same file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ModelOrigin {
    /// `./models` relative to the process working directory.
    WorkingDir,
    /// `./models` next to the running executable.
    ExecutableDir,
    /// The platform's app-data directory.
    AppData,
}

impl ModelOrigin {
    /// Short label used in dropdown rows.
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::WorkingDir => "working dir",
            Self::ExecutableDir => "next to exe",
            Self::AppData => "app data",
        }
    }

    fn rank(self) -> u8 {
        match self {
            Self::WorkingDir => 0,
            Self::ExecutableDir => 1,
            Self::AppData => 2,
        }
    }
}

/// A checkpoint registered for the model dropdown.
#[derive(Clone, Debug)]
pub(crate) struct ModelItem {
    /// Path shown to the user (and written into the free-text field).
    pub(crate) display_path: PathBuf,
    /// Canonical absolute path: dedupe key and the select's identity.
    pub(crate) canonical_path: PathBuf,
    /// File stem, e.g. `realesr-general-x4v3`.
    pub(crate) name: SharedString,
    pub(crate) origin: ModelOrigin,
    /// Native upscale hinted by the catalog or the file name; the truth still
    /// comes from `ModelInfo` once the model is loaded.
    pub(crate) scale_hint: Option<u8>,
    /// Catalog match when the file name is a known checkpoint.
    pub(crate) catalog: Option<&'static CatalogEntry>,
    /// On-disk size in bytes (0 when unknown).
    pub(crate) size_bytes: u64,
}

/// A downloadable entry in the built-in Real-ESRGAN catalog.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CatalogEntry {
    /// Exact file name on disk.
    pub(crate) name: &'static str,
    pub(crate) url: &'static str,
    /// Size reported by GitHub for the release asset, used as a progress fallback.
    pub(crate) approx_bytes: u64,
    pub(crate) arch: &'static str,
    /// Native upscale.
    pub(crate) scale: u8,
    /// One-line description shown in the dropdown row.
    pub(crate) blurb: &'static str,
}

pub(crate) const CATALOG: &[CatalogEntry] = &[
    CatalogEntry {
        name: "realesr-general-x4v3.pth",
        url: "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth",
        approx_bytes: 4_885_111,
        arch: "SRVGGNetCompact",
        scale: 4,
        blurb: "fast general-purpose model",
    },
    CatalogEntry {
        name: "realesr-general-wdn-x4v3.pth",
        url: "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-wdn-x4v3.pth",
        approx_bytes: 4_885_111,
        arch: "SRVGGNetCompact",
        scale: 4,
        blurb: "denoise variant for DNI blending",
    },
    CatalogEntry {
        name: "realesr-animevideov3.pth",
        url: "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth",
        approx_bytes: 2_504_012,
        arch: "SRVGGNetCompact",
        scale: 4,
        blurb: "fast anime and video model",
    },
    CatalogEntry {
        name: "RealESRGAN_x4plus.pth",
        url: "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
        approx_bytes: 67_040_989,
        arch: "RRDBNet",
        scale: 4,
        blurb: "original x4 photo model",
    },
    CatalogEntry {
        name: "RealESRGAN_x2plus.pth",
        url: "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
        approx_bytes: 67_061_725,
        arch: "RRDBNet",
        scale: 2,
        blurb: "original x2 photo model",
    },
    CatalogEntry {
        name: "RealESRGAN_x4plus_anime_6B.pth",
        url: "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
        approx_bytes: 17_938_799,
        arch: "RRDBNet",
        scale: 4,
        blurb: "smaller x4 anime model",
    },
];

/// A row of the download dropdown.
#[derive(Clone, Debug)]
pub(crate) struct CatalogItem {
    pub(crate) entry: &'static CatalogEntry,
    /// `None` when the checkpoint is not installed anywhere yet.
    pub(crate) installed: Option<ModelOrigin>,
}

impl CatalogItem {
    pub(crate) fn from_catalog(
        catalog: &'static [CatalogEntry],
        models: &[ModelItem],
    ) -> Vec<Self> {
        catalog
            .iter()
            .map(|entry| {
                let installed = models
                    .iter()
                    .find(|model| model.catalog.is_some_and(|known| known.name == entry.name))
                    .map(|model| model.origin);
                Self { entry, installed }
            })
            .collect()
    }
}

/// Select state types, so `app.rs` signatures stay readable.
pub(crate) type ModelSelect = SelectState<SearchableVec<ModelItem>>;
pub(crate) type CatalogSelect = SelectState<SearchableVec<CatalogItem>>;

impl SearchableListItem for ModelItem {
    type Value = PathBuf;

    fn value(&self) -> &PathBuf {
        &self.canonical_path
    }

    fn title(&self) -> SharedString {
        SharedString::from(format!("{} ({})", self.name, self.origin.label()))
    }

    fn display_title(&self) -> Option<AnyElement> {
        Some(self.name.clone().into_any_element())
    }

    fn render(&self, _window: &mut Window, cx: &mut App) -> impl IntoElement {
        let muted = cx.theme().muted_foreground;
        h_flex()
            .gap_2()
            .min_w_0()
            .items_center()
            .justify_between()
            .child(
                v_flex()
                    .min_w_0()
                    .flex_1()
                    .child(div().min_w_0().truncate().child(self.name.clone()))
                    .child(
                        div()
                            .text_xs()
                            .min_w_0()
                            .truncate()
                            .text_color(muted)
                            .child(format!(
                                "{} · {}",
                                self.origin.label(),
                                human_size(self.size_bytes)
                            )),
                    ),
            )
            .when_some(self.scale_hint, |row, scale| {
                row.child(Tag::secondary().child(format!("x{scale}")))
            })
    }
}

impl SearchableListItem for CatalogItem {
    type Value = &'static str;

    fn value(&self) -> &&'static str {
        &self.entry.name
    }

    fn title(&self) -> SharedString {
        SharedString::from(self.entry.name)
    }

    fn disabled(&self) -> bool {
        self.installed.is_some()
    }

    fn render(&self, _window: &mut Window, cx: &mut App) -> impl IntoElement {
        let muted = cx.theme().muted_foreground;
        let tag = match self.installed {
            Some(origin) => Tag::success().child(format!("installed · {}", origin.label())),
            None => Tag::secondary().child(format!("≈ {}", human_size(self.entry.approx_bytes))),
        };
        h_flex()
            .gap_2()
            .min_w_0()
            .items_center()
            .justify_between()
            .child(
                v_flex()
                    .min_w_0()
                    .flex_1()
                    .child(div().min_w_0().truncate().child(self.title()))
                    .child(
                        div()
                            .text_xs()
                            .min_w_0()
                            .truncate()
                            .text_color(muted)
                            .child(format!(
                                "{} · x{} · {}",
                                self.entry.blurb, self.entry.scale, self.entry.arch
                            )),
                    ),
            )
            .child(tag)
    }
}

/// The platform data dir used for downloads: `<data dir>/maizou/models`.
pub(crate) fn app_data_models_dir() -> Option<PathBuf> {
    dirs::data_dir().map(|dir| dir.join("maizou").join("models"))
}

/// The search roots, in precedence order.
pub(crate) fn model_roots() -> Vec<(PathBuf, ModelOrigin)> {
    [
        std::env::current_dir()
            .ok()
            .map(|cwd| (cwd.join("models"), ModelOrigin::WorkingDir)),
        std::env::current_exe().ok().and_then(|exe| {
            exe.parent()
                .map(|dir| (dir.join("models"), ModelOrigin::ExecutableDir))
        }),
        app_data_models_dir().map(|dir| (dir, ModelOrigin::AppData)),
    ]
    .into_iter()
    .flatten()
    .collect()
}

/// Scan the real roots.
pub(crate) fn discover_models() -> Vec<ModelItem> {
    discover_in(&model_roots())
}

/// Pure discovery core: scan `roots`, dedupe by canonical path and sort
/// deterministically. Roots are passed explicitly so tests never touch the
/// real working directory or home directory.
pub(crate) fn discover_in(roots: &[(PathBuf, ModelOrigin)]) -> Vec<ModelItem> {
    let mut seen_roots: Vec<PathBuf> = Vec::new();
    let mut seen_files: HashSet<PathBuf> = HashSet::new();
    let mut items: Vec<ModelItem> = Vec::new();

    for (root, origin) in roots {
        // The same directory can be reachable twice (exe dir == cwd, symlinked
        // roots); only scan it once.
        let canonical_root = std::fs::canonicalize(root).unwrap_or_else(|_| root.clone());
        if seen_roots.iter().any(|seen| seen == &canonical_root) {
            continue;
        }
        seen_roots.push(canonical_root);

        let Ok(entries) = std::fs::read_dir(root) else {
            continue; // missing or unreadable root: skip it
        };

        for entry in entries.flatten() {
            let raw = entry.path();
            let Some(file_name) = raw.file_name() else {
                continue;
            };
            let file_name = file_name.to_string_lossy();
            // Dot files cover `.DS_Store` and our in-flight `.part` downloads.
            if file_name.starts_with('.') {
                continue;
            }
            if !is_checkpoint(&raw) {
                continue;
            }

            let canonical = std::fs::canonicalize(&raw).unwrap_or_else(|_| raw.clone());
            if !seen_files.insert(canonical.clone()) {
                continue;
            }

            let catalog = catalog_lookup(&file_name);
            let scale_hint = catalog
                .map(|entry| entry.scale)
                .or_else(|| scale_hint_from_name(&file_name));
            let name = Path::new(file_name.as_ref()).file_stem().map_or_else(
                || file_name.clone().into_owned(),
                |stem| stem.to_string_lossy().into_owned(),
            );

            items.push(ModelItem {
                display_path: raw.clone(),
                canonical_path: canonical,
                name: SharedString::from(name),
                origin: *origin,
                scale_hint,
                catalog,
                size_bytes: entry.metadata().map_or(0, |meta| meta.len()),
            });
        }
    }

    items.sort_by(|a, b| {
        a.name
            .to_lowercase()
            .cmp(&b.name.to_lowercase())
            .then_with(|| a.origin.rank().cmp(&b.origin.rank()))
            .then_with(|| a.canonical_path.cmp(&b.canonical_path))
    });
    items
}

/// Checkpoints are the formats the loader and the drop handler accept.
fn is_checkpoint(path: &Path) -> bool {
    let is_file = std::fs::metadata(path).is_ok_and(|meta| meta.is_file());
    is_file
        && path
            .extension()
            .and_then(|ext| ext.to_str())
            .map(str::to_ascii_lowercase)
            .is_some_and(|ext| matches!(ext.as_str(), "pth" | "pt" | "safetensors" | "bin"))
}

fn catalog_lookup(file_name: &str) -> Option<&'static CatalogEntry> {
    CATALOG.iter().find(|entry| entry.name == file_name)
}

/// Filename heuristic for the native scale tag; the catalog wins first.
fn scale_hint_from_name(file_name: &str) -> Option<u8> {
    let lower = file_name.to_ascii_lowercase();
    [("x8", 8), ("x4", 4), ("x3", 3), ("x2", 2), ("x1", 1)]
        .into_iter()
        .find_map(|(needle, scale)| lower.contains(needle).then_some(scale))
}

/// Human-readable byte count, e.g. `4.7 MB` or `64 MB`.
#[allow(clippy::cast_precision_loss)] // display only
pub(crate) fn human_size(bytes: u64) -> String {
    const UNITS: [&str; 4] = ["B", "KB", "MB", "GB"];
    let mut value = bytes as f64;
    let mut unit = 0;
    while value >= 1024.0 && unit + 1 < UNITS.len() {
        value /= 1024.0;
        unit += 1;
    }
    match (unit, value) {
        (0, exact) => format!("{exact:.0} B"),
        (_, value) if value >= 10.0 => format!("{value:.0} {}", UNITS[unit]),
        (_, value) => format!("{value:.1} {}", UNITS[unit]),
    }
}

/// Messages from the blocking download thread to the UI loop.
#[derive(Debug)]
pub(crate) enum DownloadEvent {
    Progress { downloaded: u64, total: Option<u64> },
    Finished { path: PathBuf },
    Failed { message: String },
}

/// Download `entry` into the app-data models dir.
///
/// Writes `<dir>/.<name>.part`, flushes it, then renames it into place, so a
/// half-finished download never shows up as a model. Progress is throttled and
/// pushed through a bounded channel; the last message is `Finished`/`Failed`.
pub(crate) fn download_entry(
    entry: &'static CatalogEntry,
    events: &tokio::sync::mpsc::Sender<DownloadEvent>,
) -> Result<PathBuf> {
    const PROGRESS_CHUNK: u64 = 256 * 1024;

    let dir = app_data_models_dir().context("no platform data directory")?;
    std::fs::create_dir_all(&dir).with_context(|| format!("cannot create {}", dir.display()))?;
    let dest = dir.join(entry.name);
    if dest.exists() {
        return Ok(dest); // idempotent: another copy landed meanwhile
    }
    let temp = dir.join(format!(".{}.part", entry.name));

    let result = (|| -> Result<PathBuf> {
        let response = ureq::get(entry.url)
            .config()
            .timeout_connect(Some(Duration::from_secs(10)))
            .timeout_per_read(Some(Duration::from_secs(30)))
            .build()
            .call()
            .map_err(|err| anyhow::anyhow!("request failed: {err}"))?;
        let total = response
            .body()
            .content_length()
            .or(Some(entry.approx_bytes));
        let (_, body) = response.into_parts();
        let mut reader = body.into_reader();
        let mut file = std::fs::File::create(&temp)
            .with_context(|| format!("cannot create {}", temp.display()))?;

        let mut buffer = vec![0u8; 64 * 1024];
        let mut downloaded: u64 = 0;
        let mut last_sent: u64 = 0;
        loop {
            let read = reader.read(&mut buffer)?;
            if read == 0 {
                break;
            }
            file.write_all(&buffer[..read])?;
            downloaded += read as u64;
            if downloaded - last_sent >= PROGRESS_CHUNK {
                last_sent = downloaded;
                let _ = events.blocking_send(DownloadEvent::Progress { downloaded, total });
            }
        }

        // `into_reader` errors when the body ends before Content-Length, so a
        // truncated transfer never reaches the rename below.
        file.sync_all().ok();
        drop(file);
        std::fs::rename(&temp, &dest)
            .with_context(|| format!("cannot move download into {}", dest.display()))?;
        Ok(dest)
    })();

    match &result {
        Ok(path) => {
            let _ = events.blocking_send(DownloadEvent::Finished { path: path.clone() });
        }
        Err(err) => {
            let _ = std::fs::remove_file(&temp);
            let _ = events.blocking_send(DownloadEvent::Failed {
                message: format!("{err:#}"),
            });
        }
    }
    result
}

impl MaizouApp {
    /// The download dropdown confirmed `name` (a catalog entry).
    pub(crate) fn begin_download_model(&mut self, name: &'static str, cx: &mut Context<'_, Self>) {
        if self.busy() {
            return;
        }
        let Some(entry) = CATALOG.iter().find(|entry| entry.name == name) else {
            return;
        };
        let Some(dir) = app_data_models_dir() else {
            self.set_status("No platform data directory for downloads", cx);
            return;
        };
        if dir.join(entry.name).exists() {
            self.set_status(format!("{} is already installed", entry.name), cx);
            return;
        }

        self.begin_job(
            Job::DownloadModel,
            format!("Downloading {}…", entry.name),
            cx,
        );
        self.jobs.download = Some(DownloadProgress {
            downloaded: 0,
            total: Some(entry.approx_bytes),
        });
        cx.notify();

        // Bounded channel: the blocking download feeds progress, the UI loop
        // below drains it. `blocking_send` gives natural backpressure.
        let (sender, mut receiver) = tokio::sync::mpsc::channel::<DownloadEvent>(32);

        cx.background_spawn(async move {
            let _ = download_entry(entry, &sender);
        })
        .detach();

        cx.spawn(async move |this, cx| {
            loop {
                match receiver.recv().await {
                    Some(DownloadEvent::Progress { downloaded, total }) => {
                        this.update(cx, |this, cx| {
                            this.download_progress(entry, downloaded, total, cx);
                        })
                        .ok();
                    }
                    Some(DownloadEvent::Finished { path }) => {
                        this.update_in(cx, |this, window, cx| {
                            this.download_finished(entry, path, window, cx);
                        })
                        .ok();
                        break;
                    }
                    Some(DownloadEvent::Failed { message }) => {
                        this.update(cx, |this, cx| this.download_failed(&message, cx))
                            .ok();
                        break;
                    }
                    None => break, // sender gone: the download already finished
                }
            }
        })
        .detach();
    }

    pub(crate) fn download_progress(
        &mut self,
        entry: &'static CatalogEntry,
        downloaded: u64,
        total: Option<u64>,
        cx: &mut Context<'_, Self>,
    ) {
        if self.jobs.job != Some(Job::DownloadModel) {
            return;
        }
        let progress = DownloadProgress { downloaded, total };
        self.jobs.status = format!("Downloading {} · {}", entry.name, progress.label()).into();
        self.jobs.download = Some(progress);
        cx.notify();
    }

    pub(crate) fn download_finished(
        &mut self,
        entry: &'static CatalogEntry,
        path: PathBuf,
        window: &mut Window,
        cx: &mut Context<'_, Self>,
    ) {
        self.jobs.job = None;
        self.jobs.download = None;
        self.refresh_model_registry(window, cx);
        // The catalog row is now disabled ("installed"); reset the trigger.
        self.catalog_select()
            .update(cx, |state, cx| state.set_selected_index(None, window, cx));
        self.select_discovered_model(&std::fs::canonicalize(&path).unwrap_or(path), window, cx);
        self.set_status(format!("Downloaded {} · loading…", entry.name), cx);
    }

    pub(crate) fn download_failed(&mut self, message: &str, cx: &mut Context<'_, Self>) {
        self.jobs.job = None;
        self.jobs.download = None;
        self.set_status(format!("Download failed: {message}"), cx);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Minimal scoped temp dir (the UI crate has no `tempfile` dependency).
    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            use std::sync::atomic::{AtomicU32, Ordering};
            static NEXT: AtomicU32 = AtomicU32::new(0);
            let dir = std::env::temp_dir().join(format!(
                "maizou-models-{}-{}-{}",
                tag,
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn touch(dir: &Path, name: &str) -> PathBuf {
        let path = dir.join(name);
        std::fs::write(&path, b"x").unwrap();
        path
    }

    fn roots(dirs: &[(&Path, ModelOrigin)]) -> Vec<(PathBuf, ModelOrigin)> {
        dirs.iter()
            .map(|(path, origin)| (path.to_path_buf(), *origin))
            .collect()
    }

    #[test]
    fn discovery_dedupes_exe_dir_eq_cwd() {
        let dir = TempDir::new("dedupe");
        std::fs::create_dir_all(dir.path().join("models")).unwrap();
        touch(&dir.path().join("models"), "a.pth");

        let models = discover_in(&roots(&[
            (&dir.path().join("models"), ModelOrigin::WorkingDir),
            (&dir.path().join("models"), ModelOrigin::ExecutableDir),
        ]));

        assert_eq!(models.len(), 1);
        assert_eq!(models[0].origin, ModelOrigin::WorkingDir);
    }

    #[test]
    fn discovery_orders_deterministically() {
        let a = TempDir::new("order-a");
        let b = TempDir::new("order-b");
        touch(a.path(), "zeta.pth");
        touch(b.path(), "Alpha.pth");

        let models = discover_in(&roots(&[
            (a.path(), ModelOrigin::WorkingDir),
            (b.path(), ModelOrigin::ExecutableDir),
        ]));

        let names: Vec<_> = models.iter().map(|m| m.name.to_string()).collect();
        assert_eq!(names, ["Alpha", "zeta"]);
    }

    #[test]
    fn duplicate_names_across_locations_both_listed() {
        let a = TempDir::new("dup-a");
        let b = TempDir::new("dup-b");
        touch(a.path(), "same.pth");
        touch(b.path(), "same.pth");

        let models = discover_in(&roots(&[
            (a.path(), ModelOrigin::WorkingDir),
            (b.path(), ModelOrigin::AppData),
        ]));

        assert_eq!(models.len(), 2);
        assert_ne!(models[0].canonical_path, models[1].canonical_path);
        assert_eq!(models[0].origin, ModelOrigin::WorkingDir);
        assert_eq!(models[1].origin, ModelOrigin::AppData);
    }

    #[test]
    fn missing_roots_are_skipped() {
        let missing = std::env::temp_dir().join("maizou-models-does-not-exist");
        let models = discover_in(&roots(&[(&missing, ModelOrigin::AppData)]));
        assert!(models.is_empty());
    }

    #[test]
    fn partial_downloads_and_dot_files_are_ignored() {
        let dir = TempDir::new("partial");
        touch(dir.path(), ".RealESRGAN_x4plus.pth.part");
        touch(dir.path(), ".hidden.pth");
        touch(dir.path(), "kept.pth");

        let models = discover_in(&roots(&[(dir.path(), ModelOrigin::AppData)]));

        assert_eq!(models.len(), 1);
        assert_eq!(models[0].name, "kept");
    }

    #[test]
    fn extensions_filter_matches_drop_handler() {
        let dir = TempDir::new("extensions");
        for name in ["a.pth", "b.pt", "c.safetensors", "d.bin"] {
            touch(dir.path(), name);
        }
        for name in ["notes.txt", "model.onnx"] {
            touch(dir.path(), name);
        }
        std::fs::create_dir_all(dir.path().join("folder.pth")).unwrap();

        let models = discover_in(&roots(&[(dir.path(), ModelOrigin::AppData)]));
        assert_eq!(models.len(), 4);
    }

    #[test]
    fn catalog_lookup_and_scale_hints() {
        assert_eq!(scale_hint_from_name("RealESRGAN_x2plus.pth"), Some(2));
        assert_eq!(scale_hint_from_name("realesr-general-x4v3.pth"), Some(4));
        assert_eq!(scale_hint_from_name("my-model.pth"), None);
        assert_eq!(
            catalog_lookup("RealESRGAN_x2plus.pth").map(|entry| entry.scale),
            Some(2)
        );
        assert!(catalog_lookup("unknown.pth").is_none());
    }

    #[cfg(unix)]
    #[test]
    fn symlinked_roots_dedupe_to_target() {
        let dir = TempDir::new("symlink");
        let models_dir = dir.path().join("models");
        std::fs::create_dir_all(&models_dir).unwrap();
        touch(&models_dir, "linked.pth");

        let alias = dir.path().join("alias");
        std::os::unix::fs::symlink(&models_dir, &alias).unwrap();

        let models = discover_in(&roots(&[
            (&models_dir, ModelOrigin::WorkingDir),
            (&alias, ModelOrigin::AppData),
        ]));

        assert_eq!(models.len(), 1);
        assert_eq!(models[0].origin, ModelOrigin::WorkingDir);
    }

    #[cfg(unix)]
    #[test]
    fn non_utf8_names_do_not_panic() {
        use std::ffi::OsStr;
        use std::os::unix::ffi::OsStrExt as _;

        let dir = TempDir::new("non-utf8");
        let name = OsStr::from_bytes(b"bad\xff.pth");
        std::fs::write(dir.path().join(name), b"x").unwrap();

        let models = discover_in(&roots(&[(dir.path(), ModelOrigin::AppData)]));
        assert_eq!(models.len(), 1);
        assert!(models[0].canonical_path.exists());
    }

    #[test]
    fn human_size_formats() {
        assert_eq!(human_size(0), "0 B");
        assert_eq!(human_size(512), "512 B");
        assert_eq!(human_size(4_885_111), "4.7 MB");
        assert_eq!(human_size(67_040_989), "64 MB");
        assert_eq!(human_size(2_504_012), "2.4 MB");
    }

    #[test]
    fn catalog_is_consistent() {
        assert_eq!(CATALOG.len(), 6);
        let mut names: Vec<_> = CATALOG.iter().map(|entry| entry.name).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), CATALOG.len(), "catalog names are unique");
        for entry in CATALOG {
            assert!(
                entry
                    .url
                    .starts_with("https://github.com/xinntao/Real-ESRGAN/releases/"),
                "{} points at the upstream release",
                entry.name
            );
            assert!(entry.approx_bytes > 0);
        }
    }

    #[test]
    fn temp_download_name_is_hidden_and_ignored() {
        let temp = format!(".{}.part", CATALOG[0].name);
        assert!(temp.starts_with('.'));
        assert!(
            std::path::Path::new(&temp)
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("part"))
        );
    }
}
