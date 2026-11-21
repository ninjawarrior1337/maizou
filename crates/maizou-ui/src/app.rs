//! The application entity: state shared by the view and the background jobs.

use std::cell::Cell;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use gpui_kit::component::searchable_list::SearchableVec;
use gpui_kit::component::select::SelectEvent;
use gpui_kit::component::{IndexPath, input::InputState, slider::SliderState};
use gpui_kit::{
    App, AppContext as _, Bounds, Context, Entity, ExternalPaths, Pixels, SharedString,
    Subscription, Window,
};
use maizou::Upscaler;

use crate::inference::{DeviceChoice, Job, LoadedModel, ScaleChoice, UpscaledImage};
use crate::models::{self, CatalogItem, ModelItem};

const DEFAULT_MODEL: &str = "models/realesr-general-x4v3.pth";

#[derive(Clone, Copy)]
pub(crate) struct InferenceSettings {
    pub(crate) device: DeviceChoice,
    pub(crate) scale: ScaleChoice,
    pub(crate) tiling: bool,
}

pub(crate) struct SourceImage {
    pub(crate) path: PathBuf,
    pub(crate) dims: (u32, u32),
}

pub(crate) struct PreviewState {
    pub(crate) result: Option<UpscaledImage>,
    pub(crate) split: f32,
    /// Window-space bounds captured at prepaint. The `Cell` is the one intended
    /// escape hatch: the prepaint listener only gets a shared reference.
    pub(crate) bounds: Rc<Cell<Bounds<Pixels>>>,
}

pub(crate) struct JobState {
    pub(crate) job: Option<Job>,
    pub(crate) status: SharedString,
    /// Live progress while `job == Some(Job::DownloadModel)`.
    pub(crate) download: Option<DownloadProgress>,
}

/// Byte progress of the model download currently running.
pub(crate) struct DownloadProgress {
    pub(crate) downloaded: u64,
    pub(crate) total: Option<u64>,
}

impl DownloadProgress {
    /// `None` when the server did not send a `Content-Length`.
    #[allow(clippy::cast_precision_loss)] // progress bar only
    pub(crate) fn fraction(&self) -> Option<f32> {
        let total = self.total?;
        (total > 0).then(|| (self.downloaded as f32 / total as f32).clamp(0.0, 1.0))
    }

    pub(crate) fn label(&self) -> String {
        match self.total.filter(|total| *total > 0) {
            Some(total) => format!(
                "{} / {} · {:.0}%",
                models::human_size(self.downloaded),
                models::human_size(total),
                self.fraction().unwrap_or(0.0) * 100.0
            ),
            None => models::human_size(self.downloaded),
        }
    }
}

pub(crate) struct MaizouApp {
    loaded: Option<LoadedModel>,
    pub(crate) settings: InferenceSettings,
    source: Option<SourceImage>,
    preview: PreviewState,
    pub(crate) jobs: JobState,
    model_path: Entity<InputState>,
    tile_slider: Entity<SliderState>,
    /// Checkpoints discovered in the three search locations.
    models: Vec<ModelItem>,
    model_select: Entity<models::ModelSelect>,
    catalog_select: Entity<models::CatalogSelect>,
    _model_select_sub: Subscription,
    _catalog_select_sub: Subscription,
    /// Keeps the system-appearance observer alive.
    _appearance: Subscription,
}

impl MaizouApp {
    // The subscription fields are intentionally never read; they only keep
    // their observers alive for as long as the app exists.
    #[allow(clippy::used_underscore_binding)]
    pub(crate) fn new(window: &mut Window, cx: &mut Context<'_, Self>) -> Self {
        let model_path = cx.new(|cx| {
            InputState::new(window, cx)
                .placeholder(DEFAULT_MODEL)
                .default_value(DEFAULT_MODEL)
        });
        let tile_slider = cx.new(|_| {
            SliderState::new()
                .min(64.0)
                .max(1024.0)
                .step(32.0)
                .default_value(256.0)
        });

        // Discovery is a handful of local dir reads; syncing it at startup is fine.
        let models = models::discover_models();
        let initial = std::fs::canonicalize(DEFAULT_MODEL)
            .ok()
            .and_then(|canonical| {
                models
                    .iter()
                    .position(|model| model.canonical_path == canonical)
            });
        let model_select = cx.new(|cx| {
            models::ModelSelect::new(
                SearchableVec::new(models.clone()),
                initial.map(IndexPath::new),
                window,
                cx,
            )
        });
        let catalog_select = cx.new(|cx| {
            models::CatalogSelect::new(
                SearchableVec::new(CatalogItem::from_catalog(models::CATALOG, &models)),
                None,
                window,
                cx,
            )
        });

        let _model_select_sub = cx.subscribe_in(
            &model_select,
            window,
            |this, _entity, event: &SelectEvent<SearchableVec<ModelItem>>, window, cx| {
                if let SelectEvent::Confirm(Some(canonical)) = event {
                    this.select_discovered_model(canonical, window, cx);
                }
            },
        );
        let _catalog_select_sub = cx.subscribe_in(
            &catalog_select,
            window,
            |this, _entity, event: &SelectEvent<SearchableVec<CatalogItem>>, _window, cx| {
                if let SelectEvent::Confirm(Some(name)) = event {
                    this.begin_download_model(name, cx);
                }
            },
        );

        let appearance = cx.observe_window_appearance(window, |_this, window, cx| {
            Self::follow_system_appearance(window, cx);
        });

        Self {
            loaded: None,
            settings: InferenceSettings {
                device: DeviceChoice::all().next().unwrap_or(DeviceChoice::Flex),
                scale: ScaleChoice::Native,
                tiling: false,
            },
            source: None,
            preview: PreviewState {
                result: None,
                split: 0.5,
                bounds: Rc::new(Cell::new(Bounds::default())),
            },
            jobs: JobState {
                job: None,
                status: "Drop an image to begin".into(),
                download: None,
            },
            model_path,
            tile_slider,
            models,
            model_select,
            catalog_select,
            _model_select_sub,
            _catalog_select_sub,
            _appearance: appearance,
        }
    }

    // ----- reads -----------------------------------------------------------

    pub(crate) fn settings(&self) -> InferenceSettings {
        self.settings
    }

    pub(crate) fn source(&self) -> Option<&SourceImage> {
        self.source.as_ref()
    }

    pub(crate) fn preview(&self) -> &PreviewState {
        &self.preview
    }

    pub(crate) fn busy(&self) -> bool {
        self.jobs.job.is_some()
    }

    pub(crate) fn job(&self) -> Option<Job> {
        self.jobs.job
    }

    pub(crate) fn status(&self) -> SharedString {
        self.jobs.status.clone()
    }

    pub(crate) fn loaded(&self) -> Option<&LoadedModel> {
        self.loaded.as_ref()
    }

    pub(crate) fn model_path(&self) -> &Entity<InputState> {
        &self.model_path
    }

    pub(crate) fn tile_slider(&self) -> &Entity<SliderState> {
        &self.tile_slider
    }

    pub(crate) fn model_select(&self) -> &Entity<models::ModelSelect> {
        &self.model_select
    }

    pub(crate) fn catalog_select(&self) -> &Entity<models::CatalogSelect> {
        &self.catalog_select
    }

    /// Fraction of the running download, `None` when it is indeterminate.
    pub(crate) fn download_fraction(&self) -> Option<f32> {
        self.jobs
            .download
            .as_ref()
            .and_then(DownloadProgress::fraction)
    }

    /// The tile size currently shown by the slider, in pixels.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // slider range is positive
    pub(crate) fn tile_size(&self, cx: &App) -> usize {
        self.tile_slider.read(cx).value().end().round() as usize
    }

    // ----- state transitions ----------------------------------------------

    pub(crate) fn begin_job(
        &mut self,
        job: Job,
        status: impl Into<SharedString>,
        cx: &mut Context<'_, Self>,
    ) {
        self.jobs.job = Some(job);
        self.jobs.status = status.into();
        cx.notify();
    }

    pub(crate) fn job_failed(
        &mut self,
        status: impl Into<SharedString>,
        cx: &mut Context<'_, Self>,
    ) {
        self.jobs.job = None;
        self.jobs.status = status.into();
        cx.notify();
    }

    pub(crate) fn model_loaded(
        &mut self,
        model: LoadedModel,
        status: impl Into<SharedString>,
        cx: &mut Context<'_, Self>,
    ) {
        self.jobs.job = None;
        self.loaded = Some(model);
        self.jobs.status = status.into();
        cx.notify();
    }

    pub(crate) fn upscale_finished(
        &mut self,
        model: LoadedModel,
        result: UpscaledImage,
        status: impl Into<SharedString>,
        cx: &mut Context<'_, Self>,
    ) {
        self.jobs.job = None;
        self.loaded = Some(model);
        self.preview.result = Some(result);
        self.preview.split = 0.5;
        self.jobs.status = status.into();
        cx.notify();
    }

    /// Report something outside a job, e.g. a file-picker error.
    pub(crate) fn set_status(
        &mut self,
        status: impl Into<SharedString>,
        cx: &mut Context<'_, Self>,
    ) {
        self.jobs.status = status.into();
        cx.notify();
    }

    pub(crate) fn set_split(&mut self, split: f32, cx: &mut Context<'_, Self>) {
        self.preview.split = split;
        cx.notify();
    }

    /// Park the divider in the middle, e.g. when the pointer leaves the image.
    pub(crate) fn reset_split(&mut self, cx: &mut Context<'_, Self>) {
        if self.preview.result.is_some() && (self.preview.split - 0.5).abs() > 0.0005 {
            self.preview.split = 0.5;
            cx.notify();
        }
    }

    /// Take the resident model if it matches `path`/`device`, otherwise drop it.
    pub(crate) fn take_resident_upscaler(
        &mut self,
        path: &Path,
        device: DeviceChoice,
    ) -> Option<Upscaler> {
        let reuse = self
            .loaded
            .as_ref()
            .is_some_and(|loaded| loaded.is_resident_for(path, device));
        if reuse {
            self.loaded
                .take()
                .map(super::inference::LoadedModel::into_upscaler)
        } else {
            self.loaded = None;
            None
        }
    }

    // ----- actions ---------------------------------------------------------

    pub(crate) fn set_device(&mut self, device: DeviceChoice, cx: &mut Context<'_, Self>) {
        if self.busy() || self.settings.device == device {
            return;
        }
        self.settings.device = device;
        // The resident model belongs to the old backend.
        self.loaded = None;
        cx.notify();
    }

    pub(crate) fn set_scale(&mut self, scale: ScaleChoice, cx: &mut Context<'_, Self>) {
        if self.busy() || self.settings.scale == scale {
            return;
        }
        self.settings.scale = scale;
        cx.notify();
    }

    pub(crate) fn set_tiling(&mut self, tiling: bool, cx: &mut Context<'_, Self>) {
        if self.busy() || self.settings.tiling == tiling {
            return;
        }
        self.settings.tiling = tiling;
        cx.notify();
    }

    pub(crate) fn clear_image(&mut self, cx: &mut Context<'_, Self>) {
        self.source = None;
        self.preview.result = None;
        self.preview.split = 0.5;
        self.jobs.status = "Drop an image to begin".into();
        cx.notify();
    }

    /// Route dropped files: checkpoints set the model, images become the input.
    pub(crate) fn on_files_dropped(
        &mut self,
        paths: &ExternalPaths,
        window: &mut Window,
        cx: &mut Context<'_, Self>,
    ) {
        let mut handled = false;

        for path in paths.paths() {
            let extension = path
                .extension()
                .and_then(|ext| ext.to_str())
                .unwrap_or_default()
                .to_ascii_lowercase();

            if matches!(extension.as_str(), "pth" | "pt" | "safetensors" | "bin") {
                self.set_model_path(path, window, cx);
                handled = true;
                continue;
            }

            if self.open_image(path, cx) {
                handled = true;
            }
        }

        if !handled {
            self.jobs.status = "Dropped files are not images or checkpoints".into();
        }
        cx.notify();
    }

    /// Make `path` the input image, if it decodes as one.
    pub(crate) fn open_image(&mut self, path: &Path, cx: &mut Context<'_, Self>) -> bool {
        let Ok(dims) = image::image_dimensions(path) else {
            return false;
        };

        let name = path.file_name().map_or_else(
            || path.display().to_string(),
            |name| name.to_string_lossy().into_owned(),
        );

        // Untiled x4 inference materializes the whole output head at once; on
        // large frames that is a multi-gigabyte buffer. Turn tiling on up
        // front so the switch reflects what will actually run.
        let auto_tiled = u64::from(dims.0) * u64::from(dims.1) > maizou::SAFE_UNTILED_PIXELS
            && !self.settings.tiling;
        if auto_tiled {
            self.settings.tiling = true;
        }

        self.source = Some(SourceImage {
            path: path.to_path_buf(),
            dims,
        });
        self.preview.result = None;
        self.preview.split = 0.5;
        self.jobs.status = if auto_tiled {
            format!(
                "{name} · {}×{} · tiling enabled for this size",
                dims.0, dims.1
            )
            .into()
        } else {
            format!("{name} · {}×{}", dims.0, dims.1).into()
        };
        cx.notify();
        true
    }

    pub(crate) fn set_model_path(
        &mut self,
        path: &Path,
        window: &mut Window,
        cx: &mut Context<'_, Self>,
    ) {
        let value = path.to_string_lossy().to_string();
        self.model_path
            .update(cx, |state, cx| state.set_value(value, window, cx));
        self.loaded = None;
        self.jobs.status = format!("Model set to {}", path.display()).into();
        self.sync_select_to_model_input(window, cx);
        cx.notify();
    }

    /// Dropdown → app: mirror the file picker (set the path, then load).
    pub(crate) fn select_discovered_model(
        &mut self,
        canonical: &Path,
        window: &mut Window,
        cx: &mut Context<'_, Self>,
    ) {
        let Some(item) = self
            .models
            .iter()
            .find(|model| model.canonical_path == canonical)
        else {
            return;
        };
        let path = item.display_path.clone();
        self.set_model_path(&path, window, cx);
        self.begin_load_model(cx);
    }

    /// Free-text field / picker / drop → dropdown. Select setters do not emit
    /// `Confirm`, so this cannot loop back into the subscription.
    pub(crate) fn sync_select_to_model_input(
        &mut self,
        window: &mut Window,
        cx: &mut Context<'_, Self>,
    ) {
        let value = self.model_path.read(cx).value().to_string();
        let canonical = std::fs::canonicalize(&value).unwrap_or_else(|_| PathBuf::from(&value));
        let matched = self
            .models
            .iter()
            .any(|model| model.canonical_path == canonical);
        self.model_select.update(cx, |state, cx| {
            if matched {
                state.set_selected_value(&canonical, window, cx);
            } else {
                // A hand-typed or dropped path outside the registry.
                state.set_selected_index(None, window, cx);
            }
        });
    }

    /// Re-scan the search locations and refresh both dropdowns.
    pub(crate) fn refresh_model_registry(
        &mut self,
        window: &mut Window,
        cx: &mut Context<'_, Self>,
    ) {
        self.models = models::discover_models();
        let discovered = self.models.clone();
        self.model_select.update(cx, |state, cx| {
            state.set_items(SearchableVec::new(discovered), window, cx);
        });
        let catalog = CatalogItem::from_catalog(models::CATALOG, &self.models);
        self.catalog_select.update(cx, |state, cx| {
            state.set_items(SearchableVec::new(catalog), window, cx);
        });
    }
}
