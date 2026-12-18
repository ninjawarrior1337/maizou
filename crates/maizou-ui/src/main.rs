//! GPUI Kit desktop front-end for `maizou`.
//!
//! Drop an image (and optionally a checkpoint) onto the window, pick the
//! backend and scale, then press *Upscale*. Inference runs on a background
//! executor so the window keeps painting while the GPU is busy.

mod app;
mod dialogs;
mod inference;
mod models;
mod save;
mod themes;
mod ui;

use gpui_kit::{
    App, AppContext as _, Bounds, TaskExt as _, TitlebarOptions, WindowBounds, WindowOptions, px,
    size,
};

use crate::app::MaizouApp;

fn main() {
    gpui_kit::application()
        .with_assets(gpui_kit::assets::AllAssets)
        .run(|cx: &mut App| {
            gpui_kit::init(cx);
            themes::install(cx);

            let bounds = Bounds::centered(None, size(px(1080.), px(740.)), cx);
            gpui_kit::open_window(
                WindowOptions {
                    window_bounds: Some(WindowBounds::Windowed(bounds)),
                    window_min_size: Some(size(px(900.), px(620.))),
                    titlebar: Some(TitlebarOptions {
                        title: Some("maizou".into()),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
                cx,
                |window, cx| cx.new(|cx| MaizouApp::new(window, cx)),
            )
            .detach_and_log_err(cx);

            cx.activate(true);
        });
}
