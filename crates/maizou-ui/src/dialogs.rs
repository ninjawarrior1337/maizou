//! Native file-picker flows: opening an image, choosing weights and saving.

use std::path::PathBuf;

use gpui_kit::{PathPromptOptions, prelude::*};

use crate::app::MaizouApp;
use crate::save::{next_output_path, save_image};

const DEFAULT_OUTPUT: &str = "output";

impl MaizouApp {
    /// Open the platform file picker and load the chosen image.
    pub(crate) fn pick_image(&mut self, cx: &mut Context<'_, Self>) {
        if self.busy() {
            return;
        }

        let receiver = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some("Choose an image".into()),
        });

        cx.spawn(async move |this, cx| {
            let picked = receiver.await;
            this.update(cx, |this, cx| match picked {
                Ok(Ok(Some(paths))) => {
                    if let Some(path) = paths.first()
                        && !this.open_image(path, cx)
                    {
                        this.set_status(format!("{} is not a supported image", path.display()), cx);
                    }
                }
                Ok(Ok(None)) => {}
                Ok(Err(err)) => {
                    this.set_status(format!("Could not open the file picker: {err}"), cx);
                }
                Err(err) => {
                    this.set_status(format!("File picker closed unexpectedly: {err}"), cx);
                }
            })
            .ok();
        })
        .detach();
    }

    /// Open the platform file picker and put the chosen checkpoint in the model field.
    pub(crate) fn pick_model(&mut self, cx: &mut Context<'_, Self>) {
        if self.busy() {
            return;
        }

        let receiver = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some("Choose a checkpoint".into()),
        });

        cx.spawn(async move |this, cx| {
            let picked = receiver.await;
            this.update_in(cx, |this, window, cx| match picked {
                Ok(Ok(Some(paths))) => {
                    if let Some(path) = paths.first() {
                        this.set_model_path(path, window, cx);
                        this.begin_load_model(cx);
                    }
                }
                Ok(Ok(None)) => {}
                Ok(Err(err)) => {
                    this.set_status(format!("Could not open the file picker: {err}"), cx);
                }
                Err(err) => {
                    this.set_status(format!("File picker closed unexpectedly: {err}"), cx);
                }
            })
            .ok();
        })
        .detach();
    }

    /// Ask where to save the result, then write it in the format the name asks for.
    pub(crate) fn save_result_as(&mut self, cx: &mut Context<'_, Self>) {
        if self.busy() {
            return;
        }
        let Some(result) = self.preview().result.as_ref() else {
            return;
        };

        let directory = PathBuf::from(DEFAULT_OUTPUT);
        // The portal's `current_folder` should exist; create the default save folder.
        let _ = std::fs::create_dir_all(&directory);
        let suggested = next_output_path(&directory, &result.stem);
        let suggested_name = suggested.file_name().map_or_else(
            || "image_out.png".to_owned(),
            |name| name.to_string_lossy().into_owned(),
        );
        let image = result.image.clone();

        let receiver = cx.prompt_for_new_path(&directory, Some(&suggested_name));

        cx.spawn(async move |this, cx| {
            let picked = receiver.await;
            this.update(cx, |this, cx| {
                let status = match picked {
                    Ok(Ok(Some(path))) => save_image(&path, &image),
                    Ok(Ok(None)) => "Save cancelled".to_owned(),
                    Ok(Err(err)) => format!("Could not open the save dialog: {err}"),
                    Err(err) => format!("Save dialog closed unexpectedly: {err}"),
                };
                this.set_status(status, cx);
            })
            .ok();
        })
        .detach();
    }
}
