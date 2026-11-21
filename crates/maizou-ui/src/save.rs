//! Where a result goes and how it is encoded.

use std::path::{Path, PathBuf};

use anyhow::{Context as _, Result};
use gpui_kit::Image as GpuiImage;

/// `<dir>/<stem>_out.png`, suffixed with `-1`, `-2`, … if the name is taken.
pub(crate) fn next_output_path(directory: &Path, stem: &str) -> PathBuf {
    let mut candidate = directory.join(format!("{stem}_out.png"));
    let mut index = 1;
    while candidate.exists() && index < 1000 {
        candidate = directory.join(format!("{stem}_out-{index}.png"));
        index += 1;
    }
    candidate
}

/// Write an encoded PNG result, converting it when the chosen name asks for another format.
pub(crate) fn save_image(path: &Path, image: &GpuiImage) -> String {
    let path = ensure_image_extension(path.to_path_buf());
    let outcome = (|| -> Result<()> {
        if path
            .extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|extension| extension.eq_ignore_ascii_case("png"))
        {
            std::fs::write(&path, &image.bytes)?;
            return Ok(());
        }

        let decoded = image::load_from_memory_with_format(&image.bytes, image::ImageFormat::Png)
            .context("failed to decode the result")?;
        decoded.save(&path)?;
        Ok(())
    })();

    match outcome {
        Ok(()) => format!("Saved {}", path.display()),
        Err(err) => format!("Could not save {}: {err}", path.display()),
    }
}

/// Keep the save dialog's name if it is a format the image crate can write, else use PNG.
fn ensure_image_extension(mut path: PathBuf) -> PathBuf {
    let writable = path
        .extension()
        .and_then(|extension| extension.to_str())
        .and_then(image::ImageFormat::from_extension)
        .is_some_and(|format| format.can_write());
    if !writable {
        path.set_extension("png");
    }
    path
}

#[cfg(test)]
mod tests {
    use gpui_kit::ImageFormat;

    use super::*;

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(prefix: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("{prefix}-{}", std::process::id()));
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

    #[test]
    fn output_names_do_not_clobber() {
        let dir = TempDir::new("maizou-ui");

        assert_eq!(
            next_output_path(dir.path(), "photo"),
            dir.path().join("photo_out.png")
        );
        std::fs::write(dir.path().join("photo_out.png"), b"x").unwrap();
        assert_eq!(
            next_output_path(dir.path(), "photo"),
            dir.path().join("photo_out-1.png")
        );
    }

    #[test]
    fn save_image_follows_the_extension() {
        let dir = TempDir::new("maizou-save");

        let mut png = Vec::new();
        image::DynamicImage::new_rgba8(4, 4)
            .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
            .unwrap();
        let image = GpuiImage::from_bytes(ImageFormat::Png, png);

        // A writable extension is honored (re-encoded through the image crate).
        let jpg = dir.path().join("shot.jpg");
        save_image(&jpg, &image);
        assert!(jpg.exists());

        // A name without a usable extension falls back to PNG.
        let bare = dir.path().join("shot");
        save_image(&bare, &image);
        assert!(bare.with_extension("png").exists());
    }
}
