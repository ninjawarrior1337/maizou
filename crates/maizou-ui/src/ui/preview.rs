//! The preview surface: drop target, empty state and before/after slider.

use gpui_kit::assets::IconName;
use gpui_kit::component::{
    ActiveTheme as _, Disableable as _, Icon, Sizable as _, Size as UiSize, StyledExt as _,
    button::Button,
    empty::{
        Empty, EmptyContent, EmptyDescription, EmptyHeader, EmptyMedia, EmptyMediaVariant,
        EmptyTitle,
    },
    v_flex,
};
use gpui_kit::{
    AnyElement, Bounds, ExternalPaths, MouseMoveEvent, ObjectFit, Pixels, Point, Window, div, img,
    prelude::*, px, relative, size,
};

use crate::app::MaizouApp;
use crate::inference::UpscaledImage;

impl MaizouApp {
    fn caption(&self) -> String {
        match self.preview().result.as_ref() {
            Some(result) => format!(
                "{}×{} · hover the image to compare",
                result.dims.0, result.dims.1
            ),
            None => match self.source() {
                Some(source) => {
                    let name = source
                        .path
                        .file_name()
                        .map_or_default(|name| name.to_string_lossy().into_owned());
                    format!("{name} · {}×{}", source.dims.0, source.dims.1)
                }
                None => "Nothing loaded yet".to_owned(),
            },
        }
    }

    pub(super) fn preview_caption(&self, cx: &mut Context<'_, Self>) -> impl IntoElement {
        let muted = cx.theme().muted_foreground;
        v_flex()
            .gap_0p5()
            .child(div().text_sm().font_medium().child("Preview"))
            .child(div().text_xs().text_color(muted).child(self.caption()))
    }

    fn empty_state(&self, cx: &mut Context<'_, Self>) -> AnyElement {
        let muted = cx.theme().muted_foreground;
        Empty::new()
            .border_0()
            .header(
                EmptyHeader::new()
                    .media(
                        EmptyMedia::new()
                            .with_variant(EmptyMediaVariant::Icon)
                            .child(Icon::new(IconName::ImageUpscale).with_size(UiSize::Large)),
                    )
                    .title(EmptyTitle::new().child("Drop an image to upscale"))
                    .description(EmptyDescription::new().child(
                        "PNG, JPEG, WebP, BMP or TIFF. Dropping a .pth or .safetensors \
                         checkpoint anywhere on the window sets the model.",
                    )),
            )
            .content(
                EmptyContent::new()
                    .child(
                        Button::new("browse-image")
                            .small()
                            .icon(IconName::FolderOpen)
                            .label("Choose an image…")
                            .disabled(self.busy())
                            .on_click(cx.listener(|this, _, _, cx| this.pick_image(cx))),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(muted)
                            .child("The default checkpoint lives in models/"),
                    ),
            )
            .into_any_element()
    }

    fn on_preview_mouse_move(
        &mut self,
        event: &MouseMoveEvent,
        _window: &mut Window,
        cx: &mut Context<'_, Self>,
    ) {
        if self.busy() {
            return;
        }
        let Some(dims) = self.preview().result.as_ref().map(|result| result.dims) else {
            return;
        };

        let bounds = self.preview().bounds.get();
        if !contained_image_bounds(bounds, dims).contains(&event.position) {
            self.reset_split(cx);
            return;
        }

        let split = split_at(bounds, event.position);
        if (self.preview().split - split).abs() > 0.001 {
            self.set_split(split, cx);
        }
    }

    #[allow(clippy::trivially_copy_pass_by_ref)] // GPUI passes `&bool` to hover listeners
    fn on_preview_hover(
        &mut self,
        hovered: &bool,
        _window: &mut Window,
        cx: &mut Context<'_, Self>,
    ) {
        if !hovered {
            self.reset_split(cx);
        }
    }

    /// Result on the right, the source image on the left of `split`.
    fn compare_view(
        &self,
        result: &UpscaledImage,
        split: f32,
        cx: &mut Context<'_, Self>,
    ) -> AnyElement {
        let split = split.clamp(0.0, 1.0);
        let popover = cx.theme().popover;
        let popover_foreground = cx.theme().popover_foreground;
        let border = cx.theme().border;
        let primary = cx.theme().primary;

        let chip = |label: &'static str| {
            div()
                .px_2()
                .py_0p5()
                .rounded_full()
                .bg(popover)
                .border_1()
                .border_color(border)
                .text_xs()
                .text_color(popover_foreground)
                .child(label)
        };

        let mut frame = div().relative().size_full().overflow_hidden().child(
            img(result.image.clone())
                .absolute()
                .top_0()
                .left_0()
                .h_full()
                .w_full()
                .object_fit(ObjectFit::Contain),
        );

        // The source image sits on top, clipped to the left of the divider. The
        // inner image is laid out at the full frame size (1 / split of the clip)
        // so both layers align pixel for pixel. Below ~1% the sliver is invisible,
        // so show the full result instead and skip the huge inner width.
        if split > 0.01
            && let Some(source) = self.source()
        {
            frame = frame.child(
                div()
                    .absolute()
                    .top_0()
                    .left_0()
                    .h_full()
                    .w(relative(split))
                    .overflow_hidden()
                    .child(
                        img(source.path.clone())
                            .absolute()
                            .top_0()
                            .left_0()
                            .h_full()
                            .w(relative(1.0 / split))
                            .object_fit(ObjectFit::Contain),
                    ),
            );
        }

        frame
            .child(
                div()
                    .absolute()
                    .top_0()
                    .bottom_0()
                    .left(relative(split))
                    .w(px(2.0))
                    .bg(primary),
            )
            .when(split > 0.02 && split < 0.98, |this| {
                this.child(
                    div()
                        .absolute()
                        .top(relative(0.5))
                        .left(relative(split))
                        .ml(px(-14.0))
                        .mt(px(-14.0))
                        .size(px(28.0))
                        .rounded_full()
                        .bg(popover)
                        .border_1()
                        .border_color(border)
                        .flex()
                        .items_center()
                        .justify_center()
                        .child(
                            Icon::new(IconName::ChevronsLeftRight)
                                .small()
                                .text_color(popover_foreground),
                        ),
                )
            })
            .when(split > 0.06, |this| {
                this.child(div().absolute().top_3().left_3().child(chip("Before")))
            })
            .when(split < 0.94, |this| {
                this.child(div().absolute().top_3().right_3().child(chip("After")))
            })
            .into_any_element()
    }

    pub(super) fn drop_zone(&self, cx: &mut Context<'_, Self>) -> impl IntoElement {
        let theme_primary = cx.theme().primary;
        let border = cx.theme().border;
        let surface = cx.theme().secondary;
        let preview_bounds = self.preview().bounds.clone();
        let comparing = self.preview().result.is_some() && !self.busy();

        let content: AnyElement = match self.preview().result.as_ref() {
            Some(result) => self.compare_view(result, self.preview().split, cx),
            None => match self.source() {
                Some(source) => img(source.path.clone())
                    .size_full()
                    .object_fit(ObjectFit::Contain)
                    .into_any_element(),
                None => self.empty_state(cx),
            },
        };

        v_flex()
            .on_children_prepainted(move |children, _, _| {
                if let Some(bounds) = children.first() {
                    preview_bounds.set(*bounds);
                }
            })
            .id("drop-zone")
            .flex_1()
            .w_full()
            .min_h_0()
            .items_center()
            .justify_center()
            .overflow_hidden()
            .rounded(cx.theme().radius)
            .border_1()
            .border_dashed()
            .border_color(border)
            .bg(surface)
            .when(comparing, gpui_kit::Styled::cursor_ew_resize)
            .drag_over::<ExternalPaths>(move |mut style, _, _, _| {
                style.border_color = Some(theme_primary);
                style
            })
            .on_drop(cx.listener(Self::on_files_dropped))
            .on_mouse_move(cx.listener(Self::on_preview_mouse_move))
            .on_hover(cx.listener(Self::on_preview_hover))
            .child(content)
    }
}

/// Where the pointer sits horizontally within `bounds`, as a 0..=1 fraction.
fn split_at(bounds: Bounds<Pixels>, position: Point<Pixels>) -> f32 {
    let width = bounds.size.width;
    if width <= px(0.0) {
        return 0.5;
    }
    ((position.x - bounds.origin.x) / width).clamp(0.0, 1.0)
}

/// The rectangle an `ObjectFit::Contain` image of `image` dimensions occupies in `bounds`.
#[allow(clippy::cast_precision_loss)] // layout math uses small pixel counts
fn contained_image_bounds(bounds: Bounds<Pixels>, image: (u32, u32)) -> Bounds<Pixels> {
    let (image_width, image_height) = (image.0 as f32, image.1 as f32);
    if image_width <= 0.0
        || image_height <= 0.0
        || bounds.size.width <= px(0.0)
        || bounds.size.height <= px(0.0)
    {
        return bounds;
    }

    let scale = (f32::from(bounds.size.width) / image_width)
        .min(f32::from(bounds.size.height) / image_height);
    let width = px(image_width * scale);
    let height = px(image_height * scale);

    Bounds {
        origin: Point::new(
            bounds.origin.x + (bounds.size.width - width) * 0.5,
            bounds.origin.y + (bounds.size.height - height) * 0.5,
        ),
        size: size(width, height),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_follows_the_pointer() {
        let bounds = Bounds {
            origin: Point::new(px(100.0), px(50.0)),
            size: size(px(200.0), px(100.0)),
        };

        assert_eq!(split_at(bounds, Point::new(px(100.0), px(75.0))), 0.0);
        assert_eq!(split_at(bounds, Point::new(px(200.0), px(75.0))), 0.5);
        assert_eq!(split_at(bounds, Point::new(px(300.0), px(75.0))), 1.0);
        assert_eq!(split_at(bounds, Point::new(px(0.0), px(75.0))), 0.0);
        assert_eq!(split_at(bounds, Point::new(px(400.0), px(75.0))), 1.0);
        assert_eq!(split_at(Bounds::default(), Point::default()), 0.5);
    }

    #[test]
    fn contained_bounds_match_object_fit() {
        let bounds = Bounds {
            origin: Point::new(px(10.0), px(20.0)),
            size: size(px(200.0), px(100.0)),
        };

        // A square image in a 2:1 box becomes a 100x100 square, centered.
        let rect = contained_image_bounds(bounds, (400, 400));
        assert_eq!(rect.origin, Point::new(px(60.0), px(20.0)));
        assert_eq!(rect.size, size(px(100.0), px(100.0)));
        assert!(rect.contains(&Point::new(px(100.0), px(60.0))));
        assert!(!rect.contains(&Point::new(px(20.0), px(60.0))));

        // A wide image in the same box is width-limited.
        let rect = contained_image_bounds(bounds, (400, 100));
        assert_eq!(rect.origin, Point::new(px(10.0), px(45.0)));
        assert_eq!(rect.size, size(px(200.0), px(50.0)));
    }
}
