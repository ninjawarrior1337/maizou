//! The window shell: header, main body and status bar.

use std::sync::{Arc, LazyLock};

use gpui_kit::assets::IconName;
use gpui_kit::component::{
    ActiveTheme as _, Disableable as _, Icon, Sizable as _, StyledExt as _,
    button::{Button, ButtonVariants as _},
    h_flex,
    progress::Progress,
    scroll::ScrollableElement as _,
    spinner::Spinner,
    tag::Tag,
    v_flex,
};
use gpui_kit::{Image, ImageFormat, ImageSource, Window, div, img, prelude::*, px};

use crate::app::MaizouApp;
use crate::inference::Job;

mod preview;
mod sidebar;
mod theme;

static LOGO: LazyLock<Arc<Image>> = LazyLock::new(|| {
    Arc::new(Image::from_bytes(
        ImageFormat::Svg,
        include_bytes!("../../../../assets/logo.svg").to_vec(),
    ))
});

impl MaizouApp {
    fn body(&self, cx: &mut Context<'_, Self>) -> impl IntoElement {
        let border = cx.theme().border;

        h_flex()
            .flex_1()
            .w_full()
            .min_h_0()
            .child(
                v_flex()
                    .flex_1()
                    .min_w_0()
                    .h_full()
                    .gap_3()
                    .p_5()
                    .child(
                        h_flex()
                            .justify_between()
                            .items_center()
                            .child(self.preview_caption(cx))
                            .child(
                                h_flex()
                                    .gap_2()
                                    .items_center()
                                    .when(self.preview().result.is_some(), |this| {
                                        this.child(Tag::secondary().child("Before / After"))
                                    })
                                    .child(
                                        Button::new("open-image")
                                            .ghost()
                                            .small()
                                            .icon(IconName::FolderOpen)
                                            .label("Open")
                                            .tooltip("Choose an image file…")
                                            .disabled(self.busy())
                                            .on_click(
                                                cx.listener(|this, _, _, cx| this.pick_image(cx)),
                                            ),
                                    )
                                    .when(self.source().is_some(), |this| {
                                        this.child(
                                            Button::new("clear")
                                                .ghost()
                                                .small()
                                                .icon(IconName::Trash)
                                                .tooltip("Clear the current image")
                                                .disabled(self.busy())
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    this.clear_image(cx);
                                                })),
                                        )
                                    }),
                            ),
                    )
                    .child(self.drop_zone(cx)),
            )
            .child(
                v_flex()
                    .w(px(340.))
                    .h_full()
                    .min_h_0()
                    .flex_shrink_0()
                    .gap_5()
                    .p_5()
                    .overflow_y_scrollbar()
                    .border_l_1()
                    .border_color(border)
                    .child(self.model_section(cx))
                    .child(self.inference_section(cx)),
            )
    }

    fn footer(&self, cx: &mut Context<'_, Self>) -> impl IntoElement {
        let muted = cx.theme().muted_foreground;
        let busy = self.busy();
        let can_upscale = self.source().is_some() && !busy;
        let can_save = self.preview().result.is_some() && !busy;

        h_flex()
            .w_full()
            .gap_3()
            .items_center()
            .px_6()
            .py_3()
            .border_t_1()
            .border_color(cx.theme().border)
            .bg(cx.theme().background)
            .child(
                h_flex()
                    .flex_1()
                    .min_w_0()
                    .gap_2()
                    .items_center()
                    .child(
                        Icon::new(if busy {
                            IconName::LoaderCircle
                        } else {
                            IconName::Info
                        })
                        .text_color(muted),
                    )
                    .child(
                        div()
                            .text_sm()
                            .text_color(muted)
                            .truncate()
                            .child(self.status()),
                    ),
            )
            .when(busy, |this| {
                let progress = match (
                    self.job() == Some(Job::DownloadModel),
                    self.download_fraction(),
                ) {
                    (true, Some(value)) => Progress::new("job-progress").value(value),
                    _ => Progress::new("job-progress").loading(true),
                };
                this.child(
                    h_flex()
                        .w(px(120.))
                        .gap_2()
                        .items_center()
                        .child(Spinner::new().small().color(muted))
                        .child(progress.w_full()),
                )
            })
            .child(
                Button::new("upscale")
                    .primary()
                    .icon(IconName::Sparkles)
                    .label("Upscale")
                    .loading(self.job() == Some(Job::Upscale))
                    .disabled(!can_upscale)
                    .on_click(cx.listener(|this, _, _, cx| this.begin_upscale(cx))),
            )
            .child(
                Button::new("save")
                    .icon(IconName::Save)
                    .label("Save")
                    .disabled(!can_save)
                    .on_click(cx.listener(|this, _, _, cx| this.save_result_as(cx))),
            )
    }
}

impl Render for MaizouApp {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<'_, Self>) -> impl IntoElement {
        let background = cx.theme().background;
        let foreground = cx.theme().foreground;
        let muted = cx.theme().muted_foreground;

        let header = h_flex()
            .w_full()
            .items_center()
            .justify_between()
            .px_6()
            .py_4()
            .border_b_1()
            .border_color(cx.theme().border)
            .child(
                h_flex()
                    .gap_3()
                    .items_center()
                    .child(
                        img(ImageSource::Image(LOGO.clone()))
                            .w(px(36.))
                            .h(px(36.))
                            .flex_shrink_0(),
                    )
                    .child(
                        v_flex()
                            .gap_0p5()
                            .child(div().text_lg().font_semibold().child("maizou"))
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(muted)
                                    .child("Real-ESRGAN super resolution on Burn"),
                            ),
                    ),
            )
            .child(
                h_flex()
                    .gap_2()
                    .items_center()
                    .when_some(self.loaded(), |this, loaded| {
                        this.child(Tag::success().child(format!("x{}", loaded.info.scale)))
                    })
                    .child(Self::theme_menu(cx)),
            );

        v_flex()
            .id("app-root")
            .size_full()
            .bg(background)
            .text_color(foreground)
            .child(header)
            .child(self.body(cx))
            .child(self.footer(cx))
            .on_drop(cx.listener(Self::on_files_dropped))
    }
}
