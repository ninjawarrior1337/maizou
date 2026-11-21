//! Right-hand control panels: model loading and inference settings.

use gpui_kit::assets::IconName;
use gpui_kit::component::{
    ActiveTheme as _, Disableable as _, Sizable as _, Size as UiSize, StyledExt as _,
    button::{Button, ButtonVariants as _},
    group_box::{GroupBox, GroupBoxVariants as _},
    h_flex,
    input::Input,
    select::Select,
    slider::Slider,
    switch::Switch,
    tag::Tag,
    v_flex,
};
use gpui_kit::{App, ClickEvent, Window, div, prelude::*};

use crate::app::MaizouApp;
use crate::inference::{DeviceChoice, Job, ScaleChoice, TILE_PAD};

impl MaizouApp {
    fn option_button(
        id: &'static str,
        label: &'static str,
        selected: bool,
        tooltip: Option<&'static str>,
        disabled: bool,
        on_click: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
    ) -> Button {
        let button = Button::new(id)
            .small()
            .label(label)
            .disabled(disabled)
            .on_click(on_click);
        let button = match tooltip {
            Some(tooltip) => button.tooltip(tooltip),
            None => button,
        };
        if selected {
            button.primary()
        } else {
            button.ghost()
        }
    }

    fn field_label(
        cx: &mut Context<'_, Self>,
        text: &'static str,
        hint: &'static str,
    ) -> impl IntoElement {
        let muted = cx.theme().muted_foreground;
        h_flex()
            .justify_between()
            .items_baseline()
            .child(div().text_xs().font_medium().text_color(muted).child(text))
            .child(div().text_xs().text_color(muted).child(hint))
    }

    pub(super) fn model_section(&self, cx: &mut Context<'_, Self>) -> impl IntoElement {
        let muted = cx.theme().muted_foreground;
        let busy = self.busy();

        let status = match self.loaded() {
            Some(_) => Tag::success().child("Loaded"),
            None => Tag::secondary().child("Not loaded"),
        };
        let detail = match self.loaded() {
            Some(loaded) => format!("{} · {}", loaded.info.kind, loaded.params_label()),
            None => "Loaded on demand, or press Load.".to_owned(),
        };

        GroupBox::new().outline().title("Model").child(
            v_flex()
                .gap_2()
                .child(Self::field_label(cx, "Discovered", "3 search locations"))
                .child(
                    Select::new(self.model_select())
                        .placeholder("No checkpoints found — download below")
                        .with_size(UiSize::Small)
                        .disabled(busy)
                        .w_full(),
                )
                .child(Self::field_label(cx, "Checkpoint", ".pth / .safetensors"))
                .child(
                    h_flex()
                        .gap_2()
                        .items_center()
                        .child(
                            div().flex_1().min_w_0().child(
                                Input::new(self.model_path()).cleanable(true).disabled(busy),
                            ),
                        )
                        .child(
                            Button::new("load-model")
                                .small()
                                .icon(IconName::Cpu)
                                .label("Load")
                                .loading(self.job() == Some(Job::LoadModel))
                                .disabled(busy)
                                .on_click(cx.listener(|this, _, _, cx| this.begin_load_model(cx))),
                        )
                        .child(
                            Button::new("pick-model")
                                .small()
                                .ghost()
                                .icon(IconName::FolderOpen)
                                .tooltip("Choose a checkpoint…")
                                .disabled(busy)
                                .on_click(cx.listener(|this, _, _, cx| this.pick_model(cx))),
                        ),
                )
                .child(
                    h_flex().gap_2().items_center().child(status).child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .truncate()
                            .text_xs()
                            .text_color(muted)
                            .child(detail),
                    ),
                )
                .child(Self::field_label(cx, "Download", "Real-ESRGAN releases"))
                .child(
                    Select::new(self.catalog_select())
                        .placeholder("Pick a checkpoint to download")
                        .with_size(UiSize::Small)
                        .disabled(busy)
                        .w_full(),
                ),
        )
    }

    pub(super) fn inference_section(&self, cx: &mut Context<'_, Self>) -> impl IntoElement {
        let muted = cx.theme().muted_foreground;
        let radius = cx.theme().radius;
        let settings = self.settings();

        let mut devices = h_flex().gap_1();
        for choice in DeviceChoice::all() {
            devices = devices.child(Self::option_button(
                match choice {
                    DeviceChoice::Wgpu => "device-wgpu",
                    DeviceChoice::Flex => "device-flex",
                },
                choice.label(),
                settings.device == choice,
                Some(choice.tooltip()),
                self.busy(),
                cx.listener(move |this, _, _, cx| this.set_device(choice, cx)),
            ));
        }

        let mut scales = h_flex().gap_1();
        for choice in ScaleChoice::ALL {
            scales = scales.child(Self::option_button(
                match choice {
                    ScaleChoice::Native => "scale-native",
                    ScaleChoice::X2 => "scale-2",
                    ScaleChoice::X3 => "scale-3",
                    ScaleChoice::X4 => "scale-4",
                },
                choice.label(),
                settings.scale == choice,
                None,
                self.busy(),
                cx.listener(move |this, _, _, cx| this.set_scale(choice, cx)),
            ));
        }

        let tile = self.tile_size(cx);

        GroupBox::new().outline().title("Inference").child(
            v_flex()
                .gap_4()
                .child(
                    v_flex()
                        .gap_2()
                        .child(Self::field_label(cx, "Backend", "wgpu / flex"))
                        .child(devices),
                )
                .child(
                    v_flex()
                        .gap_2()
                        .child(Self::field_label(cx, "Output scale", "after inference"))
                        .child(scales),
                )
                .child(
                    v_flex()
                        .gap_3()
                        .child(
                            Switch::new("tiling")
                                .checked(settings.tiling)
                                .label("Tiled inference")
                                .disabled(self.busy())
                                .tooltip("Smaller feature maps use less memory; large images are always tiled")
                                .on_change(cx.listener(|this, checked, _, cx| {
                                    this.set_tiling(*checked, cx);
                                })),
                        )
                        .child(
                            v_flex()
                                .gap_2()
                                .opacity(if settings.tiling { 1.0 } else { 0.45 })
                                .child(
                                    h_flex()
                                        .justify_between()
                                        .items_center()
                                        .child(
                                            div()
                                                .text_xs()
                                                .text_color(muted)
                                                .child(format!("Tile size · {tile}px")),
                                        )
                                        .child(Tag::secondary().child(format!("pad {TILE_PAD}px"))),
                                )
                                .child(
                                    div().rounded(radius).child(
                                        Slider::new(self.tile_slider())
                                            .w_full()
                                            .disabled(!settings.tiling)
                                            .accessibility_label("Tile size"),
                                    ),
                                ),
                        ),
                ),
        )
    }
}
