//! The header's theme picker.

use gpui_kit::assets::IconName;
use gpui_kit::component::{
    Sizable as _, Theme, ThemeRegistry,
    button::{Button, ButtonVariants as _},
    menu::{DropdownMenu as _, PopupMenuItem},
};
use gpui_kit::prelude::*;

use crate::app::MaizouApp;

impl MaizouApp {
    pub(super) fn theme_menu(cx: &mut Context<'_, Self>) -> impl IntoElement {
        let this = cx.entity();
        let active = Theme::global(cx).theme_name().clone();

        Button::new("theme-menu")
            .ghost()
            .small()
            .icon(IconName::Palette)
            .label(active)
            .dropdown_caret(true)
            .tooltip("Choose a theme")
            .dropdown_menu(move |menu, _window, cx| {
                let active = Theme::global(cx).theme_name().clone();
                let this = this.clone();

                ThemeRegistry::global(cx)
                    .sorted_themes()
                    .into_iter()
                    .fold(menu, |menu, config| {
                        let name = config.name.clone();
                        let checked = name == active;
                        let this = this.clone();
                        let click_name = name.clone();

                        menu.item(PopupMenuItem::new(name).checked(checked).on_click(
                            move |_, _, cx| {
                                this.update(cx, |_app, cx| crate::themes::apply(cx, &click_name));
                            },
                        ))
                    })
            })
    }
}
