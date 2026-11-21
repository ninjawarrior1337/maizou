//! Bundled color themes and applying one to the running app.

use gpui_kit::component::{Theme, ThemeRegistry};
use gpui_kit::{App, Window, prelude::*};

use crate::app::MaizouApp;

/// Color themes from gpui-kit's `themes/` collection, embedded so the app does
/// not depend on its working directory. Each file keeps its author/URL metadata.
const THEME_FILES: &[&str] = &[
    include_str!("../themes/ayu.json"),
    include_str!("../themes/catppuccin.json"),
    include_str!("../themes/everforest.json"),
    include_str!("../themes/flexoki.json"),
    include_str!("../themes/gruvbox.json"),
    include_str!("../themes/solarized.json"),
    include_str!("../themes/tokyonight.json"),
];

/// Default pair: Latte in light mode, Mocha in dark mode.
pub(crate) const DEFAULT_LIGHT: &str = "Catppuccin Latte";
pub(crate) const DEFAULT_DARK: &str = "Catppuccin Mocha";

/// Register the bundled themes and install the default light/dark pair.
/// Call after `gpui_kit::init`.
pub(crate) fn install(cx: &mut App) {
    {
        let registry = ThemeRegistry::global_mut(cx);
        for content in THEME_FILES {
            if let Err(err) = registry.load_themes_from_str(content) {
                eprintln!("failed to load a bundled theme: {err:#}");
            }
        }
    }

    apply_defaults(cx);
}

/// Install Catppuccin Latte/Mocha as the light/dark pair and follow the system.
fn apply_defaults(cx: &mut App) {
    let (light, dark) = {
        let registry = ThemeRegistry::global(cx);
        (
            registry.themes().get(DEFAULT_LIGHT).cloned(),
            registry.themes().get(DEFAULT_DARK).cloned(),
        )
    };
    let (Some(light), Some(dark)) = (light, dark) else {
        eprintln!("default themes {DEFAULT_LIGHT:?}/{DEFAULT_DARK:?} are not registered");
        return;
    };

    Theme::update(cx, |theme| {
        theme.light_theme = light;
        theme.dark_theme = dark;
    });
    Theme::sync_system_appearance(None, cx);
}

/// Apply a registered theme by name, switching to its light/dark mode.
pub(crate) fn apply(cx: &mut App, name: &str) {
    let Some(config) = ThemeRegistry::global(cx).themes().get(name).cloned() else {
        eprintln!("theme {name:?} is not registered");
        return;
    };
    Theme::update(cx, |theme| theme.apply_config(&config));
}

impl MaizouApp {
    /// Switch to the light/dark half of the current pair when the window's
    /// appearance changes.
    pub(crate) fn follow_system_appearance(window: &mut Window, cx: &mut Context<'_, Self>) {
        Theme::change(window.appearance(), Some(window), cx);
    }
}

#[cfg(test)]
mod tests {
    use gpui_kit::component::ThemeRegistry;

    use super::*;

    #[test]
    fn bundled_themes_parse_and_register() {
        let mut registry = ThemeRegistry::default();
        for content in THEME_FILES {
            registry.load_themes_from_str(content).unwrap();
        }

        assert_eq!(registry.themes().len(), 17);
        assert!(registry.themes().contains_key(DEFAULT_LIGHT));
        assert!(registry.themes().contains_key(DEFAULT_DARK));
    }
}
