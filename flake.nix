{
  description = "maizou — Real-ESRGAN inference in Rust with Burn (CLI and GPUI desktop app)";

  inputs = {
    nixpkgs.url = "https://channels.nixos.org/nixpkgs-unstable/nixexprs.tar.zst";
    rust-overlay = {
      url = "github:oxalica/rust-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs =
    { nixpkgs, rust-overlay, ... }:
    let
      forAllSystems =
        f:
        nixpkgs.lib.genAttrs [ "x86_64-linux" ] (
          system:
          f (
            import nixpkgs {
              inherit system;
              overlays = [ rust-overlay.overlays.default ];
            }
          )
        );
      # nixpkgs-unstable's rustc can lag the stable release, and some dependencies
      # (gpui-macros) need a newer one.
      rustFor = pkgs: pkgs.rust-bin.stable.latest.default;
    in
    {
      packages = forAllSystems (pkgs: {
        default = pkgs.callPackage ./packaging {
          rustPlatform = pkgs.makeRustPlatform {
            cargo = rustFor pkgs;
            rustc = rustFor pkgs;
          };
        };
      });

      formatter = forAllSystems (pkgs: pkgs.nixfmt);

      devShells = forAllSystems (
        pkgs:
        let
          # GPUI dlopen()s libwayland-client and libfontconfig, and links against
          # xcb/xkbcommon; none of them are on the loader path for store paths.
          loaderLibs = with pkgs; [
            wayland
            libxkbcommon
            libxcb
            fontconfig
            freetype
          ];
        in
        {
          default = pkgs.mkShell {
            name = "maizou";

            # Linux-only shell: wgpu reaches the GPU through Vulkan and GPUI needs
            # Wayland plus the X11-era link libraries; macOS and Windows need no
            # equivalent setup.
            packages =
              with pkgs;
              [
                ((rustFor pkgs).override { targets = [ "wasm32-unknown-unknown" ]; })
                pkg-config
                just
                # `just web`: the model download, wasm-pack (with the wasm-bindgen
                # matching Cargo.lock and wasm-opt) and the Vite build.
                nodejs
                curl
                wasm-pack
                wasm-bindgen-cli
                binaryen
                vulkan-loader
                vulkan-headers
                vulkan-tools
                libx11
                wayland-protocols
              ]
              ++ loaderLibs;

            shellHook = ''
              # NixOS keeps the GPU driver, and therefore the NVIDIA Vulkan ICD,
              # outside the nix store.
              export LD_LIBRARY_PATH="${pkgs.lib.makeLibraryPath loaderLibs}:/run/opengl-driver/lib''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
              if [ -z "''${VK_ICD_FILENAMES:-}" ] && [ -f /run/opengl-driver/share/vulkan/icd.d/nvidia_icd.json ]; then
                export VK_ICD_FILENAMES=/run/opengl-driver/share/vulkan/icd.d/nvidia_icd.json
              fi

              echo "maizou dev shell (wgpu; Vulkan driver on Linux)"
              echo "  $(vulkaninfo --summary 2>/dev/null | sed -n 's/^[[:space:]]*deviceName[[:space:]]*=[[:space:]]*//p' | head -n 1)"
            '';
          };
        }
      );
    };
}
