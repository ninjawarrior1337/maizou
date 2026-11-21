{
  description = "maizou — Real-ESRGAN inference in Rust with Burn (CLI and GPUI desktop app)";

  inputs = {
    nixpkgs.url = "https://channels.nixos.org/nixpkgs-unstable/nixexprs.tar.zst";
  };

  outputs =
    { self, nixpkgs }:
    let
      systems = [ "x86_64-linux" ];
      forAllSystems =
        f: nixpkgs.lib.genAttrs systems (system: f system (import nixpkgs { inherit system; }));
    in
    {
      packages = forAllSystems (
        system: pkgs: {
          default = pkgs.callPackage ./packaging { };
        }
      );

      devShells = forAllSystems (
        system: pkgs: {
          default = pkgs.mkShell {
            name = "maizou";

            # Linux-only shell: GPUI needs Wayland plus the X11-era link
            # libraries; macOS and Windows need no equivalent setup.
            packages = [
              pkgs.cargo
              pkgs.rustc
              pkgs.rustfmt
              pkgs.clippy
              pkgs.pkg-config
              pkgs.just

              # Vulkan loader/headers plus vulkaninfo: on Linux wgpu reaches the
              # GPU through Vulkan.
              pkgs.vulkan-loader
              pkgs.vulkan-headers
              pkgs.vulkan-tools

              # GPUI's Linux windowing, input and font stack.
              pkgs.libx11
              pkgs.libxcb
              pkgs.libxkbcommon
              pkgs.wayland
              pkgs.wayland-protocols
              pkgs.fontconfig
              pkgs.freetype
            ];

            shellHook = ''
              # NixOS keeps the GPU driver, and therefore the NVIDIA Vulkan ICD,
              # outside the nix store.
              export LD_LIBRARY_PATH="${
                pkgs.lib.makeLibraryPath [
                  # GPUI dlopen()s libwayland-client and libfontconfig, and
                  # links against xcb/xkbcommon, none of which are in the
                  # default loader path for store paths.
                  pkgs.wayland
                  pkgs.libxkbcommon
                  pkgs.libxcb
                  pkgs.fontconfig
                  pkgs.freetype
                ]
              }:/run/opengl-driver/lib''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
              if [ -z "''${VK_ICD_FILENAMES:-}" ] && [ -f /run/opengl-driver/share/vulkan/icd.d/nvidia_icd.json ]; then
                export VK_ICD_FILENAMES=/run/opengl-driver/share/vulkan/icd.d/nvidia_icd.json
              fi

              echo "maizou dev shell (wgpu; Vulkan driver on Linux)"
              echo "  $(vulkaninfo --summary 2>/dev/null | sed -n 's/^[[:space:]]*deviceName[[:space:]]*=[[:space:]]*//p' | head -n 1)"
            '';
          };
        }
      );

      formatter = forAllSystems (system: pkgs: pkgs.nixfmt-rfc-style);
    };
}
