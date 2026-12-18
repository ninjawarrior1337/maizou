{
  lib,
  rustPlatform,
  pkg-config,
  makeWrapper,
  vulkan-loader,
  libx11,
  libxcb,
  libxkbcommon,
  wayland,
  wayland-protocols,
  fontconfig,
  freetype,
}:

let
  # Libraries GPUI dlopen()s or links against, plus the Vulkan loader wgpu
  # uses at run time. The GPU driver itself stays outside the store on
  # NixOS, so /run/opengl-driver/lib is appended by the wrapper below.
  runtimeLibs = [
    vulkan-loader
    libx11
    libxcb
    libxkbcommon
    wayland
    fontconfig
    freetype
  ];
in
rustPlatform.buildRustPackage {
  pname = "maizou";
  version = (lib.importTOML ../Cargo.toml).workspace.package.version;

  src = lib.fileset.toSource {
    root = ../.;
    fileset = lib.fileset.unions [
      ../Cargo.toml
      ../Cargo.lock
      ../crates
      ../assets
      ../packaging
    ];
  };

  cargoLock.lockFile = ../Cargo.lock;

  # Build only the native front-ends. maizou-web is a workspace member but
  # targets wasm32 and must not be built here.
  cargoBuildFlags = [
    "--package"
    "maizou-cli"
    "--package"
    "maizou-ui"
  ];

  nativeBuildInputs = [
    pkg-config
    makeWrapper
  ];

  buildInputs = runtimeLibs ++ [ wayland-protocols ];

  # cargo-setup-hook exports AWS_LC_SYS_USE_SYSTEM=1, but no system AWS-LC is
  # provided; let aws-lc-sys (via ureq's rustls) build its bundled copy.
  preBuild = ''
    unset AWS_LC_SYS_USE_SYSTEM
  '';

  # The tests load PyTorch checkpoints and run GPU inference; packaging only
  # needs the two binaries.
  doCheck = false;

  # cargoInstallHook (the default install phase) copies both binaries, then
  # this adds the desktop integration and the runtime search path.
  postInstall = ''
    install -Dm644 assets/logo.svg \
      $out/share/icons/hicolor/scalable/apps/maizou.svg
    install -Dm644 assets/logo.png \
      $out/share/icons/hicolor/128x128/apps/maizou.png

    install -Dm644 packaging/maizou.desktop \
      $out/share/applications/maizou.desktop

    for program in maizou maizou-ui; do
      wrapProgram $out/bin/$program \
        --prefix LD_LIBRARY_PATH : "${lib.makeLibraryPath runtimeLibs}:/run/opengl-driver/lib"
    done
  '';

  meta = {
    description = "Real-ESRGAN image upscaler with a CLI and a GPUI desktop app";
    license = with lib.licenses; [
      mit
      asl20
    ];
    mainProgram = "maizou";
    platforms = lib.platforms.linux;
  };
}
