# syntax=docker/dockerfile:1
#
# Build the maizou CLI with a regular distribution toolchain instead of the
# Nix one, so the resulting binary links against the distro's glibc and
# dynamic loader rather than /nix/store.
#
# Fedora 45 ships glibc 2.44, so the binary runs on Fedora 45 and newer and on
# other distributions with glibc >= 2.44. For an older compatibility floor
# build with that distribution's toolchain or with cargo-zigbuild.
#
# Extract just the binary:
#   podman build --target binary -o type=local,dest=dist .
#   ./dist/maizou --help
#
# Or build the runnable image:
#   podman build -t maizou .
#   podman run --rm -v "$PWD:/work" -w /work maizou --device flex \
#     -i assets/maimai.png -o output

FROM fedora:45 AS builder

RUN dnf install -y --setopt=install_weak_deps=False \
      cargo \
      rust \
      gcc \
      pkgconf-pkg-config \
 && dnf clean all

WORKDIR /src

# The whole workspace has to be present because Cargo resolves every member,
# even though only the CLI (and its path dependencies) is compiled.
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates

# Cache the registry and target directory between builds; the binary is copied
# out of the mounted target directory in the same step.
RUN --mount=type=cache,target=/root/.cargo/registry,sharing=locked \
    --mount=type=cache,target=/root/.cargo/git,sharing=locked \
    --mount=type=cache,target=/src/target,sharing=locked \
    cargo build --release --locked -p maizou-cli \
 && install -Dm755 target/release/maizou /out/maizou \
 && strip --strip-all /out/maizou

# Artifact-only stage: `--target binary -o type=local,dest=dist`.
FROM scratch AS binary
COPY --from=builder /out/maizou /maizou

# Build the GPUI desktop UI with Fedora's toolchain. GPUI needs fontconfig and
# FreeType to discover system fonts, plus xkbcommon for keyboard input; all of
# them are linked at build time, while Wayland and Vulkan are loaded at run time.
FROM fedora:45 AS ui-builder

RUN dnf install -y --setopt=install_weak_deps=False \
      cargo \
      rust \
      gcc \
      pkgconf-pkg-config \
      fontconfig-devel \
      freetype-devel \
      libxkbcommon-devel \
      libxkbcommon-x11-devel \
 && dnf clean all

WORKDIR /src

COPY Cargo.toml Cargo.lock ./
COPY crates ./crates

RUN --mount=type=cache,target=/root/.cargo/registry,sharing=locked \
    --mount=type=cache,target=/root/.cargo/git,sharing=locked \
    --mount=type=cache,target=/src/target-ui,sharing=locked \
    CARGO_TARGET_DIR=/src/target-ui cargo build --release --locked -p maizou-ui \
 && install -Dm755 /src/target-ui/release/maizou-ui /out/maizou-ui \
 && strip --strip-all /out/maizou-ui

# Artifact-only stage: `--target ui-binary -o type=local,dest=dist`.
FROM scratch AS ui-binary
COPY --from=ui-builder /out/maizou-ui /maizou-ui

# Runnable image. Vulkan is loaded at run time by wgpu; `--device flex` needs
# nothing beyond glibc. GPU access also needs the host driver and /dev/dri
# passed through by the container runtime.
FROM fedora:45

RUN dnf install -y --setopt=install_weak_deps=False vulkan-loader \
 && dnf clean all

COPY --from=builder /out/maizou /usr/local/bin/maizou

ENTRYPOINT ["/usr/local/bin/maizou"]
CMD ["--help"]
