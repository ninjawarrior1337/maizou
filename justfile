# Container engine used for the Linux builds.
engine := env("CONTAINER_ENGINE", "podman")

# List available recipes.
default:
    @just --list

# Build the Linux binary with Fedora's toolchain and put it in dist/.
dist:
    rm -rf dist
    {{engine}} build --target binary -o type=local,dest=dist .
    @ls -lh dist/maizou

# Build the Linux desktop UI with Fedora's toolchain and put it in dist/.
ui:
    {{engine}} build --target ui-binary -o type=local,dest=dist .
    @ls -lh dist/maizou-ui

# Build the browser front-end (wasm bindings + Solid app) into web/dist.
web:
    npm --prefix web install
    npm --prefix web run build
    @ls -lh web/dist/index.html

# Build the runnable Fedora image with the Vulkan loader.
image:
    {{engine}} build -t maizou .

# Remove build artifacts.
clean:
    rm -rf dist
