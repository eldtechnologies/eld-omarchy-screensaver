# Changelog

All notable changes to this screensaver. The version is set in `Cargo.toml`;
`eld-voxels --version` reads it from there.

## 1.2.0 — 2026-12-07

- **Hardware-accelerated OpenGL ES 3.0 GPU renderer (`wayland-egl`) with
  automatic CPU fallback:** In Wayland screensaver and preview modes,
  `eld-voxels` now defaults to `--renderer auto`:
  - Dynamically loads `libwayland-client`, `libwayland-egl`, `libEGL`, and
    `libGLESv2` at runtime (still zero Cargo dependencies).
  - Automatically detects real GPU hardware and falls back seamlessly to the
    optimized CPU `wl_shm` renderer when Omarchy is in software-rendering mode,
    on software GL (`llvmpipe`/`softpipe`/`swrast`), or if EGL is unavailable.
  - Renders all ~4,800 voxels in a single instanced draw call with GLSL shaders
    for the reflective synthwave floor, soft shadows, anti-aliased outlines,
    stars, meteors, dust motes, bloom, and tonemapping at native physical
    display resolution (using `wp_fractional_scale_v1` + `wp_viewporter`).
  - Override anytime with `--renderer gpu|cpu|auto` or `ELD_VOXELS_RENDERER`.
- `install.sh` builds with `-C target-cpu=native` by default so CPU fallback
  and terminal previews also benefit from host SIMD/FMA instructions.

## 1.1.0 — 2026-12-07

- **Omarchy 4.6 compatibility (native Wayland layer-shell):** Omarchy 4.6
  replaced its terminal-based screensaver with a native Wayland layer-shell
  binary and removed the old `org.omarchy.screensaver` Hyprland window rules
  and terminal screensaver configs. `eld-voxels --screensaver` now renders
  directly onto `zwlr_layer_shell_v1` overlay surfaces per monitor via
  double-buffered `wl_shm` + `wp_viewporter` hardware scaling (still with zero
  external Rust dependencies), running at 60 fps by default with no terminal
  emulator overhead, no Hyprland window rules, and native cursor hiding.
- **Omarchy 4.6 idle & lock integration:** `eld-screensaver-launch` now runs
  `eld-voxels` directly in the foreground so Omarchy's idle service can stop it
  cleanly on app inhibit, uses an advisory lockfile to prevent duplicate
  instances, and exits automatically when the Omarchy lock screen activates.
- **Performance optimizations (~2.5×–3.3× faster CPU rendering):**
  - Persistent zero-dependency worker thread pool (replaces 6×/frame
    `std::thread::scope` spawns).
  - Parallel voxel projection with per-band quad binning, precomputed rotation
    axes, view-space linear corner projection, opposite-face culling, and
    horizon-clipped reflection passes.
  - Direct-write main voxel rasterizer with convex scanline early-exit and
    division-free edge outline tests.
  - Region-of-interest shadow clearing/blurring, row-major vertical box blurs,
    fast division-free floor grid stepping, and fused bloom upsample + vignette
    + tonemap writing directly to RGB24 or Wayland `XRGB8888`.
  - Faster terminal diff encoder for preview mode using a compile-time decimal
    lookup table, `▄`/`█` color-reuse glyphs, relative cursor moves, and
    recycled frame buffers.

## 1.0.2 — 2026-11-11

- The screensaver works again on Omarchy 4.5. Omarchy now sends screensaver
  windows to a hidden workspace unless the launcher picks one, so ours
  opened out of sight and quit at once. Each monitor's screensaver now gets
  its own special workspace, as with Omarchy's own launcher.

## 1.0.1 — 2026-10-23

- `install.sh` installs Rust when `cargo` is missing, as on a fresh Omarchy
  install, instead of failing with "cargo: command not found".

## 1.0.0 — 2026-10-11

First release.

- The ELD logo as about 4,800 voxels, rendered in 3D in the terminal with
  truecolor half-block cells, at 30 fps by default.
- Each cycle the logo bounces in from the sky, then plays four random acts
  (wave, explode, globe, torus, vortex, galaxy, helix) and lifts off again.
- Four palettes (Brand, Spectrum, Duo, Aurora), all built from the active
  Omarchy theme. Switching themes while it runs fades to the new colors.
- Synthwave grid floor with reflections and soft shadows, stars, shooting
  stars, dust, bloom and a vignette.
- Replaces Omarchy's idle screensaver and the menu's Screensaver entry;
  one window per monitor in foot, alacritty, ghostty or kitty. Exits on
  any key, mouse movement or focus loss.
- `install.sh` and `uninstall.sh`; `tools/png2mask.py` to use another logo.
- No dependencies beyond the Rust standard library.
