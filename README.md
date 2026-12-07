# ELD Voxels: an Omarchy screensaver

Version 1.2.0 · [Changelog](CHANGELOG.md) · MIT licensed · by ELD Technologies

The ELD logo as roughly 4,800 voxels, rendered in 3D as a native Wayland
layer-shell screensaver for Omarchy 4.6+ — with a truecolor half-block (`▀`)
terminal mode built in for quick previews.

**It follows your Omarchy theme.** Every color comes from the active theme's
`colors.toml`: logo, sky, floor and glow. If you switch themes while it is
running, it fades to the new colors within a couple of seconds.

![preview](assets/preview.webp)

> **Unofficial.** This is an independent community screensaver. It is not
> made, endorsed, or supported by the Omarchy project.

Each cycle the logo drops out of the sky and bounces into place, and a sweep of
light passes across it. Then it plays four random acts:

| act       | what happens                                                         |
|-----------|----------------------------------------------------------------------|
| `wave`    | a ripple rolls through the logo                                      |
| `explode` | voxels burst out, tumble, bounce on the floor, then fly back home     |
| `globe`   | the logo wraps itself around a spinning planet                       |
| `torus`   | the logo wraps around a tumbling donut                               |
| `vortex`  | the voxels are pulled up into a swaying tornado                      |
| `galaxy`  | a three-armed spiral galaxy with a glowing core                      |
| `helix`   | a double helix with rungs                                            |

At the end of the cycle the voxels lift off, and the next cycle starts with a
new palette:

- **Brand**: light faces tinted with the theme accent, and an accent-colored extrusion
- **Spectrum**: the theme's whole rainbow
- **Duo**: accent to magenta
- **Aurora**: northern-lights gradient

Each palette is built from the active theme's colors. The theme is
re-checked about once a second. To preview another theme without switching
to it, point `ELD_VOXELS_THEME` at that theme's `colors.toml`.

The scene also has a synthwave grid floor with reflections and soft shadows,
twinkling stars, shooting stars, floating dust, bloom and a vignette.

## Install

Needs Rust (`cargo`). If it is missing, as on a fresh Omarchy install, the
script installs Arch's `rust` package with pacman (it asks for your sudo
password).

```bash
./install.sh
```

This script:

1. builds the renderer and installs `eld-voxels`, `eld-screensaver` and
   `eld-screensaver-launch` into `~/.local/bin`;
2. hooks Omarchy's idle screensaver. The idle service starts the screensaver
   with `bash -lc omarchy-launch-screensaver`, so a function of that name in
   `~/.bash_profile` (between `eld-voxels` marker comments) sends it to
   `eld-screensaver-launch`. If the launcher is missing, the function falls
   back to the stock command;
3. points **Menu → System → Screensaver** at it, using
   `~/.config/omarchy/extensions/omarchy-menu.jsonc`.

To install only the binaries, use `./install.sh --no-hook`. To undo everything,
run `./uninstall.sh`.

The idle timeout, the screensaver toggle and the lock timer keep working as
before. They live in `~/.config/omarchy/shell.json` and the Omarchy menu.

## Use

```bash
eld-voxels                     # preview in the current terminal
eld-voxels --wayland           # fullscreen native Wayland preview
eld-voxels --act galaxy        # start with a particular act
eld-screensaver-launch force   # full screen on every monitor, like idle does
```

In preview mode (terminal or `--wayland`), `n` skips to the next act and `p`
switches palette. Any other key quits. As a screensaver it runs directly on
Wayland's overlay layer across every monitor and quits on any key, pointer
movement/click, touch, focus loss, or when the session locks.

### Tuning

`eld-screensaver-launch` reads these environment variables. The idle service
launches it from a login shell, so export them in `~/.bash_profile`:

| variable               | default | effect                                                                    |
|------------------------|---------|---------------------------------------------------------------------------|
| `ELD_VOXELS_RENDERER`  | `auto`  | `auto` (GPU with automatic CPU fallback), `gpu` (GLES 3.0), or `cpu`      |
| `ELD_VOXELS_FPS`       | `60`    | target frame rate (compositor-paced via Wayland frame callbacks)          |
| `ELD_VOXELS_WIDTH`     | unset   | max render width in pixels (default: native physical on GPU, 960 on CPU)  |

On machines with a hardware GPU (Intel, AMD, NVIDIA, Apple Silicon), screensaver
mode automatically uses the OpenGL ES 3.0 (`wayland-egl`) renderer at native
physical resolution with minimal CPU usage. On VMs or software-rendered sessions
it falls back transparently to the multi-threaded CPU `wl_shm` renderer scaled
by Hyprland (`wp_viewporter`).

## Using a different logo

The voxel layout comes from `assets/eld.mask`, which was generated from
`assets/eld-logo.png`. Any transparent PNG works:

```bash
python3 tools/png2mask.py my-logo.png 72 > assets/eld.mask   # 72 voxels wide
./install.sh
```

You can also pass `--mask file` at runtime. A cell is filled when at least 55%
of its area is covered, which keeps thin gaps between letters open. Change the
threshold with a third argument. `--depth N` sets the extrusion depth.

## How it works

A dependency-free Rust CPU renderer (`src/`):

- `scene.rs`: the voxel logo and the choreography. Each act is a list of
  phases: *morph* from a snapshot toward a target shape (which may be moving),
  *hold* a shape, or run a small *explode* physics simulation. Every act starts
  and ends with the logo assembled, so acts can play in any order.
- `render.rs` & `pool.rs`: the floor pass (one ray per row, since the camera
  never rolls), a soft shadow map projected along the light, mirrored voxels for
  reflections, and a z-buffered cube rasterizer with perspective-correct face
  outlines. After that come dust, meteors, a 4× downsampled bloom and a fused
  tonemap/vignette pass. Projection, rasterization, and pixel passes run across
  a persistent worker thread pool.
- `gpu.rs` & `gl_ffi.rs`: zero-dependency dynamic FFI (`dlopen`) for
  `libwayland-client`, `libwayland-egl`, `libEGL`, and `libGLESv2`. Renders all
  voxels in one instanced draw call plus fragment shaders for the floor, soft
  shadows, reflections, stars, motes, bloom, and tonemapping at native HiDPI
  resolution (`wp_fractional_scale_v1`), falling back automatically to
  `wayland.rs` if no hardware GPU is available.
- `wayland.rs`: pure-Rust CPU fallback Wayland client speaking
  `zwlr_layer_shell_v1`, `wp_viewporter`, and `wl_shm` directly over the
  compositor socket into double-buffered `XRGB8888` shared-memory surfaces.
- `term.rs`: turns pairs of pixels into `▀`/`▄`/`█` cells for terminal previews
  and only re-sends cells that changed, wrapped in synchronized-update escapes
  on a background writer thread with recycled buffers.

Developer options:

```bash
eld-voxels --snapshot out.png --at 14 --act globe --size 640x288 --aspect 1.25
eld-voxels --snapshot f.png --frames 60 --fps 12      # frame sequence
eld-voxels --bench 300 --size 640x288 > /dev/null     # per-stage timings
```

## Disclaimer

This software is provided **as is, without warranty of any kind**, and ELD
Technologies accepts no liability for any damage or loss arising from its
use. See [LICENSE](LICENSE) for the full terms. In particular:

- `install.sh` edits your `~/.bash_profile` and your Omarchy menu
  (`~/.config/omarchy/extensions/omarchy-menu.jsonc`). Its changes are
  marked, and `uninstall.sh` removes them, but back up both files if you
  have customized them.
- The ELD name and logo are trademarks of ELD Technologies. The MIT license
  covers the code, not the logo. To use the screensaver with your own
  branding, see [Using a different logo](#using-a-different-logo).

## License

MIT © 2026 ELD Technologies. See [LICENSE](LICENSE).
