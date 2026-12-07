//! CPU software renderer: sky, reflective grid floor with soft shadows,
//! z-buffered voxel cubes with outlines, dust motes, meteors and bloom.

use crate::math::*;
use crate::pool::{SendPtr, ThreadPool};
use crate::scene::Scene;
use crate::theme::{lerp, scale, Rgb, WHITE};

pub struct Camera {
    pub pos: V3,
    pub right: V3,
    pub up: V3,
    pub fwd: V3,
    pub f: f32,
    pub f_aspect: f32,
    pub cx: f32,
    pub cy: f32,
    /// Height / width of one output pixel.
    pub aspect: f32,
}

impl Camera {
    /// The camera drifts on a slow orbit in front of the logo.
    pub fn orbit(scene: &Scene, t: f32, w: usize, h: usize, aspect: f32) -> Camera {
        let target = scene.center + v3(0.0, 1.0, 0.0);
        let yaw = 0.5 * (t * 0.09).sin() + 0.22 * (t * 0.031 + 1.0).sin();
        let pitch = 0.17 + 0.07 * (t * 0.05).sin();
        let punch = scene.punch * scene.punch;
        let dist = 92.0 * (1.0 + 0.06 * (t * 0.07).sin()) - punch * 6.0;
        let shake = v3((t * 53.0).sin(), (t * 61.0).cos(), 0.0) * (punch * 0.6);
        let (sy, cy) = yaw.sin_cos();
        let (sp, cp) = pitch.sin_cos();
        let pos = target + v3(sy * cp, sp, cy * cp) * dist + shake;
        let fwd = (target - pos).norm();
        let right = fwd.cross(v3(0.0, 1.0, 0.0)).norm();
        let up = right.cross(fwd);

        // Fit the logo width and the tallest shapes into the frame.
        let logo_w = scene.width as f32 + 8.0;
        let f_w = 0.86 * w as f32 * 92.0 / logo_w;
        let f_h = 0.95 * h as f32 * aspect * 92.0 / 46.0;
        let f = f_w.min(f_h);
        Camera {
            pos,
            right,
            up,
            fwd,
            f,
            f_aspect: f / aspect,
            cx: w as f32 * 0.5,
            cy: h as f32 * 0.54,
            aspect,
        }
    }

    #[inline(always)]
    fn view(&self, p: V3) -> V3 {
        let d = p - self.pos;
        v3(d.dot(self.right), d.dot(self.up), d.dot(self.fwd))
    }

    #[inline(always)]
    fn view_dir(&self, d: V3) -> V3 {
        v3(d.dot(self.right), d.dot(self.up), d.dot(self.fwd))
    }

    #[inline(always)]
    fn project_view_iz(&self, v: V3) -> (f32, f32, f32) {
        let iz = 1.0 / v.z;
        (self.cx + v.x * self.f * iz, self.cy - v.y * self.f_aspect * iz, iz)
    }
}

#[derive(Clone, Copy)]
struct SV {
    x: f32,
    y: f32,
    iz: f32,
    u: f32,
    v: f32,
}

#[derive(Clone, Copy)]
struct Quad {
    v: [SV; 4],
    col: Rgb,
    col_edge: Rgb,
    /// For main pass: pre-tonemapped emit color (and edge emit color).
    /// For reflection pass: `[glow, 0.0, 0.0]`.
    emit: Rgb,
    emit_edge: Rgb,
    edge: f32,
}

struct Star {
    dir: V3,
    bright: f32,
    phase: f32,
    speed: f32,
    tint: f32,
}

struct Mote {
    base: V3,
    phase: f32,
}

pub const SHADOW_RES: f32 = 2.0; // cells per world unit
pub const SHADOW_W: usize = 300;
pub const SHADOW_H: usize = 220;

/// Reusable CPU soft shadow builder shared by the CPU and GPU renderers.
pub struct ShadowGrid {
    pub data: Vec<f32>,
    tmp: Vec<f32>,
    pub bbox: (usize, usize, usize, usize),
}

impl ShadowGrid {
    pub fn new() -> ShadowGrid {
        ShadowGrid {
            data: vec![0.0; SHADOW_W * SHADOW_H],
            tmp: vec![0.0; SHADOW_W * SHADOW_H],
            bbox: (0, SHADOW_W, 0, SHADOW_H),
        }
    }

    pub fn build(&mut self, scene: &Scene, light: V3) {
        let (px0, px1, pz0, pz1) = self.bbox;
        if px0 < px1 && pz0 < pz1 {
            for z in pz0..pz1 {
                self.data[z * SHADOW_W + px0..z * SHADOW_W + px1].fill(0.0);
            }
        }
        let lx_ly = light.x / light.y;
        let lz_ly = light.z / light.y;
        let (ox, oz) = (SHADOW_W as f32 * 0.5, SHADOW_H as f32 * 0.5);
        let (mut min_x, mut max_x, mut min_z, mut max_z) = (SHADOW_W, 0usize, SHADOW_H, 0usize);

        for v in &scene.voxels {
            let y = v.pos.y;
            if !(0.0..80.0).contains(&y) || v.scale < 0.05 {
                continue;
            }
            let x = (v.pos.x - lx_ly * y) * SHADOW_RES + ox;
            let z = (v.pos.z - lz_ly * y) * SHADOW_RES + oz;
            let xi = x as i32;
            let zi = z as i32;
            let k = v.scale * (1.0 - y * (1.0 / 80.0)) * 0.5;
            for dz in 0..2 {
                let sz = (zi + dz) as usize;
                if sz < SHADOW_H {
                    let row = sz * SHADOW_W;
                    for dx in 0..2 {
                        let sx = (xi + dx) as usize;
                        if sx < SHADOW_W {
                            self.data[row + sx] += k;
                            if sx < min_x { min_x = sx; }
                            if sx >= max_x { max_x = sx + 1; }
                            if sz < min_z { min_z = sz; }
                            if sz >= max_z { max_z = sz + 1; }
                        }
                    }
                }
            }
        }

        if min_x >= max_x || min_z >= max_z {
            self.bbox = (0, 0, 0, 0);
            return;
        }
        let x0 = min_x.saturating_sub(4);
        let x1 = (max_x + 4).min(SHADOW_W);
        let z0 = min_z.saturating_sub(4);
        let z1 = (max_z + 4).min(SHADOW_H);
        self.bbox = (x0, x1, z0, z1);

        box_blur_f32_roi(&mut self.data, &mut self.tmp, SHADOW_W, x0, x1, z0, z1, 2);
        box_blur_f32_roi(&mut self.data, &mut self.tmp, SHADOW_W, x0, x1, z0, z1, 2);
    }
}

pub struct Renderer {
    pub w: usize,
    pub h: usize,
    pub aspect: f32,
    color: Vec<Rgb>,
    emit: Vec<Rgb>,
    floor_t: Vec<f32>,
    // Scratch voxel buffer, reused for the reflection and main passes.
    g_col: Vec<Rgb>,
    g_glow: Vec<f32>,
    g_iz: Vec<f32>,
    shadow: Vec<f32>,
    shadow_tmp: Vec<f32>,
    shadow_bbox: (usize, usize, usize, usize),
    horizon_y: usize,
    small: Vec<Rgb>,
    small_tmp: Vec<Rgb>,
    small_acc: Vec<Rgb>,
    bloom_x: Vec<(usize, usize, f32)>,
    vig_x: Vec<f32>,
    vig_y: Vec<f32>,
    pub out: Vec<u8>,
    stars: Vec<Star>,
    motes: Vec<Mote>,
    light: V3,
    /// Seconds spent per stage: shadow, sky+floor, reflection, voxels, bloom, tonemap.
    pub timings: [f64; 6],
    tone_lut: Vec<u8>,
    /// Per-projection-worker, per-raster-band quad bins: `[worker][band]`.
    worker_bins: Vec<Vec<Vec<Quad>>>,
}

impl Renderer {
    pub fn new(w: usize, h: usize, aspect: f32, seed: u64) -> Renderer {
        let n = w * h;
        let mut rng = Rng::new(seed ^ 0x5eed);
        let stars = (0..420)
            .map(|_| {
                let a = rng.range(0.0, TAU);
                let y = rng.range(0.02, 1.0).powf(1.6);
                let r = (1.0 - y * y).sqrt();
                Star {
                    dir: v3(r * a.sin(), y, -r * a.cos()),
                    bright: rng.range(0.15, 1.0).powi(3),
                    phase: rng.range(0.0, TAU),
                    speed: rng.range(0.5, 3.0),
                    tint: rng.f32(),
                }
            })
            .collect();
        let motes = (0..160)
            .map(|_| Mote { base: v3(rng.range(-70.0, 70.0), rng.range(0.0, 50.0), rng.range(-50.0, 40.0)), phase: rng.range(0.0, TAU) })
            .collect();
        let (sw, sh) = (w.div_ceil(4), h.div_ceil(4));
        let bloom_x = (0..w)
            .map(|x| {
                let fx = ((x as f32 + 0.5) * 0.25 - 0.5).clamp(0.0, (sw - 1) as f32);
                let x0 = fx as usize;
                let x1 = (x0 + 1).min(sw - 1);
                (x0, x1, fx - x0 as f32)
            })
            .collect();
        let (wf, hf) = (w as f32, h as f32);
        let vig_x = (0..w).map(|x| ((x as f32 + 0.5) / wf * 2.0 - 1.0).powi(2) * (0.6 * 0.38)).collect();
        let vig_y = (0..h).map(|y| ((y as f32 + 0.5) / hf * 2.0 - 1.0).powi(2) * (0.8 * 0.38)).collect();
        let nt = threads();
        let worker_bins = (0..nt).map(|_| (0..nt).map(|_| Vec::with_capacity(512)).collect()).collect();

        Renderer {
            w,
            h,
            aspect,
            color: vec![[0.0; 3]; n],
            emit: vec![[0.0; 3]; n],
            floor_t: vec![0.0; n],
            g_col: vec![[0.0; 3]; n],
            g_glow: vec![0.0; n],
            g_iz: vec![0.0; n],
            shadow: vec![0.0; SHADOW_W * SHADOW_H],
            shadow_tmp: vec![0.0; SHADOW_W * SHADOW_H],
            shadow_bbox: (0, SHADOW_W, 0, SHADOW_H),
            horizon_y: 0,
            small: vec![[0.0; 3]; sw * sh],
            small_tmp: vec![[0.0; 3]; sw * sh],
            small_acc: vec![[0.0; 3]; sw],
            bloom_x,
            vig_x,
            vig_y,
            out: vec![0; n * 3],
            stars,
            motes,
            light: v3(-0.45, 0.85, 0.55).norm(),
            timings: [0.0; 6],
            tone_lut: tone_lut(),
            worker_bins,
        }
    }

    /// Render the scene into `self.out` (RGB24, used by terminal mode and PNG snapshots).
    pub fn render(&mut self, scene: &Scene, cam: &Camera) {
        self.render_core(scene, cam);
        let t0 = std::time::Instant::now();
        self.bloom_blur();
        self.timings[4] += t0.elapsed().as_secs_f64();
        let t1 = std::time::Instant::now();
        self.bloom_upsample_tonemap_rgb();
        self.timings[5] += t1.elapsed().as_secs_f64();
    }

    /// Render the scene directly into a Wayland XRGB8888 pixel buffer (`w * h` u32s).
    pub fn render_xrgb(&mut self, scene: &Scene, cam: &Camera, dst: &mut [u32]) {
        debug_assert_eq!(dst.len(), self.w * self.h);
        self.render_core(scene, cam);
        let t0 = std::time::Instant::now();
        self.bloom_blur();
        self.timings[4] += t0.elapsed().as_secs_f64();
        let t1 = std::time::Instant::now();
        self.bloom_upsample_tonemap_xrgb(dst);
        self.timings[5] += t1.elapsed().as_secs_f64();
    }

    fn render_core(&mut self, scene: &Scene, cam: &Camera) {
        let t = scene.time;
        let mut clock = std::time::Instant::now();
        let mut lap = |k: usize, timings: &mut [f64; 6]| {
            timings[k] += clock.elapsed().as_secs_f64();
            clock = std::time::Instant::now();
        };
        self.build_shadow(scene);
        lap(0, &mut self.timings);
        self.sky_and_floor(scene, cam);
        self.draw_stars(scene, cam, t);
        lap(1, &mut self.timings);

        // Reflection: mirror voxels in the floor and blend in-place per band.
        self.draw_voxels(scene, cam, true);
        lap(2, &mut self.timings);

        // Main pass: rasterize voxels and composite in-place per band.
        self.draw_voxels(scene, cam, false);
        lap(3, &mut self.timings);

        self.draw_motes(scene, cam, t);
    }

    fn build_shadow(&mut self, scene: &Scene) {
        // Only clear the previous frame's active shadow bounding box.
        let (px0, px1, pz0, pz1) = self.shadow_bbox;
        if px0 < px1 && pz0 < pz1 {
            for z in pz0..pz1 {
                self.shadow[z * SHADOW_W + px0..z * SHADOW_W + px1].fill(0.0);
            }
        }

        let l = self.light;
        let lx_ly = l.x / l.y;
        let lz_ly = l.z / l.y;
        let (ox, oz) = (SHADOW_W as f32 * 0.5, SHADOW_H as f32 * 0.5);
        let (mut min_x, mut max_x, mut min_z, mut max_z) = (SHADOW_W, 0usize, SHADOW_H, 0usize);

        for v in &scene.voxels {
            let y = v.pos.y;
            if !(0.0..80.0).contains(&y) || v.scale < 0.05 {
                continue;
            }
            let x = (v.pos.x - lx_ly * y) * SHADOW_RES + ox;
            let z = (v.pos.z - lz_ly * y) * SHADOW_RES + oz;
            let xi = x as i32;
            let zi = z as i32;
            let k = v.scale * (1.0 - y * (1.0 / 80.0)) * 0.5;
            for dz in 0..2 {
                let sz = (zi + dz) as usize;
                if sz < SHADOW_H {
                    let row = sz * SHADOW_W;
                    for dx in 0..2 {
                        let sx = (xi + dx) as usize;
                        if sx < SHADOW_W {
                            self.shadow[row + sx] += k;
                            if sx < min_x { min_x = sx; }
                            if sx >= max_x { max_x = sx + 1; }
                            if sz < min_z { min_z = sz; }
                            if sz >= max_z { max_z = sz + 1; }
                        }
                    }
                }
            }
        }

        if min_x >= max_x || min_z >= max_z {
            self.shadow_bbox = (0, 0, 0, 0);
            return;
        }

        // Pad by total blur radius (2 + 2 = 4) and blur only the active region.
        let x0 = min_x.saturating_sub(4);
        let x1 = (max_x + 4).min(SHADOW_W);
        let z0 = min_z.saturating_sub(4);
        let z1 = (max_z + 4).min(SHADOW_H);
        self.shadow_bbox = (x0, x1, z0, z1);

        box_blur_f32_roi(&mut self.shadow, &mut self.shadow_tmp, SHADOW_W, x0, x1, z0, z1, 2);
        box_blur_f32_roi(&mut self.shadow, &mut self.shadow_tmp, SHADOW_W, x0, x1, z0, z1, 2);
    }

    fn sky_and_floor(&mut self, scene: &Scene, cam: &Camera) {
        let th = &scene.theme;
        let accent = th.accent;
        let deep = scale(th.background, 0.35);
        let horizon = lerp(scale(th.background, 0.8), accent, 0.35);
        let floor_base = scale(th.background, 0.45);
        let grid = 4.0f32;
        let inv_grid = 1.0 / grid;
        let w = self.w;
        let h = self.h;
        let ax = 1.0 / cam.f;
        let x0 = (0.5 - cam.cx) * ax;
        let aspect_inv_f = cam.aspect / cam.f;
        let center_x_off = cam.right * ((w as f32 * 0.5 - cam.cx) * ax);

        // Locate the first floor row so the reflection pass can skip the sky.
        let mut horizon_y = h;
        for py in 0..h {
            let b = -(py as f32 + 0.5 - cam.cy) * aspect_inv_f;
            if cam.fwd.y + cam.up.y * b < -1e-4 {
                horizon_y = py;
                break;
            }
        }
        self.horizon_y = horizon_y;

        let shadow_buf = &self.shadow;
        let (sb_x0, sb_x1, sb_z0, sb_z1) = self.shadow_bbox;
        let pool = ThreadPool::global();
        let n_threads = pool.num_threads();
        let rows_per = h.div_ceil(n_threads);
        let color_ptr = SendPtr(self.color.as_mut_ptr());
        let emit_ptr = SendPtr(self.emit.as_mut_ptr());
        let floor_ptr = SendPtr(self.floor_t.as_mut_ptr());

        pool.run(|tid, _| {
            let y_start = tid * rows_per;
            if y_start >= h {
                return;
            }
            let y_end = (y_start + rows_per).min(h);
            for py in y_start..y_end {
                let b = -(py as f32 + 0.5 - cam.cy) * aspect_inv_f;
                let row = cam.fwd + cam.up * b;
                let row_center = row + center_x_off;
                let row_center_len = row_center.len();
                let center_y = row_center.y / row_center_len;
                let glow_band = (-center_y.abs() * 28.0).exp();
                let band_c = scale(accent, glow_band * 0.25);

                // SAFETY: each worker owns disjoint row ranges [y_start..y_end).
                let (line, emit, floor_t) = unsafe {
                    let off = py * w;
                    (
                        std::slice::from_raw_parts_mut(color_ptr.add(off), w),
                        std::slice::from_raw_parts_mut(emit_ptr.add(off), w),
                        std::slice::from_raw_parts_mut(floor_ptr.add(off), w),
                    )
                };

                if row.y >= -1e-4 {
                    let k = smoothstep(0.0, 0.55, center_y);
                    let hl = lerp(horizon, deep, k);
                    let ag = scale(accent, glow_band * 0.3);
                    line.fill([hl[0] + ag[0], hl[1] + ag[1], hl[2] + ag[2]]);
                    emit.fill(scale(accent, glow_band * 0.12));
                    floor_t.fill(0.0);
                    continue;
                }

                let tp = -cam.pos.y / row.y;
                let t = tp * row_center_len;
                let fw = t * ax;
                let fz = fw / (-center_y).max(0.05) * cam.aspect;
                let fade = (1.0 - fz * (1.0 / 1.6)).max(0.0) * (-t * 0.004).exp();
                let fog = 1.0 - (-t * 0.0045).exp();
                let base = lerp(floor_base, horizon, fog * 0.9);
                let hz = cam.pos.z + (row.z + cam.right.z * x0) * tp;
                let hx0 = cam.pos.x + (row.x + cam.right.x * x0) * tp;
                let dhx = cam.right.x * ax * tp;
                let dhz = cam.right.z * ax * tp;

                let mut hx_g = hx0 * inv_grid;
                let mut hz_g = hz * inv_grid;
                let dhx_g = dhx * inv_grid;
                let dhz_g = dhz * inv_grid;
                let inv_wx = grid / (0.06 + fw * 0.9);
                let inv_wz = grid / (0.06 + fz * 0.9);

                let mut sx_f = hx0 * SHADOW_RES + SHADOW_W as f32 * 0.5;
                let mut sz_f = hz * SHADOW_RES + SHADOW_H as f32 * 0.5;
                let sdx = dhx * SHADOW_RES;
                let sdz = dhz * SHADOW_RES;

                floor_t.fill(t);
                if fade <= 1e-4 {
                    // Distant horizon rows have no visible grid; only shadow + base + band.
                    for px in 0..w {
                        let sx = sx_f as i32 as usize;
                        let sz = sz_f as i32 as usize;
                        let shadow = if sx >= sb_x0 && sx < sb_x1 && sz >= sb_z0 && sz < sb_z1 {
                            shadow_buf[sz * SHADOW_W + sx].min(1.0)
                        } else {
                            0.0
                        };
                        let lit = 1.0 - 0.8 * shadow;
                        line[px] = [base[0] * lit + band_c[0], base[1] * lit + band_c[1], base[2] * lit + band_c[2]];
                        emit[px] = [0.0; 3];
                        sx_f += sdx;
                        sz_f += sdz;
                    }
                } else {
                    for px in 0..w {
                        let gx = grid_line_fast(hx_g, inv_wx);
                        let gz = grid_line_fast(hz_g, inv_wz);
                        let l = (gx.max(gz) * fade).min(1.0);
                        let sx = sx_f as i32 as usize;
                        let sz = sz_f as i32 as usize;
                        let shadow = if sx >= sb_x0 && sx < sb_x1 && sz >= sb_z0 && sz < sb_z1 {
                            shadow_buf[sz * SHADOW_W + sx].min(1.0)
                        } else {
                            0.0
                        };
                        let lit = 1.0 - 0.8 * shadow;
                        let gl = l * 0.75 * lit;
                        let gc0 = accent[0] * gl;
                        let gc1 = accent[1] * gl;
                        let gc2 = accent[2] * gl;
                        line[px] = [
                            base[0] * lit + gc0 + band_c[0],
                            base[1] * lit + gc1 + band_c[1],
                            base[2] * lit + gc2 + band_c[2],
                        ];
                        emit[px] = [gc0 * 0.55, gc1 * 0.55, gc2 * 0.55];
                        hx_g += dhx_g;
                        hz_g += dhz_g;
                        sx_f += sdx;
                        sz_f += sdz;
                    }
                }
            }
        });
    }

    fn put_sky(&mut self, cam: &Camera, dir: V3, c: Rgb, emit: f32) {
        let v = cam.view_dir(dir);
        if v.z <= 0.05 {
            return;
        }
        let (sx, sy, _) = cam.project_view_iz(v);
        if sx < 0.0 || sy < 0.0 || sx >= self.w as f32 || sy >= self.h as f32 {
            return;
        }
        let i = sy as usize * self.w + sx as usize;
        if self.floor_t[i] > 0.0 {
            return;
        }
        self.color[i][0] += c[0];
        self.color[i][1] += c[1];
        self.color[i][2] += c[2];
        self.emit[i][0] += c[0] * emit;
        self.emit[i][1] += c[1] * emit;
        self.emit[i][2] += c[2] * emit;
    }

    fn draw_stars(&mut self, scene: &Scene, cam: &Camera, t: f32) {
        let th = &scene.theme;
        for s in 0..self.stars.len() {
            let st = &self.stars[s];
            let tw = 0.55 + 0.45 * (t * st.speed + st.phase).sin();
            let tint = if st.tint < 0.2 { th.cyan } else if st.tint < 0.35 { th.magenta } else { WHITE };
            let c = scale(lerp(WHITE, tint, 0.6), st.bright * tw * 1.1);
            let dir = st.dir;
            let em = if st.bright > 0.5 { 1.5 } else { 0.0 };
            self.put_sky(cam, dir, c, em);
        }

        // A meteor every ~9 seconds, its slot chosen by a hash of the period index.
        let period = 9.0;
        let n = (t / period).floor();
        let lt = t - n * period;
        if lt < 1.2 {
            let h = |k: f32| ((n * 12.9898 + k * 78.233).sin() * 43758.547).fract().abs();
            let a = h(1.0) * TAU * 0.5 - PI * 0.75;
            let el = 0.25 + h(2.0) * 0.35;
            let start = v3(a.sin() * el.cos(), el.sin(), -a.cos() * el.cos());
            let travel = v3(0.55 + h(3.0) * 0.3, -0.35, 0.1 + h(4.0) * 0.2) * if h(5.0) < 0.5 { 1.0 } else { -1.0 };
            let head = lt / 1.2;
            let fade = (PI * head).sin();
            for k in 0..24 {
                let s = head - k as f32 * 0.012;
                if s < 0.0 {
                    break;
                }
                let dir = (start + v3(travel.x.abs() * travel.x.signum(), travel.y, travel.z) * (s * 0.6)).norm();
                let b = fade * (1.0 - k as f32 / 24.0).powi(2) * 1.6;
                self.put_sky(cam, dir, lerp(scale(WHITE, b), scale(scene.theme.cyan, b), k as f32 / 24.0), 1.2);
            }
        }
    }

    fn draw_motes(&mut self, scene: &Scene, cam: &Camera, t: f32) {
        let c = lerp(scene.theme.accent, WHITE, 0.5);
        for m in &self.motes {
            let y = (m.base.y + t * 0.8).rem_euclid(50.0);
            let p = v3(m.base.x + (t * 0.3 + m.phase).sin() * 2.0, y, m.base.z + (t * 0.23 + m.phase).cos() * 2.0);
            let v = cam.view(p);
            if v.z < 1.0 {
                continue;
            }
            let (sx, sy, iz) = cam.project_view_iz(v);
            if sx < 0.0 || sy < 0.0 || sx >= self.w as f32 || sy >= self.h as f32 {
                continue;
            }
            let i = sy as usize * self.w + sx as usize;
            if self.g_iz[i] > iz {
                continue;
            }
            let edge = smoothstep(0.0, 6.0, y) * smoothstep(50.0, 44.0, y);
            let b = (0.35 + 0.25 * (t * 2.0 + m.phase).sin()) * edge * (60.0 * iz).min(1.0);
            self.color[i][0] += c[0] * b;
            self.color[i][1] += c[1] * b;
            self.color[i][2] += c[2] * b;
            let eb = b * 0.8;
            self.emit[i][0] += c[0] * eb;
            self.emit[i][1] += c[1] * eb;
            self.emit[i][2] += c[2] * eb;
        }
    }

    fn draw_voxels(&mut self, scene: &Scene, cam: &Camera, mirror: bool) {
        let pool = ThreadPool::global();
        let n_threads = pool.num_threads();
        let w = self.w;
        let h = self.h;
        let rows_per = h.div_ceil(n_threads);
        let horizon_y = self.horizon_y;

        // 1. Parallel projection & per-band binning.
        let vox = &scene.voxels;
        let l = self.light;
        let voxel_px = cam.f / (cam.pos - scene.center).len();
        let outlines = voxel_px >= 5.0;
        let wf = w as f32;
        let hf = h as f32;
        let horizon_f = horizon_y as f32;
        let bins_ptr = SendPtr(self.worker_bins.as_mut_ptr());
        let chunk_len = vox.len().div_ceil(n_threads);

        pool.run(|tid, _| {
            // SAFETY: each worker `tid` has exclusive access to `self.worker_bins[tid]`.
            // Move Vec header onto stack to avoid false sharing between adjacent workers.
            let slot = unsafe { &mut *bins_ptr.add(tid) };
            let mut local_bins = std::mem::take(slot);
            for b in local_bins.iter_mut() {
                b.clear();
            }
            let start = tid * chunk_len;
            if start >= vox.len() {
                *slot = local_bins;
                return;
            }
            let end = (start + chunk_len).min(vox.len());

            for v in &vox[start..end] {
                if v.scale < 0.02 {
                    continue;
                }
                let center = if mirror { v3(v.pos.x, -v.pos.y, v.pos.z) } else { v.pos };
                let vc = cam.view(center);
                if vc.z < 2.0 {
                    continue;
                }
                let (sx, sy, izc) = cam.project_view_iz(vc);
                let margin = cam.f * izc * 2.0 + 2.0;
                if sx < -margin || sy < -margin || sx > wf + margin || sy > hf + margin {
                    continue;
                }
                if mirror && sy + margin < horizon_f {
                    continue;
                }

                let hs = 0.5 * v.scale;
                let axes = v.axes;
                let m_axes = if mirror {
                    [v3(axes[0].x, -axes[0].y, axes[0].z), v3(axes[1].x, -axes[1].y, axes[1].z), v3(axes[2].x, -axes[2].y, axes[2].z)]
                } else {
                    axes
                };
                let v_axes = [
                    cam.view_dir(m_axes[0]) * hs,
                    cam.view_dir(m_axes[1]) * hs,
                    cam.view_dir(m_axes[2]) * hs,
                ];
                let d_cam = cam.pos - center;

                // Compute half-vector once per voxel (reused across up to 3 visible faces).
                let view_dir = (cam.pos - v.pos).norm();
                let hv = (l + view_dir).norm();
                let jitter = 0.93 + 0.14 * v.seed[3];

                const TANGENTS: [(usize, usize); 3] = [(1, 2), (0, 2), (0, 1)];
                for axis in 0..3 {
                    let d_dot = m_axes[axis].dot(d_cam);
                    let (f_idx, sign) = if d_dot > hs {
                        (axis * 2, 1.0f32)
                    } else if d_dot < -hs {
                        (axis * 2 + 1, -1.0f32)
                    } else {
                        continue;
                    };
                    if v.at_home {
                        let nb = v.neighbors[f_idx];
                        if nb >= 0 && vox[nb as usize].at_home {
                            continue;
                        }
                    }

                    let (t0, t1) = TANGENTS[axis];
                    let vfc = vc + v_axes[axis] * sign;
                    let va = v_axes[t0];
                    let vb = v_axes[t1];

                    let c0 = vfc - va - vb;
                    let c1 = vfc + va - vb;
                    let c2 = vfc + va + vb;
                    let c3 = vfc - va + vb;
                    if c0.z < 0.5 || c1.z < 0.5 || c2.z < 0.5 || c3.z < 0.5 {
                        continue;
                    }

                    let (x0, y0, iz0) = cam.project_view_iz(c0);
                    let (x1, y1, iz1) = cam.project_view_iz(c1);
                    let (x2, y2, iz2) = cam.project_view_iz(c2);
                    let (x3, y3, iz3) = cam.project_view_iz(c3);

                    let qy0 = y0.min(y1).min(y2).min(y3);
                    let qy1 = y0.max(y1).max(y2).max(y3);
                    if qy1 < 0.0 || qy0 >= hf || (mirror && qy1 < horizon_f) {
                        continue;
                    }

                    let n = axes[axis] * sign;
                    let ndl = n.dot(l).max(0.0);
                    let nh = n.dot(hv).max(0.0);
                    let nh2 = nh * nh;
                    let nh4 = nh2 * nh2;
                    let nh8 = nh4 * nh4;
                    let spec = (nh8 * nh8 * nh8) * 0.35;
                    let amb = 0.3 + 0.14 * (n.y * 0.5 + 0.5);
                    let k = (amb + 0.85 * ndl) * jitter;
                    let col = [v.color[0] * k + spec, v.color[1] * k + spec, v.color[2] * k + spec];

                    let edge = if outlines {
                        let area = ((x2 - x0) * (y3 - y1) - (x3 - x1) * (y2 - y0)).abs() * 0.5;
                        let px = area.sqrt();
                        if px >= 2.0 { (0.9 / px).min(0.3) } else { 0.0 }
                    } else {
                        0.0
                    };
                    let col_edge = if edge > 0.0 { scale(col, 0.72) } else { col };
                    let (qcol, qcol_edge, qemit, qemit_edge) = if mirror {
                        (col, col_edge, [v.glow, 0.0, 0.0], [v.glow, 0.0, 0.0])
                    } else {
                        let gw = (v.glow * 0.35).min(0.6);
                        let e_mul = 0.1 + v.glow * 0.9;
                        (
                            lerp(col, WHITE, gw),
                            lerp(col_edge, WHITE, gw),
                            scale(col, e_mul),
                            scale(col_edge, e_mul),
                        )
                    };

                    let quad = Quad {
                        v: [
                            SV { x: x0, y: y0, iz: iz0, u: 0.0, v: 0.0 },
                            SV { x: x1, y: y1, iz: iz1, u: 1.0, v: 0.0 },
                            SV { x: x2, y: y2, iz: iz2, u: 1.0, v: 1.0 },
                            SV { x: x3, y: y3, iz: iz3, u: 0.0, v: 1.0 },
                        ],
                        col: qcol,
                        col_edge: qcol_edge,
                        emit: qemit,
                        emit_edge: qemit_edge,
                        edge,
                    };

                    let min_row = (qy0.floor().max(if mirror { horizon_f } else { 0.0 }) as usize).min(h - 1);
                    let max_row = (qy1.ceil().max(0.0) as usize).min(h - 1);
                    let b0 = min_row / rows_per;
                    let b1 = (max_row / rows_per).min(n_threads - 1);
                    for b in b0..=b1 {
                        local_bins[b].push(quad);
                    }
                }
            }
            *slot = local_bins;
        });

        // 2. Parallel per-band rasterization + fused composite into color/emit.
        let worker_bins = &self.worker_bins;
        let iz_ptr = SendPtr(self.g_iz.as_mut_ptr());
        let col_ptr = SendPtr(self.g_col.as_mut_ptr());
        let glow_ptr = SendPtr(self.g_glow.as_mut_ptr());
        let color_ptr = SendPtr(self.color.as_mut_ptr());
        let emit_ptr = SendPtr(self.emit.as_mut_ptr());
        let floor_t = &self.floor_t;

        pool.run(|band, _| {
            let by0 = band * rows_per;
            if by0 >= h {
                return;
            }
            let by1 = (by0 + rows_per).min(h);
            if mirror && by1 <= horizon_y {
                return;
            }

            let eff_y0 = if mirror { by0.max(horizon_y) } else { by0 };
            let off = by0 * w;
            let len = (by1 - by0) * w;
            // SAFETY: each band owns disjoint row ranges [by0..by1).
            let (iz, col, glow, color, emit) = unsafe {
                (
                    std::slice::from_raw_parts_mut(iz_ptr.add(off), len),
                    std::slice::from_raw_parts_mut(col_ptr.add(off), len),
                    std::slice::from_raw_parts_mut(glow_ptr.add(off), len),
                    std::slice::from_raw_parts_mut(color_ptr.add(off), len),
                    std::slice::from_raw_parts_mut(emit_ptr.add(off), len),
                )
            };

            let clear_start = (eff_y0 - by0) * w;
            iz[clear_start..].fill(0.0);

            if mirror {
                let mut target = BandMirror {
                    w,
                    y0: by0 as i32,
                    clip_y0: eff_y0 as i32,
                    clip_y1: by1 as i32,
                    iz,
                    col,
                    glow,
                };
                for wb in worker_bins {
                    for q in &wb[band] {
                        if q.edge > 0.0 {
                            target.tri_edged(&q.v[0], &q.v[1], &q.v[2], q);
                            target.tri_edged(&q.v[0], &q.v[2], &q.v[3], q);
                        } else {
                            target.tri_flat(&q.v[0], &q.v[1], &q.v[2], q);
                            target.tri_flat(&q.v[0], &q.v[2], &q.v[3], q);
                        }
                    }
                }
                let fl = &floor_t[off..off + len];
                for i in clear_start..len {
                    if target.iz[i] > 0.0 {
                        let ft = fl[i];
                        if ft > 0.0 {
                            let a = 0.32 * (1.0 - ft * (1.0 / 260.0)).max(0.0);
                            let c = target.col[i];
                            let g = target.glow[i];
                            color[i] = lerp(color[i], scale(c, 1.0 + g), a);
                            emit[i] = lerp(emit[i], scale(c, g * 0.5), a);
                        }
                    }
                }
            } else {
                let mut target = BandDirect {
                    w,
                    y0: by0 as i32,
                    clip_y0: eff_y0 as i32,
                    clip_y1: by1 as i32,
                    iz,
                    color,
                    emit,
                };
                for wb in worker_bins {
                    for q in &wb[band] {
                        if q.edge > 0.0 {
                            target.tri_edged(&q.v[0], &q.v[1], &q.v[2], q);
                            target.tri_edged(&q.v[0], &q.v[2], &q.v[3], q);
                        } else {
                            target.tri_flat(&q.v[0], &q.v[1], &q.v[2], q);
                            target.tri_flat(&q.v[0], &q.v[2], &q.v[3], q);
                        }
                    }
                }
            }
        });
    }

    fn bloom_blur(&mut self) {
        let (w, h) = (self.w, self.h);
        let (sw, sh) = (w.div_ceil(4), h.div_ceil(4));
        let emit = &self.emit;
        let small_ptr = SendPtr(self.small.as_mut_ptr());
        let pool = ThreadPool::global();
        let n_threads = pool.num_threads();
        let sy_per = sh.div_ceil(n_threads);

        pool.run(|tid, _| {
            let sy0 = tid * sy_per;
            if sy0 >= sh {
                return;
            }
            let sy1 = (sy0 + sy_per).min(sh);
            let full_sx = w / 4;
            for sy in sy0..sy1 {
                let y0 = sy * 4;
                let y1 = (y0 + 4).min(h);
                let out_row = unsafe { std::slice::from_raw_parts_mut(small_ptr.add(sy * sw), sw) };
                if y1 - y0 == 4 {
                    let r0 = &emit[y0 * w..(y0 + 1) * w];
                    let r1 = &emit[(y0 + 1) * w..(y0 + 2) * w];
                    let r2 = &emit[(y0 + 2) * w..(y0 + 3) * w];
                    let r3 = &emit[(y0 + 3) * w..(y0 + 4) * w];
                    for sx in 0..full_sx {
                        let x0 = sx * 4;
                        let mut acc = [0.0f32; 3];
                        for dx in 0..4 {
                            let x = x0 + dx;
                            acc[0] += r0[x][0] + r1[x][0] + r2[x][0] + r3[x][0];
                            acc[1] += r0[x][1] + r1[x][1] + r2[x][1] + r3[x][1];
                            acc[2] += r0[x][2] + r1[x][2] + r2[x][2] + r3[x][2];
                        }
                        out_row[sx] = [acc[0] * 0.0625, acc[1] * 0.0625, acc[2] * 0.0625];
                    }
                    if full_sx < sw {
                        let mut acc = [0.0f32; 3];
                        let x0 = full_sx * 4;
                        let count = ((w - x0) * 4) as f32;
                        for x in x0..w {
                            acc[0] += r0[x][0] + r1[x][0] + r2[x][0] + r3[x][0];
                            acc[1] += r0[x][1] + r1[x][1] + r2[x][1] + r3[x][1];
                            acc[2] += r0[x][2] + r1[x][2] + r2[x][2] + r3[x][2];
                        }
                        out_row[full_sx] = scale(acc, 1.0 / count);
                    }
                } else {
                    for sx in 0..sw {
                        let mut acc = [0.0f32; 3];
                        let mut n = 0.0;
                        for y in y0..y1 {
                            for x in sx * 4..(sx * 4 + 4).min(w) {
                                let e = emit[y * w + x];
                                acc[0] += e[0];
                                acc[1] += e[1];
                                acc[2] += e[2];
                                n += 1.0;
                            }
                        }
                        out_row[sx] = scale(acc, 1.0 / n);
                    }
                }
            }
        });

        box_blur_rgb(&mut self.small, &mut self.small_tmp, &mut self.small_acc, sw, sh, 2);
        box_blur_rgb(&mut self.small, &mut self.small_tmp, &mut self.small_acc, sw, sh, 2);
    }

    /// Fused bloom upsample + vignette + tonemap directly to RGB24.
    fn bloom_upsample_tonemap_rgb(&mut self) {
        let (w, h) = (self.w, self.h);
        let (sw, sh) = (w.div_ceil(4), h.div_ceil(4));
        let strength = 1.25f32;
        let small = &self.small;
        let bloom_x = &self.bloom_x;
        let vx = &self.vig_x;
        let vy = &self.vig_y;
        let lut = &self.tone_lut;
        let scale_lut = (TONE_LUT_LEN - 1) as f32 / TONE_LUT_MAX;
        let max_idx = TONE_LUT_LEN - 1;
        let color = &self.color;
        let out_ptr = SendPtr(self.out.as_mut_ptr());
        let pool = ThreadPool::global();
        let rows_per = h.div_ceil(pool.num_threads());

        pool.run(|band, _| {
            let y_start = band * rows_per;
            if y_start >= h {
                return;
            }
            let y_end = (y_start + rows_per).min(h);
            for y in y_start..y_end {
                let fy = ((y as f32 + 0.5) * 0.25 - 0.5).clamp(0.0, (sh - 1) as f32);
                let y0 = fy as usize;
                let y1 = (y0 + 1).min(sh - 1);
                let ty = fy - y0 as f32;
                let srow0 = &small[y0 * sw..(y0 + 1) * sw];
                let srow1 = &small[y1 * sw..(y1 + 1) * sw];
                let crow = &color[y * w..(y + 1) * w];
                let out_row = unsafe { std::slice::from_raw_parts_mut(out_ptr.add(y * w * 3), w * 3) };
                let vig_base = 1.0 - vy[y];

                for x in 0..w {
                    let (x0, x1, tx) = bloom_x[x];
                    let top = lerp(srow0[x0], srow0[x1], tx);
                    let bot = lerp(srow1[x0], srow1[x1], tx);
                    let b = lerp(top, bot, ty);
                    let c = crow[x];
                    let vig = vig_base - vx[x];
                    let r = ((c[0] + b[0] * strength) * vig).max(0.0) * scale_lut;
                    let g = ((c[1] + b[1] * strength) * vig).max(0.0) * scale_lut;
                    let bl = ((c[2] + b[2] * strength) * vig).max(0.0) * scale_lut;
                    let o = x * 3;
                    out_row[o] = lut[(r as usize).min(max_idx)];
                    out_row[o + 1] = lut[(g as usize).min(max_idx)];
                    out_row[o + 2] = lut[(bl as usize).min(max_idx)];
                }
            }
        });
    }

    /// Fused bloom upsample + vignette + tonemap directly to XRGB8888 (Wayland SHM).
    fn bloom_upsample_tonemap_xrgb(&mut self, dst: &mut [u32]) {
        let (w, h) = (self.w, self.h);
        let (sw, sh) = (w.div_ceil(4), h.div_ceil(4));
        let strength = 1.25f32;
        let small = &self.small;
        let bloom_x = &self.bloom_x;
        let vx = &self.vig_x;
        let vy = &self.vig_y;
        let lut = &self.tone_lut;
        let scale_lut = (TONE_LUT_LEN - 1) as f32 / TONE_LUT_MAX;
        let max_idx = TONE_LUT_LEN - 1;
        let color = &self.color;
        let dst_ptr = SendPtr(dst.as_mut_ptr());
        let pool = ThreadPool::global();
        let rows_per = h.div_ceil(pool.num_threads());

        pool.run(|band, _| {
            let y_start = band * rows_per;
            if y_start >= h {
                return;
            }
            let y_end = (y_start + rows_per).min(h);
            for y in y_start..y_end {
                let fy = ((y as f32 + 0.5) * 0.25 - 0.5).clamp(0.0, (sh - 1) as f32);
                let y0 = fy as usize;
                let y1 = (y0 + 1).min(sh - 1);
                let ty = fy - y0 as f32;
                let srow0 = &small[y0 * sw..(y0 + 1) * sw];
                let srow1 = &small[y1 * sw..(y1 + 1) * sw];
                let crow = &color[y * w..(y + 1) * w];
                let out_row = unsafe { std::slice::from_raw_parts_mut(dst_ptr.add(y * w), w) };
                let vig_base = 1.0 - vy[y];

                for x in 0..w {
                    let (x0, x1, tx) = bloom_x[x];
                    let top = lerp(srow0[x0], srow0[x1], tx);
                    let bot = lerp(srow1[x0], srow1[x1], tx);
                    let b = lerp(top, bot, ty);
                    let c = crow[x];
                    let vig = vig_base - vx[x];
                    let r_idx = ((((c[0] + b[0] * strength) * vig).max(0.0) * scale_lut) as usize).min(max_idx);
                    let g_idx = ((((c[1] + b[1] * strength) * vig).max(0.0) * scale_lut) as usize).min(max_idx);
                    let b_idx = ((((c[2] + b[2] * strength) * vig).max(0.0) * scale_lut) as usize).min(max_idx);
                    let r = lut[r_idx] as u32;
                    let g = lut[g_idx] as u32;
                    let bl = lut[b_idx] as u32;
                    out_row[x] = 0xFF00_0000 | (r << 16) | (g << 8) | bl;
                }
            }
        });
    }
}

/// A horizontal slice of the reflection buffers, owned by one raster thread.
struct BandMirror<'a> {
    w: usize,
    y0: i32,
    clip_y0: i32,
    clip_y1: i32,
    iz: &'a mut [f32],
    col: &'a mut [Rgb],
    glow: &'a mut [f32],
}

impl BandMirror<'_> {
    #[inline]
    fn tri_flat(&mut self, a: &SV, b: &SV, c: &SV, q: &Quad) {
        let area = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
        if area.abs() < 1e-5 {
            return;
        }
        let inv = 1.0 / area;
        let x0 = a.x.min(b.x).min(c.x).floor().max(0.0) as i32;
        let x1 = a.x.max(b.x).max(c.x).ceil().min(self.w as f32 - 1.0) as i32;
        let y0 = (a.y.min(b.y).min(c.y).floor() as i32).max(self.clip_y0);
        let y1 = (a.y.max(b.y).max(c.y).ceil() as i32).min(self.clip_y1 - 1);
        if x0 > x1 || y0 > y1 {
            return;
        }
        let d0 = -(c.y - b.y) * inv;
        let d1 = -(a.y - c.y) * inv;
        let d2 = -d0 - d1;
        let diz = d0 * a.iz + d1 * b.iz + d2 * c.iz;
        let eps = -1e-4;
        let px0 = x0 as f32 + 0.5;
        let qcol = q.col;
        let qglow = q.emit[0];
        for y in y0..=y1 {
            let py = y as f32 + 0.5;
            let mut w0 = ((c.x - b.x) * (py - b.y) - (c.y - b.y) * (px0 - b.x)) * inv;
            let mut w1 = ((a.x - c.x) * (py - c.y) - (a.y - c.y) * (px0 - c.x)) * inv;
            let mut w2 = 1.0 - w0 - w1;
            let mut iz = w0 * a.iz + w1 * b.iz + w2 * c.iz;
            let row = (y - self.y0) as usize * self.w;
            let mut entered = false;
            for x in x0..=x1 {
                if w0 >= eps && w1 >= eps && w2 >= eps {
                    entered = true;
                    let i = row + x as usize;
                    if iz > self.iz[i] {
                        self.iz[i] = iz;
                        self.col[i] = qcol;
                        self.glow[i] = qglow;
                    }
                } else if entered {
                    break;
                }
                w0 += d0;
                w1 += d1;
                w2 += d2;
                iz += diz;
            }
        }
    }

    #[inline]
    fn tri_edged(&mut self, a: &SV, b: &SV, c: &SV, q: &Quad) {
        let area = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
        if area.abs() < 1e-5 {
            return;
        }
        let inv = 1.0 / area;
        let x0 = a.x.min(b.x).min(c.x).floor().max(0.0) as i32;
        let x1 = a.x.max(b.x).max(c.x).ceil().min(self.w as f32 - 1.0) as i32;
        let y0 = (a.y.min(b.y).min(c.y).floor() as i32).max(self.clip_y0);
        let y1 = (a.y.max(b.y).max(c.y).ceil() as i32).min(self.clip_y1 - 1);
        if x0 > x1 || y0 > y1 {
            return;
        }
        let d0 = -(c.y - b.y) * inv;
        let d1 = -(a.y - c.y) * inv;
        let d2 = -d0 - d1;
        let (au, av, bu, bv, cu, cv) = (a.u * a.iz, a.v * a.iz, b.u * b.iz, b.v * b.iz, c.u * c.iz, c.v * c.iz);
        let diz = d0 * a.iz + d1 * b.iz + d2 * c.iz;
        let dsu = d0 * au + d1 * bu + d2 * cu;
        let dsv = d0 * av + d1 * bv + d2 * cv;
        let eps = -1e-4;
        let px0 = x0 as f32 + 0.5;
        let edge = q.edge;
        let qcol = q.col;
        let qcol_edge = q.col_edge;
        let qglow = q.emit[0];
        for y in y0..=y1 {
            let py = y as f32 + 0.5;
            let mut w0 = ((c.x - b.x) * (py - b.y) - (c.y - b.y) * (px0 - b.x)) * inv;
            let mut w1 = ((a.x - c.x) * (py - c.y) - (a.y - c.y) * (px0 - c.x)) * inv;
            let mut w2 = 1.0 - w0 - w1;
            let mut iz = w0 * a.iz + w1 * b.iz + w2 * c.iz;
            let mut su = w0 * au + w1 * bu + w2 * cu;
            let mut sv = w0 * av + w1 * bv + w2 * cv;
            let row = (y - self.y0) as usize * self.w;
            let mut entered = false;
            for x in x0..=x1 {
                if w0 >= eps && w1 >= eps && w2 >= eps {
                    entered = true;
                    let i = row + x as usize;
                    if iz > self.iz[i] {
                        self.iz[i] = iz;
                        let border = su.min(iz - su).min(sv).min(iz - sv) < edge * iz;
                        self.col[i] = if border { qcol_edge } else { qcol };
                        self.glow[i] = qglow;
                    }
                } else if entered {
                    break;
                }
                w0 += d0;
                w1 += d1;
                w2 += d2;
                iz += diz;
                su += dsu;
                sv += dsv;
            }
        }
    }
}

/// Direct-write band target for the main voxel pass (writes straight to color/emit,
/// eliminating the intermediate g_col/g_glow buffer and full-screen composite pass).
struct BandDirect<'a> {
    w: usize,
    y0: i32,
    clip_y0: i32,
    clip_y1: i32,
    iz: &'a mut [f32],
    color: &'a mut [Rgb],
    emit: &'a mut [Rgb],
}

impl BandDirect<'_> {
    #[inline]
    fn tri_flat(&mut self, a: &SV, b: &SV, c: &SV, q: &Quad) {
        let area = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
        if area.abs() < 1e-5 {
            return;
        }
        let inv = 1.0 / area;
        let x0 = a.x.min(b.x).min(c.x).floor().max(0.0) as i32;
        let x1 = a.x.max(b.x).max(c.x).ceil().min(self.w as f32 - 1.0) as i32;
        let y0 = (a.y.min(b.y).min(c.y).floor() as i32).max(self.clip_y0);
        let y1 = (a.y.max(b.y).max(c.y).ceil() as i32).min(self.clip_y1 - 1);
        if x0 > x1 || y0 > y1 {
            return;
        }
        let d0 = -(c.y - b.y) * inv;
        let d1 = -(a.y - c.y) * inv;
        let d2 = -d0 - d1;
        let diz = d0 * a.iz + d1 * b.iz + d2 * c.iz;
        let eps = -1e-4;
        let px0 = x0 as f32 + 0.5;
        let qcol = q.col;
        let qemit = q.emit;
        for y in y0..=y1 {
            let py = y as f32 + 0.5;
            let mut w0 = ((c.x - b.x) * (py - b.y) - (c.y - b.y) * (px0 - b.x)) * inv;
            let mut w1 = ((a.x - c.x) * (py - c.y) - (a.y - c.y) * (px0 - c.x)) * inv;
            let mut w2 = 1.0 - w0 - w1;
            let mut iz = w0 * a.iz + w1 * b.iz + w2 * c.iz;
            let row = (y - self.y0) as usize * self.w;
            let mut entered = false;
            for x in x0..=x1 {
                if w0 >= eps && w1 >= eps && w2 >= eps {
                    entered = true;
                    let i = row + x as usize;
                    if iz > self.iz[i] {
                        self.iz[i] = iz;
                        self.color[i] = qcol;
                        self.emit[i] = qemit;
                    }
                } else if entered {
                    break;
                }
                w0 += d0;
                w1 += d1;
                w2 += d2;
                iz += diz;
            }
        }
    }

    #[inline]
    fn tri_edged(&mut self, a: &SV, b: &SV, c: &SV, q: &Quad) {
        let area = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
        if area.abs() < 1e-5 {
            return;
        }
        let inv = 1.0 / area;
        let x0 = a.x.min(b.x).min(c.x).floor().max(0.0) as i32;
        let x1 = a.x.max(b.x).max(c.x).ceil().min(self.w as f32 - 1.0) as i32;
        let y0 = (a.y.min(b.y).min(c.y).floor() as i32).max(self.clip_y0);
        let y1 = (a.y.max(b.y).max(c.y).ceil() as i32).min(self.clip_y1 - 1);
        if x0 > x1 || y0 > y1 {
            return;
        }
        let d0 = -(c.y - b.y) * inv;
        let d1 = -(a.y - c.y) * inv;
        let d2 = -d0 - d1;
        let (au, av, bu, bv, cu, cv) = (a.u * a.iz, a.v * a.iz, b.u * b.iz, b.v * b.iz, c.u * c.iz, c.v * c.iz);
        let diz = d0 * a.iz + d1 * b.iz + d2 * c.iz;
        let dsu = d0 * au + d1 * bu + d2 * cu;
        let dsv = d0 * av + d1 * bv + d2 * cv;
        let eps = -1e-4;
        let px0 = x0 as f32 + 0.5;
        let edge = q.edge;
        let qcol = q.col;
        let qcol_edge = q.col_edge;
        let qemit = q.emit;
        let qemit_edge = q.emit_edge;
        for y in y0..=y1 {
            let py = y as f32 + 0.5;
            let mut w0 = ((c.x - b.x) * (py - b.y) - (c.y - b.y) * (px0 - b.x)) * inv;
            let mut w1 = ((a.x - c.x) * (py - c.y) - (a.y - c.y) * (px0 - c.x)) * inv;
            let mut w2 = 1.0 - w0 - w1;
            let mut iz = w0 * a.iz + w1 * b.iz + w2 * c.iz;
            let mut su = w0 * au + w1 * bu + w2 * cu;
            let mut sv = w0 * av + w1 * bv + w2 * cv;
            let row = (y - self.y0) as usize * self.w;
            let mut entered = false;
            for x in x0..=x1 {
                if w0 >= eps && w1 >= eps && w2 >= eps {
                    entered = true;
                    let i = row + x as usize;
                    if iz > self.iz[i] {
                        self.iz[i] = iz;
                        let border = su.min(iz - su).min(sv).min(iz - sv) < edge * iz;
                        if border {
                            self.color[i] = qcol_edge;
                            self.emit[i] = qemit_edge;
                        } else {
                            self.color[i] = qcol;
                            self.emit[i] = qemit;
                        }
                    }
                } else if entered {
                    break;
                }
                w0 += d0;
                w1 += d1;
                w2 += d2;
                iz += diz;
                su += dsu;
                sv += dsv;
            }
        }
    }
}

const TONE_LUT_LEN: usize = 2048;
const TONE_LUT_MAX: f32 = 4.0;

fn tone_lut() -> Vec<u8> {
    (0..TONE_LUT_LEN)
        .map(|i| {
            let v = i as f32 / (TONE_LUT_LEN - 1) as f32 * TONE_LUT_MAX;
            let v = if v < 0.78 { v } else { 0.78 + 0.22 * (1.0 - (-(v - 0.78) / 0.22).exp()) };
            (v * 255.0 + 0.5) as u8
        })
        .collect()
}

pub fn threads() -> usize {
    ThreadPool::global().num_threads()
}

/// Fast distance-to-line intensity for a grid pre-scaled by `1 / spacing`.
#[inline(always)]
fn grid_line_fast(x_scaled: f32, inv_w: f32) -> f32 {
    let f = x_scaled - x_scaled.floor();
    let dist = f.min(1.0 - f);
    (1.0 - dist * inv_w).max(0.0)
}

/// Separable box blur over a region of interest `[x0..x1, y0..y1)` using
/// cache-friendly row-major traversal for both passes.
fn box_blur_f32_roi(buf: &mut [f32], tmp: &mut [f32], stride: usize, x0: usize, x1: usize, y0: usize, y1: usize, r: usize) {
    let norm = 1.0 / (2 * r + 1) as f32;
    let rw = x1 - x0;
    let rh = y1 - y0;
    if rw == 0 || rh == 0 {
        return;
    }

    // Horizontal pass: buf -> tmp
    for y in y0..y1 {
        let base = y * stride;
        let row = &buf[base + x0..base + x1];
        let out = &mut tmp[base + x0..base + x1];
        let mut acc = row[0] * r as f32;
        for k in 0..=r {
            acc += row[k.min(rw - 1)];
        }
        for x in 0..rw {
            out[x] = acc * norm;
            acc += row[(x + r + 1).min(rw - 1)] - row[x.saturating_sub(r)];
        }
    }

    // Vertical pass (row-major for sequential memory access & SIMD): tmp -> buf
    let mut acc = [0.0f32; SHADOW_W];
    let first = &tmp[y0 * stride + x0..y0 * stride + x1];
    for x in 0..rw {
        acc[x] = first[x] * r as f32;
    }
    for k in 0..=r {
        let ky = (y0 + k).min(y1 - 1);
        let row = &tmp[ky * stride + x0..ky * stride + x1];
        for x in 0..rw {
            acc[x] += row[x];
        }
    }
    for y in 0..rh {
        let out = &mut buf[(y0 + y) * stride + x0..(y0 + y) * stride + x1];
        let add_y = (y0 + y + r + 1).min(y1 - 1);
        let sub_y = y0 + y.saturating_sub(r);
        let add_row = &tmp[add_y * stride + x0..add_y * stride + x1];
        let sub_row = &tmp[sub_y * stride + x0..sub_y * stride + x1];
        for x in 0..rw {
            out[x] = acc[x] * norm;
            acc[x] += add_row[x] - sub_row[x];
        }
    }
}

/// Separable RGB box blur with row-major vertical pass.
fn box_blur_rgb(buf: &mut [Rgb], tmp: &mut [Rgb], acc: &mut [Rgb], w: usize, h: usize, r: usize) {
    if w == 0 || h == 0 {
        return;
    }
    let norm = 1.0 / (2 * r + 1) as f32;
    for y in 0..h {
        let row = &buf[y * w..(y + 1) * w];
        let out = &mut tmp[y * w..(y + 1) * w];
        let mut s = scale(row[0], r as f32);
        for k in 0..=r {
            let v = row[k.min(w - 1)];
            s[0] += v[0];
            s[1] += v[1];
            s[2] += v[2];
        }
        for x in 0..w {
            out[x] = [s[0] * norm, s[1] * norm, s[2] * norm];
            let a = row[(x + r + 1).min(w - 1)];
            let sub = row[x.saturating_sub(r)];
            s[0] += a[0] - sub[0];
            s[1] += a[1] - sub[1];
            s[2] += a[2] - sub[2];
        }
    }

    // Row-major vertical pass.
    for x in 0..w {
        acc[x] = scale(tmp[x], r as f32);
    }
    for k in 0..=r {
        let row = &tmp[k.min(h - 1) * w..(k.min(h - 1) + 1) * w];
        for x in 0..w {
            acc[x][0] += row[x][0];
            acc[x][1] += row[x][1];
            acc[x][2] += row[x][2];
        }
    }
    for y in 0..h {
        let out = &mut buf[y * w..(y + 1) * w];
        let add_row = &tmp[(y + r + 1).min(h - 1) * w..((y + r + 1).min(h - 1) + 1) * w];
        let sub_row = &tmp[y.saturating_sub(r) * w..(y.saturating_sub(r) + 1) * w];
        for x in 0..w {
            out[x] = [acc[x][0] * norm, acc[x][1] * norm, acc[x][2] * norm];
            acc[x][0] += add_row[x][0] - sub_row[x][0];
            acc[x][1] += add_row[x][1] - sub_row[x][1];
            acc[x][2] += add_row[x][2] - sub_row[x][2];
        }
    }
}
