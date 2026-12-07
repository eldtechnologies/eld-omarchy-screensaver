//! Hardware-accelerated OpenGL ES 3.0 renderer over Wayland EGL (`zwlr_layer_shell_v1`).
//!
//! Dynamically loads `libwayland-client`, `libwayland-egl`, `libEGL`, and `libGLESv2`
//! at runtime (zero Cargo dependencies) and automatically falls back to the CPU
//! `wl_shm` backend if no hardware GPU is available or Omarchy is in software mode.

use std::ffi::{c_char, c_int, c_void, CStr};
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::gl_ffi::*;
use crate::math::*;
use crate::render::{Camera, ShadowGrid, SHADOW_H, SHADOW_W};
use crate::scene::Scene;
use crate::term::QUIT;
use crate::theme::{lerp, scale, WHITE};
use crate::wayland::InstanceLock;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum RenderBackend {
    Auto,
    Gpu,
    Cpu,
}

pub enum GpuError {
    /// Hardware GPU unavailable/disabled in `auto` mode — caller should fall back to CPU.
    Fallback(String),
    /// Fatal error (e.g. explicit `--renderer gpu` failed or Wayland protocol error).
    Fatal(String),
}

pub struct GpuOpts {
    pub screensaver: bool,
    pub fps: f32,
    pub max_width: Option<usize>,
    pub seed: u64,
    pub duration: Option<f32>,
    pub stats: Option<String>,
    pub allow_software_gl: bool,
}

#[repr(C)]
struct PollFd {
    fd: c_int,
    events: i16,
    revents: i16,
}

extern "C" {
    fn poll(fds: *mut PollFd, nfds: usize, timeout: c_int) -> c_int;
    fn close(fd: c_int) -> c_int;
}

const POLLIN: i16 = 1;
const LAYER_OVERLAY: u32 = 3;
const ANCHOR_ALL: u32 = 1 | 2 | 4 | 8;
const KB_INTERACTIVITY_EXCLUSIVE: u32 = 1;
const SEAT_CAP_POINTER: u32 = 1;
const SEAT_CAP_KEYBOARD: u32 = 2;
const SEAT_CAP_TOUCH: u32 = 4;
const KEY_P: u32 = 25;
const KEY_N: u32 = 49;

// ---- Shaders (OpenGL ES 3.0 / GLSL ES 300 es) ----

const VS_FULLSCREEN: &str = "\
#version 300 es
precision highp float;
out vec2 vUv;
void main() {
    vec2 p = vec2((gl_VertexID == 1) ? 3.0 : -1.0, (gl_VertexID == 2) ? 3.0 : -1.0);
    vUv = p * 0.5 + 0.5;
    gl_Position = vec4(p, 0.0, 1.0);
}
";

const FS_SKY_FLOOR: &str = "\
#version 300 es
precision highp float;
uniform vec2 uSize;
uniform vec3 uCamPos;
uniform vec3 uCamRight;
uniform vec3 uCamUp;
uniform vec3 uCamFwd;
uniform vec3 uCamProj; // (f, cx, cy)
uniform vec3 uAccent;
uniform vec3 uBg;
uniform sampler2D uShadow;
layout(location = 0) out vec4 outColor;
layout(location = 1) out vec4 outEmit;

float gridLine(float x, float spacing, float footprint) {
    float f = fract(x / spacing);
    float dist = min(f, 1.0 - f) * spacing;
    float width = 0.06 + footprint * 0.9;
    return max(0.0, 1.0 - dist / width);
}

void main() {
    float py = uSize.y - gl_FragCoord.y;
    float a = (gl_FragCoord.x - uCamProj.y) / uCamProj.x;
    float b = -(py - uCamProj.z) / uCamProj.x;
    vec3 row = uCamFwd + uCamUp * b;
    vec3 center = normalize(row);
    float glowBand = exp(-abs(center.y) * 28.0);
    vec3 deep = uBg * 0.35;
    vec3 horizon = mix(uBg * 0.8, uAccent, 0.35);
    vec3 floorBase = uBg * 0.45;
    vec3 band = uAccent * (glowBand * 0.25);

    if (row.y >= -1e-4) {
        float k = smoothstep(0.0, 0.55, center.y);
        outColor = vec4(mix(horizon, deep, k) + uAccent * (glowBand * 0.3), 1.0);
        outEmit = vec4(uAccent * (glowBand * 0.12), 1.0);
        return;
    }

    float tp = -uCamPos.y / row.y;
    float t = tp * length(row);
    float fw = t / uCamProj.x;
    float fz = fw / max(-center.y, 0.05);
    float fade = max(0.0, 1.0 - fz / 1.6) * exp(-t * 0.004);
    float fog = 1.0 - exp(-t * 0.0045);
    vec3 base = mix(floorBase, horizon, fog * 0.9);
    vec3 hit = uCamPos + (row + uCamRight * a) * tp;
    float l = min(1.0, max(gridLine(hit.x, 4.0, fw), gridLine(hit.z, 4.0, fz)) * fade);

    vec2 suv = (hit.xz * 2.0 + vec2(150.0, 110.0)) / vec2(300.0, 220.0);
    float shadow = 0.0;
    if (suv.x >= 0.0 && suv.x <= 1.0 && suv.y >= 0.0 && suv.y <= 1.0) {
        shadow = texture(uShadow, suv).r;
    }
    float lit = 1.0 - 0.8 * shadow;
    vec3 gc = uAccent * (l * 0.75 * lit);
    outColor = vec4(base * lit + gc + band, 1.0);
    outEmit = vec4(gc * 0.55, 1.0);
}
";

const VS_VOXEL: &str = "\
#version 300 es
precision highp float;
layout(location = 0) in vec3 aLocalPos;
layout(location = 1) in vec3 aLocalNorm;
layout(location = 2) in vec2 aLocalUv;
layout(location = 3) in vec4 aInstPosScale;
layout(location = 4) in vec3 aAxisX;
layout(location = 5) in vec3 aAxisY;
layout(location = 6) in vec3 aAxisZ;
layout(location = 7) in vec4 aColorGlow;
layout(location = 8) in float aJitter;

uniform vec2 uSize;
uniform vec3 uCamPos;
uniform vec3 uCamRight;
uniform vec3 uCamUp;
uniform vec3 uCamFwd;
uniform vec3 uCamProj; // (f, cx, cy)
uniform vec3 uLight;
uniform float uMirror;

out vec3 vShaded;
out float vGlow;
out vec2 vUv;

void main() {
    vec3 center = aInstPosScale.xyz;
    float sc = aInstPosScale.w;
    mat3 rot = mat3(aAxisX, aAxisY, aAxisZ);
    vec3 worldPos = center + rot * (aLocalPos * sc);
    vec3 n = rot * aLocalNorm;

    // Lighting in un-mirrored world space (matches CPU renderer).
    float ndl = max(dot(n, uLight), 0.0);
    vec3 viewDir = normalize(uCamPos - center);
    vec3 hv = normalize(uLight + viewDir);
    float nh = max(dot(n, hv), 0.0);
    float nh2 = nh * nh;
    float nh4 = nh2 * nh2;
    float nh8 = nh4 * nh4;
    float spec = (nh8 * nh8 * nh8) * 0.35;
    float amb = 0.3 + 0.14 * (n.y * 0.5 + 0.5);
    float k = (amb + 0.85 * ndl) * aJitter;
    vShaded = aColorGlow.rgb * k + vec3(spec);
    vGlow = aColorGlow.w;
    vUv = aLocalUv;

    if (uMirror > 0.5) {
        worldPos.y = -worldPos.y;
    }
    vec3 d = worldPos - uCamPos;
    vec3 v = vec3(dot(d, uCamRight), dot(d, uCamUp), dot(d, uCamFwd));

    float nearP = 0.5;
    float farP = 500.0;
    float cxNdc = 2.0 * uCamProj.y / uSize.x - 1.0;
    float cyNdc = 1.0 - 2.0 * uCamProj.z / uSize.y;
    vec4 clip;
    clip.x = (2.0 * uCamProj.x / uSize.x) * v.x + cxNdc * v.z;
    clip.y = (2.0 * uCamProj.x / uSize.y) * v.y + cyNdc * v.z;
    clip.z = ((farP + nearP) * v.z - 2.0 * farP * nearP) / (farP - nearP);
    clip.w = v.z;
    gl_Position = clip;
}
";

const FS_VOXEL: &str = "\
#version 300 es
precision highp float;
in vec3 vShaded;
in float vGlow;
in vec2 vUv;
uniform float uMirror;
uniform float uOutlines;
layout(location = 0) out vec4 outColor;
layout(location = 1) out vec4 outEmit;

void main() {
    float shade = 1.0;
    if (uOutlines > 0.5) {
        vec2 fw = fwidth(vUv);
        float maxFw = max(fw.x, fw.y);
        if (maxFw < 0.35) {
            vec2 edgePx = min(vUv, 1.0 - vUv) / max(fw, vec2(1e-5));
            float distPx = min(edgePx.x, edgePx.y);
            shade = mix(0.72, 1.0, smoothstep(0.45, 1.35, distPx));
        }
    }
    vec3 c = vShaded * shade;
    if (uMirror > 0.5) {
        outColor = vec4(c * (1.0 + vGlow), 1.0);
        outEmit = vec4(c * (vGlow * 0.5), 1.0);
    } else {
        outColor = vec4(mix(c, vec3(1.0), min(vGlow * 0.35, 0.6)), 1.0);
        outEmit = vec4(c * (0.1 + vGlow * 0.9), 1.0);
    }
}
";

const FS_REFL_BLEND: &str = "\
#version 300 es
precision highp float;
in vec2 vUv;
uniform vec2 uSize;
uniform vec3 uCamPos;
uniform vec3 uCamUp;
uniform vec3 uCamFwd;
uniform vec3 uCamProj; // (f, cx, cy)
uniform sampler2D uReflCol;
uniform sampler2D uReflEmit;
layout(location = 0) out vec4 outColor;
layout(location = 1) out vec4 outEmit;

void main() {
    vec4 rc = texture(uReflCol, vUv);
    if (rc.a < 0.5) discard;
    float py = uSize.y - gl_FragCoord.y;
    float b = -(py - uCamProj.z) / uCamProj.x;
    vec3 row = uCamFwd + uCamUp * b;
    if (row.y >= -1e-4) discard;
    float t = (-uCamPos.y / row.y) * length(row);
    float a = 0.32 * max(0.0, 1.0 - t / 260.0);
    if (a <= 1e-4) discard;
    vec4 re = texture(uReflEmit, vUv);
    outColor = vec4(rc.rgb, a);
    outEmit = vec4(re.rgb, a);
}
";

const VS_PARTICLE: &str = "\
#version 300 es
precision highp float;
layout(location = 0) in vec4 aPosSize; // clip/world pos or (x,y,z,size)
layout(location = 1) in vec4 aColorEmit;
uniform vec2 uSize;
uniform vec3 uCamPos;
uniform vec3 uCamRight;
uniform vec3 uCamUp;
uniform vec3 uCamFwd;
uniform vec3 uCamProj;
uniform float uSkyMode; // 1.0 = direction vector (stars/meteor), 0.0 = world position (motes)
out vec3 vCol;
out float vEmit;

void main() {
    vec3 p = aPosSize.xyz;
    vec3 v;
    if (uSkyMode > 0.5) {
        v = vec3(dot(p, uCamRight), dot(p, uCamUp), dot(p, uCamFwd));
    } else {
        vec3 d = p - uCamPos;
        v = vec3(dot(d, uCamRight), dot(d, uCamUp), dot(d, uCamFwd));
    }
    if (v.z < 0.5) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        gl_PointSize = 0.0;
        vCol = vec3(0.0);
        vEmit = 0.0;
        return;
    }
    float nearP = 0.5;
    float farP = 500.0;
    float cxNdc = 2.0 * uCamProj.y / uSize.x - 1.0;
    float cyNdc = 1.0 - 2.0 * uCamProj.z / uSize.y;
    vec4 clip;
    clip.x = (2.0 * uCamProj.x / uSize.x) * v.x + cxNdc * v.z;
    clip.y = (2.0 * uCamProj.x / uSize.y) * v.y + cyNdc * v.z;
    clip.z = (uSkyMode > 0.5) ? 0.999 * v.z : (((farP + nearP) * v.z - 2.0 * farP * nearP) / (farP - nearP));
    clip.w = v.z;
    gl_Position = clip;
    gl_PointSize = aPosSize.w;
    vCol = aColorEmit.rgb;
    vEmit = aColorEmit.w;
}
";

const FS_PARTICLE: &str = "\
#version 300 es
precision highp float;
in vec3 vCol;
in float vEmit;
uniform vec2 uSize;
uniform vec3 uCamUp;
uniform vec3 uCamFwd;
uniform vec3 uCamProj;
uniform float uSkyOnly;
layout(location = 0) out vec4 outColor;
layout(location = 1) out vec4 outEmit;

void main() {
    if (uSkyOnly > 0.5) {
        float py = uSize.y - gl_FragCoord.y;
        float b = -(py - uCamProj.z) / uCamProj.x;
        if (uCamFwd.y + uCamUp.y * b < -1e-4) discard;
    }
    vec2 pc = gl_PointCoord - vec2(0.5);
    float r2 = dot(pc, pc);
    if (r2 > 0.25) discard;
    float soft = 1.0 - smoothstep(0.08, 0.25, r2);
    vec3 c = vCol * soft;
    outColor = vec4(c, 1.0);
    outEmit = vec4(c * vEmit, 1.0);
}
";

const FS_BLOOM_DOWN: &str = "\
#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uSrc;
uniform vec2 uTexel;
out vec4 outColor;
void main() {
    vec3 s = texture(uSrc, vUv + uTexel * vec2(-1.0, -1.0)).rgb
           + texture(uSrc, vUv + uTexel * vec2( 1.0, -1.0)).rgb
           + texture(uSrc, vUv + uTexel * vec2(-1.0,  1.0)).rgb
           + texture(uSrc, vUv + uTexel * vec2( 1.0,  1.0)).rgb;
    outColor = vec4(s * 0.25, 1.0);
}
";

const FS_BLOOM_BLUR: &str = "\
#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uSrc;
uniform vec2 uDir;
out vec4 outColor;
void main() {
    vec3 s = texture(uSrc, vUv - uDir * 2.0).rgb
           + texture(uSrc, vUv - uDir).rgb
           + texture(uSrc, vUv).rgb
           + texture(uSrc, vUv + uDir).rgb
           + texture(uSrc, vUv + uDir * 2.0).rgb;
    outColor = vec4(s * 0.2, 1.0);
}
";

const FS_TONEMAP: &str = "\
#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uColor;
uniform sampler2D uBloom;
out vec4 outColor;

vec3 softClip(vec3 v) {
    vec3 hi = 0.78 + 0.22 * (1.0 - exp(-(v - 0.78) / 0.22));
    return mix(v, hi, step(vec3(0.78), v));
}

void main() {
    vec3 c = texture(uColor, vUv).rgb + texture(uBloom, vUv).rgb * 1.25;
    vec2 p = vUv * 2.0 - 1.0;
    float vig = 1.0 - (p.x * p.x * 0.6 + p.y * p.y * 0.8) * 0.38;
    vec3 mapped = clamp(softClip(max(c * vig, vec3(0.0))), 0.0, 1.0);
    outColor = vec4(mapped, 1.0);
}
";

// ---- GPU Renderer ----

#[repr(C)]
#[derive(Clone, Copy)]
struct InstanceData {
    pos_scale: [f32; 4],
    axis_x: [f32; 3],
    axis_y: [f32; 3],
    axis_z: [f32; 3],
    color_glow: [f32; 4],
    jitter: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ParticleVertex {
    pos_size: [f32; 4],
    color_emit: [f32; 4],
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

struct GpuRenderer {
    gl: GlLib,
    hdr_fmt: GLenum,
    hdr_type: GLenum,
    w: usize,
    h: usize,
    bw: usize,
    bh: usize,

    prog_sky: GLuint,
    prog_voxel: GLuint,
    prog_refl: GLuint,
    prog_part: GLuint,
    prog_down: GLuint,
    prog_blur: GLuint,
    prog_tone: GLuint,

    vao_empty: GLuint,
    vao_voxel: GLuint,
    vbo_cube: GLuint,
    ebo_cube: GLuint,
    vbo_inst: GLuint,
    inst_cap: usize,
    vao_part: GLuint,
    vbo_part: GLuint,

    tex_shadow: GLuint,
    hdr_fbo: GLuint,
    hdr_col: GLuint,
    hdr_emit: GLuint,
    hdr_depth: GLuint,
    refl_fbo: GLuint,
    refl_col: GLuint,
    refl_emit: GLuint,
    refl_depth: GLuint,
    bloom_fbo: [GLuint; 2],
    bloom_tex: [GLuint; 2],

    shadow: ShadowGrid,
    shadow_u8: Vec<u8>,
    instances: Vec<InstanceData>,
    particles: Vec<ParticleVertex>,
    stars: Vec<Star>,
    motes: Vec<Mote>,
    light: V3,
}

unsafe fn compile_shader(gl: &GlLib, kind: GLenum, src: &str) -> Result<GLuint, String> {
    let sh = (gl.glCreateShader)(kind);
    let ptr = src.as_ptr() as *const c_char;
    let len = src.len() as GLint;
    (gl.glShaderSource)(sh, 1, &ptr, &len);
    (gl.glCompileShader)(sh);
    let mut ok = 0;
    (gl.glGetShaderiv)(sh, GL_COMPILE_STATUS, &mut ok);
    if ok == 0 {
        let mut log = vec![0u8; 2048];
        let mut n = 0;
        (gl.glGetShaderInfoLog)(sh, log.len() as GLsizei, &mut n, log.as_mut_ptr() as *mut c_char);
        (gl.glDeleteShader)(sh);
        return Err(format!("shader compile failed: {}", String::from_utf8_lossy(&log[..n.max(0) as usize])));
    }
    Ok(sh)
}

unsafe fn link_program(gl: &GlLib, vs_src: &str, fs_src: &str) -> Result<GLuint, String> {
    let vs = compile_shader(gl, GL_VERTEX_SHADER, vs_src)?;
    let fs = match compile_shader(gl, GL_FRAGMENT_SHADER, fs_src) {
        Ok(s) => s,
        Err(e) => {
            (gl.glDeleteShader)(vs);
            return Err(e);
        }
    };
    let p = (gl.glCreateProgram)();
    (gl.glAttachShader)(p, vs);
    (gl.glAttachShader)(p, fs);
    (gl.glLinkProgram)(p);
    (gl.glDeleteShader)(vs);
    (gl.glDeleteShader)(fs);
    let mut ok = 0;
    (gl.glGetProgramiv)(p, GL_LINK_STATUS, &mut ok);
    if ok == 0 {
        let mut log = vec![0u8; 2048];
        let mut n = 0;
        (gl.glGetProgramInfoLog)(p, log.len() as GLsizei, &mut n, log.as_mut_ptr() as *mut c_char);
        (gl.glDeleteProgram)(p);
        return Err(format!("program link failed: {}", String::from_utf8_lossy(&log[..n.max(0) as usize])));
    }
    Ok(p)
}

unsafe fn uloc(gl: &GlLib, prog: GLuint, name: &[u8]) -> GLint {
    (gl.glGetUniformLocation)(prog, name.as_ptr() as *const c_char)
}

fn cube_geometry() -> (Vec<f32>, Vec<u16>) {
    // 6 faces * 4 vertices: pos(3), norm(3), uv(2) = 8 floats/vert.
    #[rustfmt::skip]
    let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
        ([ 1.0,  0.0,  0.0], [[ 0.5, -0.5, -0.5], [ 0.5,  0.5, -0.5], [ 0.5,  0.5,  0.5], [ 0.5, -0.5,  0.5]]),
        ([-1.0,  0.0,  0.0], [[-0.5, -0.5,  0.5], [-0.5,  0.5,  0.5], [-0.5,  0.5, -0.5], [-0.5, -0.5, -0.5]]),
        ([ 0.0,  1.0,  0.0], [[-0.5,  0.5, -0.5], [-0.5,  0.5,  0.5], [ 0.5,  0.5,  0.5], [ 0.5,  0.5, -0.5]]),
        ([ 0.0, -1.0,  0.0], [[-0.5, -0.5,  0.5], [-0.5, -0.5, -0.5], [ 0.5, -0.5, -0.5], [ 0.5, -0.5,  0.5]]),
        ([ 0.0,  0.0,  1.0], [[-0.5, -0.5,  0.5], [ 0.5, -0.5,  0.5], [ 0.5,  0.5,  0.5], [-0.5,  0.5,  0.5]]),
        ([ 0.0,  0.0, -1.0], [[ 0.5, -0.5, -0.5], [-0.5, -0.5, -0.5], [-0.5,  0.5, -0.5], [ 0.5,  0.5, -0.5]]),
    ];
    let uvs = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    let mut verts = Vec::with_capacity(24 * 8);
    let mut idx = Vec::with_capacity(36);
    for (fi, (n, corners)) in faces.iter().enumerate() {
        // Ensure CCW winding from outside (cross(c1-c0, c2-c0) · n > 0).
        let e1 = v3(corners[1][0] - corners[0][0], corners[1][1] - corners[0][1], corners[1][2] - corners[0][2]);
        let e2 = v3(corners[2][0] - corners[0][0], corners[2][1] - corners[0][1], corners[2][2] - corners[0][2]);
        let ccw = e1.cross(e2).dot(v3(n[0], n[1], n[2])) > 0.0;
        let base = (fi * 4) as u16;
        for (k, c) in corners.iter().enumerate() {
            verts.extend_from_slice(c);
            verts.extend_from_slice(n);
            verts.extend_from_slice(&uvs[k]);
        }
        if ccw {
            idx.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        } else {
            idx.extend_from_slice(&[base, base + 2, base + 1, base, base + 3, base + 2]);
        }
    }
    (verts, idx)
}

impl GpuRenderer {
    unsafe fn new(gl: GlLib, seed: u64) -> Result<GpuRenderer, String> {
        let exts_ptr = (gl.glGetString)(GL_EXTENSIONS);
        let exts = if exts_ptr.is_null() { "" } else { CStr::from_ptr(exts_ptr as *const c_char).to_str().unwrap_or("") };
        let (hdr_fmt, hdr_type) = if exts.contains("EXT_color_buffer_float") || exts.contains("EXT_color_buffer_half_float") {
            (GL_RGBA16F, GL_HALF_FLOAT)
        } else {
            (GL_RGBA8, GL_UNSIGNED_BYTE)
        };

        let prog_sky = link_program(&gl, VS_FULLSCREEN, FS_SKY_FLOOR)?;
        let prog_voxel = link_program(&gl, VS_VOXEL, FS_VOXEL)?;
        let prog_refl = link_program(&gl, VS_FULLSCREEN, FS_REFL_BLEND)?;
        let prog_part = link_program(&gl, VS_PARTICLE, FS_PARTICLE)?;
        let prog_down = link_program(&gl, VS_FULLSCREEN, FS_BLOOM_DOWN)?;
        let prog_blur = link_program(&gl, VS_FULLSCREEN, FS_BLOOM_BLUR)?;
        let prog_tone = link_program(&gl, VS_FULLSCREEN, FS_TONEMAP)?;

        let mut vao_empty = 0;
        (gl.glGenVertexArrays)(1, &mut vao_empty);

        // Cube + instanced VAO.
        let (verts, idx) = cube_geometry();
        let (mut vao_voxel, mut vbo_cube, mut ebo_cube, mut vbo_inst) = (0, 0, 0, 0);
        (gl.glGenVertexArrays)(1, &mut vao_voxel);
        (gl.glGenBuffers)(1, &mut vbo_cube);
        (gl.glGenBuffers)(1, &mut ebo_cube);
        (gl.glGenBuffers)(1, &mut vbo_inst);

        (gl.glBindVertexArray)(vao_voxel);
        (gl.glBindBuffer)(GL_ARRAY_BUFFER, vbo_cube);
        (gl.glBufferData)(GL_ARRAY_BUFFER, (verts.len() * 4) as GLsizeiptr, verts.as_ptr() as *const c_void, GL_STATIC_DRAW);
        (gl.glBindBuffer)(GL_ELEMENT_ARRAY_BUFFER, ebo_cube);
        (gl.glBufferData)(GL_ELEMENT_ARRAY_BUFFER, (idx.len() * 2) as GLsizeiptr, idx.as_ptr() as *const c_void, GL_STATIC_DRAW);

        let vstride = (8 * 4) as GLsizei;
        (gl.glEnableVertexAttribArray)(0);
        (gl.glVertexAttribPointer)(0, 3, GL_FLOAT, GL_FALSE, vstride, 0 as *const c_void);
        (gl.glEnableVertexAttribArray)(1);
        (gl.glVertexAttribPointer)(1, 3, GL_FLOAT, GL_FALSE, vstride, (3 * 4) as *const c_void);
        (gl.glEnableVertexAttribArray)(2);
        (gl.glVertexAttribPointer)(2, 2, GL_FLOAT, GL_FALSE, vstride, (6 * 4) as *const c_void);

        let inst_cap = 8192usize;
        let istride = std::mem::size_of::<InstanceData>() as GLsizei;
        (gl.glBindBuffer)(GL_ARRAY_BUFFER, vbo_inst);
        (gl.glBufferData)(GL_ARRAY_BUFFER, (inst_cap * istride as usize) as GLsizeiptr, std::ptr::null(), GL_STREAM_DRAW);
        let attrs: [(GLuint, GLint, usize); 6] = [
            (3, 4, 0),
            (4, 3, 16),
            (5, 3, 28),
            (6, 3, 40),
            (7, 4, 52),
            (8, 1, 68),
        ];
        for (loc, comps, off) in attrs {
            (gl.glEnableVertexAttribArray)(loc);
            (gl.glVertexAttribPointer)(loc, comps, GL_FLOAT, GL_FALSE, istride, off as *const c_void);
            (gl.glVertexAttribDivisor)(loc, 1);
        }
        (gl.glBindVertexArray)(0);

        // Particle VAO.
        let (mut vao_part, mut vbo_part) = (0, 0);
        (gl.glGenVertexArrays)(1, &mut vao_part);
        (gl.glGenBuffers)(1, &mut vbo_part);
        (gl.glBindVertexArray)(vao_part);
        (gl.glBindBuffer)(GL_ARRAY_BUFFER, vbo_part);
        (gl.glBufferData)(GL_ARRAY_BUFFER, (1024 * std::mem::size_of::<ParticleVertex>()) as GLsizeiptr, std::ptr::null(), GL_STREAM_DRAW);
        let pstride = std::mem::size_of::<ParticleVertex>() as GLsizei;
        (gl.glEnableVertexAttribArray)(0);
        (gl.glVertexAttribPointer)(0, 4, GL_FLOAT, GL_FALSE, pstride, 0 as *const c_void);
        (gl.glEnableVertexAttribArray)(1);
        (gl.glVertexAttribPointer)(1, 4, GL_FLOAT, GL_FALSE, pstride, 16 as *const c_void);
        (gl.glBindVertexArray)(0);

        // Shadow map texture (R8 300x220).
        let mut tex_shadow = 0;
        (gl.glGenTextures)(1, &mut tex_shadow);
        (gl.glBindTexture)(GL_TEXTURE_2D, tex_shadow);
        (gl.glTexParameteri)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        (gl.glTexParameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        (gl.glTexParameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        (gl.glTexParameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        (gl.glPixelStorei)(GL_UNPACK_ALIGNMENT, 1);
        (gl.glTexImage2D)(GL_TEXTURE_2D, 0, GL_R8 as GLint, SHADOW_W as GLsizei, SHADOW_H as GLsizei, 0, GL_RED, GL_UNSIGNED_BYTE, std::ptr::null());

        // Same stars & motes seed as CPU Renderer.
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

        Ok(GpuRenderer {
            gl,
            hdr_fmt,
            hdr_type,
            w: 0,
            h: 0,
            bw: 0,
            bh: 0,
            prog_sky,
            prog_voxel,
            prog_refl,
            prog_part,
            prog_down,
            prog_blur,
            prog_tone,
            vao_empty,
            vao_voxel,
            vbo_cube,
            ebo_cube,
            vbo_inst,
            inst_cap,
            vao_part,
            vbo_part,
            tex_shadow,
            hdr_fbo: 0,
            hdr_col: 0,
            hdr_emit: 0,
            hdr_depth: 0,
            refl_fbo: 0,
            refl_col: 0,
            refl_emit: 0,
            refl_depth: 0,
            bloom_fbo: [0, 0],
            bloom_tex: [0, 0],
            shadow: ShadowGrid::new(),
            shadow_u8: vec![0u8; SHADOW_W * SHADOW_H],
            instances: Vec::with_capacity(5120),
            particles: Vec::with_capacity(512),
            stars,
            motes,
            light: v3(-0.45, 0.85, 0.55).norm(),
        })
    }

    unsafe fn make_tex(&self, w: usize, h: usize) -> GLuint {
        let mut t = 0;
        (self.gl.glGenTextures)(1, &mut t);
        (self.gl.glBindTexture)(GL_TEXTURE_2D, t);
        (self.gl.glTexParameteri)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        (self.gl.glTexParameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        (self.gl.glTexParameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        (self.gl.glTexParameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        (self.gl.glTexImage2D)(GL_TEXTURE_2D, 0, self.hdr_fmt as GLint, w as GLsizei, h as GLsizei, 0, GL_RGBA, self.hdr_type, std::ptr::null());
        t
    }

    unsafe fn destroy_fbos(&mut self) {
        if self.hdr_fbo != 0 {
            (self.gl.glDeleteFramebuffers)(1, &self.hdr_fbo);
            (self.gl.glDeleteTextures)(1, &self.hdr_col);
            (self.gl.glDeleteTextures)(1, &self.hdr_emit);
            (self.gl.glDeleteRenderbuffers)(1, &self.hdr_depth);
            (self.gl.glDeleteFramebuffers)(1, &self.refl_fbo);
            (self.gl.glDeleteTextures)(1, &self.refl_col);
            (self.gl.glDeleteTextures)(1, &self.refl_emit);
            (self.gl.glDeleteRenderbuffers)(1, &self.refl_depth);
            (self.gl.glDeleteFramebuffers)(2, self.bloom_fbo.as_ptr());
            (self.gl.glDeleteTextures)(2, self.bloom_tex.as_ptr());
            self.hdr_fbo = 0;
        }
    }

    unsafe fn ensure_size(&mut self, w: usize, h: usize) -> Result<(), String> {
        if self.w == w && self.h == h && self.hdr_fbo != 0 {
            return Ok(());
        }
        self.destroy_fbos();
        self.w = w;
        self.h = h;
        // Resolution-independent bloom grid so glow radius matches CPU renderer at 4K/HiDPI.
        self.bw = (w / 4).clamp(64, 320);
        self.bh = ((h * self.bw) / w.max(1)).max(36);

        let setup_mrt = |gl: &GlLib, fbo: &mut GLuint, col: &mut GLuint, emit: &mut GLuint, depth: &mut GLuint| -> Result<(), String> {
            (gl.glGenFramebuffers)(1, fbo);
            *col = self.make_tex(w, h);
            *emit = self.make_tex(w, h);
            (gl.glGenRenderbuffers)(1, depth);
            (gl.glBindRenderbuffer)(GL_RENDERBUFFER, *depth);
            (gl.glRenderbufferStorage)(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, w as GLsizei, h as GLsizei);
            (gl.glBindFramebuffer)(GL_FRAMEBUFFER, *fbo);
            (gl.glFramebufferTexture2D)(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, *col, 0);
            (gl.glFramebufferTexture2D)(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D, *emit, 0);
            (gl.glFramebufferRenderbuffer)(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, *depth);
            let bufs = [GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1];
            (gl.glDrawBuffers)(2, bufs.as_ptr());
            if (gl.glCheckFramebufferStatus)(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE {
                return Err("HDR framebuffer incomplete".into());
            }
            Ok(())
        };

        let (mut hf, mut hc, mut he, mut hd) = (0, 0, 0, 0);
        let (mut rf, mut rc, mut re, mut rd) = (0, 0, 0, 0);
        setup_mrt(&self.gl, &mut hf, &mut hc, &mut he, &mut hd)?;
        setup_mrt(&self.gl, &mut rf, &mut rc, &mut re, &mut rd)?;
        self.hdr_fbo = hf;
        self.hdr_col = hc;
        self.hdr_emit = he;
        self.hdr_depth = hd;
        self.refl_fbo = rf;
        self.refl_col = rc;
        self.refl_emit = re;
        self.refl_depth = rd;

        (self.gl.glGenFramebuffers)(2, self.bloom_fbo.as_mut_ptr());
        for i in 0..2 {
            self.bloom_tex[i] = self.make_tex(self.bw, self.bh);
            (self.gl.glBindFramebuffer)(GL_FRAMEBUFFER, self.bloom_fbo[i]);
            (self.gl.glFramebufferTexture2D)(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, self.bloom_tex[i], 0);
            let b = [GL_COLOR_ATTACHMENT0];
            (self.gl.glDrawBuffers)(1, b.as_ptr());
        }
        (self.gl.glBindFramebuffer)(GL_FRAMEBUFFER, 0);
        Ok(())
    }

    /// Update per-frame scene GPU data (shadow map + voxel instance buffer) once per frame.
    unsafe fn upload_scene(&mut self, scene: &Scene) {
        self.shadow.build(scene, self.light);
        for (dst, &src) in self.shadow_u8.iter_mut().zip(self.shadow.data.iter()) {
            *dst = (src.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        }
        (self.gl.glActiveTexture)(GL_TEXTURE0);
        (self.gl.glBindTexture)(GL_TEXTURE_2D, self.tex_shadow);
        (self.gl.glTexSubImage2D)(
            GL_TEXTURE_2D, 0, 0, 0, SHADOW_W as GLsizei, SHADOW_H as GLsizei,
            GL_RED, GL_UNSIGNED_BYTE, self.shadow_u8.as_ptr() as *const c_void,
        );

        self.instances.clear();
        for v in &scene.voxels {
            if v.scale < 0.02 {
                continue;
            }
            self.instances.push(InstanceData {
                pos_scale: [v.pos.x, v.pos.y, v.pos.z, v.scale],
                axis_x: [v.axes[0].x, v.axes[0].y, v.axes[0].z],
                axis_y: [v.axes[1].x, v.axes[1].y, v.axes[1].z],
                axis_z: [v.axes[2].x, v.axes[2].y, v.axes[2].z],
                color_glow: [v.color[0], v.color[1], v.color[2], v.glow],
                jitter: 0.93 + 0.14 * v.seed[3],
            });
        }
        (self.gl.glBindBuffer)(GL_ARRAY_BUFFER, self.vbo_inst);
        let bytes = self.instances.len() * std::mem::size_of::<InstanceData>();
        if self.instances.len() > self.inst_cap {
            self.inst_cap = self.instances.len().next_power_of_two();
            (self.gl.glBufferData)(GL_ARRAY_BUFFER, (self.inst_cap * std::mem::size_of::<InstanceData>()) as GLsizeiptr, std::ptr::null(), GL_STREAM_DRAW);
        }
        (self.gl.glBufferSubData)(GL_ARRAY_BUFFER, 0, bytes as GLsizeiptr, self.instances.as_ptr() as *const c_void);
    }

    unsafe fn render(&mut self, scene: &Scene, w: usize, h: usize) -> Result<(), String> {
        self.ensure_size(w, h)?;
        let gl = &self.gl;
        let cam = Camera::orbit(scene, scene.time, w, h, 1.0);
        let t = scene.time;
        let th = &scene.theme;
        let wf = w as f32;
        let hf = h as f32;
        let voxel_px = cam.f / (cam.pos - scene.center).len();
        let outlines = if voxel_px >= 5.0 { 1.0f32 } else { 0.0f32 };
        let pt_scale = (hf / 360.0).clamp(1.0, 4.0);

        let set_cam = |prog: GLuint| {
            (gl.glUniform2f)(uloc(gl, prog, b"uSize\0"), wf, hf);
            (gl.glUniform3f)(uloc(gl, prog, b"uCamPos\0"), cam.pos.x, cam.pos.y, cam.pos.z);
            (gl.glUniform3f)(uloc(gl, prog, b"uCamRight\0"), cam.right.x, cam.right.y, cam.right.z);
            (gl.glUniform3f)(uloc(gl, prog, b"uCamUp\0"), cam.up.x, cam.up.y, cam.up.z);
            (gl.glUniform3f)(uloc(gl, prog, b"uCamFwd\0"), cam.fwd.x, cam.fwd.y, cam.fwd.z);
            (gl.glUniform3f)(uloc(gl, prog, b"uCamProj\0"), cam.f, cam.cx, cam.cy);
        };

        // 1. Render mirrored voxel reflections into refl_fbo.
        (gl.glBindFramebuffer)(GL_FRAMEBUFFER, self.refl_fbo);
        (gl.glViewport)(0, 0, w as GLsizei, h as GLsizei);
        (gl.glClearColor)(0.0, 0.0, 0.0, 0.0);
        (gl.glDepthMask)(GL_TRUE);
        (gl.glClear)(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        (gl.glEnable)(GL_DEPTH_TEST);
        (gl.glDepthFunc)(GL_LESS);
        (gl.glDisable)(GL_BLEND);
        (gl.glEnable)(GL_CULL_FACE);
        (gl.glCullFace)(GL_FRONT); // Y-mirror flips winding.

        (gl.glUseProgram)(self.prog_voxel);
        set_cam(self.prog_voxel);
        (gl.glUniform3f)(uloc(gl, self.prog_voxel, b"uLight\0"), self.light.x, self.light.y, self.light.z);
        (gl.glUniform1f)(uloc(gl, self.prog_voxel, b"uMirror\0"), 1.0);
        (gl.glUniform1f)(uloc(gl, self.prog_voxel, b"uOutlines\0"), outlines);
        (gl.glBindVertexArray)(self.vao_voxel);
        (gl.glDrawElementsInstanced)(GL_TRIANGLES, 36, GL_UNSIGNED_SHORT, std::ptr::null(), self.instances.len() as GLsizei);

        // 2. Render sky + floor into hdr_fbo.
        (gl.glBindFramebuffer)(GL_FRAMEBUFFER, self.hdr_fbo);
        (gl.glViewport)(0, 0, w as GLsizei, h as GLsizei);
        (gl.glClear)(GL_DEPTH_BUFFER_BIT);
        (gl.glDisable)(GL_DEPTH_TEST);
        (gl.glDisable)(GL_CULL_FACE);
        (gl.glDisable)(GL_BLEND);
        (gl.glUseProgram)(self.prog_sky);
        set_cam(self.prog_sky);
        (gl.glUniform3f)(uloc(gl, self.prog_sky, b"uAccent\0"), th.accent[0], th.accent[1], th.accent[2]);
        (gl.glUniform3f)(uloc(gl, self.prog_sky, b"uBg\0"), th.background[0], th.background[1], th.background[2]);
        (gl.glActiveTexture)(GL_TEXTURE0);
        (gl.glBindTexture)(GL_TEXTURE_2D, self.tex_shadow);
        (gl.glUniform1i)(uloc(gl, self.prog_sky, b"uShadow\0"), 0);
        (gl.glBindVertexArray)(self.vao_empty);
        (gl.glDrawArrays)(GL_TRIANGLES, 0, 3);

        // 3. Additive stars + shooting star in sky.
        self.particles.clear();
        for st in &self.stars {
            let tw = 0.55 + 0.45 * (t * st.speed + st.phase).sin();
            let tint = if st.tint < 0.2 { th.cyan } else if st.tint < 0.35 { th.magenta } else { WHITE };
            let c = scale(lerp(WHITE, tint, 0.6), st.bright * tw * 1.1);
            let em = if st.bright > 0.5 { 1.5 } else { 0.0 };
            let sz = if st.bright > 0.5 { 2.2 * pt_scale } else { 1.4 * pt_scale };
            self.particles.push(ParticleVertex {
                pos_size: [st.dir.x, st.dir.y, st.dir.z, sz],
                color_emit: [c[0], c[1], c[2], em],
            });
        }
        let period = 9.0;
        let mn = (t / period).floor();
        let lt = t - mn * period;
        if lt < 1.2 {
            let h = |k: f32| ((mn * 12.9898 + k * 78.233).sin() * 43758.547).fract().abs();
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
                let c = lerp(scale(WHITE, b), scale(th.cyan, b), k as f32 / 24.0);
                self.particles.push(ParticleVertex {
                    pos_size: [dir.x, dir.y, dir.z, (2.4 - k as f32 * 0.05) * pt_scale],
                    color_emit: [c[0], c[1], c[2], 1.2],
                });
            }
        }
        (gl.glEnable)(GL_BLEND);
        (gl.glBlendFunc)(GL_ONE, GL_ONE);
        (gl.glUseProgram)(self.prog_part);
        set_cam(self.prog_part);
        (gl.glUniform1f)(uloc(gl, self.prog_part, b"uSkyMode\0"), 1.0);
        (gl.glUniform1f)(uloc(gl, self.prog_part, b"uSkyOnly\0"), 1.0);
        (gl.glBindVertexArray)(self.vao_part);
        (gl.glBindBuffer)(GL_ARRAY_BUFFER, self.vbo_part);
        (gl.glBufferSubData)(
            GL_ARRAY_BUFFER, 0,
            (self.particles.len() * std::mem::size_of::<ParticleVertex>()) as GLsizeiptr,
            self.particles.as_ptr() as *const c_void,
        );
        (gl.glDrawArrays)(GL_POINTS, 0, self.particles.len() as GLsizei);

        // 4. Blend floor reflections into hdr_fbo.
        (gl.glBlendFunc)(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
        (gl.glUseProgram)(self.prog_refl);
        (gl.glUniform2f)(uloc(gl, self.prog_refl, b"uSize\0"), wf, hf);
        (gl.glUniform3f)(uloc(gl, self.prog_refl, b"uCamPos\0"), cam.pos.x, cam.pos.y, cam.pos.z);
        (gl.glUniform3f)(uloc(gl, self.prog_refl, b"uCamUp\0"), cam.up.x, cam.up.y, cam.up.z);
        (gl.glUniform3f)(uloc(gl, self.prog_refl, b"uCamFwd\0"), cam.fwd.x, cam.fwd.y, cam.fwd.z);
        (gl.glUniform3f)(uloc(gl, self.prog_refl, b"uCamProj\0"), cam.f, cam.cx, cam.cy);
        (gl.glActiveTexture)(GL_TEXTURE0);
        (gl.glBindTexture)(GL_TEXTURE_2D, self.refl_col);
        (gl.glUniform1i)(uloc(gl, self.prog_refl, b"uReflCol\0"), 0);
        (gl.glActiveTexture)(GL_TEXTURE1);
        (gl.glBindTexture)(GL_TEXTURE_2D, self.refl_emit);
        (gl.glUniform1i)(uloc(gl, self.prog_refl, b"uReflEmit\0"), 1);
        (gl.glBindVertexArray)(self.vao_empty);
        (gl.glDrawArrays)(GL_TRIANGLES, 0, 3);

        // 5. Main voxel pass into hdr_fbo (with depth test & back-face culling).
        (gl.glDisable)(GL_BLEND);
        (gl.glEnable)(GL_DEPTH_TEST);
        (gl.glDepthMask)(GL_TRUE);
        (gl.glEnable)(GL_CULL_FACE);
        (gl.glCullFace)(GL_BACK);
        (gl.glUseProgram)(self.prog_voxel);
        set_cam(self.prog_voxel);
        (gl.glUniform3f)(uloc(gl, self.prog_voxel, b"uLight\0"), self.light.x, self.light.y, self.light.z);
        (gl.glUniform1f)(uloc(gl, self.prog_voxel, b"uMirror\0"), 0.0);
        (gl.glUniform1f)(uloc(gl, self.prog_voxel, b"uOutlines\0"), outlines);
        (gl.glBindVertexArray)(self.vao_voxel);
        (gl.glDrawElementsInstanced)(GL_TRIANGLES, 36, GL_UNSIGNED_SHORT, std::ptr::null(), self.instances.len() as GLsizei);

        // 6. Floating dust motes (depth-tested against voxels, additive).
        self.particles.clear();
        let mc = lerp(th.accent, WHITE, 0.5);
        for m in &self.motes {
            let y = (m.base.y + t * 0.8).rem_euclid(50.0);
            let p = v3(m.base.x + (t * 0.3 + m.phase).sin() * 2.0, y, m.base.z + (t * 0.23 + m.phase).cos() * 2.0);
            let vz = (p - cam.pos).dot(cam.fwd);
            if vz < 1.0 {
                continue;
            }
            let edge = smoothstep(0.0, 6.0, y) * smoothstep(50.0, 44.0, y);
            let b = (0.35 + 0.25 * (t * 2.0 + m.phase).sin()) * edge * (60.0 / vz).min(1.0);
            self.particles.push(ParticleVertex {
                pos_size: [p.x, p.y, p.z, 2.0 * pt_scale],
                color_emit: [mc[0] * b, mc[1] * b, mc[2] * b, 0.8],
            });
        }
        (gl.glDepthMask)(GL_FALSE);
        (gl.glDisable)(GL_CULL_FACE);
        (gl.glEnable)(GL_BLEND);
        (gl.glBlendFunc)(GL_ONE, GL_ONE);
        (gl.glUseProgram)(self.prog_part);
        set_cam(self.prog_part);
        (gl.glUniform1f)(uloc(gl, self.prog_part, b"uSkyMode\0"), 0.0);
        (gl.glUniform1f)(uloc(gl, self.prog_part, b"uSkyOnly\0"), 0.0);
        (gl.glBindVertexArray)(self.vao_part);
        (gl.glBindBuffer)(GL_ARRAY_BUFFER, self.vbo_part);
        (gl.glBufferSubData)(
            GL_ARRAY_BUFFER, 0,
            (self.particles.len() * std::mem::size_of::<ParticleVertex>()) as GLsizeiptr,
            self.particles.as_ptr() as *const c_void,
        );
        (gl.glDrawArrays)(GL_POINTS, 0, self.particles.len() as GLsizei);

        // 7. Bloom downsample + 2x separable 5-tap blur.
        (gl.glDisable)(GL_DEPTH_TEST);
        (gl.glDisable)(GL_BLEND);
        (gl.glBindVertexArray)(self.vao_empty);
        (gl.glViewport)(0, 0, self.bw as GLsizei, self.bh as GLsizei);

        (gl.glBindFramebuffer)(GL_FRAMEBUFFER, self.bloom_fbo[0]);
        (gl.glUseProgram)(self.prog_down);
        (gl.glActiveTexture)(GL_TEXTURE0);
        (gl.glBindTexture)(GL_TEXTURE_2D, self.hdr_emit);
        (gl.glUniform1i)(uloc(gl, self.prog_down, b"uSrc\0"), 0);
        (gl.glUniform2f)(uloc(gl, self.prog_down, b"uTexel\0"), 1.0 / wf, 1.0 / hf);
        (gl.glDrawArrays)(GL_TRIANGLES, 0, 3);

        (gl.glUseProgram)(self.prog_blur);
        (gl.glUniform1i)(uloc(gl, self.prog_blur, b"uSrc\0"), 0);
        let dx = 1.0 / self.bw as f32;
        let dy = 1.0 / self.bh as f32;
        for _ in 0..2 {
            (gl.glBindFramebuffer)(GL_FRAMEBUFFER, self.bloom_fbo[1]);
            (gl.glBindTexture)(GL_TEXTURE_2D, self.bloom_tex[0]);
            (gl.glUniform2f)(uloc(gl, self.prog_blur, b"uDir\0"), dx, 0.0);
            (gl.glDrawArrays)(GL_TRIANGLES, 0, 3);

            (gl.glBindFramebuffer)(GL_FRAMEBUFFER, self.bloom_fbo[0]);
            (gl.glBindTexture)(GL_TEXTURE_2D, self.bloom_tex[1]);
            (gl.glUniform2f)(uloc(gl, self.prog_blur, b"uDir\0"), 0.0, dy);
            (gl.glDrawArrays)(GL_TRIANGLES, 0, 3);
        }

        // 8. Final composite + vignette + tonemap to default EGL backbuffer.
        (gl.glBindFramebuffer)(GL_FRAMEBUFFER, 0);
        (gl.glViewport)(0, 0, w as GLsizei, h as GLsizei);
        (gl.glUseProgram)(self.prog_tone);
        (gl.glActiveTexture)(GL_TEXTURE0);
        (gl.glBindTexture)(GL_TEXTURE_2D, self.hdr_col);
        (gl.glUniform1i)(uloc(gl, self.prog_tone, b"uColor\0"), 0);
        (gl.glActiveTexture)(GL_TEXTURE1);
        (gl.glBindTexture)(GL_TEXTURE_2D, self.bloom_tex[0]);
        (gl.glUniform1i)(uloc(gl, self.prog_tone, b"uBloom\0"), 1);
        (gl.glDrawArrays)(GL_TRIANGLES, 0, 3);
        (gl.glDepthMask)(GL_TRUE);
        Ok(())
    }
}

impl Drop for GpuRenderer {
    fn drop(&mut self) {
        unsafe {
            self.destroy_fbos();
            (self.gl.glDeleteTextures)(1, &self.tex_shadow);
            (self.gl.glDeleteVertexArrays)(1, &self.vao_empty);
            (self.gl.glDeleteVertexArrays)(1, &self.vao_voxel);
            (self.gl.glDeleteBuffers)(1, &self.vbo_cube);
            (self.gl.glDeleteBuffers)(1, &self.ebo_cube);
            (self.gl.glDeleteBuffers)(1, &self.vbo_inst);
            (self.gl.glDeleteVertexArrays)(1, &self.vao_part);
            (self.gl.glDeleteBuffers)(1, &self.vbo_part);
            for p in [self.prog_sky, self.prog_voxel, self.prog_refl, self.prog_part, self.prog_down, self.prog_blur, self.prog_tone] {
                (self.gl.glDeleteProgram)(p);
            }
        }
    }
}

// ---- Wayland EGL Multi-Monitor Host ----

struct EglOutput {
    global_name: u32,
    output: *mut WlProxy,
    surface: *mut WlProxy,
    layer_surface: *mut WlProxy,
    viewport: *mut WlProxy,
    frac_scale: *mut WlProxy,
    frame_cb: *mut WlProxy,
    egl_window: *mut WlEglWindow,
    egl_surface: EGLSurface,
    logical_w: u32,
    logical_h: u32,
    scale120: u32,
    phys_w: usize,
    phys_h: usize,
    configured: bool,
    frame_ready: bool,
    needs_resize: bool,
    closed: bool,
}

struct HostState {
    wl: WlLib,
    egl: EglLib,
    egl_dpy: EGLDisplay,
    egl_ctx: EGLContext,
    compositor: *mut WlProxy,
    layer_shell: *mut WlProxy,
    viewporter: *mut WlProxy,
    frac_mgr: *mut WlProxy,
    seat: *mut WlProxy,
    pointer: *mut WlProxy,
    keyboard: *mut WlProxy,
    touch: *mut WlProxy,
    outputs: Vec<EglOutput>,
    pending_outputs: Vec<(u32, *mut WlProxy)>,
    pointer_origin: Option<(f32, f32)>,
    kb_entered: bool,
    kb_left_at: Option<Instant>,
    screensaver: bool,
    max_width: Option<usize>,
    started: Instant,
    quit_reason: &'static str,
    skip_act: bool,
    next_palette: bool,
}

fn compute_phys_size(logical_w: u32, logical_h: u32, scale120: u32, max_w: Option<usize>) -> (usize, usize) {
    let mut pw = ((logical_w as u64 * scale120 as u64 + 60) / 120).max(64) as usize;
    let mut ph = ((logical_h as u64 * scale120 as u64 + 60) / 120).max(64) as usize;
    if let Some(cap) = max_w {
        if cap > 0 && pw.max(ph) > cap {
            let s = cap as f32 / pw.max(ph) as f32;
            pw = ((pw as f32 * s).round() as usize).max(64);
            ph = ((ph as f32 * s).round() as usize).max(64);
        }
    }
    (pw, ph)
}

impl HostState {
    unsafe fn marshal(&self, proxy: *mut WlProxy, op: u32, iface: *const WlInterface, ver: u32, flags: u32, args: &mut [WlArg]) -> *mut WlProxy {
        let ptr = if args.is_empty() { std::ptr::null_mut() } else { args.as_mut_ptr() };
        (self.wl.wl_proxy_marshal_array_flags)(proxy, op, iface, ver, flags, ptr)
    }

    unsafe fn create_output_surface(&mut self, global_name: u32, output: *mut WlProxy, state_ptr: *mut HostState) {
        if self.compositor.is_null() || self.layer_shell.is_null() {
            self.pending_outputs.push((global_name, output));
            return;
        }
        let comp_ver = (self.wl.wl_proxy_get_version)(self.compositor);
        let mut a = [WlArg { n: 0 }];
        let surface = self.marshal(self.compositor, 0, self.wl.iface_surface, comp_ver, 0, &mut a);

        let viewport = if !self.viewporter.is_null() {
            let mut va = [WlArg { n: 0 }, WlArg { o: surface as *mut c_void }];
            self.marshal(self.viewporter, 1, &WP_VIEWPORT_INTERFACE, 1, 0, &mut va)
        } else {
            std::ptr::null_mut()
        };

        let frac_scale = if !self.frac_mgr.is_null() {
            let mut fa = [WlArg { n: 0 }, WlArg { o: surface as *mut c_void }];
            let fs = self.marshal(self.frac_mgr, 1, &WP_FRACTIONAL_SCALE_V1_INTERFACE, 1, 0, &mut fa);
            (self.wl.wl_proxy_add_dispatcher)(fs, disp_frac_scale, state_ptr as *const c_void, surface as *mut c_void);
            fs
        } else {
            std::ptr::null_mut()
        };

        let ls_ver = (self.wl.wl_proxy_get_version)(self.layer_shell);
        let ns = b"org.omarchy.screensaver\0".as_ptr() as *const c_char;
        let mut la = [
            WlArg { n: 0 },
            WlArg { o: surface as *mut c_void },
            WlArg { o: output as *mut c_void },
            WlArg { u: LAYER_OVERLAY },
            WlArg { s: ns },
        ];
        let layer_surface = self.marshal(self.layer_shell, 0, &ZWLR_LAYER_SURFACE_V1_INTERFACE, ls_ver, 0, &mut la);
        (self.wl.wl_proxy_add_dispatcher)(layer_surface, disp_layer_surface, state_ptr as *const c_void, surface as *mut c_void);

        self.marshal(layer_surface, 1, std::ptr::null(), ls_ver, 0, &mut [WlArg { u: ANCHOR_ALL }]);
        self.marshal(layer_surface, 0, std::ptr::null(), ls_ver, 0, &mut [WlArg { u: 0 }, WlArg { u: 0 }]);
        self.marshal(layer_surface, 2, std::ptr::null(), ls_ver, 0, &mut [WlArg { i: -1 }]);
        self.marshal(layer_surface, 4, std::ptr::null(), ls_ver, 0, &mut [WlArg { u: KB_INTERACTIVITY_EXCLUSIVE }]);
        self.marshal(surface, 6, std::ptr::null(), comp_ver, 0, &mut []);

        self.outputs.push(EglOutput {
            global_name,
            output,
            surface,
            layer_surface,
            viewport,
            frac_scale,
            frame_cb: std::ptr::null_mut(),
            egl_window: std::ptr::null_mut(),
            egl_surface: std::ptr::null_mut(),
            logical_w: 0,
            logical_h: 0,
            scale120: 120,
            phys_w: 0,
            phys_h: 0,
            configured: false,
            frame_ready: false,
            needs_resize: false,
            closed: false,
        });
    }

    unsafe fn destroy_output(&mut self, o: &mut EglOutput) {
        if !o.frame_cb.is_null() {
            (self.wl.wl_proxy_destroy)(o.frame_cb);
            o.frame_cb = std::ptr::null_mut();
        }
        if !o.egl_surface.is_null() {
            (self.egl.eglMakeCurrent)(self.egl_dpy, std::ptr::null_mut(), std::ptr::null_mut(), self.egl_ctx);
            (self.egl.eglDestroySurface)(self.egl_dpy, o.egl_surface);
            o.egl_surface = std::ptr::null_mut();
        }
        if !o.egl_window.is_null() {
            (self.wl.wl_egl_window_destroy)(o.egl_window);
            o.egl_window = std::ptr::null_mut();
        }
        if !o.frac_scale.is_null() {
            self.marshal(o.frac_scale, 0, std::ptr::null(), 1, WL_MARSHAL_FLAG_DESTROY, &mut []);
            o.frac_scale = std::ptr::null_mut();
        }
        if !o.viewport.is_null() {
            self.marshal(o.viewport, 0, std::ptr::null(), 1, WL_MARSHAL_FLAG_DESTROY, &mut []);
            o.viewport = std::ptr::null_mut();
        }
        if !o.layer_surface.is_null() {
            let v = (self.wl.wl_proxy_get_version)(o.layer_surface);
            self.marshal(o.layer_surface, 7, std::ptr::null(), v, WL_MARSHAL_FLAG_DESTROY, &mut []);
            o.layer_surface = std::ptr::null_mut();
        }
        if !o.surface.is_null() {
            let v = (self.wl.wl_proxy_get_version)(o.surface);
            self.marshal(o.surface, 0, std::ptr::null(), v, WL_MARSHAL_FLAG_DESTROY, &mut []);
            o.surface = std::ptr::null_mut();
        }
        if !o.output.is_null() {
            (self.wl.wl_proxy_destroy)(o.output);
            o.output = std::ptr::null_mut();
        }
    }

    unsafe fn set_opaque_region(&self, surface: *mut WlProxy, w: i32, h: i32) {
        if self.compositor.is_null() {
            return;
        }
        let v = (self.wl.wl_proxy_get_version)(self.compositor);
        let reg = self.marshal(self.compositor, 1, self.wl.iface_region, v, 0, &mut [WlArg { n: 0 }]);
        self.marshal(reg, 1, std::ptr::null(), v, 0, &mut [WlArg { i: 0 }, WlArg { i: 0 }, WlArg { i: w }, WlArg { i: h }]);
        self.marshal(surface, 4, std::ptr::null(), v, 0, &mut [WlArg { o: reg as *mut c_void }]);
        self.marshal(reg, 0, std::ptr::null(), v, WL_MARSHAL_FLAG_DESTROY, &mut []);
    }

    unsafe fn request_frame(&mut self, idx: usize, state_ptr: *mut HostState) {
        let surf = self.outputs[idx].surface;
        let v = (self.wl.wl_proxy_get_version)(surf);
        let cb = self.marshal(surf, 3, self.wl.iface_callback, v, 0, &mut [WlArg { n: 0 }]);
        (self.wl.wl_proxy_add_dispatcher)(cb, disp_frame_cb, state_ptr as *const c_void, surf as *mut c_void);
        self.outputs[idx].frame_cb = cb;
        self.outputs[idx].frame_ready = false;
    }
}

unsafe extern "C" fn disp_registry(data: *const c_void, target: *mut c_void, opcode: u32, _: *const WlMessage, args: *mut WlArg) -> c_int {
    let st = &mut *(data as *mut HostState);
    let reg = target as *mut WlProxy;
    if opcode == 0 {
        let name = (*args.add(0)).u;
        let iface_ptr = (*args.add(1)).s;
        let ver = (*args.add(2)).u;
        let iface = CStr::from_ptr(iface_ptr).to_str().unwrap_or("");
        let bind = |wl_iface: *const WlInterface, bind_ver: u32| -> *mut WlProxy {
            let mut a = [WlArg { u: name }, WlArg { s: (*wl_iface).name }, WlArg { u: bind_ver }, WlArg { n: 0 }];
            st.marshal(reg, 0, wl_iface, bind_ver, 0, &mut a)
        };
        match iface {
            "wl_compositor" if st.compositor.is_null() => {
                st.compositor = bind(st.wl.iface_compositor, ver.min(4));
            }
            "zwlr_layer_shell_v1" if st.layer_shell.is_null() => {
                st.layer_shell = bind(&ZWLR_LAYER_SHELL_V1_INTERFACE, ver.min(4));
            }
            "wp_viewporter" if st.viewporter.is_null() => {
                st.viewporter = bind(&WP_VIEWPORTER_INTERFACE, 1);
            }
            "wp_fractional_scale_manager_v1" if st.frac_mgr.is_null() => {
                st.frac_mgr = bind(&WP_FRACTIONAL_SCALE_MANAGER_V1_INTERFACE, 1);
            }
            "wl_seat" if st.seat.is_null() => {
                let s = bind(st.wl.iface_seat, ver.min(5));
                (st.wl.wl_proxy_add_dispatcher)(s, disp_seat, data, std::ptr::null_mut());
                st.seat = s;
            }
            "wl_output" => {
                let out = bind(st.wl.iface_output, ver.min(4));
                st.create_output_surface(name, out, data as *mut HostState);
            }
            _ => {}
        }
    } else if opcode == 1 {
        let name = (*args.add(0)).u;
        if let Some(o) = st.outputs.iter_mut().find(|o| o.global_name == name) {
            o.closed = true;
        }
    }
    0
}

unsafe extern "C" fn disp_frac_scale(data: *const c_void, target: *mut c_void, opcode: u32, _: *const WlMessage, args: *mut WlArg) -> c_int {
    if opcode == 0 {
        let st = &mut *(data as *mut HostState);
        let scale120 = (*args.add(0)).u.max(60);
        if let Some(o) = st.outputs.iter_mut().find(|o| o.frac_scale == target as *mut WlProxy) {
            if o.scale120 != scale120 {
                o.scale120 = scale120;
                if o.configured {
                    o.needs_resize = true;
                }
            }
        }
    }
    0
}

unsafe extern "C" fn disp_layer_surface(data: *const c_void, target: *mut c_void, opcode: u32, _: *const WlMessage, args: *mut WlArg) -> c_int {
    let st = &mut *(data as *mut HostState);
    let ls = target as *mut WlProxy;
    if opcode == 0 {
        let serial = (*args.add(0)).u;
        let w = (*args.add(1)).u;
        let h = (*args.add(2)).u;
        let v = (st.wl.wl_proxy_get_version)(ls);
        st.marshal(ls, 6, std::ptr::null(), v, 0, &mut [WlArg { u: serial }]);
        if let Some(o) = st.outputs.iter_mut().find(|o| o.layer_surface == ls) {
            if w > 0 && h > 0 && (w != o.logical_w || h != o.logical_h || !o.configured) {
                o.logical_w = w;
                o.logical_h = h;
                o.needs_resize = true;
            }
            o.configured = true;
            o.frame_ready = true;
        }
    } else if opcode == 1 {
        if let Some(o) = st.outputs.iter_mut().find(|o| o.layer_surface == ls) {
            o.closed = true;
        }
    }
    0
}

unsafe extern "C" fn disp_frame_cb(data: *const c_void, target: *mut c_void, opcode: u32, _: *const WlMessage, _: *mut WlArg) -> c_int {
    if opcode == 0 {
        let st = &mut *(data as *mut HostState);
        let cb = target as *mut WlProxy;
        if let Some(o) = st.outputs.iter_mut().find(|o| o.frame_cb == cb) {
            o.frame_cb = std::ptr::null_mut();
            o.frame_ready = true;
        }
        (st.wl.wl_proxy_destroy)(cb);
    }
    0
}

unsafe extern "C" fn disp_seat(data: *const c_void, target: *mut c_void, opcode: u32, _: *const WlMessage, args: *mut WlArg) -> c_int {
    if opcode != 0 {
        return 0;
    }
    let st = &mut *(data as *mut HostState);
    let seat = target as *mut WlProxy;
    let ver = (st.wl.wl_proxy_get_version)(seat);
    let caps = (*args.add(0)).u;
    if caps & SEAT_CAP_POINTER != 0 && st.pointer.is_null() {
        let p = st.marshal(seat, 0, st.wl.iface_pointer, ver, 0, &mut [WlArg { n: 0 }]);
        (st.wl.wl_proxy_add_dispatcher)(p, disp_pointer, data, std::ptr::null_mut());
        st.pointer = p;
    }
    if caps & SEAT_CAP_KEYBOARD != 0 && st.keyboard.is_null() {
        let k = st.marshal(seat, 1, st.wl.iface_keyboard, ver, 0, &mut [WlArg { n: 0 }]);
        (st.wl.wl_proxy_add_dispatcher)(k, disp_keyboard, data, std::ptr::null_mut());
        st.keyboard = k;
    }
    if caps & SEAT_CAP_TOUCH != 0 && st.touch.is_null() {
        let t = st.marshal(seat, 2, st.wl.iface_touch, ver, 0, &mut [WlArg { n: 0 }]);
        (st.wl.wl_proxy_add_dispatcher)(t, disp_touch, data, std::ptr::null_mut());
        st.touch = t;
    }
    0
}

unsafe extern "C" fn disp_pointer(data: *const c_void, target: *mut c_void, opcode: u32, _: *const WlMessage, args: *mut WlArg) -> c_int {
    let st = &mut *(data as *mut HostState);
    let ptr = target as *mut WlProxy;
    let grace_over = st.started.elapsed() >= Duration::from_millis(400);
    match opcode {
        0 => {
            // enter(serial, surface, x, y): hide cursor immediately & record entry pos.
            let serial = (*args.add(0)).u;
            let x = (*args.add(2)).f as f32 / 256.0;
            let y = (*args.add(3)).f as f32 / 256.0;
            let v = (st.wl.wl_proxy_get_version)(ptr);
            st.marshal(ptr, 0, std::ptr::null(), v, 0, &mut [
                WlArg { u: serial },
                WlArg { o: std::ptr::null_mut() },
                WlArg { i: 0 },
                WlArg { i: 0 },
            ]);
            st.pointer_origin = Some((x, y));
        }
        2 => {
            // motion(time, x, y)
            let x = (*args.add(1)).f as f32 / 256.0;
            let y = (*args.add(2)).f as f32 / 256.0;
            if let Some((ox, oy)) = st.pointer_origin {
                if grace_over && st.screensaver {
                    let dx = x - ox;
                    let dy = y - oy;
                    if dx * dx + dy * dy > 16.0 {
                        st.quit_reason = "pointer motion";
                        QUIT.store(true, Ordering::SeqCst);
                    }
                }
            } else {
                st.pointer_origin = Some((x, y));
            }
        }
        3 => {
            // button(serial, time, button, state)
            let state = (*args.add(3)).u;
            if state == 1 && grace_over {
                st.quit_reason = "pointer button";
                QUIT.store(true, Ordering::SeqCst);
            }
        }
        4 => {
            if grace_over && st.screensaver {
                st.quit_reason = "pointer scroll";
                QUIT.store(true, Ordering::SeqCst);
            }
        }
        _ => {}
    }
    0
}

unsafe extern "C" fn disp_keyboard(data: *const c_void, _: *mut c_void, opcode: u32, _: *const WlMessage, args: *mut WlArg) -> c_int {
    let st = &mut *(data as *mut HostState);
    let grace_over = st.started.elapsed() >= Duration::from_millis(400);
    match opcode {
        0 => {
            // keymap(format, fd, size): always close fd to avoid leaking.
            let fd = (*args.add(1)).h;
            if fd >= 0 {
                close(fd);
            }
        }
        1 => {
            st.kb_entered = true;
            st.kb_left_at = None;
        }
        2 => {
            if st.kb_entered && grace_over && st.screensaver {
                st.kb_left_at = Some(Instant::now());
            }
        }
        3 => {
            let key = (*args.add(2)).u;
            let state = (*args.add(3)).u;
            if state == 1 && st.started.elapsed() >= Duration::from_millis(200) {
                if !st.screensaver && key == KEY_N {
                    st.skip_act = true;
                } else if !st.screensaver && key == KEY_P {
                    st.next_palette = true;
                } else {
                    st.quit_reason = "key";
                    QUIT.store(true, Ordering::SeqCst);
                }
            }
        }
        _ => {}
    }
    0
}

unsafe extern "C" fn disp_touch(data: *const c_void, _: *mut c_void, opcode: u32, _: *const WlMessage, _: *mut WlArg) -> c_int {
    let st = &mut *(data as *mut HostState);
    if opcode == 0 && st.started.elapsed() >= Duration::from_millis(400) {
        st.quit_reason = "touch";
        QUIT.store(true, Ordering::SeqCst);
    }
    0
}

/// Returns true if Omarchy flagged this session as software-rendered (e.g. VM / no GPU).
fn omarchy_software_rendering() -> bool {
    let (Ok(rt), Ok(sig)) = (std::env::var("XDG_RUNTIME_DIR"), std::env::var("HYPRLAND_INSTANCE_SIGNATURE")) else {
        return false;
    };
    PathBuf::from(rt).join("hypr").join(sig).join("omarchy-software-rendering").exists()
}

pub fn run(opts: &GpuOpts, mut scene: Scene) -> Result<(), GpuError> {
    if !opts.allow_software_gl && omarchy_software_rendering() {
        return Err(GpuError::Fallback("Omarchy software-rendering mode active".into()));
    }

    let wl = WlLib::load().map_err(GpuError::Fallback)?;
    let egl = EglLib::load().map_err(GpuError::Fallback)?;
    let gl = GlLib::load().map_err(GpuError::Fallback)?;

    crate::term::install_signal_handlers();

    let _lock = if opts.screensaver {
        match InstanceLock::try_acquire() {
            Some(l) => Some(l),
            None => return Ok(()),
        }
    } else {
        None
    };

    unsafe {
        let wl_dpy = (wl.wl_display_connect)(std::ptr::null());
        if wl_dpy.is_null() {
            return Err(GpuError::Fatal("failed to connect to Wayland display".into()));
        }

        let egl_dpy = (egl.eglGetDisplay)(wl_dpy as *mut c_void);
        if egl_dpy.is_null() {
            (wl.wl_display_disconnect)(wl_dpy);
            return Err(GpuError::Fallback("eglGetDisplay failed".into()));
        }
        let (mut maj, mut min) = (0, 0);
        if (egl.eglInitialize)(egl_dpy, &mut maj, &mut min) == 0 {
            (wl.wl_display_disconnect)(wl_dpy);
            return Err(GpuError::Fallback("eglInitialize failed".into()));
        }
        (egl.eglBindAPI)(EGL_OPENGL_ES_API);
        let cfg_attrs = [
            EGL_SURFACE_TYPE, EGL_WINDOW_BIT,
            EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT,
            EGL_RED_SIZE, 8,
            EGL_GREEN_SIZE, 8,
            EGL_BLUE_SIZE, 8,
            EGL_NONE,
        ];
        let mut egl_cfg: EGLConfig = std::ptr::null_mut();
        let mut n_cfg = 0;
        if (egl.eglChooseConfig)(egl_dpy, cfg_attrs.as_ptr(), &mut egl_cfg, 1, &mut n_cfg) == 0 || n_cfg == 0 {
            (egl.eglTerminate)(egl_dpy);
            (wl.wl_display_disconnect)(wl_dpy);
            return Err(GpuError::Fallback("no suitable EGL ES3 config".into()));
        }
        let ctx_attrs = [EGL_CONTEXT_MAJOR_VERSION, 3, EGL_CONTEXT_MINOR_VERSION, 0, EGL_NONE];
        let egl_ctx = (egl.eglCreateContext)(egl_dpy, egl_cfg, std::ptr::null_mut(), ctx_attrs.as_ptr());
        if egl_ctx.is_null() {
            (egl.eglTerminate)(egl_dpy);
            (wl.wl_display_disconnect)(wl_dpy);
            return Err(GpuError::Fallback("eglCreateContext(GLES 3.0) failed".into()));
        }
        if (egl.eglMakeCurrent)(egl_dpy, std::ptr::null_mut(), std::ptr::null_mut(), egl_ctx) == 0 {
            (egl.eglDestroyContext)(egl_dpy, egl_ctx);
            (egl.eglTerminate)(egl_dpy);
            (wl.wl_display_disconnect)(wl_dpy);
            return Err(GpuError::Fallback("surfaceless eglMakeCurrent failed".into()));
        }

        let r_ptr = (gl.glGetString)(GL_RENDERER);
        let gl_renderer_name = if r_ptr.is_null() {
            String::new()
        } else {
            CStr::from_ptr(r_ptr as *const c_char).to_string_lossy().into_owned()
        };
        let lower = gl_renderer_name.to_ascii_lowercase();
        if !opts.allow_software_gl && (lower.contains("llvmpipe") || lower.contains("softpipe") || lower.contains("swrast")) {
            (egl.eglMakeCurrent)(egl_dpy, std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut());
            (egl.eglDestroyContext)(egl_dpy, egl_ctx);
            (egl.eglTerminate)(egl_dpy);
            (wl.wl_display_disconnect)(wl_dpy);
            return Err(GpuError::Fallback(format!("software GL renderer detected ({gl_renderer_name})")));
        }

        let mut gpu = match GpuRenderer::new(gl, opts.seed) {
            Ok(g) => g,
            Err(e) => {
                (egl.eglMakeCurrent)(egl_dpy, std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut());
                (egl.eglDestroyContext)(egl_dpy, egl_ctx);
                (egl.eglTerminate)(egl_dpy);
                (wl.wl_display_disconnect)(wl_dpy);
                return Err(GpuError::Fallback(e));
            }
        };

        let started = Instant::now();
        let mut host = Box::new(HostState {
            wl,
            egl,
            egl_dpy,
            egl_ctx,
            compositor: std::ptr::null_mut(),
            layer_shell: std::ptr::null_mut(),
            viewporter: std::ptr::null_mut(),
            frac_mgr: std::ptr::null_mut(),
            seat: std::ptr::null_mut(),
            pointer: std::ptr::null_mut(),
            keyboard: std::ptr::null_mut(),
            touch: std::ptr::null_mut(),
            outputs: Vec::new(),
            pending_outputs: Vec::new(),
            pointer_origin: None,
            kb_entered: false,
            kb_left_at: None,
            screensaver: opts.screensaver,
            max_width: opts.max_width,
            started,
            quit_reason: "signal",
            skip_act: false,
            next_palette: false,
        });
        let host_ptr: *mut HostState = &mut *host;

        // Bind wl_registry and discover globals.
        let mut reg_arg = [WlArg { n: 0 }];
        let registry = (host.wl.wl_proxy_marshal_array_flags)(
            wl_dpy as *mut WlProxy, 1, host.wl.iface_registry, 1, 0, reg_arg.as_mut_ptr(),
        );
        (host.wl.wl_proxy_add_dispatcher)(registry, disp_registry, host_ptr as *const c_void, std::ptr::null_mut());

        // Roundtrip 1: discover globals.
        (host.wl.wl_display_roundtrip)(wl_dpy);
        if host.compositor.is_null() || host.layer_shell.is_null() {
            drop(gpu);
            (host.wl.wl_proxy_destroy)(registry);
            (host.egl.eglMakeCurrent)(egl_dpy, std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut());
            (host.egl.eglDestroyContext)(egl_dpy, egl_ctx);
            (host.egl.eglTerminate)(egl_dpy);
            (host.wl.wl_display_disconnect)(wl_dpy);
            return Err(GpuError::Fatal("compositor missing wl_compositor or zwlr_layer_shell_v1".into()));
        }

        let pending = std::mem::take(&mut host.pending_outputs);
        for (gname, out) in pending {
            host.create_output_surface(gname, out, host_ptr);
        }
        if host.outputs.is_empty() {
            host.create_output_surface(0, std::ptr::null_mut(), host_ptr);
        }

        // Roundtrip 2: receive seat caps, preferred_scale, and configure events.
        (host.wl.wl_display_roundtrip)(wl_dpy);

        let locked_flag = Arc::new(AtomicBool::new(false));
        if opts.screensaver {
            let lf = locked_flag.clone();
            std::thread::spawn(move || {
                while !QUIT.load(Ordering::SeqCst) {
                    std::thread::sleep(Duration::from_millis(500));
                    if QUIT.load(Ordering::SeqCst) {
                        break;
                    }
                    if let Ok(out) = Command::new("omarchy-shell").args(["lock", "isLocked"]).output() {
                        if out.status.success() && String::from_utf8_lossy(&out.stdout).trim() == "true" {
                            lf.store(true, Ordering::SeqCst);
                            QUIT.store(true, Ordering::SeqCst);
                            break;
                        }
                    }
                }
            });
        }

        let wl_fd = (host.wl.wl_display_get_fd)(wl_dpy);
        let frame_period = Duration::from_secs_f32(1.0 / opts.fps.max(1.0));
        let mut last_tick = Instant::now();
        let mut next_frame_at = Instant::now();
        let mut frames = 0u64;
        let mut busy_render = Duration::ZERO;

        while !QUIT.load(Ordering::SeqCst) {
            if opts.duration.is_some_and(|d| started.elapsed().as_secs_f32() >= d) {
                host.quit_reason = "duration";
                break;
            }

            if (host.wl.wl_display_dispatch_pending)(wl_dpy) < 0 {
                host.quit_reason = "compositor disconnected";
                break;
            }
            if host.kb_left_at.is_some_and(|t| t.elapsed() >= Duration::from_millis(200)) {
                host.quit_reason = "focus lost";
                QUIT.store(true, Ordering::SeqCst);
            }
            if QUIT.load(Ordering::SeqCst) {
                break;
            }

            // Reap any closed outputs.
            let mut i = 0;
            while i < host.outputs.len() {
                if host.outputs[i].closed {
                    let mut o = host.outputs.remove(i);
                    host.destroy_output(&mut o);
                } else {
                    i += 1;
                }
            }
            if host.outputs.is_empty() {
                host.quit_reason = "surface closed";
                break;
            }

            if host.skip_act {
                host.skip_act = false;
                scene.skip_act();
            }
            if host.next_palette {
                host.next_palette = false;
                scene.next_palette();
            }

            // Apply any pending configure / fractional-scale resizes.
            for idx in 0..host.outputs.len() {
                if host.outputs[idx].configured && host.outputs[idx].needs_resize {
                    let (lw, lh, s120) = (host.outputs[idx].logical_w, host.outputs[idx].logical_h, host.outputs[idx].scale120);
                    let (pw, ph) = compute_phys_size(lw, lh, s120, host.max_width);
                    host.outputs[idx].phys_w = pw;
                    host.outputs[idx].phys_h = ph;
                    host.outputs[idx].needs_resize = false;

                    if !host.outputs[idx].viewport.is_null() {
                        let vp = host.outputs[idx].viewport;
                        host.marshal(vp, 2, std::ptr::null(), 1, 0, &mut [WlArg { i: lw as i32 }, WlArg { i: lh as i32 }]);
                    }
                    let surf = host.outputs[idx].surface;
                    host.set_opaque_region(surf, lw as i32, lh as i32);

                    if host.outputs[idx].egl_window.is_null() {
                        let ewin = (host.wl.wl_egl_window_create)(surf, pw as c_int, ph as c_int);
                        let esurf = (host.egl.eglCreateWindowSurface)(egl_dpy, egl_cfg, ewin as *mut c_void, std::ptr::null());
                        host.outputs[idx].egl_window = ewin;
                        host.outputs[idx].egl_surface = esurf;
                    } else {
                        (host.wl.wl_egl_window_resize)(host.outputs[idx].egl_window, pw as c_int, ph as c_int, 0, 0);
                    }
                }
            }

            let now = Instant::now();
            let any_ready = host.outputs.iter().any(|o| o.configured && o.frame_ready && !o.egl_surface.is_null());
            if any_ready && now >= next_frame_at {
                let t0 = Instant::now();
                let dt = last_tick.elapsed().as_secs_f32().min(0.1);
                last_tick = t0;
                scene.update(dt);

                let mut uploaded = false;
                for idx in 0..host.outputs.len() {
                    if !host.outputs[idx].configured || !host.outputs[idx].frame_ready || host.outputs[idx].egl_surface.is_null() {
                        continue;
                    }
                    let esurf = host.outputs[idx].egl_surface;
                    let (pw, ph) = (host.outputs[idx].phys_w, host.outputs[idx].phys_h);
                    if (host.egl.eglMakeCurrent)(egl_dpy, esurf, esurf, egl_ctx) == 0 {
                        continue;
                    }
                    (host.egl.eglSwapInterval)(egl_dpy, 0);
                    if !uploaded {
                        gpu.upload_scene(&scene);
                        uploaded = true;
                    }
                    if let Err(e) = gpu.render(&scene, pw, ph) {
                        eprintln!("eld-voxels gpu render error: {e}");
                        QUIT.store(true, Ordering::SeqCst);
                        break;
                    }
                    host.request_frame(idx, host_ptr);
                    (host.egl.eglSwapBuffers)(egl_dpy, esurf);
                }
                (host.wl.wl_display_flush)(wl_dpy);
                busy_render += t0.elapsed();
                frames += 1;

                next_frame_at += frame_period;
                let after = Instant::now();
                if next_frame_at < after {
                    next_frame_at = after;
                }
            } else {
                let wait_ms = if any_ready {
                    next_frame_at.saturating_duration_since(now).as_millis().clamp(1, 50) as c_int
                } else {
                    16
                };
                while (host.wl.wl_display_prepare_read)(wl_dpy) != 0 {
                    if (host.wl.wl_display_dispatch_pending)(wl_dpy) < 0 {
                        host.quit_reason = "compositor disconnected";
                        QUIT.store(true, Ordering::SeqCst);
                        break;
                    }
                }
                if QUIT.load(Ordering::SeqCst) {
                    break;
                }
                (host.wl.wl_display_flush)(wl_dpy);
                let mut pfd = PollFd { fd: wl_fd, events: POLLIN, revents: 0 };
                let pr = poll(&mut pfd, 1, wait_ms);
                if pr > 0 && (pfd.revents & POLLIN) != 0 {
                    (host.wl.wl_display_read_events)(wl_dpy);
                } else {
                    (host.wl.wl_display_cancel_read)(wl_dpy);
                }
            }
        }

        if locked_flag.load(Ordering::SeqCst) {
            host.quit_reason = "session locked";
        }

        let (pw, ph) = host.outputs.first().map(|o| (o.phys_w, o.phys_h)).unwrap_or_default();

        // Clean teardown: make context current surfaceless before dropping GL objects.
        (host.egl.eglMakeCurrent)(egl_dpy, std::ptr::null_mut(), std::ptr::null_mut(), egl_ctx);
        drop(gpu);
        let mut outs = std::mem::take(&mut host.outputs);
        for o in &mut outs {
            host.destroy_output(o);
        }
        if !host.pointer.is_null() { (host.wl.wl_proxy_destroy)(host.pointer); }
        if !host.keyboard.is_null() { (host.wl.wl_proxy_destroy)(host.keyboard); }
        if !host.touch.is_null() { (host.wl.wl_proxy_destroy)(host.touch); }
        if !host.seat.is_null() { (host.wl.wl_proxy_destroy)(host.seat); }
        if !host.frac_mgr.is_null() { (host.wl.wl_proxy_destroy)(host.frac_mgr); }
        if !host.viewporter.is_null() { (host.wl.wl_proxy_destroy)(host.viewporter); }
        if !host.layer_shell.is_null() { (host.wl.wl_proxy_destroy)(host.layer_shell); }
        if !host.compositor.is_null() { (host.wl.wl_proxy_destroy)(host.compositor); }
        (host.wl.wl_proxy_destroy)(registry);
        (host.wl.wl_display_flush)(wl_dpy);
        (host.egl.eglMakeCurrent)(egl_dpy, std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut());
        (host.egl.eglDestroyContext)(egl_dpy, egl_ctx);
        (host.egl.eglTerminate)(egl_dpy);
        (host.wl.wl_display_disconnect)(wl_dpy);

        if let Some(path) = &opts.stats {
            let secs = started.elapsed().as_secs_f64().max(1e-6);
            let line = format!(
                "{frames} frames in {secs:.1}s = {:.1} fps, {pw}x{ph} px (gpu: {gl_renderer_name}), cpu {:.2} ms, exit: {}\n",
                frames as f64 / secs,
                busy_render.as_secs_f64() * 1000.0 / frames.max(1) as f64,
                host.quit_reason
            );
            let _ = std::fs::write(path, line);
        }
    }

    Ok(())
}
