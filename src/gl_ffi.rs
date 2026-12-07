//! Zero-dependency dynamic FFI loader (`dlopen`/`dlsym`) for:
//! - `libwayland-client.so.0` (needed so Mesa EGL can bind to Wayland surfaces)
//! - `libwayland-egl.so.1`
//! - `libEGL.so.1`
//! - `libGLESv2.so.2`

#![allow(non_camel_case_types, non_snake_case, dead_code)]

use std::ffi::{c_char, c_int, c_void, CStr};

const RTLD_NOW: c_int = 2;
const RTLD_LOCAL: c_int = 0;

extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

unsafe fn load_sym<T>(lib: *mut c_void, name: &[u8]) -> Result<T, String> {
    let p = dlsym(lib, name.as_ptr() as *const c_char);
    if p.is_null() {
        let s = CStr::from_bytes_with_nul(name).map(|c| c.to_string_lossy().into_owned()).unwrap_or_default();
        return Err(format!("missing symbol {s}"));
    }
    Ok(std::mem::transmute_copy(&p))
}

unsafe fn open_lib(names: &[&[u8]]) -> Result<*mut c_void, String> {
    for &n in names {
        let h = dlopen(n.as_ptr() as *const c_char, RTLD_NOW | RTLD_LOCAL);
        if !h.is_null() {
            return Ok(h);
        }
    }
    let first = CStr::from_bytes_with_nul(names[0]).map(|c| c.to_string_lossy().into_owned()).unwrap_or_default();
    Err(format!("could not load {first}"))
}

// ---- libwayland-client & libwayland-egl ----

#[repr(C)]
pub struct WlDisplay { _priv: [u8; 0] }
#[repr(C)]
pub struct WlProxy { _priv: [u8; 0] }
#[repr(C)]
pub struct WlEglWindow { _priv: [u8; 0] }

#[repr(C)]
pub struct WlMessage {
    pub name: *const c_char,
    pub signature: *const c_char,
    pub types: *const *const WlInterface,
}
unsafe impl Sync for WlMessage {}

#[repr(C)]
pub struct WlInterface {
    pub name: *const c_char,
    pub version: c_int,
    pub method_count: c_int,
    pub methods: *const WlMessage,
    pub event_count: c_int,
    pub events: *const WlMessage,
}
unsafe impl Sync for WlInterface {}

#[repr(C)]
#[derive(Clone, Copy)]
pub union WlArg {
    pub i: i32,
    pub u: u32,
    pub f: i32,
    pub s: *const c_char,
    pub o: *mut c_void,
    pub n: u32,
    pub h: i32,
}

pub type WlDispatcherFn = unsafe extern "C" fn(
    dispatcher_data: *const c_void,
    target: *mut c_void,
    opcode: u32,
    msg: *const WlMessage,
    args: *mut WlArg,
) -> c_int;

pub const WL_MARSHAL_FLAG_DESTROY: u32 = 1;

pub struct WlLib {
    pub wl_display_connect: unsafe extern "C" fn(*const c_char) -> *mut WlDisplay,
    pub wl_display_disconnect: unsafe extern "C" fn(*mut WlDisplay),
    pub wl_display_get_fd: unsafe extern "C" fn(*mut WlDisplay) -> c_int,
    pub wl_display_flush: unsafe extern "C" fn(*mut WlDisplay) -> c_int,
    pub wl_display_roundtrip: unsafe extern "C" fn(*mut WlDisplay) -> c_int,
    pub wl_display_prepare_read: unsafe extern "C" fn(*mut WlDisplay) -> c_int,
    pub wl_display_read_events: unsafe extern "C" fn(*mut WlDisplay) -> c_int,
    pub wl_display_cancel_read: unsafe extern "C" fn(*mut WlDisplay),
    pub wl_display_dispatch_pending: unsafe extern "C" fn(*mut WlDisplay) -> c_int,
    pub wl_proxy_marshal_array_flags: unsafe extern "C" fn(
        *mut WlProxy, u32, *const WlInterface, u32, u32, *mut WlArg,
    ) -> *mut WlProxy,
    pub wl_proxy_add_dispatcher: unsafe extern "C" fn(
        *mut WlProxy, WlDispatcherFn, *const c_void, *mut c_void,
    ) -> c_int,
    pub wl_proxy_destroy: unsafe extern "C" fn(*mut WlProxy),
    pub wl_proxy_get_version: unsafe extern "C" fn(*mut WlProxy) -> u32,

    pub wl_egl_window_create: unsafe extern "C" fn(*mut WlProxy, c_int, c_int) -> *mut WlEglWindow,
    pub wl_egl_window_destroy: unsafe extern "C" fn(*mut WlEglWindow),
    pub wl_egl_window_resize: unsafe extern "C" fn(*mut WlEglWindow, c_int, c_int, c_int, c_int),

    // Standard protocol interfaces exported by libwayland-client.
    pub iface_registry: *const WlInterface,
    pub iface_callback: *const WlInterface,
    pub iface_compositor: *const WlInterface,
    pub iface_surface: *const WlInterface,
    pub iface_region: *const WlInterface,
    pub iface_output: *const WlInterface,
    pub iface_seat: *const WlInterface,
    pub iface_pointer: *const WlInterface,
    pub iface_keyboard: *const WlInterface,
    pub iface_touch: *const WlInterface,
}

impl WlLib {
    pub fn load() -> Result<WlLib, String> {
        unsafe {
            let wl = open_lib(&[b"libwayland-client.so.0\0", b"libwayland-client.so\0"])?;
            let wegl = open_lib(&[b"libwayland-egl.so.1\0", b"libwayland-egl.so\0"])?;
            let iface = |sym: &[u8]| -> Result<*const WlInterface, String> {
                let p = dlsym(wl, sym.as_ptr() as *const c_char);
                if p.is_null() {
                    return Err(format!("missing interface {:?}", CStr::from_bytes_with_nul(sym)));
                }
                Ok(p as *const WlInterface)
            };
            Ok(WlLib {
                wl_display_connect: load_sym(wl, b"wl_display_connect\0")?,
                wl_display_disconnect: load_sym(wl, b"wl_display_disconnect\0")?,
                wl_display_get_fd: load_sym(wl, b"wl_display_get_fd\0")?,
                wl_display_flush: load_sym(wl, b"wl_display_flush\0")?,
                wl_display_roundtrip: load_sym(wl, b"wl_display_roundtrip\0")?,
                wl_display_prepare_read: load_sym(wl, b"wl_display_prepare_read\0")?,
                wl_display_read_events: load_sym(wl, b"wl_display_read_events\0")?,
                wl_display_cancel_read: load_sym(wl, b"wl_display_cancel_read\0")?,
                wl_display_dispatch_pending: load_sym(wl, b"wl_display_dispatch_pending\0")?,
                wl_proxy_marshal_array_flags: load_sym(wl, b"wl_proxy_marshal_array_flags\0")?,
                wl_proxy_add_dispatcher: load_sym(wl, b"wl_proxy_add_dispatcher\0")?,
                wl_proxy_destroy: load_sym(wl, b"wl_proxy_destroy\0")?,
                wl_proxy_get_version: load_sym(wl, b"wl_proxy_get_version\0")?,
                wl_egl_window_create: load_sym(wegl, b"wl_egl_window_create\0")?,
                wl_egl_window_destroy: load_sym(wegl, b"wl_egl_window_destroy\0")?,
                wl_egl_window_resize: load_sym(wegl, b"wl_egl_window_resize\0")?,
                iface_registry: iface(b"wl_registry_interface\0")?,
                iface_callback: iface(b"wl_callback_interface\0")?,
                iface_compositor: iface(b"wl_compositor_interface\0")?,
                iface_surface: iface(b"wl_surface_interface\0")?,
                iface_region: iface(b"wl_region_interface\0")?,
                iface_output: iface(b"wl_output_interface\0")?,
                iface_seat: iface(b"wl_seat_interface\0")?,
                iface_pointer: iface(b"wl_pointer_interface\0")?,
                iface_keyboard: iface(b"wl_keyboard_interface\0")?,
                iface_touch: iface(b"wl_touch_interface\0")?,
            })
        }
    }
}

// ---- Extension protocol wl_interface descriptors ----

#[repr(transparent)]
struct SyncPtr(*const WlInterface);
unsafe impl Sync for SyncPtr {}

static NULL_TYPES: [SyncPtr; 5] = [SyncPtr(std::ptr::null()), SyncPtr(std::ptr::null()), SyncPtr(std::ptr::null()), SyncPtr(std::ptr::null()), SyncPtr(std::ptr::null())];

static LAYER_SURFACE_METHODS: [WlMessage; 8] = [
    WlMessage { name: b"set_size\0".as_ptr() as _, signature: b"uu\0".as_ptr() as _, types: NULL_TYPES.as_ptr() as _ },
    WlMessage { name: b"set_anchor\0".as_ptr() as _, signature: b"u\0".as_ptr() as _, types: NULL_TYPES.as_ptr() as _ },
    WlMessage { name: b"set_exclusive_zone\0".as_ptr() as _, signature: b"i\0".as_ptr() as _, types: NULL_TYPES.as_ptr() as _ },
    WlMessage { name: b"set_margin\0".as_ptr() as _, signature: b"iiii\0".as_ptr() as _, types: NULL_TYPES.as_ptr() as _ },
    WlMessage { name: b"set_keyboard_interactivity\0".as_ptr() as _, signature: b"u\0".as_ptr() as _, types: NULL_TYPES.as_ptr() as _ },
    WlMessage { name: b"get_popup\0".as_ptr() as _, signature: b"o\0".as_ptr() as _, types: NULL_TYPES.as_ptr() as _ },
    WlMessage { name: b"ack_configure\0".as_ptr() as _, signature: b"u\0".as_ptr() as _, types: NULL_TYPES.as_ptr() as _ },
    WlMessage { name: b"destroy\0".as_ptr() as _, signature: b"\0".as_ptr() as _, types: NULL_TYPES.as_ptr() as _ },
];

static LAYER_SURFACE_EVENTS: [WlMessage; 2] = [
    WlMessage { name: b"configure\0".as_ptr() as _, signature: b"uuu\0".as_ptr() as _, types: NULL_TYPES.as_ptr() as _ },
    WlMessage { name: b"closed\0".as_ptr() as _, signature: b"\0".as_ptr() as _, types: NULL_TYPES.as_ptr() as _ },
];

pub static ZWLR_LAYER_SURFACE_V1_INTERFACE: WlInterface = WlInterface {
    name: b"zwlr_layer_surface_v1\0".as_ptr() as _,
    version: 4,
    method_count: 8,
    methods: LAYER_SURFACE_METHODS.as_ptr(),
    event_count: 2,
    events: LAYER_SURFACE_EVENTS.as_ptr(),
};

static LAYER_SHELL_GET_TYPES: [SyncPtr; 5] = [
    SyncPtr(&ZWLR_LAYER_SURFACE_V1_INTERFACE),
    SyncPtr(std::ptr::null()),
    SyncPtr(std::ptr::null()),
    SyncPtr(std::ptr::null()),
    SyncPtr(std::ptr::null()),
];

static LAYER_SHELL_METHODS: [WlMessage; 2] = [
    WlMessage { name: b"get_layer_surface\0".as_ptr() as _, signature: b"no?ous\0".as_ptr() as _, types: LAYER_SHELL_GET_TYPES.as_ptr() as _ },
    WlMessage { name: b"destroy\0".as_ptr() as _, signature: b"3\0".as_ptr() as _, types: NULL_TYPES.as_ptr() as _ },
];

pub static ZWLR_LAYER_SHELL_V1_INTERFACE: WlInterface = WlInterface {
    name: b"zwlr_layer_shell_v1\0".as_ptr() as _,
    version: 4,
    method_count: 2,
    methods: LAYER_SHELL_METHODS.as_ptr(),
    event_count: 0,
    events: std::ptr::null(),
};

static VIEWPORT_METHODS: [WlMessage; 3] = [
    WlMessage { name: b"destroy\0".as_ptr() as _, signature: b"\0".as_ptr() as _, types: NULL_TYPES.as_ptr() as _ },
    WlMessage { name: b"set_source\0".as_ptr() as _, signature: b"ffff\0".as_ptr() as _, types: NULL_TYPES.as_ptr() as _ },
    WlMessage { name: b"set_destination\0".as_ptr() as _, signature: b"ii\0".as_ptr() as _, types: NULL_TYPES.as_ptr() as _ },
];

pub static WP_VIEWPORT_INTERFACE: WlInterface = WlInterface {
    name: b"wp_viewport\0".as_ptr() as _,
    version: 1,
    method_count: 3,
    methods: VIEWPORT_METHODS.as_ptr(),
    event_count: 0,
    events: std::ptr::null(),
};

static VIEWPORTER_GET_TYPES: [SyncPtr; 2] = [SyncPtr(&WP_VIEWPORT_INTERFACE), SyncPtr(std::ptr::null())];

static VIEWPORTER_METHODS: [WlMessage; 2] = [
    WlMessage { name: b"destroy\0".as_ptr() as _, signature: b"\0".as_ptr() as _, types: NULL_TYPES.as_ptr() as _ },
    WlMessage { name: b"get_viewport\0".as_ptr() as _, signature: b"no\0".as_ptr() as _, types: VIEWPORTER_GET_TYPES.as_ptr() as _ },
];

pub static WP_VIEWPORTER_INTERFACE: WlInterface = WlInterface {
    name: b"wp_viewporter\0".as_ptr() as _,
    version: 1,
    method_count: 2,
    methods: VIEWPORTER_METHODS.as_ptr(),
    event_count: 0,
    events: std::ptr::null(),
};

static FRAC_SCALE_METHODS: [WlMessage; 1] = [
    WlMessage { name: b"destroy\0".as_ptr() as _, signature: b"\0".as_ptr() as _, types: NULL_TYPES.as_ptr() as _ },
];

static FRAC_SCALE_EVENTS: [WlMessage; 1] = [
    WlMessage { name: b"preferred_scale\0".as_ptr() as _, signature: b"u\0".as_ptr() as _, types: NULL_TYPES.as_ptr() as _ },
];

pub static WP_FRACTIONAL_SCALE_V1_INTERFACE: WlInterface = WlInterface {
    name: b"wp_fractional_scale_v1\0".as_ptr() as _,
    version: 1,
    method_count: 1,
    methods: FRAC_SCALE_METHODS.as_ptr(),
    event_count: 1,
    events: FRAC_SCALE_EVENTS.as_ptr(),
};

static FRAC_MGR_GET_TYPES: [SyncPtr; 2] = [SyncPtr(&WP_FRACTIONAL_SCALE_V1_INTERFACE), SyncPtr(std::ptr::null())];

static FRAC_MGR_METHODS: [WlMessage; 2] = [
    WlMessage { name: b"destroy\0".as_ptr() as _, signature: b"\0".as_ptr() as _, types: NULL_TYPES.as_ptr() as _ },
    WlMessage { name: b"get_fractional_scale\0".as_ptr() as _, signature: b"no\0".as_ptr() as _, types: FRAC_MGR_GET_TYPES.as_ptr() as _ },
];

pub static WP_FRACTIONAL_SCALE_MANAGER_V1_INTERFACE: WlInterface = WlInterface {
    name: b"wp_fractional_scale_manager_v1\0".as_ptr() as _,
    version: 1,
    method_count: 2,
    methods: FRAC_MGR_METHODS.as_ptr(),
    event_count: 0,
    events: std::ptr::null(),
};

// ---- EGL ----

pub type EGLDisplay = *mut c_void;
pub type EGLConfig = *mut c_void;
pub type EGLContext = *mut c_void;
pub type EGLSurface = *mut c_void;
pub type EGLint = i32;
pub type EGLBoolean = u32;
pub type EGLenum = u32;

pub const EGL_NONE: EGLint = 0x3038;
pub const EGL_RED_SIZE: EGLint = 0x3024;
pub const EGL_GREEN_SIZE: EGLint = 0x3023;
pub const EGL_BLUE_SIZE: EGLint = 0x3022;
pub const EGL_ALPHA_SIZE: EGLint = 0x3021;
pub const EGL_SURFACE_TYPE: EGLint = 0x3033;
pub const EGL_WINDOW_BIT: EGLint = 0x0004;
pub const EGL_RENDERABLE_TYPE: EGLint = 0x3040;
pub const EGL_OPENGL_ES3_BIT: EGLint = 0x0040;
pub const EGL_OPENGL_ES_API: EGLenum = 0x30A0;
pub const EGL_CONTEXT_MAJOR_VERSION: EGLint = 0x3098;
pub const EGL_CONTEXT_MINOR_VERSION: EGLint = 0x30FB;

pub struct EglLib {
    pub eglGetDisplay: unsafe extern "C" fn(*mut c_void) -> EGLDisplay,
    pub eglInitialize: unsafe extern "C" fn(EGLDisplay, *mut EGLint, *mut EGLint) -> EGLBoolean,
    pub eglTerminate: unsafe extern "C" fn(EGLDisplay) -> EGLBoolean,
    pub eglBindAPI: unsafe extern "C" fn(EGLenum) -> EGLBoolean,
    pub eglChooseConfig: unsafe extern "C" fn(EGLDisplay, *const EGLint, *mut EGLConfig, EGLint, *mut EGLint) -> EGLBoolean,
    pub eglCreateContext: unsafe extern "C" fn(EGLDisplay, EGLConfig, EGLContext, *const EGLint) -> EGLContext,
    pub eglDestroyContext: unsafe extern "C" fn(EGLDisplay, EGLContext) -> EGLBoolean,
    pub eglCreateWindowSurface: unsafe extern "C" fn(EGLDisplay, EGLConfig, *mut c_void, *const EGLint) -> EGLSurface,
    pub eglDestroySurface: unsafe extern "C" fn(EGLDisplay, EGLSurface) -> EGLBoolean,
    pub eglMakeCurrent: unsafe extern "C" fn(EGLDisplay, EGLSurface, EGLSurface, EGLContext) -> EGLBoolean,
    pub eglSwapBuffers: unsafe extern "C" fn(EGLDisplay, EGLSurface) -> EGLBoolean,
    pub eglSwapInterval: unsafe extern "C" fn(EGLDisplay, EGLint) -> EGLBoolean,
}

impl EglLib {
    pub fn load() -> Result<EglLib, String> {
        unsafe {
            let lib = open_lib(&[b"libEGL.so.1\0", b"libEGL.so\0"])?;
            Ok(EglLib {
                eglGetDisplay: load_sym(lib, b"eglGetDisplay\0")?,
                eglInitialize: load_sym(lib, b"eglInitialize\0")?,
                eglTerminate: load_sym(lib, b"eglTerminate\0")?,
                eglBindAPI: load_sym(lib, b"eglBindAPI\0")?,
                eglChooseConfig: load_sym(lib, b"eglChooseConfig\0")?,
                eglCreateContext: load_sym(lib, b"eglCreateContext\0")?,
                eglDestroyContext: load_sym(lib, b"eglDestroyContext\0")?,
                eglCreateWindowSurface: load_sym(lib, b"eglCreateWindowSurface\0")?,
                eglDestroySurface: load_sym(lib, b"eglDestroySurface\0")?,
                eglMakeCurrent: load_sym(lib, b"eglMakeCurrent\0")?,
                eglSwapBuffers: load_sym(lib, b"eglSwapBuffers\0")?,
                eglSwapInterval: load_sym(lib, b"eglSwapInterval\0")?,
            })
        }
    }
}

// ---- OpenGL ES 3.0 ----

pub type GLenum = u32;
pub type GLuint = u32;
pub type GLint = i32;
pub type GLsizei = i32;
pub type GLboolean = u8;
pub type GLfloat = f32;
pub type GLbitfield = u32;
pub type GLsizeiptr = isize;
pub type GLintptr = isize;

pub const GL_FALSE: GLboolean = 0;
pub const GL_TRUE: GLboolean = 1;
pub const GL_POINTS: GLenum = 0x0000;
pub const GL_TRIANGLES: GLenum = 0x0004;
pub const GL_DEPTH_BUFFER_BIT: GLbitfield = 0x0000_0100;
pub const GL_COLOR_BUFFER_BIT: GLbitfield = 0x0000_4000;
pub const GL_SRC_ALPHA: GLenum = 0x0302;
pub const GL_ONE_MINUS_SRC_ALPHA: GLenum = 0x0303;
pub const GL_ONE: GLenum = 1;
pub const GL_DEPTH_TEST: GLenum = 0x0B71;
pub const GL_BLEND: GLenum = 0x0BE2;
pub const GL_CULL_FACE: GLenum = 0x0B44;
pub const GL_BACK: GLenum = 0x0405;
pub const GL_FRONT: GLenum = 0x0404;
pub const GL_LESS: GLenum = 0x0201;
pub const GL_UNSIGNED_BYTE: GLenum = 0x1401;
pub const GL_UNSIGNED_SHORT: GLenum = 0x1403;
pub const GL_FLOAT: GLenum = 0x1406;
pub const GL_HALF_FLOAT: GLenum = 0x140B;
pub const GL_RED: GLenum = 0x1903;
pub const GL_RGBA: GLenum = 0x1908;
pub const GL_R8: GLenum = 0x8229;
pub const GL_RGBA8: GLenum = 0x8058;
pub const GL_RGBA16F: GLenum = 0x881A;
pub const GL_R11F_G11F_B10F: GLenum = 0x8C3A;
pub const GL_RGB: GLenum = 0x1907;
pub const GL_DEPTH_COMPONENT24: GLenum = 0x81A6;
pub const GL_TEXTURE_2D: GLenum = 0x0DE1;
pub const GL_TEXTURE0: GLenum = 0x84C0;
pub const GL_TEXTURE1: GLenum = 0x84C1;
pub const GL_TEXTURE_MIN_FILTER: GLenum = 0x2801;
pub const GL_TEXTURE_MAG_FILTER: GLenum = 0x2800;
pub const GL_TEXTURE_WRAP_S: GLenum = 0x2802;
pub const GL_TEXTURE_WRAP_T: GLenum = 0x2803;
pub const GL_LINEAR: GLint = 0x2601;
pub const GL_CLAMP_TO_EDGE: GLint = 0x812F;
pub const GL_UNPACK_ALIGNMENT: GLenum = 0x0CF5;
pub const GL_VENDOR: GLenum = 0x1F00;
pub const GL_RENDERER: GLenum = 0x1F01;
pub const GL_EXTENSIONS: GLenum = 0x1F03;
pub const GL_ARRAY_BUFFER: GLenum = 0x8892;
pub const GL_ELEMENT_ARRAY_BUFFER: GLenum = 0x8893;
pub const GL_STATIC_DRAW: GLenum = 0x88E4;
pub const GL_STREAM_DRAW: GLenum = 0x88E0;
pub const GL_FRAGMENT_SHADER: GLenum = 0x8B30;
pub const GL_VERTEX_SHADER: GLenum = 0x8B31;
pub const GL_COMPILE_STATUS: GLenum = 0x8B81;
pub const GL_LINK_STATUS: GLenum = 0x8B82;
pub const GL_FRAMEBUFFER: GLenum = 0x8D40;
pub const GL_RENDERBUFFER: GLenum = 0x8D41;
pub const GL_COLOR_ATTACHMENT0: GLenum = 0x8CE0;
pub const GL_COLOR_ATTACHMENT1: GLenum = 0x8CE1;
pub const GL_DEPTH_ATTACHMENT: GLenum = 0x8D00;
pub const GL_FRAMEBUFFER_COMPLETE: GLenum = 0x8CD5;

pub struct GlLib {
    pub glGetString: unsafe extern "C" fn(GLenum) -> *const u8,
    pub glViewport: unsafe extern "C" fn(GLint, GLint, GLsizei, GLsizei),
    pub glClearColor: unsafe extern "C" fn(GLfloat, GLfloat, GLfloat, GLfloat),
    pub glClear: unsafe extern "C" fn(GLbitfield),
    pub glEnable: unsafe extern "C" fn(GLenum),
    pub glDisable: unsafe extern "C" fn(GLenum),
    pub glDepthMask: unsafe extern "C" fn(GLboolean),
    pub glDepthFunc: unsafe extern "C" fn(GLenum),
    pub glCullFace: unsafe extern "C" fn(GLenum),
    pub glBlendFunc: unsafe extern "C" fn(GLenum, GLenum),
    pub glPixelStorei: unsafe extern "C" fn(GLenum, GLint),

    pub glCreateShader: unsafe extern "C" fn(GLenum) -> GLuint,
    pub glShaderSource: unsafe extern "C" fn(GLuint, GLsizei, *const *const c_char, *const GLint),
    pub glCompileShader: unsafe extern "C" fn(GLuint),
    pub glGetShaderiv: unsafe extern "C" fn(GLuint, GLenum, *mut GLint),
    pub glGetShaderInfoLog: unsafe extern "C" fn(GLuint, GLsizei, *mut GLsizei, *mut c_char),
    pub glDeleteShader: unsafe extern "C" fn(GLuint),

    pub glCreateProgram: unsafe extern "C" fn() -> GLuint,
    pub glAttachShader: unsafe extern "C" fn(GLuint, GLuint),
    pub glLinkProgram: unsafe extern "C" fn(GLuint),
    pub glGetProgramiv: unsafe extern "C" fn(GLuint, GLenum, *mut GLint),
    pub glGetProgramInfoLog: unsafe extern "C" fn(GLuint, GLsizei, *mut GLsizei, *mut c_char),
    pub glUseProgram: unsafe extern "C" fn(GLuint),
    pub glDeleteProgram: unsafe extern "C" fn(GLuint),

    pub glGetUniformLocation: unsafe extern "C" fn(GLuint, *const c_char) -> GLint,
    pub glUniform1i: unsafe extern "C" fn(GLint, GLint),
    pub glUniform1f: unsafe extern "C" fn(GLint, GLfloat),
    pub glUniform2f: unsafe extern "C" fn(GLint, GLfloat, GLfloat),
    pub glUniform3f: unsafe extern "C" fn(GLint, GLfloat, GLfloat, GLfloat),
    pub glUniform4f: unsafe extern "C" fn(GLint, GLfloat, GLfloat, GLfloat, GLfloat),

    pub glGenVertexArrays: unsafe extern "C" fn(GLsizei, *mut GLuint),
    pub glBindVertexArray: unsafe extern "C" fn(GLuint),
    pub glDeleteVertexArrays: unsafe extern "C" fn(GLsizei, *const GLuint),
    pub glGenBuffers: unsafe extern "C" fn(GLsizei, *mut GLuint),
    pub glBindBuffer: unsafe extern "C" fn(GLenum, GLuint),
    pub glBufferData: unsafe extern "C" fn(GLenum, GLsizeiptr, *const c_void, GLenum),
    pub glBufferSubData: unsafe extern "C" fn(GLenum, GLintptr, GLsizeiptr, *const c_void),
    pub glDeleteBuffers: unsafe extern "C" fn(GLsizei, *const GLuint),
    pub glEnableVertexAttribArray: unsafe extern "C" fn(GLuint),
    pub glVertexAttribPointer: unsafe extern "C" fn(GLuint, GLint, GLenum, GLboolean, GLsizei, *const c_void),
    pub glVertexAttribDivisor: unsafe extern "C" fn(GLuint, GLuint),

    pub glGenTextures: unsafe extern "C" fn(GLsizei, *mut GLuint),
    pub glActiveTexture: unsafe extern "C" fn(GLenum),
    pub glBindTexture: unsafe extern "C" fn(GLenum, GLuint),
    pub glTexParameteri: unsafe extern "C" fn(GLenum, GLenum, GLint),
    pub glTexImage2D: unsafe extern "C" fn(GLenum, GLint, GLint, GLsizei, GLsizei, GLint, GLenum, GLenum, *const c_void),
    pub glTexSubImage2D: unsafe extern "C" fn(GLenum, GLint, GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, *const c_void),
    pub glDeleteTextures: unsafe extern "C" fn(GLsizei, *const GLuint),

    pub glGenFramebuffers: unsafe extern "C" fn(GLsizei, *mut GLuint),
    pub glBindFramebuffer: unsafe extern "C" fn(GLenum, GLuint),
    pub glFramebufferTexture2D: unsafe extern "C" fn(GLenum, GLenum, GLenum, GLuint, GLint),
    pub glFramebufferRenderbuffer: unsafe extern "C" fn(GLenum, GLenum, GLenum, GLuint),
    pub glCheckFramebufferStatus: unsafe extern "C" fn(GLenum) -> GLenum,
    pub glDrawBuffers: unsafe extern "C" fn(GLsizei, *const GLenum),
    pub glDeleteFramebuffers: unsafe extern "C" fn(GLsizei, *const GLuint),

    pub glGenRenderbuffers: unsafe extern "C" fn(GLsizei, *mut GLuint),
    pub glBindRenderbuffer: unsafe extern "C" fn(GLenum, GLuint),
    pub glRenderbufferStorage: unsafe extern "C" fn(GLenum, GLenum, GLsizei, GLsizei),
    pub glDeleteRenderbuffers: unsafe extern "C" fn(GLsizei, *const GLuint),

    pub glDrawArrays: unsafe extern "C" fn(GLenum, GLint, GLsizei),
    pub glDrawElementsInstanced: unsafe extern "C" fn(GLenum, GLsizei, GLenum, *const c_void, GLsizei),
}

impl GlLib {
    pub fn load() -> Result<GlLib, String> {
        unsafe {
            let lib = open_lib(&[b"libGLESv2.so.2\0", b"libGLESv2.so\0"])?;
            Ok(GlLib {
                glGetString: load_sym(lib, b"glGetString\0")?,
                glViewport: load_sym(lib, b"glViewport\0")?,
                glClearColor: load_sym(lib, b"glClearColor\0")?,
                glClear: load_sym(lib, b"glClear\0")?,
                glEnable: load_sym(lib, b"glEnable\0")?,
                glDisable: load_sym(lib, b"glDisable\0")?,
                glDepthMask: load_sym(lib, b"glDepthMask\0")?,
                glDepthFunc: load_sym(lib, b"glDepthFunc\0")?,
                glCullFace: load_sym(lib, b"glCullFace\0")?,
                glBlendFunc: load_sym(lib, b"glBlendFunc\0")?,
                glPixelStorei: load_sym(lib, b"glPixelStorei\0")?,
                glCreateShader: load_sym(lib, b"glCreateShader\0")?,
                glShaderSource: load_sym(lib, b"glShaderSource\0")?,
                glCompileShader: load_sym(lib, b"glCompileShader\0")?,
                glGetShaderiv: load_sym(lib, b"glGetShaderiv\0")?,
                glGetShaderInfoLog: load_sym(lib, b"glGetShaderInfoLog\0")?,
                glDeleteShader: load_sym(lib, b"glDeleteShader\0")?,
                glCreateProgram: load_sym(lib, b"glCreateProgram\0")?,
                glAttachShader: load_sym(lib, b"glAttachShader\0")?,
                glLinkProgram: load_sym(lib, b"glLinkProgram\0")?,
                glGetProgramiv: load_sym(lib, b"glGetProgramiv\0")?,
                glGetProgramInfoLog: load_sym(lib, b"glGetProgramInfoLog\0")?,
                glUseProgram: load_sym(lib, b"glUseProgram\0")?,
                glDeleteProgram: load_sym(lib, b"glDeleteProgram\0")?,
                glGetUniformLocation: load_sym(lib, b"glGetUniformLocation\0")?,
                glUniform1i: load_sym(lib, b"glUniform1i\0")?,
                glUniform1f: load_sym(lib, b"glUniform1f\0")?,
                glUniform2f: load_sym(lib, b"glUniform2f\0")?,
                glUniform3f: load_sym(lib, b"glUniform3f\0")?,
                glUniform4f: load_sym(lib, b"glUniform4f\0")?,
                glGenVertexArrays: load_sym(lib, b"glGenVertexArrays\0")?,
                glBindVertexArray: load_sym(lib, b"glBindVertexArray\0")?,
                glDeleteVertexArrays: load_sym(lib, b"glDeleteVertexArrays\0")?,
                glGenBuffers: load_sym(lib, b"glGenBuffers\0")?,
                glBindBuffer: load_sym(lib, b"glBindBuffer\0")?,
                glBufferData: load_sym(lib, b"glBufferData\0")?,
                glBufferSubData: load_sym(lib, b"glBufferSubData\0")?,
                glDeleteBuffers: load_sym(lib, b"glDeleteBuffers\0")?,
                glEnableVertexAttribArray: load_sym(lib, b"glEnableVertexAttribArray\0")?,
                glVertexAttribPointer: load_sym(lib, b"glVertexAttribPointer\0")?,
                glVertexAttribDivisor: load_sym(lib, b"glVertexAttribDivisor\0")?,
                glGenTextures: load_sym(lib, b"glGenTextures\0")?,
                glActiveTexture: load_sym(lib, b"glActiveTexture\0")?,
                glBindTexture: load_sym(lib, b"glBindTexture\0")?,
                glTexParameteri: load_sym(lib, b"glTexParameteri\0")?,
                glTexImage2D: load_sym(lib, b"glTexImage2D\0")?,
                glTexSubImage2D: load_sym(lib, b"glTexSubImage2D\0")?,
                glDeleteTextures: load_sym(lib, b"glDeleteTextures\0")?,
                glGenFramebuffers: load_sym(lib, b"glGenFramebuffers\0")?,
                glBindFramebuffer: load_sym(lib, b"glBindFramebuffer\0")?,
                glFramebufferTexture2D: load_sym(lib, b"glFramebufferTexture2D\0")?,
                glFramebufferRenderbuffer: load_sym(lib, b"glFramebufferRenderbuffer\0")?,
                glCheckFramebufferStatus: load_sym(lib, b"glCheckFramebufferStatus\0")?,
                glDrawBuffers: load_sym(lib, b"glDrawBuffers\0")?,
                glDeleteFramebuffers: load_sym(lib, b"glDeleteFramebuffers\0")?,
                glGenRenderbuffers: load_sym(lib, b"glGenRenderbuffers\0")?,
                glBindRenderbuffer: load_sym(lib, b"glBindRenderbuffer\0")?,
                glRenderbufferStorage: load_sym(lib, b"glRenderbufferStorage\0")?,
                glDeleteRenderbuffers: load_sym(lib, b"glDeleteRenderbuffers\0")?,
                glDrawArrays: load_sym(lib, b"glDrawArrays\0")?,
                glDrawElementsInstanced: load_sym(lib, b"glDrawElementsInstanced\0")?,
            })
        }
    }
}
