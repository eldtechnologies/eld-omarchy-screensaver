//! Native Wayland layer-shell backend (`zwlr_layer_shell_v1` + `wp_viewporter` + `wl_shm`).
//!
//! Zero external dependencies: speaks the Wayland wire protocol directly over the
//! compositor Unix socket, renders into double-buffered `memfd` `XRGB8888` SHM
//! pools, and lets Hyprland hardware-scale each output on the `overlay` layer.

use std::collections::HashMap;
use std::ffi::c_void;
use std::fs::OpenOptions;
use std::io;
use std::os::fd::{AsRawFd, RawFd};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use crate::render::{Camera, Renderer};
use crate::scene::Scene;
use crate::term::QUIT;

// ---- Linux libc FFI (x86_64 & aarch64 compatible) ----

const SOL_SOCKET: i32 = 1;
const SCM_RIGHTS: i32 = 1;
const MSG_DONTWAIT: i32 = 0x40;
const MSG_NOSIGNAL: i32 = 0x4000;
const MFD_CLOEXEC: u32 = 1;
const PROT_READ: i32 = 1;
const PROT_WRITE: i32 = 2;
const MAP_SHARED: i32 = 1;
const POLLIN: i16 = 1;
const LOCK_EX: i32 = 2;
const LOCK_NB: i32 = 4;

#[repr(C)]
struct IoVec {
    iov_base: *mut c_void,
    iov_len: usize,
}

#[repr(C)]
struct MsgHdr {
    msg_name: *mut c_void,
    msg_namelen: u32,
    _pad0: u32,
    msg_iov: *mut IoVec,
    msg_iovlen: usize,
    msg_control: *mut c_void,
    msg_controllen: usize,
    msg_flags: i32,
    _pad1: i32,
}

#[repr(C)]
struct CMsgHdr {
    cmsg_len: usize,
    cmsg_level: i32,
    cmsg_type: i32,
}

#[repr(C)]
struct PollFd {
    fd: i32,
    events: i16,
    revents: i16,
}

extern "C" {
    fn sendmsg(fd: i32, msg: *const MsgHdr, flags: i32) -> isize;
    fn recvmsg(fd: i32, msg: *mut MsgHdr, flags: i32) -> isize;
    fn memfd_create(name: *const u8, flags: u32) -> i32;
    fn ftruncate(fd: i32, length: i64) -> i32;
    fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> i32;
    fn close(fd: i32) -> i32;
    fn poll(fds: *mut PollFd, nfds: usize, timeout: i32) -> i32;
    fn flock(fd: i32, operation: i32) -> i32;
}

// ---- Wayland protocol constants ----

const WL_DISPLAY_ID: u32 = 1;
const WL_SHM_FORMAT_XRGB8888: u32 = 1;
const LAYER_OVERLAY: u32 = 3;
const ANCHOR_ALL: u32 = 1 | 2 | 4 | 8;
const KB_INTERACTIVITY_EXCLUSIVE: u32 = 1;
const SEAT_CAP_POINTER: u32 = 1;
const SEAT_CAP_KEYBOARD: u32 = 2;
const SEAT_CAP_TOUCH: u32 = 4;

// Linux evdev keycodes for preview mode (`n` = next act, `p` = next palette).
const KEY_P: u32 = 25;
const KEY_N: u32 = 49;

/// Single-instance advisory lock held for the lifetime of `--screensaver`.
pub struct InstanceLock {
    _file: std::fs::File,
}

impl InstanceLock {
    pub fn try_acquire() -> Option<InstanceLock> {
        let dir = std::env::var_os("XDG_RUNTIME_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("/tmp"));
        let path = dir.join("eld-screensaver.lock");
        let file = OpenOptions::new().create(true).write(true).truncate(false).open(path).ok()?;
        // SAFETY: valid fd, advisory non-blocking exclusive lock.
        let r = unsafe { flock(file.as_raw_fd(), LOCK_EX | LOCK_NB) };
        if r == 0 {
            Some(InstanceLock { _file: file })
        } else {
            None
        }
    }
}

/// Low-level Wayland wire connection.
struct WlConn {
    _stream: UnixStream,
    fd: RawFd,
    next_id: u32,
    out: Vec<u8>,
    in_buf: Vec<u8>,
}

impl WlConn {
    fn connect() -> io::Result<WlConn> {
        let display = std::env::var("WAYLAND_DISPLAY").unwrap_or_else(|_| "wayland-0".to_string());
        let path = if display.starts_with('/') {
            PathBuf::from(display)
        } else {
            let runtime = std::env::var("XDG_RUNTIME_DIR")
                .map_err(|_| io::Error::new(io::ErrorKind::NotFound, "XDG_RUNTIME_DIR not set"))?;
            PathBuf::from(runtime).join(display)
        };
        let stream = UnixStream::connect(&path)?;
        stream.set_nonblocking(true)?;
        let fd = stream.as_raw_fd();
        Ok(WlConn {
            _stream: stream,
            fd,
            next_id: 2,
            out: Vec::with_capacity(4096),
            in_buf: Vec::with_capacity(16384),
        })
    }

    fn alloc_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn push_msg(&mut self, obj: u32, opcode: u16, payload: &[u8]) {
        debug_assert!(payload.len() % 4 == 0);
        let size = (8 + payload.len()) as u32;
        self.out.extend_from_slice(&obj.to_ne_bytes());
        self.out.extend_from_slice(&((size << 16) | opcode as u32).to_ne_bytes());
        self.out.extend_from_slice(payload);
    }

    fn push_u32(buf: &mut Vec<u8>, v: u32) {
        buf.extend_from_slice(&v.to_ne_bytes());
    }

    fn push_i32(buf: &mut Vec<u8>, v: i32) {
        buf.extend_from_slice(&v.to_ne_bytes());
    }

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        let len = s.len() + 1;
        buf.extend_from_slice(&(len as u32).to_ne_bytes());
        buf.extend_from_slice(s.as_bytes());
        buf.push(0);
        while buf.len() % 4 != 0 {
            buf.push(0);
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        let mut sent = 0;
        while sent < self.out.len() {
            let mut iov = IoVec {
                iov_base: self.out[sent..].as_ptr() as *mut c_void,
                iov_len: self.out.len() - sent,
            };
            let hdr = MsgHdr {
                msg_name: std::ptr::null_mut(),
                msg_namelen: 0,
                _pad0: 0,
                msg_iov: &mut iov,
                msg_iovlen: 1,
                msg_control: std::ptr::null_mut(),
                msg_controllen: 0,
                msg_flags: 0,
                _pad1: 0,
            };
            // SAFETY: valid socket fd and iovec slice.
            let n = unsafe { sendmsg(self.fd, &hdr, MSG_NOSIGNAL) };
            if n > 0 {
                sent += n as usize;
            } else {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::WouldBlock {
                    // Wait briefly for socket writability.
                    std::thread::sleep(Duration::from_millis(1));
                    continue;
                }
                if err.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                self.out.drain(..sent);
                return Err(err);
            }
        }
        self.out.clear();
        Ok(())
    }

    /// Flush queued bytes and send a single message carrying an `SCM_RIGHTS` file descriptor.
    fn send_with_fd(&mut self, obj: u32, opcode: u16, payload: &[u8], attach_fd: RawFd) -> io::Result<()> {
        self.flush()?;
        let mut msg = Vec::with_capacity(8 + payload.len());
        let size = (8 + payload.len()) as u32;
        msg.extend_from_slice(&obj.to_ne_bytes());
        msg.extend_from_slice(&((size << 16) | opcode as u32).to_ne_bytes());
        msg.extend_from_slice(payload);

        // CMSG_SPACE(sizeof(int)) = 24, CMSG_LEN(sizeof(int)) = 20 on 64-bit Linux.
        #[repr(C, align(8))]
        struct CtrlBuf([u8; 24]);
        let mut ctrl = CtrlBuf([0u8; 24]);
        // SAFETY: properly aligned 24-byte control buffer for one RawFd.
        unsafe {
            let cmsg = ctrl.0.as_mut_ptr() as *mut CMsgHdr;
            (*cmsg).cmsg_len = 20;
            (*cmsg).cmsg_level = SOL_SOCKET;
            (*cmsg).cmsg_type = SCM_RIGHTS;
            std::ptr::copy_nonoverlapping(&attach_fd as *const RawFd as *const u8, ctrl.0.as_mut_ptr().add(16), 4);
        }

        let mut iov = IoVec { iov_base: msg.as_mut_ptr() as *mut c_void, iov_len: msg.len() };
        let hdr = MsgHdr {
            msg_name: std::ptr::null_mut(),
            msg_namelen: 0,
            _pad0: 0,
            msg_iov: &mut iov,
            msg_iovlen: 1,
            msg_control: ctrl.0.as_mut_ptr() as *mut c_void,
            msg_controllen: 24,
            msg_flags: 0,
            _pad1: 0,
        };
        loop {
            let n = unsafe { sendmsg(self.fd, &hdr, MSG_NOSIGNAL) };
            if n == msg.len() as isize {
                return Ok(());
            }
            if n < 0 {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::WouldBlock || err.kind() == io::ErrorKind::Interrupted {
                    std::thread::sleep(Duration::from_millis(1));
                    continue;
                }
                return Err(err);
            }
            return Err(io::Error::new(io::ErrorKind::WriteZero, "short sendmsg with fd"));
        }
    }

    /// Read available Wayland packets non-blockingly, closing any received ancillary fds.
    fn read_available(&mut self) -> io::Result<bool> {
        let mut tmp = [0u8; 16384];
        #[repr(C, align(8))]
        struct CtrlBuf([u8; 256]);
        let mut ctrl = CtrlBuf([0u8; 256]);
        let mut got_any = false;

        loop {
            let mut iov = IoVec { iov_base: tmp.as_mut_ptr() as *mut c_void, iov_len: tmp.len() };
            let mut hdr = MsgHdr {
                msg_name: std::ptr::null_mut(),
                msg_namelen: 0,
                _pad0: 0,
                msg_iov: &mut iov,
                msg_iovlen: 1,
                msg_control: ctrl.0.as_mut_ptr() as *mut c_void,
                msg_controllen: ctrl.0.len(),
                msg_flags: 0,
                _pad1: 0,
            };
            // SAFETY: valid socket fd, buffers, and control buffer.
            let n = unsafe { recvmsg(self.fd, &mut hdr, MSG_DONTWAIT) };
            if n > 0 {
                // Close any fds passed via SCM_RIGHTS (e.g. wl_keyboard::keymap) so we never leak.
                let mut off = 0usize;
                while off + 16 <= hdr.msg_controllen {
                    let cmsg = unsafe { &*(ctrl.0.as_ptr().add(off) as *const CMsgHdr) };
                    if cmsg.cmsg_len < 16 || off + cmsg.cmsg_len > hdr.msg_controllen {
                        break;
                    }
                    if cmsg.cmsg_level == SOL_SOCKET && cmsg.cmsg_type == SCM_RIGHTS {
                        let data_len = cmsg.cmsg_len - 16;
                        let n_fds = data_len / 4;
                        for k in 0..n_fds {
                            let mut rfd = -1i32;
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    ctrl.0.as_ptr().add(off + 16 + k * 4),
                                    &mut rfd as *mut i32 as *mut u8,
                                    4,
                                );
                                if rfd >= 0 {
                                    close(rfd);
                                }
                            }
                        }
                    }
                    let step = (cmsg.cmsg_len + 7) & !7;
                    if step == 0 {
                        break;
                    }
                    off += step;
                }
                self.in_buf.extend_from_slice(&tmp[..n as usize]);
                got_any = true;
            } else if n == 0 {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "Wayland compositor closed connection"));
            } else {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::WouldBlock {
                    return Ok(got_any);
                }
                if err.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(err);
            }
        }
    }

    /// Block in `poll(2)` until the Wayland socket is readable or `timeout_ms` elapses.
    fn wait_readable(&self, timeout_ms: i32) {
        let mut pfd = PollFd { fd: self.fd, events: POLLIN, revents: 0 };
        // SAFETY: valid pollfd slice of length 1.
        unsafe {
            poll(&mut pfd, 1, timeout_ms);
        }
    }

    /// Pop the next complete `(object_id, opcode, payload)` message from `in_buf`.
    fn next_event(&mut self) -> Option<(u32, u16, Vec<u8>)> {
        if self.in_buf.len() < 8 {
            return None;
        }
        let obj = u32::from_ne_bytes(self.in_buf[0..4].try_into().unwrap());
        let sz_op = u32::from_ne_bytes(self.in_buf[4..8].try_into().unwrap());
        let size = (sz_op >> 16) as usize;
        let opcode = (sz_op & 0xffff) as u16;
        if size < 8 || self.in_buf.len() < size {
            return None;
        }
        let payload = self.in_buf[8..size].to_vec();
        self.in_buf.drain(..size);
        Some((obj, opcode, payload))
    }

    // ---- Protocol request helpers ----

    fn display_sync(&mut self) -> u32 {
        let cb = self.alloc_id();
        self.push_msg(WL_DISPLAY_ID, 0, &cb.to_ne_bytes());
        cb
    }

    fn display_get_registry(&mut self) -> u32 {
        let reg = self.alloc_id();
        self.push_msg(WL_DISPLAY_ID, 1, &reg.to_ne_bytes());
        reg
    }

    fn registry_bind(&mut self, reg: u32, name: u32, iface: &str, version: u32) -> u32 {
        let id = self.alloc_id();
        let mut p = Vec::with_capacity(16 + iface.len() + 4);
        Self::push_u32(&mut p, name);
        Self::push_str(&mut p, iface);
        Self::push_u32(&mut p, version);
        Self::push_u32(&mut p, id);
        self.push_msg(reg, 0, &p);
        id
    }

    fn compositor_create_surface(&mut self, comp: u32) -> u32 {
        let id = self.alloc_id();
        self.push_msg(comp, 0, &id.to_ne_bytes());
        id
    }

    fn compositor_create_region(&mut self, comp: u32) -> u32 {
        let id = self.alloc_id();
        self.push_msg(comp, 1, &id.to_ne_bytes());
        id
    }

    fn region_add(&mut self, region: u32, x: i32, y: i32, w: i32, h: i32) {
        let mut p = Vec::with_capacity(16);
        Self::push_i32(&mut p, x);
        Self::push_i32(&mut p, y);
        Self::push_i32(&mut p, w);
        Self::push_i32(&mut p, h);
        self.push_msg(region, 1, &p);
    }

    fn region_destroy(&mut self, region: u32) {
        self.push_msg(region, 0, &[]);
    }

    fn shm_create_pool(&mut self, shm: u32, fd: RawFd, size: i32) -> io::Result<u32> {
        let id = self.alloc_id();
        let mut p = Vec::with_capacity(8);
        Self::push_u32(&mut p, id);
        Self::push_i32(&mut p, size);
        self.send_with_fd(shm, 0, &p, fd)?;
        Ok(id)
    }

    fn shm_pool_create_buffer(&mut self, pool: u32, offset: i32, w: i32, h: i32, stride: i32, format: u32) -> u32 {
        let id = self.alloc_id();
        let mut p = Vec::with_capacity(24);
        Self::push_u32(&mut p, id);
        Self::push_i32(&mut p, offset);
        Self::push_i32(&mut p, w);
        Self::push_i32(&mut p, h);
        Self::push_i32(&mut p, stride);
        Self::push_u32(&mut p, format);
        self.push_msg(pool, 0, &p);
        id
    }

    fn shm_pool_destroy(&mut self, pool: u32) {
        self.push_msg(pool, 1, &[]);
    }

    fn buffer_destroy(&mut self, buf: u32) {
        self.push_msg(buf, 0, &[]);
    }

    fn surface_destroy(&mut self, surf: u32) {
        self.push_msg(surf, 0, &[]);
    }

    fn surface_attach(&mut self, surf: u32, buf: u32) {
        let mut p = Vec::with_capacity(12);
        Self::push_u32(&mut p, buf);
        Self::push_i32(&mut p, 0);
        Self::push_i32(&mut p, 0);
        self.push_msg(surf, 1, &p);
    }

    fn surface_damage(&mut self, surf: u32, w: i32, h: i32, use_buffer_damage: bool) {
        let mut p = Vec::with_capacity(16);
        Self::push_i32(&mut p, 0);
        Self::push_i32(&mut p, 0);
        Self::push_i32(&mut p, w);
        Self::push_i32(&mut p, h);
        self.push_msg(surf, if use_buffer_damage { 9 } else { 2 }, &p);
    }

    fn surface_frame(&mut self, surf: u32) -> u32 {
        let cb = self.alloc_id();
        self.push_msg(surf, 3, &cb.to_ne_bytes());
        cb
    }

    fn surface_set_opaque_region(&mut self, surf: u32, region: u32) {
        self.push_msg(surf, 4, &region.to_ne_bytes());
    }

    fn surface_commit(&mut self, surf: u32) {
        self.push_msg(surf, 6, &[]);
    }

    fn viewporter_get_viewport(&mut self, viewporter: u32, surf: u32) -> u32 {
        let id = self.alloc_id();
        let mut p = Vec::with_capacity(8);
        Self::push_u32(&mut p, id);
        Self::push_u32(&mut p, surf);
        self.push_msg(viewporter, 1, &p);
        id
    }

    fn viewport_destroy(&mut self, vp: u32) {
        self.push_msg(vp, 0, &[]);
    }

    fn viewport_set_destination(&mut self, vp: u32, w: i32, h: i32) {
        let mut p = Vec::with_capacity(8);
        Self::push_i32(&mut p, w);
        Self::push_i32(&mut p, h);
        self.push_msg(vp, 2, &p);
    }

    fn layer_shell_get_surface(&mut self, shell: u32, surf: u32, output: u32, layer: u32, ns: &str) -> u32 {
        let id = self.alloc_id();
        let mut p = Vec::with_capacity(20 + ns.len() + 4);
        Self::push_u32(&mut p, id);
        Self::push_u32(&mut p, surf);
        Self::push_u32(&mut p, output);
        Self::push_u32(&mut p, layer);
        Self::push_str(&mut p, ns);
        self.push_msg(shell, 0, &p);
        id
    }

    fn layer_surface_set_size(&mut self, ls: u32, w: u32, h: u32) {
        let mut p = Vec::with_capacity(8);
        Self::push_u32(&mut p, w);
        Self::push_u32(&mut p, h);
        self.push_msg(ls, 0, &p);
    }

    fn layer_surface_set_anchor(&mut self, ls: u32, anchor: u32) {
        self.push_msg(ls, 1, &anchor.to_ne_bytes());
    }

    fn layer_surface_set_exclusive_zone(&mut self, ls: u32, zone: i32) {
        self.push_msg(ls, 2, &zone.to_ne_bytes());
    }

    fn layer_surface_set_keyboard_interactivity(&mut self, ls: u32, mode: u32) {
        self.push_msg(ls, 4, &mode.to_ne_bytes());
    }

    fn layer_surface_ack_configure(&mut self, ls: u32, serial: u32) {
        self.push_msg(ls, 6, &serial.to_ne_bytes());
    }

    fn layer_surface_destroy(&mut self, ls: u32) {
        self.push_msg(ls, 7, &[]);
    }

    fn seat_get_pointer(&mut self, seat: u32) -> u32 {
        let id = self.alloc_id();
        self.push_msg(seat, 0, &id.to_ne_bytes());
        id
    }

    fn seat_get_keyboard(&mut self, seat: u32) -> u32 {
        let id = self.alloc_id();
        self.push_msg(seat, 1, &id.to_ne_bytes());
        id
    }

    fn seat_get_touch(&mut self, seat: u32) -> u32 {
        let id = self.alloc_id();
        self.push_msg(seat, 2, &id.to_ne_bytes());
        id
    }

    fn pointer_set_cursor_hidden(&mut self, pointer: u32, serial: u32) {
        let mut p = Vec::with_capacity(16);
        Self::push_u32(&mut p, serial);
        Self::push_u32(&mut p, 0);
        Self::push_i32(&mut p, 0);
        Self::push_i32(&mut p, 0);
        self.push_msg(pointer, 0, &p);
    }
}

/// Double-buffered `wl_shm` XRGB8888 pixel pool backed by `memfd_create`.
struct ShmPair {
    ptr: *mut u32,
    byte_len: usize,
    pixels_per_buf: usize,
    pool_id: u32,
    buf_ids: [u32; 2],
    busy: [bool; 2],
}

impl ShmPair {
    fn new(conn: &mut WlConn, shm_id: u32, w: usize, h: usize) -> io::Result<ShmPair> {
        let pixels_per_buf = w * h;
        let stride = w * 4;
        let single_bytes = stride * h;
        let total_bytes = single_bytes * 2;

        // SAFETY: valid nul-terminated name.
        let fd = unsafe { memfd_create(b"eld-voxels\0".as_ptr(), MFD_CLOEXEC) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        if unsafe { ftruncate(fd, total_bytes as i64) } != 0 {
            let e = io::Error::last_os_error();
            unsafe { close(fd) };
            return Err(e);
        }
        let ptr = unsafe { mmap(std::ptr::null_mut(), total_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0) };
        if ptr == (-1isize) as *mut c_void {
            let e = io::Error::last_os_error();
            unsafe { close(fd) };
            return Err(e);
        }

        let pool_id = match conn.shm_create_pool(shm_id, fd, total_bytes as i32) {
            Ok(id) => id,
            Err(e) => {
                unsafe {
                    munmap(ptr, total_bytes);
                    close(fd);
                }
                return Err(e);
            }
        };
        unsafe { close(fd) };

        let b0 = conn.shm_pool_create_buffer(pool_id, 0, w as i32, h as i32, stride as i32, WL_SHM_FORMAT_XRGB8888);
        let b1 = conn.shm_pool_create_buffer(pool_id, single_bytes as i32, w as i32, h as i32, stride as i32, WL_SHM_FORMAT_XRGB8888);

        Ok(ShmPair {
            ptr: ptr as *mut u32,
            byte_len: total_bytes,
            pixels_per_buf,
            pool_id,
            buf_ids: [b0, b1],
            busy: [false, false],
        })
    }

    fn acquire(&mut self) -> Option<(usize, u32, &mut [u32])> {
        let idx = if !self.busy[0] {
            0
        } else if !self.busy[1] {
            1
        } else {
            return None;
        };
        self.busy[idx] = true;
        // SAFETY: `self.ptr` points to `2 * pixels_per_buf` valid u32s; buffer `idx` is not held by compositor.
        let slice = unsafe { std::slice::from_raw_parts_mut(self.ptr.add(idx * self.pixels_per_buf), self.pixels_per_buf) };
        Some((idx, self.buf_ids[idx], slice))
    }

    fn destroy_wayland(&self, conn: &mut WlConn) {
        conn.buffer_destroy(self.buf_ids[0]);
        conn.buffer_destroy(self.buf_ids[1]);
        conn.shm_pool_destroy(self.pool_id);
    }
}

impl Drop for ShmPair {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` and `self.byte_len` came from `mmap`.
        unsafe {
            munmap(self.ptr as *mut c_void, self.byte_len);
        }
    }
}

struct OutputSurface {
    global_name: u32,
    surface_id: u32,
    layer_surface_id: u32,
    viewport_id: Option<u32>,
    logical_w: u32,
    logical_h: u32,
    render_w: usize,
    render_h: usize,
    configured: bool,
    frame_ready: bool,
    frame_cb: Option<u32>,
    shm: Option<ShmPair>,
}

pub struct WaylandOpts {
    pub screensaver: bool,
    pub fps: f32,
    pub render_width: usize,
    pub seed: u64,
    pub duration: Option<f32>,
    pub stats: Option<String>,
}

fn read_u32(p: &[u8], off: usize) -> u32 {
    u32::from_ne_bytes(p[off..off + 4].try_into().unwrap())
}

fn read_i32(p: &[u8], off: usize) -> i32 {
    i32::from_ne_bytes(p[off..off + 4].try_into().unwrap())
}

fn read_str(p: &[u8], off: usize) -> (&str, usize) {
    let len = read_u32(p, off) as usize;
    let end = (off + 4 + len.saturating_sub(1)).min(p.len());
    let s = std::str::from_utf8(&p[off + 4..end]).unwrap_or("");
    let padded = (len + 3) & !3;
    (s, off + 4 + padded)
}

fn choose_render_size(logical_w: u32, logical_h: u32, max_dim: usize, has_viewporter: bool) -> (usize, usize) {
    let lw = logical_w.max(64) as usize;
    let lh = logical_h.max(64) as usize;
    if !has_viewporter || max_dim == 0 {
        return (lw, lh);
    }
    let longest = lw.max(lh);
    if longest <= max_dim {
        return (lw, lh);
    }
    let scale = max_dim as f32 / longest as f32;
    let rw = ((lw as f32 * scale).round() as usize).max(64) & !1;
    let rh = ((lh as f32 * scale).round() as usize).max(64) & !1;
    (rw.max(64), rh.max(64))
}

struct State {
    conn: WlConn,
    registry_id: u32,
    compositor_id: Option<u32>,
    compositor_ver: u32,
    shm_id: Option<u32>,
    layer_shell_id: Option<u32>,
    viewporter_id: Option<u32>,
    seat_id: Option<u32>,
    pointer_id: Option<u32>,
    keyboard_id: Option<u32>,
    touch_id: Option<u32>,
    outputs: Vec<OutputSurface>,
    pending_outputs: Vec<(u32, u32)>,
    pointer_origin: Option<(f32, f32)>,
    kb_entered: bool,
    kb_left_at: Option<Instant>,
    screensaver: bool,
    render_width: usize,
    started: Instant,
    quit_reason: &'static str,
    skip_act: bool,
    next_palette: bool,
}

impl State {
    fn create_output_surface(&mut self, global_name: u32, output_id: u32) {
        let (Some(comp), Some(shell)) = (self.compositor_id, self.layer_shell_id) else {
            self.pending_outputs.push((global_name, output_id));
            return;
        };
        let surface_id = self.conn.compositor_create_surface(comp);
        let viewport_id = self.viewporter_id.map(|vp| self.conn.viewporter_get_viewport(vp, surface_id));
        let ls_id = self.conn.layer_shell_get_surface(shell, surface_id, output_id, LAYER_OVERLAY, "org.omarchy.screensaver");
        self.conn.layer_surface_set_anchor(ls_id, ANCHOR_ALL);
        self.conn.layer_surface_set_size(ls_id, 0, 0);
        self.conn.layer_surface_set_exclusive_zone(ls_id, -1);
        self.conn.layer_surface_set_keyboard_interactivity(ls_id, KB_INTERACTIVITY_EXCLUSIVE);
        self.conn.surface_commit(surface_id);

        self.outputs.push(OutputSurface {
            global_name,
            surface_id,
            layer_surface_id: ls_id,
            viewport_id,
            logical_w: 0,
            logical_h: 0,
            render_w: 0,
            render_h: 0,
            configured: false,
            frame_ready: false,
            frame_cb: None,
            shm: None,
        });
    }

    fn handle_event(&mut self, obj: u32, op: u16, p: &[u8]) -> io::Result<()> {
        if obj == WL_DISPLAY_ID {
            if op == 0 && p.len() >= 12 {
                let err_obj = read_u32(p, 0);
                let code = read_u32(p, 4);
                let (msg, _) = read_str(p, 8);
                return Err(io::Error::new(
                    io::ErrorKind::Other,
                    format!("Wayland protocol error on object {err_obj} (code {code}): {msg}"),
                ));
            }
            return Ok(());
        }

        if obj == self.registry_id {
            if op == 0 && p.len() >= 12 {
                let name = read_u32(p, 0);
                let (iface, next) = read_str(p, 4);
                let ver = if next + 4 <= p.len() { read_u32(p, next) } else { 1 };
                match iface {
                    "wl_compositor" if self.compositor_id.is_none() => {
                        let v = ver.min(4);
                        self.compositor_ver = v;
                        self.compositor_id = Some(self.conn.registry_bind(self.registry_id, name, iface, v));
                    }
                    "wl_shm" if self.shm_id.is_none() => {
                        self.shm_id = Some(self.conn.registry_bind(self.registry_id, name, iface, 1));
                    }
                    "zwlr_layer_shell_v1" if self.layer_shell_id.is_none() => {
                        self.layer_shell_id = Some(self.conn.registry_bind(self.registry_id, name, iface, ver.min(4)));
                    }
                    "wp_viewporter" if self.viewporter_id.is_none() => {
                        self.viewporter_id = Some(self.conn.registry_bind(self.registry_id, name, iface, 1));
                    }
                    "wl_seat" if self.seat_id.is_none() => {
                        self.seat_id = Some(self.conn.registry_bind(self.registry_id, name, iface, ver.min(5)));
                    }
                    "wl_output" => {
                        let out_id = self.conn.registry_bind(self.registry_id, name, iface, ver.min(4));
                        self.create_output_surface(name, out_id);
                    }
                    _ => {}
                }
            } else if op == 1 && p.len() >= 4 {
                let name = read_u32(p, 0);
                if let Some(pos) = self.outputs.iter().position(|o| o.global_name == name) {
                    let o = self.outputs.remove(pos);
                    if let Some(shm) = &o.shm {
                        shm.destroy_wayland(&mut self.conn);
                    }
                    if let Some(vp) = o.viewport_id {
                        self.conn.viewport_destroy(vp);
                    }
                    self.conn.layer_surface_destroy(o.layer_surface_id);
                    self.conn.surface_destroy(o.surface_id);
                }
            }
            return Ok(());
        }

        if Some(obj) == self.seat_id {
            if op == 0 && p.len() >= 4 {
                let caps = read_u32(p, 0);
                if caps & SEAT_CAP_POINTER != 0 && self.pointer_id.is_none() {
                    self.pointer_id = Some(self.conn.seat_get_pointer(obj));
                }
                if caps & SEAT_CAP_KEYBOARD != 0 && self.keyboard_id.is_none() {
                    self.keyboard_id = Some(self.conn.seat_get_keyboard(obj));
                }
                if caps & SEAT_CAP_TOUCH != 0 && self.touch_id.is_none() {
                    self.touch_id = Some(self.conn.seat_get_touch(obj));
                }
            }
            return Ok(());
        }

        let grace_over = self.started.elapsed() >= Duration::from_millis(400);

        if Some(obj) == self.pointer_id {
            match op {
                0 if p.len() >= 16 => {
                    // enter(serial, surface, x, y): hide cursor immediately & record entry pos.
                    let serial = read_u32(p, 0);
                    let x = read_i32(p, 8) as f32 / 256.0;
                    let y = read_i32(p, 12) as f32 / 256.0;
                    self.conn.pointer_set_cursor_hidden(obj, serial);
                    self.pointer_origin = Some((x, y));
                }
                2 if p.len() >= 12 => {
                    // motion(time, x, y)
                    let x = read_i32(p, 4) as f32 / 256.0;
                    let y = read_i32(p, 8) as f32 / 256.0;
                    if let Some((ox, oy)) = self.pointer_origin {
                        if grace_over && self.screensaver {
                            let dx = x - ox;
                            let dy = y - oy;
                            if dx * dx + dy * dy > 16.0 {
                                self.quit_reason = "pointer motion";
                                QUIT.store(true, Ordering::SeqCst);
                            }
                        }
                    } else {
                        self.pointer_origin = Some((x, y));
                    }
                }
                3 if p.len() >= 16 => {
                    // button(serial, time, button, state): state 1 = pressed.
                    let state = read_u32(p, 12);
                    if state == 1 && grace_over {
                        self.quit_reason = "pointer button";
                        QUIT.store(true, Ordering::SeqCst);
                    }
                }
                4 => {
                    // axis (scroll)
                    if grace_over && self.screensaver {
                        self.quit_reason = "pointer scroll";
                        QUIT.store(true, Ordering::SeqCst);
                    }
                }
                _ => {}
            }
            return Ok(());
        }

        if Some(obj) == self.keyboard_id {
            match op {
                1 => {
                    // enter
                    self.kb_entered = true;
                    self.kb_left_at = None;
                }
                2 => {
                    // leave: wait briefly in case focus merely moved between our own outputs.
                    if self.kb_entered && grace_over && self.screensaver {
                        self.kb_left_at = Some(Instant::now());
                    }
                }
                3 if p.len() >= 16 => {
                    // key(serial, time, key, state): state 1 = pressed.
                    let key = read_u32(p, 8);
                    let state = read_u32(p, 12);
                    if state == 1 && self.started.elapsed() >= Duration::from_millis(200) {
                        if !self.screensaver && key == KEY_N {
                            self.skip_act = true;
                        } else if !self.screensaver && key == KEY_P {
                            self.next_palette = true;
                        } else {
                            self.quit_reason = "key";
                            QUIT.store(true, Ordering::SeqCst);
                        }
                    }
                }
                _ => {}
            }
            return Ok(());
        }

        if Some(obj) == self.touch_id {
            if op == 0 && grace_over {
                self.quit_reason = "touch";
                QUIT.store(true, Ordering::SeqCst);
            }
            return Ok(());
        }

        // Check per-output events: layer_surface, frame callbacks, buffer releases.
        let mut closed_idx = None;
        for (idx, out) in self.outputs.iter_mut().enumerate() {
            if obj == out.layer_surface_id {
                if op == 0 && p.len() >= 12 {
                    let serial = read_u32(p, 0);
                    let w = read_u32(p, 4);
                    let h = read_u32(p, 8);
                    self.conn.layer_surface_ack_configure(obj, serial);
                    if w > 0 && h > 0 && (w != out.logical_w || h != out.logical_h || out.shm.is_none()) {
                        out.logical_w = w;
                        out.logical_h = h;
                        let (rw, rh) = choose_render_size(w, h, self.render_width, out.viewport_id.is_some());
                        out.render_w = rw;
                        out.render_h = rh;
                        if let Some(old) = out.shm.take() {
                            old.destroy_wayland(&mut self.conn);
                        }
                        if let Some(shm_id) = self.shm_id {
                            out.shm = Some(ShmPair::new(&mut self.conn, shm_id, rw, rh)?);
                        }
                        if let Some(vp) = out.viewport_id {
                            self.conn.viewport_set_destination(vp, w as i32, h as i32);
                        }
                        if let Some(comp) = self.compositor_id {
                            let reg = self.conn.compositor_create_region(comp);
                            self.conn.region_add(reg, 0, 0, w as i32, h as i32);
                            self.conn.surface_set_opaque_region(out.surface_id, reg);
                            self.conn.region_destroy(reg);
                        }
                    }
                    out.configured = true;
                    out.frame_ready = true;
                } else if op == 1 {
                    closed_idx = Some(idx);
                    break;
                }
                return Ok(());
            }
            if out.frame_cb == Some(obj) && op == 0 {
                out.frame_cb = None;
                out.frame_ready = true;
                return Ok(());
            }
            if let Some(shm) = &mut out.shm {
                if shm.buf_ids[0] == obj && op == 0 {
                    shm.busy[0] = false;
                    return Ok(());
                }
                if shm.buf_ids[1] == obj && op == 0 {
                    shm.busy[1] = false;
                    return Ok(());
                }
            }
        }
        if let Some(idx) = closed_idx {
            let o = self.outputs.remove(idx);
            if let Some(shm) = &o.shm {
                shm.destroy_wayland(&mut self.conn);
            }
            if let Some(vp) = o.viewport_id {
                self.conn.viewport_destroy(vp);
            }
            self.conn.layer_surface_destroy(o.layer_surface_id);
            self.conn.surface_destroy(o.surface_id);
            if self.outputs.is_empty() {
                self.quit_reason = "surface closed";
                QUIT.store(true, Ordering::SeqCst);
            }
        }
        Ok(())
    }

    fn roundtrip(&mut self) -> io::Result<()> {
        let cb = self.conn.display_sync();
        self.conn.flush()?;
        loop {
            self.conn.read_available()?;
            while let Some((obj, op, p)) = self.conn.next_event() {
                if obj == cb && op == 0 {
                    return Ok(());
                }
                self.handle_event(obj, op, &p)?;
            }
            self.conn.wait_readable(50);
        }
    }
}

pub fn run(opts: &WaylandOpts, mut scene: Scene) -> Result<(), String> {
    crate::term::install_signal_handlers();

    let _lock = if opts.screensaver {
        match InstanceLock::try_acquire() {
            Some(l) => Some(l),
            None => return Ok(()), // Another instance is already running.
        }
    } else {
        None
    };

    let mut conn = WlConn::connect().map_err(|e| format!("Wayland connect failed: {e}"))?;
    let registry_id = conn.display_get_registry();
    let started = Instant::now();

    let mut st = State {
        conn,
        registry_id,
        compositor_id: None,
        compositor_ver: 1,
        shm_id: None,
        layer_shell_id: None,
        viewporter_id: None,
        seat_id: None,
        pointer_id: None,
        keyboard_id: None,
        touch_id: None,
        outputs: Vec::new(),
        pending_outputs: Vec::new(),
        pointer_origin: None,
        kb_entered: false,
        kb_left_at: None,
        screensaver: opts.screensaver,
        render_width: opts.render_width,
        started,
        quit_reason: "signal",
        skip_act: false,
        next_palette: false,
    };

    // Roundtrip 1: discover globals.
    st.roundtrip().map_err(|e| format!("Wayland init failed: {e}"))?;
    if st.compositor_id.is_none() || st.shm_id.is_none() || st.layer_shell_id.is_none() {
        return Err("Wayland compositor missing wl_compositor, wl_shm, or zwlr_layer_shell_v1".into());
    }

    // Create surfaces for outputs discovered before compositor/layer_shell arrived.
    let pending = std::mem::take(&mut st.pending_outputs);
    for (gname, oid) in pending {
        st.create_output_surface(gname, oid);
    }
    if st.outputs.is_empty() {
        // Fallback: single surface on default output (0).
        st.create_output_surface(0, 0);
    }

    // Roundtrip 2: receive seat capabilities & initial layer_surface configure events.
    st.roundtrip().map_err(|e| format!("Wayland configure failed: {e}"))?;

    // Watch Omarchy's lock screen state in --screensaver mode so locking always stops us.
    let locked_flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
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

    let frame_period = Duration::from_secs_f32(1.0 / opts.fps.max(1.0));
    let mut renderers: HashMap<(usize, usize), Renderer> = HashMap::new();
    let mut rendered_cache: HashMap<(usize, usize), Vec<u32>> = HashMap::new();
    let mut last_tick = Instant::now();
    let mut next_frame_at = Instant::now();
    let mut frames = 0u64;
    let mut busy_render = Duration::ZERO;
    let use_buf_damage = st.compositor_ver >= 4;

    while !QUIT.load(Ordering::SeqCst) {
        if opts.duration.is_some_and(|d| started.elapsed().as_secs_f32() >= d) {
            st.quit_reason = "duration";
            break;
        }
        if let Err(e) = st.conn.read_available() {
            st.quit_reason = "compositor disconnected";
            let _ = e;
            break;
        }
        while let Some((obj, op, p)) = st.conn.next_event() {
            if let Err(e) = st.handle_event(obj, op, &p) {
                return Err(format!("{e}"));
            }
        }
        if st.kb_left_at.is_some_and(|t| t.elapsed() >= Duration::from_millis(200)) {
            st.quit_reason = "focus lost";
            QUIT.store(true, Ordering::SeqCst);
        }
        if QUIT.load(Ordering::SeqCst) {
            break;
        }

        if st.skip_act {
            st.skip_act = false;
            scene.skip_act();
        }
        if st.next_palette {
            st.next_palette = false;
            scene.next_palette();
        }

        let now = Instant::now();
        let any_ready = st.outputs.iter().any(|o| o.configured && o.frame_ready && o.shm.is_some());
        if any_ready && now >= next_frame_at {
            let t0 = Instant::now();
            let dt = last_tick.elapsed().as_secs_f32().min(0.1);
            last_tick = t0;
            scene.update(dt);

            // Cache rendered pixel slices per `(rw, rh)` so identical monitors render only once.
            for buf in rendered_cache.values_mut() {
                buf.clear();
            }
            let multi_same = st.outputs.len() > 1;

            for out in st.outputs.iter_mut() {
                if !out.configured || !out.frame_ready {
                    continue;
                }
                let (rw, rh) = (out.render_w, out.render_h);
                let Some(shm) = out.shm.as_mut() else { continue };
                let Some((_idx, buf_id, dst)) = shm.acquire() else { continue };

                if let Some(cached) = rendered_cache.get(&(rw, rh)).filter(|c| !c.is_empty()) {
                    dst.copy_from_slice(cached);
                } else {
                    let r = renderers.entry((rw, rh)).or_insert_with(|| Renderer::new(rw, rh, 1.0, opts.seed));
                    let cam = Camera::orbit(&scene, scene.time, rw, rh, 1.0);
                    r.render_xrgb(&scene, &cam, dst);
                    if multi_same {
                        let entry = rendered_cache.entry((rw, rh)).or_default();
                        entry.extend_from_slice(dst);
                    }
                }

                st.conn.surface_attach(out.surface_id, buf_id);
                if use_buf_damage {
                    st.conn.surface_damage(out.surface_id, rw as i32, rh as i32, true);
                } else {
                    st.conn.surface_damage(out.surface_id, out.logical_w as i32, out.logical_h as i32, false);
                }
                let cb = st.conn.surface_frame(out.surface_id);
                out.frame_cb = Some(cb);
                out.frame_ready = false;
                st.conn.surface_commit(out.surface_id);
            }

            if st.conn.flush().is_err() {
                st.quit_reason = "compositor disconnected";
                break;
            }
            busy_render += t0.elapsed();
            frames += 1;

            next_frame_at += frame_period;
            let after = Instant::now();
            if next_frame_at < after {
                next_frame_at = after;
            }
        } else {
            let wait_ms = if any_ready {
                next_frame_at
                    .saturating_duration_since(now)
                    .as_millis()
                    .clamp(1, 50) as i32
            } else {
                16
            };
            st.conn.wait_readable(wait_ms);
        }
    }

    if locked_flag.load(Ordering::SeqCst) {
        st.quit_reason = "session locked";
    }

    // Cleanly tear down surfaces before closing socket.
    for out in &st.outputs {
        if let Some(shm) = &out.shm {
            shm.destroy_wayland(&mut st.conn);
        }
        if let Some(vp) = out.viewport_id {
            st.conn.viewport_destroy(vp);
        }
        st.conn.layer_surface_destroy(out.layer_surface_id);
        st.conn.surface_destroy(out.surface_id);
    }
    let _ = st.conn.flush();

    if let Some(path) = &opts.stats {
        let secs = started.elapsed().as_secs_f64().max(1e-6);
        let (rw, rh) = st.outputs.first().map(|o| (o.render_w, o.render_h)).unwrap_or_default();
        let line = format!(
            "{frames} frames in {secs:.1}s = {:.1} fps, {rw}x{rh} px (wayland), render {:.2} ms, exit: {}\n",
            frames as f64 / secs,
            busy_render.as_secs_f64() * 1000.0 / frames.max(1) as f64,
            st.quit_reason
        );
        let _ = std::fs::write(path, line);
    }

    Ok(())
}
