//! Terminal plumbing: window size, raw input, signals, and a diffing
//! truecolor half-block encoder (two pixels per cell).

use std::fs::File;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};

use crate::pool::{SendPtr, ThreadPool};

pub static QUIT: AtomicBool = AtomicBool::new(false);
pub static RESIZED: AtomicBool = AtomicBool::new(false);

#[repr(C)]
#[derive(Default)]
struct WinSize {
    rows: u16,
    cols: u16,
    xpix: u16,
    ypix: u16,
}

extern "C" {
    fn ioctl(fd: i32, req: u64, ...) -> i32;
    fn signal(sig: i32, handler: usize) -> usize;
}

const TIOCGWINSZ: u64 = 0x5413;

pub struct Size {
    pub cols: usize,
    pub rows: usize,
    /// Height / width of one half-block pixel.
    pub pixel_aspect: f32,
}

pub fn size() -> Option<Size> {
    let mut ws = WinSize::default();
    // SAFETY: TIOCGWINSZ writes a `struct winsize` into the pointer we pass.
    let r = unsafe { ioctl(1, TIOCGWINSZ, &mut ws as *mut WinSize) };
    if r != 0 || ws.cols == 0 || ws.rows == 0 {
        return None;
    }
    let pixel_aspect = if ws.xpix > 0 && ws.ypix > 0 {
        (ws.ypix as f32 / (ws.rows as f32 * 2.0)) / (ws.xpix as f32 / ws.cols as f32)
    } else {
        1.0
    };
    Some(Size { cols: ws.cols as usize, rows: ws.rows as usize, pixel_aspect })
}

extern "C" fn on_quit(_: i32) {
    QUIT.store(true, Ordering::SeqCst);
}

extern "C" fn on_winch(_: i32) {
    RESIZED.store(true, Ordering::SeqCst);
}

pub fn install_signal_handlers() {
    // SAFETY: the handlers only store to atomics, which is async-signal-safe.
    unsafe {
        for sig in [1, 2, 3, 15] {
            signal(sig, on_quit as extern "C" fn(i32) as usize);
        }
        signal(28, on_winch as extern "C" fn(i32) as usize);
    }
}

fn stty(args: &[&str]) -> Option<String> {
    let tty = File::open("/dev/tty").ok()?;
    let out = Command::new("stty").args(args).stdin(tty).stderr(Stdio::null()).output().ok()?;
    out.status.success().then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
}

/// Puts the tty into raw-ish mode for the lifetime of the guard.
pub struct RawMode {
    saved: Option<String>,
}

impl RawMode {
    pub fn enable() -> RawMode {
        let saved = stty(&["-g"]);
        stty(&["-icanon", "-echo", "-isig", "min", "1", "time", "0"]);
        RawMode { saved }
    }
}

impl Drop for RawMode {
    fn drop(&mut self) {
        if let Some(s) = &self.saved {
            stty(&[s.as_str()]);
        }
    }
}

pub const ENTER: &str = "\x1b[?1049h\x1b[?25l\x1b[?7l\x1b[0m\x1b[2J";
pub const LEAVE: &str = "\x1b[0m\x1b[?7h\x1b[?25h\x1b[?1049l";
pub const MOUSE_ON: &str = "\x1b[?1003h\x1b[?1006h";
pub const MOUSE_OFF: &str = "\x1b[?1003l\x1b[?1006l";

pub struct Encoder {
    prev: Vec<u64>,
    parts: Vec<Vec<u8>>,
    cols: usize,
    rows: usize,
}

const UPPER_HALF: &[u8] = "▀".as_bytes();
const LOWER_HALF: &[u8] = "▄".as_bytes();
const FULL_BLOCK: &[u8] = "█".as_bytes();

/// Compile-time decimal lookup table for 0..=255 (eliminates divisions in RGB formatting).
const DEC: [([u8; 3], u8); 256] = {
    let mut t = [([0u8; 3], 0u8); 256];
    let mut i = 0usize;
    while i < 256 {
        if i < 10 {
            t[i] = ([b'0' + i as u8, 0, 0], 1);
        } else if i < 100 {
            t[i] = ([b'0' + (i / 10) as u8, b'0' + (i % 10) as u8, 0], 2);
        } else {
            t[i] = ([b'0' + (i / 100) as u8, b'0' + ((i / 10) % 10) as u8, b'0' + (i % 10) as u8], 3);
        }
        i += 1;
    }
    t
};

impl Encoder {
    pub fn new(cols: usize, rows: usize) -> Encoder {
        let nt = ThreadPool::global().num_threads();
        let rows_per = rows.div_ceil(nt).max(1);
        let parts = (0..nt).map(|_| Vec::with_capacity(rows_per * cols * 12)).collect();
        Encoder { prev: vec![u64::MAX; cols * rows], parts, cols, rows }
    }

    /// Encode an RGB image of `cols` x `h` pixels (two per cell) into `out`,
    /// emitting only cells that changed. Bands of rows are encoded in parallel.
    pub fn encode_into(&mut self, rgb: &[u8], h: usize, out: &mut Vec<u8>) {
        let (cols, rows) = (self.cols, self.rows);
        let pool = ThreadPool::global();
        let nt = pool.num_threads();
        let rows_per = rows.div_ceil(nt).max(1);
        let prev_ptr = SendPtr(self.prev.as_mut_ptr());
        let parts_ptr = SendPtr(self.parts.as_mut_ptr());

        pool.run(|band, _| {
            // SAFETY: each band owns disjoint slices of `self.prev` and its own `self.parts[band]`.
            // Move the Vec header to the stack to avoid cache-line false sharing across workers.
            let slot = unsafe { &mut *parts_ptr.add(band) };
            let mut buf = std::mem::take(slot);
            buf.clear();
            let first_row = band * rows_per;
            if first_row < rows {
                let band_rows = (rows - first_row).min(rows_per);
                let prev = unsafe { std::slice::from_raw_parts_mut(prev_ptr.add(first_row * cols), band_rows * cols) };
                encode_band(rgb, cols, h, first_row, prev, &mut buf);
            }
            *slot = buf;
        });

        let total: usize = self.parts.iter().map(Vec::len).sum::<usize>() + 16;
        out.clear();
        if out.capacity() < total {
            out.reserve(total - out.capacity());
        }
        out.extend_from_slice(b"\x1b[?2026h");
        for p in &self.parts {
            out.extend_from_slice(p);
        }
        out.extend_from_slice(b"\x1b[?2026l");
    }
}

fn encode_band(rgb: &[u8], w: usize, h: usize, first_row: usize, prev: &mut [u64], out: &mut Vec<u8>) {
    let mut fg = u32::MAX;
    let mut bg = u32::MAX;
    let mut cur_r = usize::MAX;
    let mut cur_c = usize::MAX;
    let band_rows = prev.len() / w;

    for lr in 0..band_rows {
        let r = first_row + lr;
        let y_top = (r * 2).min(h - 1);
        let y_bot = (r * 2 + 1).min(h - 1);
        let row_top = &rgb[y_top * w * 3..(y_top + 1) * w * 3];
        let row_bot = &rgb[y_bot * w * 3..(y_bot + 1) * w * 3];
        let prev_row = &mut prev[lr * w..(lr + 1) * w];

        for c in 0..w {
            let o = c * 3;
            // Drop the lowest bit: invisible, but stops tiny gradient flicker from forcing cell rewrites.
            let top = ((row_top[o] as u32 & 0xFE) << 16) | ((row_top[o + 1] as u32 & 0xFE) << 8) | (row_top[o + 2] as u32 & 0xFE);
            let bot = ((row_bot[o] as u32 & 0xFE) << 16) | ((row_bot[o + 1] as u32 & 0xFE) << 8) | (row_bot[o + 2] as u32 & 0xFE);
            let key = ((top as u64) << 32) | bot as u64;
            if prev_row[c] == key {
                continue;
            }
            prev_row[c] = key;

            if cur_r != r || cur_c != c {
                if cur_r == r && c > cur_c && c - cur_c <= 99 {
                    let dx = c - cur_c;
                    out.extend_from_slice(b"\x1b[");
                    if dx > 1 {
                        push_num(out, dx);
                    }
                    out.push(b'C');
                } else {
                    out.extend_from_slice(b"\x1b[");
                    push_num(out, r + 1);
                    out.push(b';');
                    push_num(out, c + 1);
                    out.push(b'H');
                }
            }

            if top == bot {
                if bg == top {
                    out.push(b' ');
                } else if fg == top {
                    out.extend_from_slice(FULL_BLOCK);
                } else {
                    out.extend_from_slice(b"\x1b[48;2;");
                    push_rgb(out, top);
                    out.push(b'm');
                    bg = top;
                    out.push(b' ');
                }
            } else if fg == top && bg == bot {
                out.extend_from_slice(UPPER_HALF);
            } else if bg == top && fg == bot {
                out.extend_from_slice(LOWER_HALF);
            } else if bg == top {
                // Keep bg=top, only update fg=bot and draw lower half-block.
                out.extend_from_slice(b"\x1b[38;2;");
                push_rgb(out, bot);
                out.push(b'm');
                fg = bot;
                out.extend_from_slice(LOWER_HALF);
            } else if fg == bot {
                // Keep fg=bot, only update bg=top and draw lower half-block.
                out.extend_from_slice(b"\x1b[48;2;");
                push_rgb(out, top);
                out.push(b'm');
                bg = top;
                out.extend_from_slice(LOWER_HALF);
            } else {
                let set_fg = fg != top;
                let set_bg = bg != bot;
                out.extend_from_slice(b"\x1b[");
                if set_fg {
                    out.extend_from_slice(b"38;2;");
                    push_rgb(out, top);
                }
                if set_bg {
                    if set_fg {
                        out.push(b';');
                    }
                    out.extend_from_slice(b"48;2;");
                    push_rgb(out, bot);
                }
                out.push(b'm');
                fg = top;
                bg = bot;
                out.extend_from_slice(UPPER_HALF);
            }

            if c + 1 < w {
                cur_r = r;
                cur_c = c + 1;
            } else {
                cur_r = usize::MAX;
                cur_c = usize::MAX;
            }
        }
    }
}

#[inline(always)]
fn push_u8(out: &mut Vec<u8>, v: u8) {
    let (bytes, len) = DEC[v as usize];
    out.extend_from_slice(&bytes[..len as usize]);
}

fn push_num(out: &mut Vec<u8>, n: usize) {
    if n < 256 {
        push_u8(out, n as u8);
        return;
    }
    let mut buf = [0u8; 20];
    let mut i = buf.len();
    let mut n = n;
    loop {
        i -= 1;
        buf[i] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    out.extend_from_slice(&buf[i..]);
}

#[inline(always)]
fn push_rgb(out: &mut Vec<u8>, c: u32) {
    push_u8(out, (c >> 16) as u8);
    out.push(b';');
    push_u8(out, (c >> 8) as u8);
    out.push(b';');
    push_u8(out, c as u8);
}
