//! Lightweight persistent thread pool with zero external dependencies.
//!
//! Replaces per-pass `std::thread::scope` calls so worker threads are created
//! once and reused across every stage of every frame.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};

/// Wrapper to pass raw pointers across threads when disjoint partitions are guaranteed.
pub struct SendPtr<T>(pub *mut T);
impl<T> Copy for SendPtr<T> {}
impl<T> Clone for SendPtr<T> {
    fn clone(&self) -> Self {
        *self
    }
}
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}

impl<T> SendPtr<T> {
    #[inline(always)]
    pub unsafe fn add(&self, count: usize) -> *mut T {
        self.0.add(count)
    }
}

struct Job {
    func: fn(*const (), usize, usize),
    ctx: *const (),
    generation: usize,
}

// SAFETY: `Job` is only read by workers during `run`, which blocks until all
// workers finish before returning to the caller.
unsafe impl Send for Job {}

struct Inner {
    n_threads: usize,
    state: Mutex<Job>,
    wake: Condvar,
    done_count: AtomicUsize,
    done_mu: Mutex<()>,
    done_cv: Condvar,
}

fn noop(_: *const (), _: usize, _: usize) {}

pub struct ThreadPool {
    inner: &'static Inner,
}

impl ThreadPool {
    pub fn global() -> &'static ThreadPool {
        static POOL: OnceLock<ThreadPool> = OnceLock::new();
        POOL.get_or_init(ThreadPool::new)
    }

    fn new() -> ThreadPool {
        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .clamp(1, 8);
        let inner: &'static Inner = Box::leak(Box::new(Inner {
            n_threads,
            state: Mutex::new(Job { func: noop, ctx: std::ptr::null(), generation: 0 }),
            wake: Condvar::new(),
            done_count: AtomicUsize::new(0),
            done_mu: Mutex::new(()),
            done_cv: Condvar::new(),
        }));

        for tid in 1..n_threads {
            std::thread::Builder::new()
                .name(format!("eld-worker-{tid}"))
                .spawn(move || worker_loop(inner, tid))
                .expect("spawn worker thread");
        }
        ThreadPool { inner }
    }

    pub fn num_threads(&self) -> usize {
        self.inner.n_threads
    }

    /// Run `f(tid, n_threads)` across all `n_threads` threads (calling thread is `tid = 0`).
    pub fn run<F: Fn(usize, usize) + Sync>(&self, f: F) {
        let n = self.inner.n_threads;
        if n <= 1 {
            f(0, 1);
            return;
        }
        fn trampoline<F: Fn(usize, usize) + Sync>(ctx: *const (), tid: usize, n: usize) {
            // SAFETY: `ctx` points to `f` on the caller's stack, which remains
            // alive until all workers signal completion below.
            let f = unsafe { &*(ctx as *const F) };
            f(tid, n);
        }

        self.inner.done_count.store(0, Ordering::Release);
        {
            let mut st = self.inner.state.lock().unwrap();
            st.func = trampoline::<F>;
            st.ctx = (&f as *const F) as *const ();
            st.generation = st.generation.wrapping_add(1);
            self.inner.wake.notify_all();
        }

        // Calling thread executes partition 0 directly.
        f(0, n);

        // Wait for the remaining n - 1 worker threads.
        let target = n - 1;
        let mut spins = 0u32;
        while self.inner.done_count.load(Ordering::Acquire) < target {
            if spins < 256 {
                std::hint::spin_loop();
                spins += 1;
            } else {
                let mut guard = self.inner.done_mu.lock().unwrap();
                while self.inner.done_count.load(Ordering::Acquire) < target {
                    guard = self.inner.done_cv.wait(guard).unwrap();
                }
            }
        }
    }
}

fn worker_loop(inner: &'static Inner, tid: usize) {
    let n = inner.n_threads;
    let mut last_gen = 0usize;
    loop {
        let (func, ctx) = {
            let mut st = inner.state.lock().unwrap();
            while st.generation == last_gen {
                st = inner.wake.wait(st).unwrap();
            }
            last_gen = st.generation;
            (st.func, st.ctx)
        };
        func(ctx, tid, n);
        if inner.done_count.fetch_add(1, Ordering::AcqRel) + 1 == n - 1 {
            let _guard = inner.done_mu.lock().unwrap();
            inner.done_cv.notify_one();
        }
    }
}
