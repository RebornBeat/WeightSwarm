//! Reads through io_uring (README §6.5): one large read becomes many smaller ones in flight at once, which is how an NVMe drive
//! reaches its bandwidth from a single thread. Each thread keeps its own ring. Where the kernel has no io_uring or forbids it
//! (containers often do), [`read_exact_at`] returns `None` once and the caller reads the ordinary way from then on.
//!
//! Off unless `WEIGHTSWARM_URING=1`: on the one machine it was measured on (a virtual disk, page cache dropped) it was slower
//! than ordinary reads, 1.5-1.9 against 2.4-3.0 GB/s. `cargo run --release -p ws-store --example read_bench FILE` compares
//! the two on a drive that may profit.

use std::cell::RefCell;
use std::fs::File;
use std::io;
use std::os::fd::AsRawFd;
use std::sync::atomic::{AtomicBool, Ordering};

use io_uring::{IoUring, opcode, types};

/// Reads at least this long are split; shorter ones gain nothing.
pub const MIN_LEN: usize = 256 << 10;
const PIECE: usize = 128 << 10;
const DEPTH: u32 = 32;

static UNAVAILABLE: AtomicBool = AtomicBool::new(false);

thread_local! {
    static RING: RefCell<Option<IoUring>> = const { RefCell::new(None) };
}

/// Whether reads were asked to go through io_uring, and it has not failed.
pub fn enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("WEIGHTSWARM_URING").is_some_and(|v| v != "0"))
        && !UNAVAILABLE.load(Ordering::Relaxed)
}

/// Fills `buf` from `offset`, or returns `None` when io_uring cannot be used here.
pub fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> Option<io::Result<()>> {
    if UNAVAILABLE.load(Ordering::Relaxed) {
        return None;
    }
    RING.with(|r| {
        let mut slot = r.try_borrow_mut().ok()?;
        if slot.is_none() {
            match IoUring::new(DEPTH) {
                Ok(ring) => *slot = Some(ring),
                Err(e) => {
                    UNAVAILABLE.store(true, Ordering::Relaxed);
                    tracing::info!("io_uring is not available ({e}); using ordinary reads");
                    return None;
                }
            }
        }
        let result = read_with(slot.as_mut()?, file, buf, offset);
        if result.is_err() {
            // whatever state the ring is in, start the next read with a new one
            *slot = None;
        }
        Some(result)
    })
}

fn read_with(ring: &mut IoUring, file: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    let fd = types::Fd(file.as_raw_fd());
    let base = buf.as_mut_ptr();
    let total = buf.len();
    // (start, end) of what a slot still has to read
    let mut slots: Vec<(usize, usize)> = Vec::with_capacity(DEPTH as usize);
    let (mut next, mut flying) = (0usize, 0usize);
    let mut failure: Option<io::Error> = None;
    let mut todo: Vec<usize> = Vec::with_capacity(DEPTH as usize);
    loop {
        while failure.is_none() && next < total && slots.len() < DEPTH as usize {
            let end = (next + PIECE).min(total);
            todo.push(slots.len());
            slots.push((next, end));
            next = end;
        }
        for s in todo.drain(..) {
            let (from, to) = slots[s];
            // SAFETY: `from < to <= total`, inside `buf`
            let at = unsafe { base.add(from) };
            let e = opcode::Read::new(fd, at, (to - from) as u32)
                .offset(offset + from as u64)
                .build()
                .user_data(s as u64);
            // SAFETY: the buffer and the file outlive the operation: this function does not return while any is in flight.
            // The queue holds DEPTH entries and at most DEPTH slots exist, so there is room.
            unsafe { ring.submission().push(&e) }
                .map_err(|_| io::Error::other("submission queue is full"))?;
            flying += 1;
        }
        if flying == 0 {
            return failure.map_or(Ok(()), Err);
        }
        match ring.submit_and_wait(1) {
            Ok(_) => {}
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            // the kernel may still be writing into `buf`: leaving now would be unsound
            Err(e) => abandon(ring, flying, &e),
        }
        let done: Vec<(u64, i32)> = ring
            .completion()
            .map(|c| (c.user_data(), c.result()))
            .collect();
        for (s, n) in done {
            flying -= 1;
            let s = s as usize;
            match n {
                n if n > 0 => slots[s].0 += n as usize,
                0 => {
                    failure.get_or_insert_with(|| io::ErrorKind::UnexpectedEof.into());
                    continue;
                }
                n if n == -libc_eintr() || n == -libc_eagain() => {}
                n => {
                    failure.get_or_insert_with(|| io::Error::from_raw_os_error(-n));
                    continue;
                }
            }
            if failure.is_some() {
                continue;
            }
            if slots[s].0 < slots[s].1 {
                todo.push(s); // a short read: ask for the rest
            } else if next < total {
                let end = (next + PIECE).min(total);
                slots[s] = (next, end);
                next = end;
                todo.push(s);
            }
        }
    }
}

const fn libc_eintr() -> i32 {
    4
}
const fn libc_eagain() -> i32 {
    11
}

/// Waiting itself failed with reads in flight. Keep asking; if the kernel never answers there is no safe way on.
fn abandon(ring: &mut IoUring, flying: usize, why: &io::Error) {
    for _ in 0..1000 {
        if ring.submit_and_wait(flying).is_ok() {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    eprintln!("io_uring stopped answering with reads in flight: {why}");
    std::process::abort();
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn reads_equal_ordinary_reads_and_a_short_file_is_an_error() {
        let mut f = tempfile::NamedTempFile::new().unwrap();
        let data: Vec<u8> = (0..9_000_001u32)
            .map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8)
            .collect();
        f.write_all(&data).unwrap();
        let file = f.reopen().unwrap();
        for (at, len) in [
            (0, 9_000_001),
            (7, 300_000),
            (4_000_003, 4_999_998),
            (100, 1),
            (5, 0),
        ] {
            let mut buf = vec![0u8; len];
            match read_exact_at(&file, &mut buf, at as u64) {
                None => return eprintln!("io_uring is not available here: skipped"),
                Some(r) => r.unwrap(),
            }
            assert!(buf == data[at..at + len], "{at}+{len}");
        }
        let mut buf = vec![0u8; 1_000_000];
        let r = read_exact_at(&file, &mut buf, 8_500_000).unwrap();
        assert_eq!(r.unwrap_err().kind(), io::ErrorKind::UnexpectedEof);
        // and the thread's next read works again
        read_exact_at(&file, &mut buf, 0).unwrap().unwrap();
        assert!(buf == data[..1_000_000]);
    }

    #[test]
    fn many_threads_read_at_once() {
        let mut f = tempfile::NamedTempFile::new().unwrap();
        let data: Vec<u8> = (0..4_000_000u32).map(|i| (i % 251) as u8).collect();
        f.write_all(&data).unwrap();
        std::thread::scope(|s| {
            for t in 0..8usize {
                let (file, data) = (f.reopen().unwrap(), &data);
                s.spawn(move || {
                    let mut buf = vec![0u8; 700_000];
                    for i in 0..20 {
                        let at = (t * 31_337 + i * 99_991) % 3_300_000;
                        match read_exact_at(&file, &mut buf, at as u64) {
                            None => return,
                            Some(r) => r.unwrap(),
                        }
                        assert!(buf == data[at..at + 700_000]);
                    }
                });
            }
        });
    }
}
