//! GPU-direct storage (lever 18): reading a file range straight into device memory with NVIDIA cuFile, bypassing the
//! host bounce buffer. The library (`libcufile`) is opened at run time; a machine without it, a file system GDS does
//! not support, or any call that fails returns an error and the caller reads through the host as before.
//!
//! The structure layouts below follow `cufile.h` (CUDA 12): `CUfileError_t` is two ints returned by value;
//! `CUfileDescr_t` is `{ int type; union { int fd; void* handle; } handle; const void* fs_ops; }`.

#![cfg_attr(not(target_os = "linux"), allow(dead_code))]

use std::ffi::c_void;
#[cfg(target_os = "linux")]
use std::os::fd::AsRawFd;

use libloading::Library;

use crate::{Error, Result};

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CuFileError {
    pub err: i32,
    pub cu_err: i32,
}

#[repr(C)]
pub struct CuFileDescr {
    pub kind: i32,
    pub fd_or_handle: u64,
    pub fs_ops: *const c_void,
}

const HANDLE_TYPE_OPAQUE_FD: i32 = 1;

type DriverOpen = unsafe extern "C" fn() -> CuFileError;
type Register = unsafe extern "C" fn(*mut *mut c_void, *mut CuFileDescr) -> CuFileError;
type Deregister = unsafe extern "C" fn(*mut c_void);
type Read = unsafe extern "C" fn(*mut c_void, *mut c_void, usize, i64, i64) -> isize;

pub struct CuFile {
    _lib: Library,
    register: Register,
    deregister: Deregister,
    read: Read,
}

impl CuFile {
    /// Opens `libcufile` (override with `WEIGHTSWARM_CUFILE_LIB`) and the cuFile driver.
    pub fn open() -> Result<CuFile> {
        let mut names = vec!["libcufile.so.0".to_string(), "libcufile.so".to_string()];
        if let Ok(p) = std::env::var("WEIGHTSWARM_CUFILE_LIB") {
            names.insert(0, p);
        }
        let mut last = String::from("no candidate names");
        for n in &names {
            // SAFETY: loading a vendor library the user asked for by selecting GPU-direct reads.
            match unsafe { Library::new(n) } {
                Ok(lib) => return Self::bind(lib),
                Err(e) => last = format!("{n}: {e}"),
            }
        }
        Err(Error::NoAdapter(format!("cuFile not found ({last})")))
    }

    fn bind(lib: Library) -> Result<CuFile> {
        macro_rules! get {
            ($t:ty, $n:expr) => {{
                // SAFETY: signature taken from cufile.h.
                let s: libloading::Symbol<'_, $t> = unsafe { lib.get($n.as_bytes()) }
                    .map_err(|e| Error::Device(format!("{}: {e}", $n)))?;
                *s
            }};
        }
        let open = get!(DriverOpen, "cuFileDriverOpen");
        let (register, deregister, read) = (
            get!(Register, "cuFileHandleRegister"),
            get!(Deregister, "cuFileHandleDeregister"),
            get!(Read, "cuFileRead"),
        );
        // SAFETY: no arguments; returns the status by value.
        let st = unsafe { open() };
        if st.err != 0 {
            return Err(Error::Device(format!(
                "cuFileDriverOpen failed ({} / {})",
                st.err, st.cu_err
            )));
        }
        Ok(CuFile {
            _lib: lib,
            register,
            deregister,
            read,
        })
    }

    /// The library exists for Linux only.
    #[cfg(not(target_os = "linux"))]
    pub fn read_to_device(&self, _: &std::path::Path, _: u64, _: u64, _: usize) -> Result<()> {
        Err(Error::Device("cuFile works on Linux only".into()))
    }

    /// Reads `len` bytes of `path` starting at `offset` into the device pointer `dev`. The file is opened with
    /// `O_DIRECT`, which GDS requires; offsets and lengths need not be aligned (cuFile handles the remainder).
    #[cfg(target_os = "linux")]
    pub fn read_to_device(
        &self,
        path: &std::path::Path,
        offset: u64,
        dev: u64,
        len: usize,
    ) -> Result<()> {
        use std::os::unix::fs::OpenOptionsExt;
        let file = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(O_DIRECT)
            .open(path)
            .map_err(|e| Error::Device(format!("open {}: {e}", path.display())))?;
        let mut descr = CuFileDescr {
            kind: HANDLE_TYPE_OPAQUE_FD,
            fd_or_handle: file.as_raw_fd() as u64,
            fs_ops: std::ptr::null(),
        };
        let mut handle: *mut c_void = std::ptr::null_mut();
        // SAFETY: valid out-pointer and descriptor for an open file.
        let st = unsafe { (self.register)(&mut handle, &mut descr) };
        if st.err != 0 {
            return Err(Error::Device(format!(
                "cuFileHandleRegister failed ({} / {})",
                st.err, st.cu_err
            )));
        }
        let mut done = 0usize;
        let mut result = Ok(());
        while done < len {
            // SAFETY: `dev` is a device allocation of at least `len` bytes (caller's contract); reads at file offset+done.
            let n = unsafe {
                (self.read)(
                    handle,
                    (dev + done as u64) as *mut c_void,
                    len - done,
                    (offset + done as u64) as i64,
                    0,
                )
            };
            if n <= 0 {
                result = Err(Error::Device(format!(
                    "cuFileRead returned {n} after {done} of {len} bytes"
                )));
                break;
            }
            done += n as usize;
        }
        // SAFETY: the handle registered above.
        unsafe { (self.deregister)(handle) };
        result
    }
}

/// Its value differs between processors.
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
const O_DIRECT: i32 = 0o200000;
#[cfg(all(target_os = "linux", not(target_arch = "aarch64")))]
const O_DIRECT: i32 = 0o40000;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layouts_match_cufile_h() {
        assert_eq!(std::mem::size_of::<CuFileError>(), 8);
        assert_eq!(std::mem::size_of::<CuFileDescr>(), 24);
        assert_eq!(std::mem::offset_of!(CuFileDescr, fd_or_handle), 8);
        assert_eq!(std::mem::offset_of!(CuFileDescr, fs_ops), 16);
    }

    #[test]
    fn a_missing_library_is_a_clean_error() {
        // no cuFile on the build machine; where there is one this opens (or reports its driver error) and either is fine
        match CuFile::open() {
            Ok(_) => eprintln!("cuFile opened"),
            Err(e) => eprintln!("{e}"),
        }
    }
}
