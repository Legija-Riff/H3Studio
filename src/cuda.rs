use anyhow::{anyhow, Context, Result};
use libloading::Library;
use std::ffi::{c_char, c_int, c_uint, CStr};

#[repr(C)]
#[derive(Clone, Copy)] struct CuDevice(i_int);
type i_int = c_int;
type CuInit = unsafe extern "C" fn(c_uint) -> c_int;
type CuDeviceGet = unsafe extern "C" fn(*mut CuDevice, c_int) -> c_int;
type CuDeviceGetName = unsafe extern "C" fn(*mut c_char, c_int, CuDevice) -> c_int;
type CuDeviceTotalMem = unsafe extern "C" fn(*mut usize, CuDevice) -> c_int;

/// Dynamically probes the NVIDIA driver without linking against CUDA at build time.
pub fn probe() -> Result<String> {
    #[cfg(target_os = "windows")]
    let library = unsafe { Library::new("nvcuda.dll") }.context("nvcuda.dll not found; install NVIDIA driver")?;
    #[cfg(not(target_os = "windows"))]
    let library = unsafe { Library::new("libcuda.so.1") }.context("CUDA driver library not found")?;

    unsafe {
        let init: libloading::Symbol<CuInit> = library.get(b"cuInit\0")?;
        let get: libloading::Symbol<CuDeviceGet> = library.get(b"cuDeviceGet\0")?;
        let get_name: libloading::Symbol<CuDeviceGetName> = library.get(b"cuDeviceGetName\0")?;
        let total_mem: libloading::Symbol<CuDeviceTotalMem> = library.get(b"cuDeviceTotalMem_v2\0").or_else(|_| library.get(b"cuDeviceTotalMem\0"))?;
        let status = init(0);
        if status != 0 { return Err(anyhow!("cuInit failed with CUDA driver status {status}")); }
        let mut device = CuDevice(0);
        let status = get(&mut device, 0);
        if status != 0 { return Err(anyhow!("cuDeviceGet failed with CUDA driver status {status}")); }
        let mut name = [0i8; 256];
        let status = get_name(name.as_mut_ptr(), name.len() as c_int, device);
        if status != 0 { return Err(anyhow!("cuDeviceGetName failed with CUDA driver status {status}")); }
        let mut bytes = 0usize;
        let status = total_mem(&mut bytes, device);
        if status != 0 { return Err(anyhow!("cuDeviceTotalMem failed with CUDA driver status {status}")); }
        let name = CStr::from_ptr(name.as_ptr()).to_string_lossy();
        Ok(format!("CUDA driver initialized\nDevice 0: {name}\nVRAM: {:.2} GiB", bytes as f64 / 1_073_741_824.0))
    }
}
