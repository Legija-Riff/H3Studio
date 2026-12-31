use anyhow::{anyhow, Context, Result};
use libloading::Library;
use std::{ffi::{c_char, CStr}, path::PathBuf};

#[repr(C)]
struct DeviceInfo {
    name: [c_char; 256],
    compute_major: i32,
    compute_minor: i32,
    multiprocessor_count: i32,
    total_global_memory: usize,
    runtime_version: i32,
    driver_version: i32,
}

type GetDeviceCount = unsafe extern "C" fn(*mut i32) -> i32;
type GetDeviceInfo = unsafe extern "C" fn(i32, *mut DeviceInfo) -> i32;
type SelfTest = unsafe extern "C" fn(i32, *mut f32) -> i32;
type LastError = unsafe extern "C" fn() -> *const c_char;
type AbiVersion = unsafe extern "C" fn() -> u32;

pub struct NativeCuda {
    _library: Library,
    get_device_info: GetDeviceInfo,
    self_test: SelfTest,
    last_error: LastError,
    device_count: i32,
    device_report: String,
}

impl NativeCuda {
    pub fn load() -> Result<Self> {
        let exe = std::env::current_exe().context("locating H3Studio executable")?;
        let root = exe.parent().context("executable has no parent directory")?;
        let candidates = [
            root.join("h3_cuda.dll"),
            root.join("runtime").join("h3_cuda.dll"),
            root.join("native").join("h3_cuda.dll"),
        ];
        let path = candidates.iter().find(|p| p.is_file()).cloned().ok_or_else(|| {
            anyhow!("h3_cuda.dll not found beside the application or in its runtime/native folder")
        })?;

        unsafe {
            let library = Library::new(&path).with_context(|| format!("loading {}", path.display()))?;
            let abi: AbiVersion = *library.get(b"h3_cuda_abi_version\0")?;
            let version = abi();
            if version != 0x0001_0000 {
                return Err(anyhow!("unsupported native CUDA ABI version 0x{version:08x}"));
            }
            let get_count: GetDeviceCount = *library.get(b"h3_cuda_get_device_count\0")?;
            let get_device_info: GetDeviceInfo = *library.get(b"h3_cuda_get_device_info\0")?;
            let self_test: SelfTest = *library.get(b"h3_cuda_cublas_self_test\0")?;
            let last_error: LastError = *library.get(b"h3_cuda_last_error\0")?;

            let mut count = 0;
            let status = get_count(&mut count);
            if status != 0 {
                return Err(anyhow!("CUDA device enumeration failed ({status}): {}", read_error(last_error)));
            }
            let mut report = format!("Native CUDA runtime loaded from {}\nABI: 1.0.0\nDevices: {count}", path.display());
            for ordinal in 0..count {
                let mut info = std::mem::zeroed::<DeviceInfo>();
                let status = get_device_info(ordinal, &mut info);
                if status != 0 {
                    return Err(anyhow!("device {ordinal} query failed ({status}): {}", read_error(last_error)));
                }
                let name = CStr::from_ptr(info.name.as_ptr()).to_string_lossy();
                report.push_str(&format!(
                    "\n\nGPU {ordinal}: {name}\nCompute capability: {}.{}\nSMs: {}\nVRAM: {:.2} GiB\nCUDA runtime: {}.{}\nDriver API: {}.{}",
                    info.compute_major, info.compute_minor, info.multiprocessor_count,
                    info.total_global_memory as f64 / 1_073_741_824.0,
                    info.runtime_version / 1000, (info.runtime_version % 1000) / 10,
                    info.driver_version / 1000, (info.driver_version % 1000) / 10
                ));
            }

            Ok(Self {
                _library: library,
                get_device_info,
                self_test,
                last_error,
                device_count: count,
                device_report: report,
            })
        }
    }

    pub fn report(&self) -> &str {
        &self.device_report
    }

    pub fn self_test(&self) -> Result<String> {
        if self.device_count == 0 {
            return Err(anyhow!("no CUDA-capable GPU was found"));
        }
        let mut error = 0.0f32;
        let status = unsafe { (self.self_test)(0, &mut error) };
        if status != 0 {
            return Err(anyhow!("cuBLAS self-test failed ({status}): {}", unsafe { read_error(self.last_error) }));
        }
        Ok(format!("PASS — cuBLAS SGEMM executed on GPU 0. Maximum absolute error: {error:.6}"))
    }
}

unsafe fn read_error(last_error: LastError) -> String {
    let ptr = last_error();
    if ptr.is_null() {
        "no native diagnostic available".to_owned()
    } else {
        CStr::from_ptr(ptr).to_string_lossy().into_owned()
    }
}
