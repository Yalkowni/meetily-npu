//! Which laptop NPU this machine has, from the processor name.
//!
//! The x64 build serves Intel and AMD laptops from one installer, so the NPU runtime is
//! chosen at run time:
//! - Intel Core Ultra (Meteor Lake and newer): Intel NPU through OpenVINO.
//! - AMD Ryzen AI (XDNA 2: Ryzen AI 300 "Strix/Krackan", Ryzen AI Max "Strix Halo", Ryzen
//!   AI 400 and newer): AMD NPU through Ryzen AI. Every XDNA 2 part is branded "Ryzen AI";
//!   the 2023 XDNA 1 parts ("Ryzen 7 7840U", "Ryzen 7 8840U") are not, and are left on the
//!   CPU like other pre-2024 chips.
//! - Anything else: no NPU path (CPU, or the Intel GPU through OpenVINO where present).
//!
//! `MEETILY_NPU_VENDOR=intel|amd|none` overrides the detection (testing, or a new chip whose
//! name is not recognised yet).

use std::sync::OnceLock;

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum NpuVendor {
    Intel,
    Amd,
    Qualcomm,
    None,
}

/// The NPU vendor of this machine (detected once).
pub fn npu_vendor() -> NpuVendor {
    static VENDOR: OnceLock<NpuVendor> = OnceLock::new();
    *VENDOR.get_or_init(|| {
        if let Ok(forced) = std::env::var("MEETILY_NPU_VENDOR") {
            let vendor = match forced.to_lowercase().as_str() {
                "intel" => NpuVendor::Intel,
                "amd" => NpuVendor::Amd,
                "qualcomm" => NpuVendor::Qualcomm,
                _ => NpuVendor::None,
            };
            log::warn!("MEETILY_NPU_VENDOR={} -> {:?}", forced, vendor);
            return vendor;
        }
        let name = processor_name();
        let vendor = name.as_deref().map(classify).unwrap_or(NpuVendor::None);
        log::info!("NPU platform: processor {:?} -> {:?}", name.as_deref().unwrap_or("<unknown>"), vendor);
        vendor
    })
}

/// Classify a Windows processor name.
pub fn classify(name: &str) -> NpuVendor {
    let upper = name.to_uppercase();
    if upper.contains("SNAPDRAGON") || upper.contains("QUALCOMM") {
        return NpuVendor::Qualcomm;
    }
    if upper.contains("AMD") || upper.contains("RYZEN") {
        // "AMD Ryzen AI 9 HX 370 w/ Radeon 890M", "AMD RYZEN AI MAX+ 395 w/ Radeon 8060S",
        // "AMD Ryzen AI 7 PRO 360", "AMD Ryzen AI Z2 Extreme".
        return if upper.contains("RYZEN AI") { NpuVendor::Amd } else { NpuVendor::None };
    }
    if upper.contains("INTEL") {
        // "Intel(R) Core(TM) Ultra 7 155H", "Intel(R) Core(TM) Ultra 9 288V",
        // "Intel(R) Core(TM) Ultra X7 358H". Older Core i-series have no NPU, but OpenVINO
        // may still use their GPU, so Intel machines keep the OpenVINO path either way.
        return NpuVendor::Intel;
    }
    NpuVendor::None
}

/// AMD's ONNX Runtime folder once it has been chosen for this process (see
/// `select_onnx_runtime`).
static AMD_RUNTIME: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();

/// The AMD Ryzen AI runtime folder in use, if the app runs on AMD's ONNX Runtime.
pub fn amd_npu_runtime() -> Option<&'static std::path::Path> {
    AMD_RUNTIME.get().and_then(|dir| dir.as_deref())
}

/// The ONNX Runtime DLL this process should load.
///
/// EXPERIMENTAL, UNTESTED ON AMD HARDWARE. On a Ryzen AI laptop with AMD Ryzen AI Software
/// installed, this returns AMD's `onnxruntime.dll` from its `deployment` folder, because AMD's
/// NPU execution provider (VitisAI) only works with AMD's own ONNX Runtime build. Everything else
/// keeps `bundled`. AMD's DLL is used only after it loads and offers the ONNX Runtime API version
/// the app needs (22, i.e. ONNX Runtime 1.22+); otherwise the bundled runtime is used, so a broken
/// or old AMD install cannot stop the app from transcribing. `MEETILY_AMD_NPU=0` disables this.
///
/// Must be called once, before ONNX Runtime is initialised (the choice cannot change later).
#[cfg(windows)]
pub fn select_onnx_runtime(bundled: &std::path::Path) -> std::path::PathBuf {
    let chosen = AMD_RUNTIME.get_or_init(|| {
        if npu_vendor() != NpuVendor::Amd {
            return None;
        }
        if std::env::var("MEETILY_AMD_NPU").is_ok_and(|v| v == "0") {
            log::info!("MEETILY_AMD_NPU=0: using the bundled ONNX Runtime");
            return None;
        }
        match find_amd_runtime().and_then(|dir| check_amd_runtime(&dir).map(|version| (dir, version))) {
            Ok((dir, version)) => {
                log::info!(
                    "AMD Ryzen AI runtime found (ONNX Runtime {}) in {}; the AMD NPU path is EXPERIMENTAL",
                    version,
                    dir.display()
                );
                // AMD's provider DLLs load further DLLs (vaiml.dll, dyn_dispatch_core.dll, ...) by
                // name from their own folder; make sure Windows can find them.
                let path = std::env::var_os("PATH").unwrap_or_default();
                let mut paths = vec![dir.clone()];
                paths.extend(std::env::split_paths(&path));
                if let Ok(joined) = std::env::join_paths(paths) {
                    std::env::set_var("PATH", joined);
                }
                Some(dir)
            }
            Err(reason) => {
                log::info!("AMD NPU not used for speech: {}", reason);
                None
            }
        }
    });
    match chosen {
        Some(dir) => dir.join("onnxruntime.dll"),
        None => bundled.to_path_buf(),
    }
}

/// AMD Ryzen AI Software's `deployment` folder (or `MEETILY_RYZENAI_DIR`).
#[cfg(windows)]
fn find_amd_runtime() -> Result<std::path::PathBuf, String> {
    let mut candidates = Vec::new();
    if let Some(dir) = std::env::var_os("MEETILY_RYZENAI_DIR") {
        candidates.push(std::path::PathBuf::from(dir));
    }
    if let Some(install) = std::env::var_os("RYZEN_AI_INSTALLATION_PATH") {
        candidates.push(std::path::PathBuf::from(install).join("deployment"));
    }
    candidates
        .into_iter()
        .find(|dir| dir.join("onnxruntime.dll").exists() && dir.join("onnxruntime_providers_vitisai.dll").exists())
        .ok_or_else(|| "AMD Ryzen AI Software is not installed (no deployment folder with the VitisAI provider)".to_string())
}

/// Load AMD's onnxruntime.dll (resolving its dependencies from its own folder) and check that it
/// offers API version 22. The DLL stays loaded, so ONNX Runtime's own load of the same path reuses
/// it with its dependencies already resolved.
#[cfg(windows)]
fn check_amd_runtime(dir: &std::path::Path) -> Result<String, String> {
    use std::os::windows::ffi::OsStrExt;
    use windows::core::{PCSTR, PCWSTR};
    use windows::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryExW, LOAD_WITH_ALTERED_SEARCH_PATH};

    #[repr(C)]
    struct OrtApiBase {
        get_api: unsafe extern "system" fn(u32) -> *const core::ffi::c_void,
        get_version_string: unsafe extern "system" fn() -> *const core::ffi::c_char,
    }
    const REQUIRED_API: u32 = 22;

    let dll = dir.join("onnxruntime.dll");
    let wide: Vec<u16> = dll.as_os_str().encode_wide().chain(Some(0)).collect();
    // SAFETY: valid NUL-terminated path; the module is intentionally never freed.
    let module = unsafe { LoadLibraryExW(PCWSTR(wide.as_ptr()), None, LOAD_WITH_ALTERED_SEARCH_PATH) }
        .map_err(|e| format!("cannot load {}: {}", dll.display(), e))?;
    // SAFETY: OrtGetApiBase is ONNX Runtime's stable C entry point.
    let entry = unsafe { GetProcAddress(module, PCSTR(b"OrtGetApiBase\0".as_ptr())) }
        .ok_or_else(|| format!("{} has no OrtGetApiBase", dll.display()))?;
    let get_api_base: unsafe extern "system" fn() -> *const OrtApiBase = unsafe { std::mem::transmute(entry) };
    unsafe {
        let base = get_api_base();
        if base.is_null() {
            return Err("OrtGetApiBase returned null".into());
        }
        let version_ptr = ((*base).get_version_string)();
        let version = if version_ptr.is_null() {
            "?".to_string()
        } else {
            std::ffi::CStr::from_ptr(version_ptr).to_string_lossy().into_owned()
        };
        if ((*base).get_api)(REQUIRED_API).is_null() {
            return Err(format!("AMD's ONNX Runtime {} is too old (API {} needed)", version, REQUIRED_API));
        }
        Ok(version)
    }
}

/// Windows processor name, e.g. "AMD Ryzen AI 9 HX 370 w/ Radeon 890M".
#[cfg(windows)]
pub fn processor_name() -> Option<String> {
    #[link(name = "advapi32")]
    extern "system" {
        fn RegGetValueW(
            key: isize,
            sub_key: *const u16,
            value: *const u16,
            flags: u32,
            value_type: *mut u32,
            data: *mut core::ffi::c_void,
            data_len: *mut u32,
        ) -> i32;
    }
    // HKEY_LOCAL_MACHINE is the sign-extended 0x80000002.
    const HKEY_LOCAL_MACHINE: isize = 0x8000_0002_u32 as i32 as isize;
    const RRF_RT_REG_SZ: u32 = 0x0000_0002;

    let wide = |s: &str| s.encode_utf16().chain(Some(0)).collect::<Vec<u16>>();
    let sub_key = wide(r"HARDWARE\DESCRIPTION\System\CentralProcessor\0");
    let value = wide("ProcessorNameString");
    let mut buffer = [0_u16; 256];
    let mut len = (buffer.len() * 2) as u32;
    // SAFETY: valid NUL-terminated strings; `len` is the buffer size in bytes.
    let status = unsafe {
        RegGetValueW(
            HKEY_LOCAL_MACHINE,
            sub_key.as_ptr(),
            value.as_ptr(),
            RRF_RT_REG_SZ,
            std::ptr::null_mut(),
            buffer.as_mut_ptr().cast(),
            &mut len,
        )
    };
    if status != 0 {
        return None;
    }
    let chars = (len as usize / 2).saturating_sub(1).min(buffer.len());
    Some(String::from_utf16_lossy(&buffer[..chars]).trim().to_string())
}

#[cfg(not(windows))]
pub fn processor_name() -> Option<String> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_laptop_processors() {
        for (name, vendor) in [
            ("AMD Ryzen AI 9 HX 370 w/ Radeon 890M", NpuVendor::Amd),
            ("AMD RYZEN AI MAX+ 395 w/ Radeon 8060S", NpuVendor::Amd),
            ("AMD Ryzen AI 7 PRO 360 w/ Radeon 880M", NpuVendor::Amd),
            ("AMD Ryzen AI 5 340 w/ Radeon 840M", NpuVendor::Amd),
            ("AMD Ryzen 7 7840U w/ Radeon 780M Graphics", NpuVendor::None),
            ("AMD Ryzen 9 8945HS w/ Radeon 780M Graphics", NpuVendor::None),
            ("AMD Ryzen 9 7950X 16-Core Processor", NpuVendor::None),
            ("Intel(R) Core(TM) Ultra 9 185H", NpuVendor::Intel),
            ("Intel(R) Core(TM) Ultra 7 258V", NpuVendor::Intel),
            ("Snapdragon(R) X Elite - X1E80100 - Qualcomm(R) Oryon(TM) CPU", NpuVendor::Qualcomm),
        ] {
            assert_eq!(classify(name), vendor, "{}", name);
        }
    }
}
