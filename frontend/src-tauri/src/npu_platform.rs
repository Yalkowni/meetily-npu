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
