//! "Start Meetily when I sign in" via the per-user Run key (Windows). Launches with
//! `--minimized` so the app starts in the tray, ready for dictation.

use anyhow::{anyhow, Result};
use windows::core::{w, PCWSTR};
use windows::Win32::System::Registry::{
    RegDeleteKeyValueW, RegGetValueW, RegSetKeyValueW, HKEY_CURRENT_USER, REG_SZ, RRF_RT_REG_SZ,
};

const RUN_KEY: PCWSTR = w!("Software\\Microsoft\\Windows\\CurrentVersion\\Run");
const VALUE_NAME: PCWSTR = w!("Meetily");
pub const MINIMIZED_ARG: &str = "--minimized";

fn command_line() -> Result<String> {
    let exe = std::env::current_exe()?;
    Ok(format!("\"{}\" {}", exe.display(), MINIMIZED_ARG))
}

pub fn is_enabled() -> bool {
    let mut size = 0u32;
    unsafe {
        RegGetValueW(HKEY_CURRENT_USER, RUN_KEY, VALUE_NAME, RRF_RT_REG_SZ, None, None, Some(&mut size))
            .is_ok()
    }
}

pub fn set_enabled(enabled: bool) -> Result<()> {
    unsafe {
        if enabled {
            let value: Vec<u16> = command_line()?.encode_utf16().chain(Some(0)).collect();
            RegSetKeyValueW(
                HKEY_CURRENT_USER,
                RUN_KEY,
                VALUE_NAME,
                REG_SZ.0,
                Some(value.as_ptr() as *const _),
                (value.len() * 2) as u32,
            )
            .ok()
            .map_err(|e| anyhow!("Could not enable start at sign-in: {}", e))
        } else {
            let status = RegDeleteKeyValueW(HKEY_CURRENT_USER, RUN_KEY, VALUE_NAME);
            if status.is_ok() || status == windows::Win32::Foundation::ERROR_FILE_NOT_FOUND {
                Ok(())
            } else {
                Err(anyhow!("Could not disable start at sign-in: {:?}", status))
            }
        }
    }
}

/// True when this process was started by the Run key (start hidden in the tray).
pub fn launched_minimized() -> bool {
    std::env::args().any(|arg| arg == MINIMIZED_ARG)
}
