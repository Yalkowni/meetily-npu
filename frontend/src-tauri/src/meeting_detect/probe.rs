//! Windows: which programs are capturing from a microphone right now, and their window titles.
//!
//! Uses the audio session API (the same data as the volume mixer): every active capture
//! session on every active microphone, mapped to its process. Processes that capture on behalf
//! of a host app (WebView2 helpers, used by the new Teams and many Electron-free apps) are
//! attributed to the app that started them.
//!
//! (The CapabilityAccessManager registry store looks like the obvious source, but current
//! Windows 11 builds no longer keep its timestamps up to date.)

use std::collections::HashMap;

use windows::core::{Interface, BOOL, PWSTR};
use windows::Win32::Foundation::{CloseHandle, HWND, LPARAM};
use windows::Win32::Media::Audio::{
    eCapture, AudioSessionStateActive, IAudioSessionControl2, IAudioSessionManager2, IMMDeviceEnumerator,
    MMDeviceEnumerator, DEVICE_STATE_ACTIVE,
};
use windows::Win32::System::Com::{CoCreateInstance, CoInitializeEx, CLSCTX_ALL, COINIT_MULTITHREADED};
use windows::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, Process32FirstW, Process32NextW, PROCESSENTRY32W, TH32CS_SNAPPROCESS,
};
use windows::Win32::System::Threading::{
    OpenProcess, QueryFullProcessImageNameW, PROCESS_NAME_WIN32, PROCESS_QUERY_LIMITED_INFORMATION,
};
use windows::Win32::UI::WindowsAndMessaging::{
    EnumWindows, GetWindowTextLengthW, GetWindowTextW, GetWindowThreadProcessId, IsWindowVisible,
};

/// Helper processes that capture audio for a parent app; we report the parent instead.
const HELPER_PROCESSES: &[&str] = &["msedgewebview2.exe", "audiodg.exe"];

/// Process ids with an active capture session on any active microphone.
fn capturing_process_ids() -> windows::core::Result<Vec<u32>> {
    unsafe {
        // Already-initialized threads (in either model) are fine for these calls.
        let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
        let enumerator: IMMDeviceEnumerator = CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)?;
        let devices = enumerator.EnumAudioEndpoints(eCapture, DEVICE_STATE_ACTIVE)?;
        let mut pids = Vec::new();
        for i in 0..devices.GetCount()? {
            let Ok(device) = devices.Item(i) else { continue };
            let Ok(manager) = device.Activate::<IAudioSessionManager2>(CLSCTX_ALL, None) else { continue };
            let Ok(sessions) = manager.GetSessionEnumerator() else { continue };
            for j in 0..sessions.GetCount().unwrap_or(0) {
                let Ok(control) = sessions.GetSession(j) else { continue };
                if control.GetState().ok() != Some(AudioSessionStateActive) {
                    continue;
                }
                if let Ok(Ok(pid)) = control.cast::<IAudioSessionControl2>().map(|c| c.GetProcessId()) {
                    if pid != 0 && !pids.contains(&pid) {
                        pids.push(pid);
                    }
                }
            }
        }
        Ok(pids)
    }
}

/// pid -> (exe name lower-case, parent pid) for every running process.
fn process_table() -> HashMap<u32, (String, u32)> {
    let mut table = HashMap::new();
    unsafe {
        let Ok(snapshot) = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0) else { return table };
        let mut entry = PROCESSENTRY32W { dwSize: std::mem::size_of::<PROCESSENTRY32W>() as u32, ..Default::default() };
        let mut ok = Process32FirstW(snapshot, &mut entry).is_ok();
        while ok {
            let length = entry.szExeFile.iter().position(|&c| c == 0).unwrap_or(entry.szExeFile.len());
            let exe = String::from_utf16_lossy(&entry.szExeFile[..length]).to_ascii_lowercase();
            table.insert(entry.th32ProcessID, (exe, entry.th32ParentProcessID));
            ok = Process32NextW(snapshot, &mut entry).is_ok();
        }
        let _ = CloseHandle(snapshot);
    }
    table
}

/// Executable names (lower-case) of the apps capturing from a microphone right now.
pub fn microphone_users() -> Vec<String> {
    let pids = match capturing_process_ids() {
        Ok(pids) => pids,
        Err(error) => {
            log::debug!("Meeting detection: audio session query failed: {}", error);
            return Vec::new();
        }
    };
    if pids.is_empty() {
        return Vec::new();
    }
    let table = process_table();
    let mut users = Vec::new();
    for pid in pids {
        let mut current = pid;
        // Walk up past helper processes to the app that owns them.
        for _ in 0..6 {
            let Some((exe, parent)) = table.get(&current) else { break };
            if HELPER_PROCESSES.contains(&exe.as_str()) && table.contains_key(parent) {
                current = *parent;
                continue;
            }
            if !users.contains(exe) {
                users.push(exe.clone());
            }
            break;
        }
    }
    users
}

fn process_exe(pid: u32) -> Option<String> {
    unsafe {
        let process = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid).ok()?;
        let mut buffer = [0u16; 1024];
        let mut length = buffer.len() as u32;
        let result = QueryFullProcessImageNameW(process, PROCESS_NAME_WIN32, PWSTR(buffer.as_mut_ptr()), &mut length);
        let _ = CloseHandle(process);
        result.ok()?;
        let path = String::from_utf16_lossy(&buffer[..length as usize]);
        Some(path.rsplit('\\').next().unwrap_or(&path).to_ascii_lowercase())
    }
}

unsafe extern "system" fn collect_window(hwnd: HWND, lparam: LPARAM) -> BOOL {
    let windows = &mut *(lparam.0 as *mut Vec<(u32, String)>);
    if IsWindowVisible(hwnd).as_bool() {
        let length = GetWindowTextLengthW(hwnd);
        if length > 0 {
            let mut buffer = vec![0u16; length as usize + 1];
            let copied = GetWindowTextW(hwnd, &mut buffer);
            let mut pid = 0u32;
            GetWindowThreadProcessId(hwnd, Some(&mut pid));
            windows.push((pid, String::from_utf16_lossy(&buffer[..copied as usize])));
        }
    }
    BOOL(1)
}

/// Visible top-level window titles grouped by executable file name (lower-case).
pub fn window_titles() -> HashMap<String, Vec<String>> {
    let mut windows: Vec<(u32, String)> = Vec::new();
    unsafe {
        let _ = EnumWindows(Some(collect_window), LPARAM(&mut windows as *mut _ as isize));
    }
    let mut exe_by_pid: HashMap<u32, Option<String>> = HashMap::new();
    let mut titles: HashMap<String, Vec<String>> = HashMap::new();
    for (pid, title) in windows {
        let exe = exe_by_pid.entry(pid).or_insert_with(|| process_exe(pid)).clone();
        if let Some(exe) = exe {
            titles.entry(exe).or_default().push(title);
        }
    }
    titles
}

#[cfg(test)]
mod tests {
    /// `cargo test --lib meeting_detect::probe -- --ignored --nocapture` while in a call.
    #[test]
    #[ignore = "reads this machine's live microphone usage"]
    fn print_live_microphone_users() {
        let users = super::microphone_users();
        println!("RESULT microphone users: {:?}", users);
        let titles = super::window_titles();
        for user in &users {
            let window_titles = titles.get(user).cloned().unwrap_or_default();
            println!("RESULT {} -> {:?} windows={:?}", user, super::super::apps::classify(user, &window_titles), window_titles);
        }
    }
}
